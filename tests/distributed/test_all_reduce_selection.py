# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`CudaCommunicator.all_reduce` against the fork's first-match chain before
the selector hook.

Each production topology (B300 SM103 TP8 NVLink; PRO 6000 SM120 PCIe TP8
decode, TP4 prefill and DP8; MI350X gfx950 TP8) is built from resources whose
size gates hold the tuned table values and whose runs return the path's name,
in the communicator's order: the selector first, the PCIe IPC workspace and its
codec at warmup. Every sampled message must reach the backend the old chain
chose, both through the tables (upstream's chain routes upstream's backends,
the selector only the fork's own) and through a cost model whose synthetic
alpha-beta lines cross exactly where those tables switch.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

import vllm.envs as envs
from vllm.config.comm import CommConfig
from vllm.distributed.device_communicators import cuda_communicator
from vllm.distributed.device_communicators import flashinfer_all_reduce as fi_ar
from vllm.distributed.device_communicators import (
    flashinfer_pcie_ipc_all_reduce as pcie_ipc,
)
from vllm.distributed.device_communicators.aiter_custom_all_reduce import (
    AiterCustomAllreduce,
)
from vllm.distributed.device_communicators.all_reduce_utils import (
    CUSTOM_ALL_REDUCE_MAX_SIZES,
    FI_MNNVL_ALLREDUCE_MAX_SIZE_MB,
    SYMM_MEM_ALL_REDUCE_MAX_SIZES,
    should_nccl_symm_mem_allreduce,
)
from vllm.distributed.device_communicators.collectives.all_reduce import (
    build_all_reduce_selector,
)
from vllm.distributed.device_communicators.collectives.backend import (
    CollectiveBackend,
    CollectiveOp,
    Regime,
)
from vllm.distributed.device_communicators.collectives.cost_model import (
    AlphaBeta,
    Segment,
)
from vllm.distributed.device_communicators.collectives.pcie import (
    PCIE_DMA_ALL_REDUCE_MIN_BYTES,
)
from vllm.distributed.device_communicators.custom_all_reduce import CustomAllreduce
from vllm.distributed.device_communicators.pcie_dma_ring import PcieDmaRing
from vllm.distributed.device_communicators.pcie_ipc_envelope import (
    EnvelopeDecision,
    StrategyCurve,
)
from vllm.distributed.device_communicators.pcie_transport import (
    PcieCollectiveRouter,
    TransportContext,
    _is_stream_capturing,
)
from vllm.distributed.device_communicators.quick_all_reduce import QuickAllReduce
from vllm.distributed.device_communicators.symm_mem import SymmMemCommunicator
from vllm.platforms import current_platform

KiB, MiB = 1 << 10, 1 << 20
CUDA = torch.device("cuda:0")
AR = CollectiveOp.ALL_REDUCE
REGIMES = [
    Regime(graph=g, sm_contended=c) for g in (False, True) for c in (False, True)
]


class FakeTensor:
    """The shape, dtype and layout of a device tensor, without its memory."""

    def __init__(self, shape: tuple[int, ...], dtype: torch.dtype, contiguous=True):
        self.shape = shape
        self.dtype = dtype
        self.device = CUDA
        self.is_cuda = True
        self._contiguous = contiguous
        self._numel = math.prod(shape)
        self.nbytes = self._numel * dtype.itemsize

    def numel(self) -> int:
        return self._numel

    def element_size(self) -> int:
        return self.dtype.itemsize

    def dim(self) -> int:
        return len(self.shape)

    def is_contiguous(self) -> bool:
        return self._contiguous

    def is_floating_point(self) -> bool:
        return self.dtype.is_floating_point

    def storage(self) -> SimpleNamespace:
        return SimpleNamespace(nbytes=lambda: 2 * self.nbytes)

    def storage_offset(self) -> int:
        return 0

    def data_ptr(self) -> int:
        return 1 << 20

    def reshape(self, *_shape) -> "FakeTensor":
        return self


def legacy_choice(comm: cuda_communicator.CudaCommunicator, inp) -> str:
    """The path `CudaCommunicator.all_reduce` took before the selector hook."""
    fi_ar_comm = comm.fi_ar_comm
    use_fi_ar = (
        fi_ar_comm is not None
        and not fi_ar_comm.disabled
        and fi_ar_comm.should_use_fi_ar(inp)
    )
    pynccl = comm.pynccl_comm
    if (
        pynccl is not None
        and not use_fi_ar
        and should_nccl_symm_mem_allreduce(pynccl.world_size, inp)
    ):
        return "nccl_symm_mem"
    qr_comm = comm.qr_comm
    if (
        qr_comm is not None
        and not qr_comm.disabled
        and qr_comm.should_quick_allreduce(inp)
    ):
        return "quick_reduce"
    context = None
    ipc = comm.fi_pcie_ipc_ar_comm
    if ipc is not None:
        context = TransportContext.current()
        if ipc.should_use(inp, context=context):
            auto = ipc.ar_codec == "auto"
            codec = ipc._resolve_dispatch_codec(inp) if auto else ipc.ar_codec
            return "pcie_ipc" if codec == "bf16" else f"pcie_ipc_{codec}"
    if use_fi_ar:
        return "flashinfer"
    aiter = comm.aiter_ar_comm
    if (
        comm.use_aiter_allreduce
        and aiter is not None
        and not aiter.disabled
        and aiter.should_custom_ar(inp)
    ):
        return "aiter_custom"
    ca_comm = comm.ca_comm
    if ca_comm is not None and not ca_comm.disabled and ca_comm.should_custom_ar(inp):
        return "custom"
    if (
        envs.VLLM_BATCH_INVARIANT
        and current_platform.is_rocm()
        and inp.is_floating_point()
    ):
        return "rocm_batch_invariant"
    symm = comm.symm_mem_comm
    if symm is not None and symm.should_use_symm_mem(inp):
        return "torch_symm_mem"
    router, ring = comm.pcie, comm.pcie.dma_ring
    if ring is not None:
        context = TransportContext.current() if context is None else context
        if comm._owns_pcie_dma_ring and router.use_dma_all_reduce(inp, context):
            return (
                "pcie_dma" if ring.ar_codec == "bf16" else f"pcie_dma_{ring.ar_codec}"
            )
        if not _is_stream_capturing(inp) and all(
            router.use_dma(inp, inp.numel(), op, context)
            for op in ("all_gather", "reduce_scatter")
        ):
            return "pcie_dma_rs_ag"
    if pynccl is None or pynccl.disabled:
        return "torch_distributed"
    return "nccl"


def line(alpha: float, beta: float) -> AlphaBeta:
    return AlphaBeta((Segment(0, alpha, beta),))


def crossing(alpha: float, other: AlphaBeta, nbytes: float) -> AlphaBeta:
    """The line from `alpha` that meets `other` at `nbytes`."""
    return line(alpha, (other.predict(nbytes) - alpha) / nbytes)


def _custom_all_reduce(world_size: int, max_size: int, fully_connected: bool):
    comm = CustomAllreduce.__new__(CustomAllreduce)
    comm.__dict__.update(
        disabled=not fully_connected,
        _ptr=0,
        _IS_CAPTURING=False,
        mnnvl_only=False,
        world_size=world_size,
        max_size=max_size,
        fully_connected=fully_connected,
        batch_invariant=False,
    )
    return comm


def _flashinfer(monkeypatch, world_size: int, max_size: int):
    monkeypatch.setattr(fi_ar.FlashInferAllReduce, "_ensure_workspace", Mock())
    monkeypatch.setattr(
        fi_ar,
        "get_fi_ar_workspace",
        lambda **_: SimpleNamespace(is_buffer_size_sufficient=lambda **__: True),
    )
    comm = fi_ar.FlashInferAllReduce.__new__(fi_ar.FlashInferAllReduce)
    comm.__dict__.update(
        disabled=False,
        group=object(),
        device=CUDA,
        world_size=world_size,
        rank=0,
        max_workspace_size=max_size,
        max_num_tokens=0,
    )
    return comm


def _symm_mem(max_size: int) -> SymmMemCommunicator:
    comm = SymmMemCommunicator.__new__(SymmMemCommunicator)
    comm.__dict__.update(disabled=False, dtype=torch.bfloat16, max_size=max_size)
    return comm


class _IpcWorkspace:
    """Prepared for every shape up to `max_rows` rows, in both codecs."""

    def __init__(self, max_rows: int) -> None:
        self.max_rows = max_rows

    def supports(self, inp, codec: str | None = None) -> bool:
        return inp.shape[0] <= self.max_rows

    def all_reduce(self, inp, codec: str = "bf16") -> str:
        return "pcie_ipc" if codec == "bf16" else f"pcie_ipc_{codec}"


def _pcie_ipc() -> pcie_ipc.FlashInferPcieIpcAllReduce:
    """The PCIe IPC all-reduce of a lossy configuration as the communicator
    builds it: `setup()` at warmup allocates the workspace and resolves the
    requested `"auto"` codec, which reads `"bf16"` until then."""
    comm = pcie_ipc.FlashInferPcieIpcAllReduce.__new__(
        pcie_ipc.FlashInferPcieIpcAllReduce
    )
    comm.__dict__.update(
        disabled=False,
        device=CUDA,
        world_size=8,
        dtype=None,
        hidden_dim=0,
        widths=frozenset(),
        workspace=None,
        _requested_ar_codec="auto",
        ar_codec="bf16",
        ar_envelope={},
        ar_max_rows={},
    )
    return comm


def _set_up_pcie_ipc(
    comm: pcie_ipc.FlashInferPcieIpcAllReduce, width: int, envelope: EnvelopeDecision
) -> None:
    """What `FlashInferPcieIpcAllReduce.setup()` leaves for BF16 at `width`."""
    comm.__dict__.update(
        dtype=torch.bfloat16,
        hidden_dim=width,
        widths=frozenset({width}),
        workspace=_IpcWorkspace(max_rows=512),
        ar_codec="auto",
        ar_envelope={width: envelope},
        ar_max_rows={width: envelope.max_winning_rows},
    )


def _dma_ring(world_size: int, max_bytes: int, curves, **mins) -> PcieDmaRing:
    ring = PcieDmaRing.__new__(PcieDmaRing)
    ar_codec = "i8" if mins.get("all_reduce_min_bytes") else ""
    ring.__dict__.update(
        disabled=False,
        world_size=world_size,
        device=CUDA,
        all_reduce_min_bytes=mins.get("all_reduce_min_bytes", 0),
        sharded_min_bytes=mins.get("sharded_min_bytes", 0),
        max_numel=max_bytes // 2,
        alignment=world_size * (128 if ar_codec else 8),
        ar_codec=ar_codec,
        rs_codec="",
        curves=curves,
        _small_replay_numels=frozenset(),
        runtime=None,
        # Runs return the name of the path they took.
        all_reduce=lambda inp, use_eager_replay: (
            "pcie_dma" if ar_codec == "bf16" else f"pcie_dma_{ar_codec}"
        ),
        reduce_scatter=lambda inp: inp,
        all_gather=lambda shard: SimpleNamespace(view=lambda _: "pcie_dma_rs_ag"),
    )
    return ring


class _AiterImpl:
    """AITER's own gate: 16-byte multiples below the IPC buffer half."""

    disabled = False

    def should_custom_ar(self, inp) -> bool:
        nbytes = inp.numel() * inp.element_size()
        return nbytes % 16 == 0 and nbytes < AiterCustomAllreduce.effective_max_size()


def _aiter() -> AiterCustomAllreduce:
    comm = AiterCustomAllreduce.__new__(AiterCustomAllreduce)
    comm.__dict__.update(
        _impl=_AiterImpl(),
        _register_graph_buffers=True,
        _is_gfx950=True,
        _lamport_ar_fn=None,
    )
    return comm


def _quick_reduce_off() -> QuickAllReduce:
    comm = QuickAllReduce.__new__(QuickAllReduce)
    comm.__dict__.update(disabled=True, _flydsl_int4=None)
    return comm


def _communicator(
    world_size: int,
    unique_name: str = "tp:0",
    config: CommConfig | None = None,
    **resources,
):
    """A communicator over `resources`, its selector built as `__init__`
    builds it."""
    ring = resources.get("pcie_dma_ring")
    ipc = resources.get("fi_pcie_ipc_ar_comm")
    aiter = resources.get("aiter_ar_comm")
    comm = cuda_communicator.CudaCommunicator.__new__(
        cuda_communicator.CudaCommunicator
    )
    comm.__dict__.update(
        unique_name=unique_name,
        world_size=world_size,
        device=CUDA,
        device_group=object(),
        pynccl_comm=Mock(
            disabled=False, world_size=world_size, all_reduce=lambda inp: "nccl"
        ),
        qr_comm=resources.get("qr_comm"),
        fi_pcie_ipc_ar_comm=ipc,
        fi_pcie_ipc_ag_comm=None,
        _owns_fi_pcie_ipc_comms=ipc is not None,
        fi_ar_comm=resources.get("fi_ar_comm"),
        use_aiter_allreduce=aiter is not None,
        aiter_ar_comm=aiter,
        _owns_aiter_ar_comm=aiter is not None,
        ca_comm=resources.get("ca_comm"),
        symm_mem_comm=resources.get("symm_mem_comm"),
        pcie_dma_ring=ring,
        _owns_pcie_dma_ring=ring is not None,
        pcie=PcieCollectiveRouter(world_size, ring, ipc, None),
    )
    _label_runs(comm)
    comm.collectives = build_all_reduce_selector(comm, config or CommConfig())
    return comm


def _label_runs(comm: cuda_communicator.CudaCommunicator) -> None:
    """Make each all-reduce resource return the name of the path it ran."""
    for resource, method, label in (
        (comm.qr_comm, "quick_all_reduce", "quick_reduce"),
        (comm.fi_ar_comm, "all_reduce", "flashinfer"),
        (comm.aiter_ar_comm, "custom_all_reduce", "aiter_custom"),
        (comm.ca_comm, "custom_all_reduce", "custom"),
        (comm.symm_mem_comm, "all_reduce", "torch_symm_mem"),
    ):
        if resource is not None:
            setattr(resource, method, lambda inp, label=label: label)


def _messages(widths, dtypes, row_marks, *, flat=False) -> list[FakeTensor]:
    """2D messages around every byte threshold; with `flat` also 1D and
    non-contiguous ones."""
    shapes = []
    for width in widths:
        row_bytes = width * 2
        rows = {*range(1, 17), *(int(1.3**k) for k in range(40))}
        for mark in row_marks:
            rows.update(max(1, mark // row_bytes + d) for d in (-1, 0, 1, 2))
        for r in sorted(rows):
            for dtype in dtypes:
                shapes.append(FakeTensor((r, width), dtype))
                if flat:
                    shapes.append(FakeTensor((r * width,), dtype))
                    shapes.append(FakeTensor((r, width), dtype, contiguous=False))
    return shapes


@dataclass
class Topology:
    build: Callable[[pytest.MonkeyPatch], cuda_communicator.CudaCommunicator]
    messages: list[FakeTensor]
    models: dict[str, AlphaBeta]
    expected: set[str]
    rocm: bool = False


def _b300(monkeypatch):
    """Kimi-K3.1 on 8x B300: FlashInfer MNNVL, custom all-reduce, PyTorch
    symmetric memory, NCCL."""
    fi_max = int(FI_MNNVL_ALLREDUCE_MAX_SIZE_MB[(103, 8, 1)] * MiB)
    return _communicator(
        8,
        fi_ar_comm=_flashinfer(monkeypatch, 8, fi_max),
        ca_comm=_custom_all_reduce(8, CUSTOM_ALL_REDUCE_MAX_SIZES["10.3"][8], True),
        symm_mem_comm=_symm_mem(SYMM_MEM_ALL_REDUCE_MAX_SIZES["10.3"][8]),
    )


_NVLINK_NCCL = line(25.0, 1 / 400e3)
_SYMM = crossing(15.0, _NVLINK_NCCL, SYMM_MEM_ALL_REDUCE_MAX_SIZES["10.3"][8] + 1)

B300 = Topology(
    build=_b300,
    messages=_messages(
        (7168, 7),
        (torch.bfloat16, torch.float32),
        (4 * MiB, 64 * MiB, 128 * MiB),
        flat=True,
    ),
    models={
        "nccl": _NVLINK_NCCL,
        "torch_symm_mem": _SYMM,
        "custom": crossing(8.0, _SYMM, CUSTOM_ALL_REDUCE_MAX_SIZES["10.3"][8]),
        "flashinfer": crossing(
            4.0, _NVLINK_NCCL, FI_MNNVL_ALLREDUCE_MAX_SIZE_MB[(103, 8, 1)] * MiB + 1
        ),
    },
    expected={"flashinfer", "custom", "torch_symm_mem", "nccl"},
)


LOSSY_DMA = CommConfig(lossy_all_reduce=True, pcie_dma_all_reduce=True)


def _pro6000_tp8_lossy(width: int, envelope: EnvelopeDecision, curve: StrategyCurve):
    """8x PRO 6000 with `lossy_all_reduce` and `pcie_dma_all_reduce`: PCIe IPC
    (BF16/INT8 by the startup envelope), the copy-engine ring (INT8 leg,
    startup curve), NCCL; warmed up after the communicator was built."""
    ring = _dma_ring(
        8,
        16 * MiB,
        {"all_reduce": curve},
        all_reduce_min_bytes=PCIE_DMA_ALL_REDUCE_MIN_BYTES,
    )
    ipc = _pcie_ipc()
    comm = _communicator(
        8,
        config=LOSSY_DMA,
        fi_pcie_ipc_ar_comm=ipc,
        ca_comm=_custom_all_reduce(8, 8 * MiB, fully_connected=False),
        pcie_dma_ring=ring,
    )
    _set_up_pcie_ipc(ipc, width, envelope)
    return comm


def _pro6000_decode(monkeypatch):
    """DeepSeek-V4.1 decode on 8x PRO 6000, lossy configuration."""
    envelope = EnvelopeDecision.from_codec_points(
        [(1, "bf16"), (4, "bf16"), (8, "int8"), (32, "int8"), (128, "int8")]
        + [(256, None)]
    )
    curve = StrategyCurve.from_items(
        [(512 * KiB, "nccl"), (MiB, "dma_ring"), (2 * MiB, "dma_ring")]
        + [(8 * MiB, "dma_ring")]
    )
    return _pro6000_tp8_lossy(4096, envelope, curve)


_PCIE_NCCL = line(25.0, 1 / 20e3)
_DMA = crossing(60.0, _PCIE_NCCL, 768 * KiB + 1)
_IPC_INT8 = crossing(8.0, _DMA, 128.5 * 8192)

PRO6000_DECODE = Topology(
    build=_pro6000_decode,
    messages=_messages(
        (4096, 1024), (torch.bfloat16, torch.float32), (512 * KiB, 768 * KiB, MiB)
    ),
    models={
        "nccl": _PCIE_NCCL,
        "pcie_dma_i8": _DMA,
        "pcie_ipc_int8": _IPC_INT8,
        "pcie_ipc": crossing(4.0, _IPC_INT8, 6.5 * 8192),
    },
    expected={"pcie_ipc", "pcie_ipc_int8", "pcie_dma_i8", "nccl"},
)


def _pro6000_prefill(monkeypatch):
    """DeepSeek-V4.1 prefill, 4 GPUs per instance: eager all-reduces as a ring
    reduce-scatter plus all-gather where both startup curves pick the ring."""
    gather = StrategyCurve.from_items([(2 * MiB, "dma_ring"), (32 * MiB, "dma_ring")])
    scatter = StrategyCurve.from_items(
        [(2 * MiB, "nccl"), (4 * MiB, "dma_ring"), (32 * MiB, "dma_ring")]
    )
    ring = _dma_ring(
        4,
        128 * MiB,
        {"all_gather": gather, "reduce_scatter": scatter},
        sharded_min_bytes=2 * MiB,
    )
    return _communicator(
        4, ca_comm=_custom_all_reduce(4, 8 * MiB, False), pcie_dma_ring=ring
    )


PRO6000_PREFILL = Topology(
    build=_pro6000_prefill,
    messages=_messages((4096,), (torch.bfloat16,), (2 * MiB, 3 * MiB, 128 * MiB)),
    models={
        "nccl": _PCIE_NCCL,
        "pcie_dma_rs_ag": crossing(60.0, _PCIE_NCCL, 3 * MiB + 1),
    },
    expected={"pcie_dma_rs_ag", "nccl"},
)

PRO6000_DP8 = Topology(
    build=lambda _: _communicator(8, unique_name="dp:0"),
    messages=_messages((4096,), (torch.bfloat16,), ()),
    models={"nccl": _PCIE_NCCL},
    expected={"nccl"},
)


def _mi350x(monkeypatch):
    """Kimi-K3.1 on 8x MI350X: AITER custom all-reduce, then RCCL; QuickReduce
    is off (`VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=NONE`)."""
    return _communicator(8, qr_comm=_quick_reduce_off(), aiter_ar_comm=_aiter())


_RCCL = line(30.0, 1 / 300e3)

MI350X = Topology(
    build=_mi350x,
    messages=_messages(
        (7168,),
        (torch.bfloat16, torch.float16, torch.float32),
        (AiterCustomAllreduce.effective_max_size(),),
        flat=True,
    ),
    models={
        "nccl": _RCCL,
        "aiter_custom": crossing(6.0, _RCCL, AiterCustomAllreduce.effective_max_size()),
    },
    expected={"aiter_custom", "nccl"},
    rocm=True,
)

TOPOLOGIES = {
    "b300-sm103-tp8": B300,
    "pro6000-sm120-tp8-decode": PRO6000_DECODE,
    "pro6000-sm120-tp4-prefill": PRO6000_PREFILL,
    "pro6000-sm120-dp8": PRO6000_DP8,
    "mi350x-gfx950-tp8": MI350X,
}


@pytest.mark.parametrize("selection", ["tables", "cost_model"])
@pytest.mark.parametrize("name", list(TOPOLOGIES))
def test_all_reduce_reproduces_production_choices(monkeypatch, name, selection):
    topology = TOPOLOGIES[name]
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", False)
    monkeypatch.setattr(current_platform, "is_rocm", lambda: topology.rocm)
    comm = topology.build(monkeypatch)
    selector = comm.collectives
    if selection == "cost_model":
        # Calibration covers the regimes with free SMs; DBO steps keep the tables.
        for regime in REGIMES:
            if not regime.sm_contended:
                selector.use_cost_model(AR, regime, topology.models)
    hooked = _record_hooks(monkeypatch, selector)

    chosen: set[str] = set()
    mismatches = []
    for regime in REGIMES:
        monkeypatch.setattr(
            torch.cuda, "is_current_stream_capturing", lambda g=regime.graph: g
        )
        monkeypatch.setattr(
            "vllm.v1.worker.ubatching.dbo_enabled",
            lambda *_, c=regime.sm_contended: c,
        )
        for inp in topology.messages:
            want = legacy_choice(comm, inp)
            got = comm.all_reduce(inp)
            chosen.add(got)
            if got != want:
                mismatches.append((str(regime), inp.shape, inp.dtype, want, got))
    assert not mismatches, mismatches[:8]
    assert chosen == topology.expected
    if selection == "tables":
        # Without a cost model upstream's chain routes upstream's backends.
        assert not hooked["cost_model"]
    assert all(not backend.upstream for backend in hooked["tables"])


def _record_hooks(monkeypatch, selector) -> dict[str, list[CollectiveBackend]]:
    """The backends each of the communicator's two hooks picks."""
    hooked: dict[str, list[CollectiveBackend]] = {"cost_model": [], "tables": []}
    for hook, picks in hooked.items():
        choose = getattr(selector, f"by_{hook}")

        def recording(op, inp, regime=None, choose=choose, picks=picks):
            backend = choose(op, inp, regime)
            if backend is not None:
                picks.append(backend)
            return backend

        monkeypatch.setattr(selector, f"by_{hook}", recording)
    return hooked


@pytest.mark.parametrize("selection", ["tables", "cost_model"])
def test_pcie_int8_ipc_resolved_at_warmup_keeps_64_to_192_rows(monkeypatch, selection):
    """c33 lane C: DeepSeek-V4.1 TP8 BF16 `[rows, 5120]`. From 64 rows (640
    KiB) the INT8 DMA ring beats NCCL too, but the startup envelope keeps up
    to 192 rows on INT8 IPC, which comes first; the ring starts at 256 rows.
    The IPC workspace resolves `"auto"` only at warmup, after the
    communicator built the selector."""
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", False)
    monkeypatch.setattr(current_platform, "is_rocm", lambda: False)
    width = 5120
    envelope = EnvelopeDecision.from_codec_points(
        [(1, "bf16"), (8, "bf16"), (32, "int8"), (192, "int8"), (256, None)]
    )
    curve = StrategyCurve.from_items([(512 * KiB, "dma_ring"), (16 * MiB, "dma_ring")])
    comm = _pro6000_tp8_lossy(width, envelope, curve)
    selector = comm.collectives
    assert "pcie_ipc_int8" in [b.name for b in selector.candidates]
    if selection == "cost_model":
        # INT8 IPC is the cheapest up to 224 rows, as on c33 (30.7-67 us
        # against the ring's 84.8-138 us at 64-192 rows).
        nccl = line(25.0, 1 / 20e3)
        dma = crossing(60.0, nccl, 768 * KiB)
        ipc_int8 = crossing(8.0, dma, 224 * width * 2)
        models = {"nccl": nccl, "pcie_dma_i8": dma, "pcie_ipc_int8": ipc_int8}
        for regime in REGIMES:
            if not regime.sm_contended:
                selector.use_cost_model(AR, regime, models)
    for graph in (False, True):
        monkeypatch.setattr(
            torch.cuda, "is_current_stream_capturing", lambda g=graph: g
        )
        for rows in (64, 96, 128, 192):
            inp = FakeTensor((rows, width), torch.bfloat16)
            assert legacy_choice(comm, inp) == "pcie_ipc_int8"
            assert comm.all_reduce(inp) == "pcie_ipc_int8", (graph, rows)
        inp = FakeTensor((256, width), torch.bfloat16)
        assert comm.all_reduce(inp) == legacy_choice(comm, inp) == "pcie_dma_i8"
