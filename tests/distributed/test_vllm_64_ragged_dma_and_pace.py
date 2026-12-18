# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for vLLM #64:
1. Native ragged PCIe CE-DMA `all_gatherv` & `reduce_scatterv`
   (`VLLM_PCIE_DMA_RAGGED_AG_RS`, `pack_ragged_row_tensors` /
   `unpack_ragged_row_tensors`, `PcieDmaRing` ragged methods & capacity attrs,
   `PcieCollectiveRouter.can_dma_gatherv`/`can_dma_scatterv`, and
   `CudaCommunicator` 3-tier non-uniform routing + backwards-compat fallback).
2. Three `VLLM_DP_PREFILL_PACE` / `--enable-prefill-hold` fixes:
   - `peer_has_decodes` suppresses solo escalation during mixed decode+prefill,
   - non-RDMA default `chunk_unit` scales cleanly for `max_num_batched_tokens=2048`,
   - combined `PrefillHold` + `DPPrefillPacer` budget cap and `_solo_steps` freeze.
"""

from __future__ import annotations

import sys
import types
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist

import vllm.envs as envs
from vllm.distributed.device_communicators import (
    cuda_communicator,
    pcie_all_gatherv,
    pcie_transport,
)
from vllm.distributed.device_communicators.pcie_dma_ring import PcieDmaRing
from vllm.distributed.device_communicators.pcie_transport import (
    PcieCollectiveRouter,
    TransportContext,
)
from vllm.envs_compile_factors import COMPILE_FACTORS
from vllm.v1.core.sched import dp_prefill_hold as dph
from vllm.v1.core.sched import dp_prefill_pace as dpp
from vllm.v1.request import RequestStatus

pytestmark = pytest.mark.cpu_test


# ---------------------------------------------------------------------------
# Helpers for simulated multi-rank ragged PCIe DMA + IPC + PyNccl groups
# ---------------------------------------------------------------------------


class _FakeRaggedRuntime:
    """In-memory FlashInfer B12X DmaAllReduce stand-in supporting ragged AG/RS."""

    def __init__(
        self,
        rank: int,
        world_size: int,
        *,
        shard_capacity: int = 16 << 20,
        fp8_stage_stride: int = 16 << 20,
        support_ragged: bool = True,
        exchange_ag: list[list[torch.Tensor]] | None = None,
        exchange_rs: list[list[torch.Tensor]] | None = None,
    ) -> None:
        self.rank = rank
        self.world_size = world_size
        self.shard_capacity = shard_capacity
        self._fp8_stage_stride = fp8_stage_stride
        self.min_bytes = 0
        self.ag_calls: list[tuple[int, ...]] = []
        self.rs_calls: list[tuple[int, ...]] = []
        self._exchange_ag = exchange_ag
        self._exchange_rs = exchange_rs
        if not support_ragged:
            # Remove ragged methods so hasattr() is False on older FlashInfer.
            self._no_ragged = True

    def __getattribute__(self, name: str) -> Any:
        if name in ("all_gatherv", "reduce_scatterv") and object.__getattribute__(
            self, "__dict__"
        ).get("_no_ragged", False):
            raise AttributeError(name)
        return object.__getattribute__(self, name)

    def all_gatherv(
        self,
        inp: torch.Tensor,
        *,
        shard_bytes: tuple[int, ...],
        plan: Any,
        out: torch.Tensor,
    ) -> torch.Tensor:
        self.ag_calls.append(tuple(shard_bytes))
        if self._exchange_ag is not None:
            bufs = self._exchange_ag[0]
            offset = 0
            out_u8 = out.reshape(-1).view(torch.uint8)
            for r, sb in enumerate(shard_bytes):
                if sb > 0:
                    out_u8[offset : offset + sb].copy_(bufs[r])
                offset += sb
        return out

    def reduce_scatterv(
        self,
        inp: torch.Tensor,
        *,
        shard_elems: tuple[int, ...],
        plan: Any,
        out: torch.Tensor,
    ) -> torch.Tensor:
        self.rs_calls.append(tuple(shard_elems))
        if self._exchange_rs is not None:
            rank_inputs = self._exchange_rs[0]
            start = sum(shard_elems[: self.rank])
            length = shard_elems[self.rank]
            if length > 0:
                acc = torch.zeros(length, dtype=torch.float32)
                for r_inp in rank_inputs:
                    acc += r_inp.reshape(-1)[start : start + length].float()
                out.reshape(-1).copy_(acc.to(out.dtype))
        return out


def _make_ragged_ring(
    rank: int,
    world_size: int,
    *,
    sharded_min_bytes: int = 4096,
    max_numel: int = 16 << 20,
    shard_capacity: int = 8 << 20,
    fp8_stage_stride: int = 8 << 20,
    rs_codec: str = "",
    support_ragged: bool = True,
    exchange_ag: list[list[torch.Tensor]] | None = None,
    exchange_rs: list[list[torch.Tensor]] | None = None,
) -> tuple[PcieDmaRing, _FakeRaggedRuntime]:
    ring = PcieDmaRing.__new__(PcieDmaRing)
    ring.disabled = False
    ring.world_size = world_size
    ring.device = torch.device("cpu")
    ring.sharded_min_bytes = sharded_min_bytes
    ring.all_reduce_min_bytes = 0
    ring.max_numel = max_numel
    ring.alignment = world_size * 128
    ring.plan = object()
    ring.curves = {}
    ring.rs_codec = rs_codec
    ring.ar_codec = ""
    ring._small_replay_numels = frozenset()
    ring._disable_sharded_eager_replay = False
    rt = _FakeRaggedRuntime(
        rank,
        world_size,
        shard_capacity=shard_capacity,
        fp8_stage_stride=fp8_stage_stride,
        support_ragged=support_ragged,
        exchange_ag=exchange_ag,
        exchange_rs=exchange_rs,
    )
    ring.runtime = rt
    ring.shard_capacity = rt.shard_capacity
    ring.fp8_stage_stride = rt._fp8_stage_stride
    return ring, rt


def _make_cuda_comm(
    world_size: int,
    rank: int,
    *,
    dma_ring: PcieDmaRing | None = None,
    ipc_all_reduce: Any = None,
    ipc_all_gather: Any = None,
) -> cuda_communicator.CudaCommunicator:
    comm = cuda_communicator.CudaCommunicator.__new__(
        cuda_communicator.CudaCommunicator
    )
    comm.world_size = world_size
    comm.rank_in_group = rank
    comm.device = torch.device("cpu")
    comm.pynccl_comm = Mock(disabled=False, nccl_version=23000)
    comm.aiter_ar_comm = None
    comm.pcie_dma_ring = dma_ring
    comm._owns_pcie_dma_ring = dma_ring is not None
    comm.pcie = PcieCollectiveRouter(
        world_size,
        dma_ring=dma_ring,
        ipc_all_reduce=ipc_all_reduce,
        ipc_all_gather=ipc_all_gather,
    )
    comm._uniform_all_gather = None
    return comm


# ---------------------------------------------------------------------------
# Part 1: Ragged PCIe CE-DMA all_gatherv & reduce_scatterv
# ---------------------------------------------------------------------------


def test_ragged_ag_rs_env_default_and_compile_factor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert "VLLM_PCIE_DMA_RAGGED_AG_RS" in COMPILE_FACTORS
    monkeypatch.delenv("VLLM_PCIE_DMA_RAGGED_AG_RS", raising=False)
    assert envs.VLLM_PCIE_DMA_RAGGED_AG_RS is True
    for raw in ("0", "false", "no", "off", "FALSE"):
        monkeypatch.setenv("VLLM_PCIE_DMA_RAGGED_AG_RS", raw)
        assert envs.VLLM_PCIE_DMA_RAGGED_AG_RS is False
    monkeypatch.setenv("VLLM_PCIE_DMA_RAGGED_AG_RS", "1")
    assert envs.VLLM_PCIE_DMA_RAGGED_AG_RS is True


def test_pack_unpack_ragged_row_tensors_dsv41_fast_int64_and_zero_rows() -> None:
    """DSv4.1 `[5120, 24, 24, 160] = 5328 B/row` takes the zero-pad int64 path
    and handles `r_rank == 0` cleanly."""
    torch.manual_seed(6401)
    sizes = [17, 0, 5, 11]
    per_rank: list[list[torch.Tensor]] = []
    for r in sizes:
        per_rank.append(
            [
                torch.randn((r, 5120), dtype=torch.float32).to(torch.float8_e4m3fn),
                torch.randn((r, 6), dtype=torch.float32),
                torch.randint(0, 384, (r, 6), dtype=torch.int32),
                torch.randint(0, 1 << 30, (r, 40), dtype=torch.int32),
            ]
        )

    assert pcie_all_gatherv.packed_ragged_row_bytes(per_rank[0]) == 5328
    assert pcie_all_gatherv.packed_ragged_row_bytes(per_rank[1]) == 5328

    packed_chunks = []
    meta = None
    for r_idx, tensors in enumerate(per_rank):
        packed, m = pcie_all_gatherv.pack_ragged_row_tensors(tensors)
        assert m.use_int64 is True
        assert m.packed_row_bytes == 5328
        assert packed.dtype == torch.uint8
        assert packed.shape == (sizes[r_idx], 5328)
        assert packed.is_contiguous()
        meta = m
        packed_chunks.append(packed)

    assert meta is not None
    gathered = torch.cat(packed_chunks, dim=0)
    unpacked = pcie_all_gatherv.unpack_ragged_row_tensors(gathered, meta, sum(sizes))
    assert len(unpacked) == 4
    for t_idx in range(4):
        expected = torch.cat([per_rank[r][t_idx] for r in range(len(sizes))], dim=0)
        assert unpacked[t_idx].dtype == expected.dtype
        assert unpacked[t_idx].shape == expected.shape
        assert torch.equal(
            unpacked[t_idx].view(torch.uint8), expected.view(torch.uint8)
        )

    # Zero total_rows unpack returns empty tensors of exact dtypes/tail shapes.
    empty_outs = pcie_all_gatherv.unpack_ragged_row_tensors(
        torch.empty((0, 5328), dtype=torch.uint8), meta, 0
    )
    assert [tuple(o.shape) for o in empty_outs] == [
        (0, 5120),
        (0, 6),
        (0, 6),
        (0, 40),
    ]


def test_pack_unpack_ragged_row_tensors_general_16b_aligned_path() -> None:
    """General path aligns each row slice up to 16B for odd/unaligned widths,
    non-contiguous views, 1D tensors, and `r_rank == 0`."""
    torch.manual_seed(6402)
    sizes = [0, 7, 3]
    per_rank: list[list[torch.Tensor]] = []
    for r in sizes:
        non_contig = (
            torch.randint(0, 255, (7, r), dtype=torch.uint8).t()
            if r > 0
            else torch.empty((0, 7), dtype=torch.uint8)
        )
        per_rank.append(
            [
                non_contig,  # row_bytes=7 -> aligned 16
                torch.randn((r, 3), dtype=torch.bfloat16),  # row_bytes=6 -> 16
                torch.randint(-100, 100, (r,), dtype=torch.int32),  # 1D, 4B -> 16
            ]
        )

    assert pcie_all_gatherv.packed_ragged_row_bytes(per_rank[1]) == 48
    chunks = []
    meta = None
    for r, tensors in zip(sizes, per_rank):
        packed, m = pcie_all_gatherv.pack_ragged_row_tensors(tensors)
        assert m.use_int64 is False
        assert m.packed_row_bytes == 48
        assert packed.shape == (r, 48)
        meta = m
        chunks.append(packed)

    assert meta is not None
    gathered = torch.cat(chunks, dim=0)
    unpacked = pcie_all_gatherv.unpack_ragged_row_tensors(gathered, meta, sum(sizes))
    for i in range(3):
        expected = torch.cat([per_rank[r][i].contiguous() for r in range(len(sizes))])
        assert unpacked[i].dtype == expected.dtype
        assert unpacked[i].shape == expected.shape
        assert torch.equal(
            unpacked[i].reshape(-1).view(torch.uint8),
            expected.reshape(-1).view(torch.uint8),
        )

    # Single 24B-row tensor (multiple of 8 but not 16) pads width to 32B.
    t24 = torch.randn((4, 6), dtype=torch.float32)
    packed24, meta24 = pcie_all_gatherv.pack_ragged_row_tensors([t24])
    assert meta24.use_int64 is False
    assert meta24.packed_row_bytes == 32
    assert packed24.shape == (4, 32)
    assert torch.equal(
        pcie_all_gatherv.unpack_ragged_row_tensors(packed24, meta24, 4)[0], t24
    )


def test_pcie_dma_ring_exposes_capacities_and_supports_ragged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeRuntime:
        def __init__(self, **kwargs: Any) -> None:
            self.shard_capacity = 12 << 20
            self._fp8_stage_stride = 9 << 20
            self.min_bytes = 0
            self.rank = 0

        def prepare_eager_replay(self, dtype, *, plan, extra_elements=()) -> None:
            pass

        def prepare_sharded_replay(self, dtype, *, plan, shard_elements=()) -> None:
            pass

        def all_gatherv(self, inp, *, shard_bytes, plan, out):
            return out

        def reduce_scatterv(self, inp, *, shard_elems, plan, out):
            return out

    fake_pcie = types.ModuleType("b12x.comm.pcie")
    fake_pcie.is_supported = lambda dev: True  # type: ignore[attr-defined]
    fake_pcie.DmaAllReduce = FakeRuntime  # type: ignore[attr-defined]
    fake_pcie.query_from_runtime = lambda rt, surface, call: object()  # type: ignore[attr-defined]
    fake_pcie.plan = lambda q, runtime: SimpleNamespace(  # type: ignore[attr-defined]
        request=lambda name, prepare_call: object()
    )
    fake_comm = types.ModuleType("b12x.comm")
    fake_comm.pcie = fake_pcie  # type: ignore[attr-defined]
    fake_pcie_dma = types.ModuleType("b12x.comm.pcie.pcie_dma")
    fake_pcie_dma.FP8_QUANT_BLOCK = 128  # type: ignore[attr-defined]
    fake_pcie_dma.SUPPORTED_WORLD_SIZES = (2, 4, 8)  # type: ignore[attr-defined]
    fake_prep = types.ModuleType("b12x.comm.pcie._dma_preparation")
    fake_prep.prepared_call = lambda state, inp, out: object()  # type: ignore[attr-defined]
    fake_preparation = types.ModuleType("b12x.preparation")
    fake_preparation.PreparationSession = lambda *, device, autotune: SimpleNamespace(  # type: ignore[attr-defined]
        prepare=lambda reqs: Mock(),
        capture=lambda: nullcontext(),
    )
    fake_b12x = types.ModuleType("b12x")
    fake_b12x.comm = fake_comm  # type: ignore[attr-defined]
    fake_b12x.preparation = fake_preparation  # type: ignore[attr-defined]

    for name, mod in (
        ("b12x", fake_b12x),
        ("b12x.comm", fake_comm),
        ("b12x.comm.pcie", fake_pcie),
        ("b12x.comm.pcie.pcie_dma", fake_pcie_dma),
        ("b12x.comm.pcie._dma_preparation", fake_prep),
        ("b12x.preparation", fake_preparation),
    ):
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setattr(dist, "get_world_size", lambda group: 4)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda device: None)
    monkeypatch.setattr(torch.cuda, "Stream", lambda **kwargs: SimpleNamespace())

    ring = PcieDmaRing(
        group=Mock(),
        device=torch.device("cpu"),
        all_reduce_min_bytes=0,
        sharded_min_bytes=1 << 20,
        max_bytes=64 << 20,
    )
    assert ring.shard_capacity == 12 << 20
    assert ring.fp8_stage_stride == 9 << 20
    assert ring.supports_ragged_sharded() is True

    ring.disabled = True
    assert ring.supports_ragged_sharded() is False


def test_can_dma_gatherv_and_scatterv_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    ws = 4
    ring, _ = _make_ragged_ring(
        0,
        ws,
        sharded_min_bytes=4096,
        shard_capacity=64 << 10,
        fp8_stage_stride=32 << 10,
        rs_codec="i8_ring",
    )
    router = PcieCollectiveRouter(ws, dma_ring=ring)
    ctx = TransportContext.SM_FREE
    dev = torch.device("cpu")

    # Valid skewed AG even with 100% skew on 1 rank (no ratio limit!).
    assert router.can_dma_gatherv(5328, [10, 0, 0, 0], ctx, dev) is True
    # Exceeds shard_capacity (20 * 5328 = 106,560 > 64 KiB).
    assert router.can_dma_gatherv(5328, [20, 0, 0, 0], ctx, dev) is False
    # Below sharded_min_bytes (1 * 512 = 512 < 4096).
    assert router.can_dma_gatherv(512, [1, 0, 0, 0], ctx, dev) is False
    # Unaligned shard bytes (1 * 24 % 16 != 0).
    assert router.can_dma_gatherv(24, [1, 0, 0, 0], ctx, dev) is False
    # VLLM_BATCH_INVARIANT disables ragged DMA.
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True)
    assert router.can_dma_gatherv(5328, [10, 0, 0, 0], ctx, dev) is False
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", False)

    # Compressed RS requires 128-element shard alignment & fits fp8_stage_stride.
    inp_ok = torch.empty((12, 1024), dtype=torch.bfloat16)  # 1024 % 128 == 0
    assert router.can_dma_scatterv(inp_ok, [10, 2, 0, 0], ctx) is True
    # 10 * 1024 = 10240 elems -> wire = 10240 + 80*4 = 10560 <= 32 KiB.
    # 40 * 1024 = 40960 elems -> wire = 42240 > 32 KiB fp8_stage_stride!
    inp_big = torch.empty((40, 1024), dtype=torch.bfloat16)
    assert router.can_dma_scatterv(inp_big, [40, 0, 0, 0], ctx) is False
    # Non-128-aligned shard_elems (row_elems=64, size=1 -> 64 % 128 != 0).
    inp_unaligned = torch.empty((64, 64), dtype=torch.bfloat16)
    assert router.can_dma_scatterv(inp_unaligned, [63, 1, 0, 0], ctx) is False

    # Runtime lacking ragged methods -> both gates return False.
    ring_old, _ = _make_ragged_ring(0, ws, support_ragged=False)
    router_old = PcieCollectiveRouter(ws, dma_ring=ring_old)
    assert router_old.can_dma_gatherv(5328, [10, 0, 0, 0], ctx, dev) is False
    assert router_old.can_dma_scatterv(inp_ok, [10, 2, 0, 0], ctx) is False


def test_cuda_communicator_ragged_dma_multirank_ag_rs_and_fallbacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Lockstep 4-rank test of:
    - Multi-tensor DSv4.1 ragged `all_gatherv` packed into ONE CE-DMA call,
    - Ragged `reduce_scatterv` with/without preallocated output & `sizes[r]==0`,
    - Priority (1) small PCIe IPC oneshot before ragged DMA,
    - Backwards-compat fallback when runtime lacks ragged methods, when
      `VLLM_PCIE_DMA_RAGGED_AG_RS=0`, or during CUDA Graph capture.
    """
    torch.manual_seed(6403)
    ws = 4
    # Extreme 4x skew with zero-row ranks: even with PAD_NONUNIFORM=0 or
    # MAX_RATIO=1.5, native ragged DMA executes cleanly with ZERO padding!
    monkeypatch.setattr(envs, "VLLM_PCIE_DMA_RAGGED_AG_RS", True)
    monkeypatch.setattr(envs, "VLLM_PCIE_DMA_PAD_NONUNIFORM_AG_RS", False)
    monkeypatch.setattr(envs, "VLLM_PCIE_DMA_PAD_NONUNIFORM_MAX_RATIO", 1.5)

    sizes = [12, 0, 4, 0]
    exchange_ag: list[list[torch.Tensor]] = [[]]
    exchange_rs: list[list[torch.Tensor]] = [[]]
    comms: list[cuda_communicator.CudaCommunicator] = []
    rts: list[_FakeRaggedRuntime] = []
    for r in range(ws):
        ring, rt = _make_ragged_ring(
            r,
            ws,
            sharded_min_bytes=4096,
            exchange_ag=exchange_ag,
            exchange_rs=exchange_rs,
        )
        comms.append(_make_cuda_comm(ws, r, dma_ring=ring))
        rts.append(rt)

    # --- 1) Multi-tensor DSv4.1 ragged all_gatherv -> ONE ragged DMA call ---
    per_rank_ag = [
        [
            torch.randn((s, 5120), dtype=torch.float32).to(torch.float8_e4m3fn),
            torch.randn((s, 6), dtype=torch.float32),
            torch.randint(0, 384, (s, 6), dtype=torch.int32),
            torch.randint(0, 1 << 30, (s, 40), dtype=torch.int32),
        ]
        for s in sizes
    ]
    packed_per_rank = [
        pcie_all_gatherv.pack_ragged_row_tensors(t)[0].reshape(-1).view(torch.uint8)
        for t in per_rank_ag
    ]
    exchange_ag[0] = packed_per_rank

    outs_ag = [
        comms[r].all_gatherv(per_rank_ag[r], dim=0, sizes=sizes) for r in range(ws)
    ]
    for r in range(ws):
        assert rts[r].ag_calls == [(12 * 5328, 0, 4 * 5328, 0)]
        comms[r].pynccl_comm.all_gatherv.assert_not_called()
        for t_idx in range(4):
            expected = torch.cat([per_rank_ag[k][t_idx] for k in range(ws)], dim=0)
            assert torch.equal(
                outs_ag[r][t_idx].view(torch.uint8), expected.view(torch.uint8)
            )

    # --- 2) Ragged reduce_scatterv (both preallocated & allocated, sizes[r]==0) ---
    row_w = 512
    rank_rs_inputs = [
        torch.randn((sum(sizes), row_w), dtype=torch.bfloat16) for _ in range(ws)
    ]
    exchange_rs[0] = rank_rs_inputs
    full_sum = sum(x.float() for x in rank_rs_inputs).to(torch.bfloat16)
    offsets = [0, 12, 12, 16]
    for r in range(ws):
        out_pre = torch.empty((sizes[r], row_w), dtype=torch.bfloat16)
        got_pre = comms[r].reduce_scatterv_into_output(
            rank_rs_inputs[r], out_pre, dim=0, sizes=sizes
        )
        assert got_pre is out_pre
        got_new = comms[r].reduce_scatterv(rank_rs_inputs[r], dim=0, sizes=sizes)
        expected = full_sum[offsets[r] : offsets[r] + sizes[r]]
        assert torch.equal(got_pre, expected)
        assert torch.equal(got_new, expected)
        assert len(rts[r].rs_calls) == 2
        assert rts[r].rs_calls[0] == (12 * row_w, 0, 4 * row_w, 0)
        comms[r].pynccl_comm.reduce_scatterv.assert_not_called()

    # --- 3) Ablation VLLM_PCIE_DMA_RAGGED_AG_RS=0 skips ragged DMA cleanly ---
    monkeypatch.setattr(envs, "VLLM_PCIE_DMA_RAGGED_AG_RS", False)
    assert comms[0]._try_ragged_dma_all_gatherv(per_rank_ag[0], sizes) is None
    assert (
        comms[0]._try_ragged_dma_reduce_scatterv(rank_rs_inputs[0], sizes, None) is None
    )
    monkeypatch.setattr(envs, "VLLM_PCIE_DMA_RAGGED_AG_RS", True)

    # --- 4) CUDA Graph capture skips ragged DMA cleanly ---
    monkeypatch.setattr(pcie_transport, "_is_stream_capturing", lambda t: True)
    monkeypatch.setattr(cuda_communicator, "_is_stream_capturing", lambda t: True)
    assert comms[0]._try_ragged_dma_all_gatherv(per_rank_ag[0], sizes) is None
    assert (
        comms[0]._try_ragged_dma_reduce_scatterv(rank_rs_inputs[0], sizes, None) is None
    )
    monkeypatch.setattr(pcie_transport, "_is_stream_capturing", lambda t: False)
    monkeypatch.setattr(cuda_communicator, "_is_stream_capturing", lambda t: False)

    # --- 5) Priority (1): small < sharded_min_bytes uses PCIe IPC oneshot first ---
    ipc_ag_calls: list[int] = []
    ipc_rs_calls: list[int] = []
    fake_ipc_ag = SimpleNamespace(
        disabled=False,
        workspace=object(),
        device=torch.device("cpu"),
        allows_gather_row_bytes=lambda rb, rows: True,
        should_use=lambda shard, target, context: True,
        all_gather=lambda shard, target=None: (
            ipc_ag_calls.append(shard.nbytes)
            or torch.zeros((shard.shape[0] * ws, shard.shape[1]), dtype=shard.dtype)
        ),
    )
    fake_ipc_ar = SimpleNamespace(
        disabled=False,
        rs_workspace=object(),
        rs_codec="bf16",
        device=torch.device("cpu"),
        allows_reduce_scatter_shape=lambda pad_rows, row_elems: True,
        should_use_all_gather=lambda shard, target, context: False,
        should_use_reduce_scatter=lambda shard, context: True,
        reduce_scatter=lambda shard, target=None: (
            ipc_rs_calls.append(shard.nbytes)
            or torch.zeros((shard.shape[0] // ws, shard.shape[1]), dtype=shard.dtype)
        ),
    )
    ring_hi_floor, rt_hi = _make_ragged_ring(0, ws, sharded_min_bytes=1 << 20)
    comm_ipc = _make_cuda_comm(
        ws,
        0,
        dma_ring=ring_hi_floor,
        ipc_all_reduce=fake_ipc_ar,
        ipc_all_gather=fake_ipc_ag,
    )
    monkeypatch.setattr(envs, "VLLM_PCIE_DMA_PAD_NONUNIFORM_AG_RS", True)
    monkeypatch.setattr(envs, "VLLM_PCIE_DMA_PAD_NONUNIFORM_MAX_RATIO", 8.0)

    small_ag = torch.zeros((4, 128), dtype=torch.bfloat16)
    out_small_ag = comm_ipc.all_gatherv(small_ag, dim=0, sizes=[4, 2, 2, 2])
    assert out_small_ag.shape == (10, 128)
    assert len(ipc_ag_calls) == 1
    assert rt_hi.ag_calls == []

    small_rs = torch.zeros((10, 128), dtype=torch.bfloat16)
    out_small_rs = comm_ipc.reduce_scatterv(small_rs, dim=0, sizes=[4, 2, 2, 2])
    assert out_small_rs.shape == (4, 128)
    assert len(ipc_rs_calls) == 1
    assert rt_hi.rs_calls == []

    # --- 6) Old FlashInfer runtime without ragged methods falls back cleanly ---
    ring_legacy, _ = _make_ragged_ring(
        0, ws, sharded_min_bytes=4096, support_ragged=False
    )
    comm_legacy = _make_cuda_comm(ws, 0, dma_ring=ring_legacy)
    monkeypatch.setattr(envs, "VLLM_PCIE_DMA_PAD_NONUNIFORM_AG_RS", False)
    assert comm_legacy._try_ragged_dma_all_gatherv(per_rank_ag[0], sizes) is None
    assert (
        comm_legacy._try_ragged_dma_reduce_scatterv(rank_rs_inputs[0], sizes, None)
        is None
    )


# ---------------------------------------------------------------------------
# Part 2: VLLM_DP_PREFILL_PACE / --enable-prefill-hold fixes
# ---------------------------------------------------------------------------


def test_dp_prefill_pace_peer_has_decodes_suppresses_solo_escalation() -> None:
    """When 1 rank prefills while peers are actively decoding (`has_decodes=1`),
    `is_truly_solo` MUST stay False so the prefiller stays paced instead of
    escalating to max_budget after 2 steps."""
    policy = dpp.DPPrefillPacePolicy(max_budget=2048, chunk_unit=512)
    # 1 rank prefilling 2048 tokens, 7 peer ranks decoding (has_decodes=1).
    mixed_rows = [dpp._PaceRankRow(2048.0, 0.0, 1.0)] + [
        dpp._PaceRankRow(0.0, 0.0, 1.0) for _ in range(7)
    ]
    for _ in range(10):
        cap, reason = policy.update(mixed_rows, dp_rank=0)
        assert cap == 512
        assert reason == "peer_decode"
        assert policy._solo_steps == 0

    # Pure C=1 solo (all peers have has_decodes=0, pending_loads=0) STILL escalates!
    solo_rows = [dpp._PaceRankRow(2048.0, 0.0, 0.0)] + [
        dpp._PaceRankRow(0.0, 0.0, 0.0) for _ in range(7)
    ]
    assert policy.update(solo_rows, dp_rank=0) == (512, "peer_idle")
    assert policy.update(solo_rows, dp_rank=0) == (512, "peer_idle")
    assert policy.update(solo_rows, dp_rank=0) == (1024, "solo_escalate")
    assert policy.update(solo_rows, dp_rank=0) == (None, "uncapped")


def test_dp_prefill_pace_default_chunk_unit_non_rdma_2048() -> None:
    """When VLLM_FLASHINFER_RDMA_MAX_CHUNK_TOKENS is unset/0, default
    `chunk_unit` scales cleanly so `max_num_batched_tokens=2048` paces at 512
    instead of becoming a no-op at 2048."""
    assert dpp.default_dp_prefill_pace_chunk_unit(2048, rdma_chunk_tokens=0) == 512
    assert dpp.default_dp_prefill_pace_chunk_unit(1536, rdma_chunk_tokens=0) == 384
    assert dpp.default_dp_prefill_pace_chunk_unit(1024, rdma_chunk_tokens=0) == 256
    assert dpp.default_dp_prefill_pace_chunk_unit(512, rdma_chunk_tokens=0) == 256
    assert dpp.default_dp_prefill_pace_chunk_unit(8192, rdma_chunk_tokens=0) == 512
    # Explicit RDMA chunk tokens still preserved verbatim.
    assert dpp.default_dp_prefill_pace_chunk_unit(8192, rdma_chunk_tokens=2048) == 2048

    # End-to-end policy check for Track C (max_budget=2048, no RDMA chunk env).
    unit = dpp.default_dp_prefill_pace_chunk_unit(2048, rdma_chunk_tokens=0)
    policy = dpp.DPPrefillPacePolicy(max_budget=2048, chunk_unit=unit)
    assert policy.min_tokens == 512
    rows = [dpp._PaceRankRow(2048.0, 0.0, 1.0)] + [
        dpp._PaceRankRow(0.0, 0.0, 1.0) for _ in range(7)
    ]
    cap, reason = policy.update(rows, dp_rank=0)
    assert cap == 512 and reason == "peer_decode"


def test_prefill_hold_and_pacer_combined_guards() -> None:
    """Verify combined `PrefillHold` + `DPPrefillPacer`:
    1. `PrefillHold.local_row()` caps its estimated prefill budget by
       `pacer.step_token_cap` so the Ski-Rental model sees true paced `x`.
    2. While `hold.hold` is True, `pacer.on_dp_sync(..., held=True)` does NOT
       increment `_solo_steps`."""
    req = SimpleNamespace(
        status=RequestStatus.RUNNING,
        arrival_time=1.0,
        num_tokens=4096,
        num_computed_tokens=0,
        is_prefill_chunk=True,
    )
    sched = SimpleNamespace(
        scheduler_config=SimpleNamespace(
            prefill_hold_max_wait=10.0,
            prefill_hold_ttft_weight=1.0,
            max_num_batched_tokens=2048,
        ),
        vllm_config=SimpleNamespace(speculative_config=None),
        parallel_config=SimpleNamespace(data_parallel_rank=0),
        max_num_scheduled_tokens=2048,
        num_spec_tokens=0,
        max_num_active_reqs=32,
        num_waiting_for_streaming_input=0,
        running=[req],
        _inflight_prefills=[req],
        waiting=[],
        async_kv_waiting=[],
        kv_holding_waiting=[],
        prefill_kv_stopped=False,
        policy=None,
        prefill_estimator=SimpleNamespace(num_prefill_tokens=lambda r: r.num_tokens),
        get_request_counts=lambda: (1, 0),
        _effective_long_prefill_threshold=lambda n: 0,
        _can_start_waiting=lambda r: True,
        dp_prefill_pacer=None,
    )

    hold = dph.PrefillHold(sched)  # type: ignore[arg-type]
    pacer = dpp.DPPrefillPacer(sched, chunk_unit=512)  # type: ignore[arg-type]
    sched.dp_prefill_pacer = pacer

    # Without pacer cap -> full 2048 tokens reported.
    row_uncapped = hold.local_row()
    assert row_uncapped.x == pytest.approx(2048.0)

    # With pacer.step_token_cap == 512 -> PrefillHold.local_row() caps x to 512!
    solo_rows = [dpp._PaceRankRow(2048.0, 0.0, 0.0)] + [
        dpp._PaceRankRow(0.0, 0.0, 0.0) for _ in range(7)
    ]
    # Simulate 5 consecutive steps while `hold.hold == True`: `_solo_steps`
    # MUST stay 0 (never escalate during a hold!).
    for _ in range(5):
        pacer.on_dp_sync(solo_rows, idle=False, held=True)
        assert pacer.step_token_cap == 512
        assert pacer.policy._solo_steps == 0

    row_paced = hold.local_row()
    assert row_paced.x == pytest.approx(512.0)

    # Once hold releases (`held=False`), solo counter starts incrementing cleanly.
    pacer.on_dp_sync(solo_rows, idle=False, held=False)
    assert pacer.policy._solo_steps == 1
    assert pacer.step_token_cap == 512
    pacer.on_dp_sync(solo_rows, idle=False, held=False)
    assert pacer.policy._solo_steps == 2
    assert pacer.step_token_cap == 512
    pacer.on_dp_sync(solo_rows, idle=False, held=False)
    assert pacer.policy._solo_steps == 3
    assert pacer.step_token_cap == 1024
