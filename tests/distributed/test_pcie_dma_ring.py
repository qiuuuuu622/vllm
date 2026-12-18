# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import gzip
import json
from contextlib import nullcontext
from datetime import timedelta
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import vllm.envs as envs
from vllm.config.comm import CommConfig
from vllm.distributed import parallel_state
from vllm.distributed.device_communicators import (
    cuda_communicator,
    pcie_dma_ring,
)
from vllm.distributed.device_communicators.collectives.all_reduce import (
    build_all_reduce_selector,
)
from vllm.distributed.device_communicators.collectives.pcie import (
    PCIE_DMA_ALL_REDUCE_MIN_BYTES,
)
from vllm.distributed.device_communicators.pcie_dma_ring import PcieDmaRing
from vllm.distributed.device_communicators.pcie_ipc_envelope import StrategyCurve
from vllm.distributed.device_communicators.pcie_transport import (
    PcieCollectiveRouter,
    TransportContext,
    dma_ring_wins,
    dma_shard_capacities,
)
from vllm.platforms import current_platform
from vllm.utils.torch_utils import current_stream


def _native_worker(rank: int, rendezvous: str, captured: bool) -> None:
    device = torch.device("cuda", rank)
    torch.accelerator.set_device_index(device)
    dist.init_process_group(
        "nccl",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=120),
        device_id=device,
    )
    comm = PcieDmaRing(
        dist.group.WORLD,
        device,
        all_reduce_min_bytes=16 << 20,
        sharded_min_bytes=0,
        max_bytes=32 << 20,
        replay_numels=(8192 * 1024,),
    )
    try:
        assert not comm.disabled
        source = torch.full((8192, 1024), rank + 1, dtype=torch.bfloat16, device=device)
        caller = torch.cuda.Stream(device=device)
        caller.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(caller):
            eager = comm.all_reduce(source)
            caller.synchronize()
            graph = torch.cuda.CUDAGraph()
            capture = (
                torch.cuda.graph(graph, stream=caller) if captured else nullcontext()
            )
            with capture:
                output = comm.all_reduce(source, use_eager_replay=False)
                actual_stream = torch.cuda.current_stream(device).cuda_stream
                cached_stream = current_stream().cuda_stream
            if captured:
                graph.replay()
            caller.synchronize()
            torch.testing.assert_close(output, eager, rtol=0, atol=0)
            torch.testing.assert_close(
                output, torch.full_like(output, 3), rtol=0, atol=0
            )
            assert cached_stream == actual_stream
    finally:
        comm.destroy()
        dist.destroy_process_group()


def _sharded_worker(rank: int, rendezvous: str) -> None:
    device = torch.device("cuda", rank)
    torch.accelerator.set_device_index(device)
    dist.init_process_group(
        "nccl",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=120),
        device_id=device,
    )
    comm = PcieDmaRing(
        dist.group.WORLD,
        device,
        all_reduce_min_bytes=0,
        sharded_min_bytes=1 << 20,
        max_bytes=32 << 20,
        shard_numels=(1024 * 1024,),
    )
    try:
        assert not comm.disabled
        generator = torch.Generator(device=device).manual_seed(rank)
        full = torch.randn(
            2048, 1024, generator=generator, dtype=torch.bfloat16, device=device
        )
        assert not comm.should_use(full)
        assert PcieCollectiveRouter(comm.world_size, comm).use_dma(
            full, full.numel(), "reduce_scatter", TransportContext.SM_FREE
        )
        expected = torch.empty_like(full[:1024])
        dist.reduce_scatter_single(expected, full)
        torch.testing.assert_close(comm.reduce_scatter(full), expected, rtol=0, atol=0)
        shard = full[:1024].contiguous()
        gathered = torch.empty_like(full)
        dist.all_gather_single(gathered, shard)
        torch.testing.assert_close(comm.all_gather(shard), gathered, rtol=0, atol=0)
        # Gathers only move bytes: packed KV rows ride the ring as BF16 words.
        rows = torch.randint(
            0, 256, (2048, 656), generator=generator, dtype=torch.uint8, device=device
        )
        words = rows.reshape(-1).view(torch.bfloat16)
        out = torch.empty(2 * rows.numel(), dtype=torch.uint8, device=device)
        assert PcieCollectiveRouter(comm.world_size, comm).use_dma(
            words, 2 * words.numel(), "all_gather", TransportContext.SM_FREE
        )
        comm.all_gather(words, out=out.view(torch.bfloat16))
        expected_rows = torch.empty_like(out)
        dist.all_gather_single(expected_rows, rows.reshape(-1))
        assert torch.equal(out, expected_rows)
        # An all-reduce as the ring's two phases equals NCCL's reduce-scatter
        # followed by its all-gather.
        shard = comm.reduce_scatter(full)
        reduced = comm.all_gather(shard)
        nccl_shard = torch.empty_like(shard)
        dist.reduce_scatter_single(nccl_shard, full)
        nccl_reduced = torch.empty_like(full)
        dist.all_gather_single(nccl_reduced, nccl_shard)
        torch.testing.assert_close(reduced, nccl_reduced, rtol=0, atol=0)
    finally:
        comm.destroy()
        dist.destroy_process_group()


@pytest.mark.skipif(
    torch.accelerator.device_count() < 2
    or not current_platform.is_device_capability_family(120),
    reason="Requires two SM120/SM121 GPUs with FlashInfer B12X DMA",
)
def test_sharded_collectives_without_int8_all_reduce(tmp_path):
    """BF16 reduce-scatter and all-gather match NCCL with INT8 all-reduce off."""
    mp.spawn(_sharded_worker, args=(str(tmp_path / "rendezvous"),), nprocs=2)


@pytest.mark.skipif(
    torch.accelerator.device_count() < 2
    or not current_platform.is_device_capability_family(120),
    reason="Requires two SM120/SM121 GPUs with FlashInfer B12X DMA",
)
@pytest.mark.parametrize("captured", [False, True])
def test_dma_native_preserves_cached_caller_stream(tmp_path, captured):
    """Native DMA preserves the stream used by subsequent PyNccl ops."""
    mp.spawn(_native_worker, args=(str(tmp_path / "rendezvous"), captured), nprocs=2)


@pytest.mark.skipif(
    torch.accelerator.device_count() < 2
    or not current_platform.is_device_capability_family(120),
    reason="Requires two SM120/SM121 GPUs with FlashInfer B12X DMA",
)
def test_sequential_prefill_replays_only_exact_small_buckets(
    vllm_runner, monkeypatch, tmp_path
):
    """Small exact buckets replay; neighboring lengths retain native reduction order."""
    from vllm import SamplingParams

    params = SamplingParams(temperature=0, max_tokens=1, ignore_eos=True)
    with vllm_runner(
        "facebook/opt-125m",
        dtype="bfloat16",
        tensor_parallel_size=2,
        comm_config={"lossy_all_reduce": True, "pcie_dma_all_reduce": True},
        disable_custom_all_reduce=True,
        enable_flashinfer_autotune=False,
        gpu_memory_utilization=0.1,
        max_model_len=2048,
        max_num_batched_tokens=2048,
        max_num_seqs=1,
        enable_prefix_caching=False,
        enforce_eager=True,
        profiler_config={
            "profiler": "torch",
            "torch_profiler_dir": str(tmp_path),
            "torch_profiler_with_stack": False,
            "ignore_frontend": True,
        },
    ) as runner:
        for tokens in (1024, 1025):
            prompt = {"prompt_token_ids": [42] * tokens}
            expected = runner.llm.generate(prompt, params, use_tqdm=False)
            runner.llm.start_profile(f"dma-small-{tokens}", max_iterations=8)
            try:
                actual = runner.llm.generate(prompt, params, use_tqdm=False)
            finally:
                runner.llm.stop_profile()
            assert actual[0].outputs[0].token_ids == expected[0].outputs[0].token_ids

    for tokens in (1024, 1025):
        traces = list(tmp_path.rglob(f"*dma-small-{tokens}*.json.gz"))
        assert len(traces) == 2
        for trace in traces:
            with gzip.open(trace, "rt") as source:
                events = json.load(source)["traceEvents"]
            dma = [
                event
                for event in events
                if event.get("cat") == "kernel"
                and "dma_kernels" in event.get("name", "")
            ]
            assert dma, f"{trace.name}: prefill did not exercise DMA"
            assert all(
                bool(event["args"].get("graph id")) == (tokens == 1024) for event in dma
            ), f"{trace.name}: unexpected native/replay dispatch"


_CPU = torch.device("cpu")


def _fake_dma_ring(
    world_size: int = 4,
    *,
    device: torch.device = _CPU,
    sharded_min_bytes: int = 8192,
    all_reduce_min_bytes: int = 0,
    disabled: bool = False,
) -> tuple[PcieDmaRing, list[tuple[torch.Tensor, torch.Tensor]]]:
    ring = PcieDmaRing.__new__(PcieDmaRing)
    ring.disabled = disabled
    ring.world_size = world_size
    ring.device = device
    ring.sharded_min_bytes = sharded_min_bytes
    ring.all_reduce_min_bytes = all_reduce_min_bytes
    ring.max_numel = 16 << 20
    ring.alignment = world_size * 128
    ring.runtime = None
    ring._small_replay_numels = frozenset()
    ring.curves = {}
    ring.rs_codec = ""
    ring.ar_codec = "i8" if all_reduce_min_bytes > 0 else ""
    calls: list[tuple[torch.Tensor, torch.Tensor]] = []

    def _all_gather(inp: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
        assert inp.dtype == torch.bfloat16 and out is not None
        assert out.dtype == torch.bfloat16
        calls.append((inp, out))
        src = inp.reshape(-1).view(torch.uint8)
        dst = out.reshape(-1).view(torch.uint8).view(world_size, -1)
        for r in range(world_size):
            dst[r].copy_(src ^ r)
        return out

    ring.all_gather = _all_gather  # type: ignore[method-assign]
    ring.destroy = Mock()  # type: ignore[method-assign]
    return ring, calls


def _fake_cuda_comm(
    world_size: int = 4, **overrides: Any
) -> cuda_communicator.CudaCommunicator:
    pynccl = Mock(disabled=False)

    def _nccl_ag(output: torch.Tensor, inp: torch.Tensor) -> None:
        src = inp.contiguous().reshape(-1).view(torch.uint8)
        dst = output.reshape(-1).view(torch.uint8).view(world_size, -1)
        for r in range(world_size):
            dst[r].copy_(src ^ r)

    pynccl.all_gather.side_effect = _nccl_ag
    attrs: dict[str, Any] = {
        "unique_name": "tp:0",
        "world_size": world_size,
        "device_group": object(),
        "ranks": list(range(world_size)),
        "rank_in_group": 0,
        "device": torch.device("cpu"),
        "pynccl_comm": pynccl,
        "pcie_dma_ring": None,
        "_owns_pcie_dma_ring": False,
        "use_aiter_ag_rs": False,
        "use_aiter_allreduce": False,
        "aiter_ar_comm": None,
        "ca_comm": None,
        "qr_comm": None,
        "symm_mem_comm": None,
        "fi_ar_comm": None,
        "fi_pcie_ipc_ar_comm": None,
        "fi_pcie_ipc_ag_comm": None,
        "_owns_fi_pcie_ipc_comms": False,
        "all2all_manager": None,
        **overrides,
    }
    comm = cuda_communicator.CudaCommunicator.__new__(
        cuda_communicator.CudaCommunicator
    )
    comm.__dict__.update(attrs)
    comm.pcie = PcieCollectiveRouter(
        world_size,
        comm.pcie_dma_ring,
        comm.fi_pcie_ipc_ar_comm,
        comm.fi_pcie_ipc_ag_comm,
    )
    comm.collectives = build_all_reduce_selector(comm, CommConfig())
    return comm


def _as_mock(stub: object) -> Mock:
    """A communicator or method that a fake above replaced with a Mock."""
    assert isinstance(stub, Mock)
    return stub


def _assert_gathered_bytes(out: torch.Tensor, inp: torch.Tensor, ws: int) -> None:
    assert out.dtype == inp.dtype
    assert out.shape == (inp.shape[0] * ws, *inp.shape[1:])
    src = inp.contiguous().reshape(-1).view(torch.uint8)
    dst = out.reshape(-1).view(torch.uint8).view(ws, -1)
    for r in range(ws):
        assert torch.equal(dst[r], src ^ r)


def test_all_gatherv_mixed_non_bf16_routes_large_to_dma_and_small_to_pynccl():
    ws = 4
    ring, dma_calls = _fake_dma_ring(ws, sharded_min_bytes=8192)
    comm = _fake_cuda_comm(ws, pcie_dma_ring=ring, _owns_pcie_dma_ring=True)

    # Mirrors NVFP4 MoE dispatch: [a1q(u8), topk_w(fp32), topk_i(i32), scale(fp8)].
    a1q = torch.randint(0, 256, (32, 128), dtype=torch.uint8)  # 16 KiB -> DMA
    topk_w = torch.randn((32, 8), dtype=torch.float32)  # 4 KiB -> small
    topk_i = torch.randint(0, 64, (32, 8), dtype=torch.int32)  # 4 KiB -> small
    scale = torch.randn((32, 64)).to(torch.float8_e4m3fn)  # 8 KiB -> DMA
    inputs = [a1q, topk_w, topk_i, scale]

    # When 2+ tensors are DMA-eligible and total gathered bytes <= 32 MiB, all
    # tensors pack into a single DMA ring collective (0 PyNccl calls).
    outs = comm.all_gatherv(inputs, dim=0, sizes=[32] * ws)

    assert len(outs) == 4
    assert len(dma_calls) == 1
    _as_mock(comm.pynccl_comm).group_start.assert_not_called()
    _as_mock(comm.pynccl_comm).all_gather.assert_not_called()
    for out, inp in zip(outs, inputs):
        assert out.is_contiguous()
        _assert_gathered_bytes(out, inp, ws)

    # All-DMA list also packs into one DMA call and skips PyNccl completely.
    dma_calls.clear()
    _as_mock(comm.pynccl_comm).reset_mock()
    only_dma = comm.all_gatherv([a1q, scale], dim=0, sizes=[32] * ws)
    assert len(dma_calls) == 1
    _as_mock(comm.pynccl_comm).group_start.assert_not_called()
    _as_mock(comm.pynccl_comm).all_gather.assert_not_called()
    for out, inp in zip(only_dma, [a1q, scale]):
        assert out.is_contiguous()
        _assert_gathered_bytes(out, inp, ws)

    # When only 1 tensor (a1q) is DMA-eligible, it runs zero-copy on DMA while
    # the remaining small tensors pack when >= _ALL_GATHERV_PACK_NCCL_MIN_BYTES.
    ring_hi, dma_calls_hi = _fake_dma_ring(ws, sharded_min_bytes=1 << 20)
    comm_hi = _fake_cuda_comm(ws, pcie_dma_ring=ring_hi, _owns_pcie_dma_ring=True)
    m_big = 256
    big_inputs = [
        torch.randint(0, 256, (m_big, 2048), dtype=torch.uint8),  # 2 MiB -> DMA
        torch.randn((m_big, 8), dtype=torch.float32),  # 32 KiB
        torch.randint(0, 64, (m_big, 8), dtype=torch.int32),  # 32 KiB
        torch.randn((m_big, 512)).to(torch.float8_e4m3fn),  # 512 KiB -> pack >= 512 KiB
    ]
    outs_hi = comm_hi.all_gatherv(big_inputs, dim=0, sizes=[m_big] * ws)
    assert len(dma_calls_hi) == 1
    assert _as_mock(comm_hi.pynccl_comm).all_gather.call_count == 1
    _as_mock(comm_hi.pynccl_comm).group_start.assert_not_called()
    for out, inp in zip(outs_hi, big_inputs):
        assert out.is_contiguous()
        _assert_gathered_bytes(out, inp, ws)


def test_ring_calibration_keeps_the_faster_backend_per_size(tmp_path):
    """The ring's per-step cost loses to NCCL on small hand-offs and its
    bandwidth wins on large ones; a later start reads the crossover back."""
    ring, _ = _fake_dma_ring(8, sharded_min_bytes=1 << 20)
    latency_us: dict[str, float] = {}

    def ring_op(cost_us):
        def run(inp, out=None):
            latency_us["last"] = cost_us + max(inp.numel(), out.numel()) * 2 / 40_000

        return run

    def nccl_op(out, inp):
        latency_us["last"] = 10 + max(inp.numel(), out.numel()) * 2 / 20_000

    ring.all_gather = ring_op(60)  # type: ignore[method-assign]
    ring.reduce_scatter = ring_op(70)  # type: ignore[method-assign]
    pynccl = Mock(disabled=False)
    pynccl.all_gather.side_effect = nccl_op
    pynccl.reduce_scatter.side_effect = nccl_op
    timed = []

    def timer(fn, _device):
        fn()
        timed.append(latency_us["last"])
        return latency_us["last"]

    cache = tmp_path / "pcie_dma_ring.json"
    ring.calibrate(pynccl, None, 0, cache, row_numel=5120, max_rows=4096, timer=timer)
    # 60 + b / 40000 = 10 + b / 20000 at 2.0 MB; 70 + ... at 2.4 MB.
    for op, crossover in (("all_gather", 2_000_000), ("reduce_scatter", 2_400_000)):
        curve = ring.curves[op]
        assert curve.points[0] >= 1 << 20 and curve.points[-1] <= 32 << 20
        for point, choice in zip(curve.points, curve.choices):
            assert choice == ("dma_ring" if point > crossover else "nccl")
        small, large = curve.points[0] // 2, curve.points[-1] // 2
        inp = torch.zeros(8, dtype=torch.bfloat16)
        assert not PcieCollectiveRouter(8, ring).use_dma(
            inp, small, op, TransportContext.SM_FREE
        )
        assert PcieCollectiveRouter(8, ring).use_dma(
            inp, large, op, TransportContext.SM_FREE
        )

    num_timed = len(timed)
    again, _ = _fake_dma_ring(8, sharded_min_bytes=1 << 20)
    again.calibrate(pynccl, None, 0, cache, row_numel=5120, max_rows=4096, timer=timer)
    assert len(timed) == num_timed and again.curves == ring.curves
    assert again.dispatch_signature() == ring.dispatch_signature()


def test_communicator_follows_the_ring_curve():
    ws = 4
    ring, dma_calls = _fake_dma_ring(ws, sharded_min_bytes=8192)
    ring.curves = {
        "all_gather": StrategyCurve.from_items([(16384, "nccl"), (65536, "dma_ring")])
    }
    comm = _fake_cuda_comm(ws, pcie_dma_ring=ring, _owns_pcie_dma_ring=True)
    comm.all_gather(torch.zeros(32, 64, dtype=torch.bfloat16), dim=0)  # 16 KiB
    assert not dma_calls and _as_mock(comm.pynccl_comm).all_gather.call_count == 1
    comm.all_gather(torch.zeros(128, 64, dtype=torch.bfloat16), dim=0)  # 64 KiB
    assert len(dma_calls) == 1 and _as_mock(comm.pynccl_comm).all_gather.call_count == 1


def test_dbo_bypasses_idle_ring_curve_and_packs_single_dma_all_gatherv(monkeypatch):
    ws = 4
    ring, dma_calls = _fake_dma_ring(ws, sharded_min_bytes=1 << 20)
    # Idle-GPU curve rejects 2 MiB (where SM-copy NCCL wins without compute overlap).
    ring.curves = {
        "all_gather": StrategyCurve.from_items(
            [(2 << 20, "nccl"), (16 << 20, "dma_ring")]
        )
    }
    comm = _fake_cuda_comm(ws, pcie_dma_ring=ring, _owns_pcie_dma_ring=True)

    probe = torch.zeros(
        128, 1024, dtype=torch.bfloat16
    )  # 1 MiB gathered (4*128*1024*2)
    monkeypatch.setattr("vllm.v1.worker.ubatching.dbo_enabled", lambda *_a: False)
    assert not comm.pcie.use_dma(
        probe, probe.numel() * ws, "all_gather", TransportContext.current()
    )

    # Under DBO, concurrent compute saturates SMs so copy-engine DMA wins from
    # the floor.
    monkeypatch.setattr("vllm.v1.worker.ubatching.dbo_enabled", lambda *_a: True)
    assert comm.pcie.use_dma(
        probe, probe.numel() * ws, "all_gather", TransportContext.current()
    )

    # Mixed uniform list with only 1 DMA-eligible tensor packs into 1 DMA call under DBO
    # (0 PyNccl calls) and round-trips bit-exactly through the 8-byte aligned path.
    m = 256
    inputs = [
        torch.randint(0, 256, (m, 2048), dtype=torch.uint8),  # 2 MiB -> DMA
        torch.randn((m, 8), dtype=torch.float32),  # 32 KiB -> small
        torch.randint(0, 64, (m, 8), dtype=torch.int32),  # 32 KiB -> small
        torch.randn((m, 512)).to(torch.float8_e4m3fn),  # 512 KiB -> small
    ]
    outs = comm.all_gatherv(inputs, dim=0, sizes=[m] * ws)
    assert len(dma_calls) == 1
    _as_mock(comm.pynccl_comm).all_gather.assert_not_called()
    _as_mock(comm.pynccl_comm).group_start.assert_not_called()
    for out, inp in zip(outs, inputs):
        assert out.is_contiguous()
        _assert_gathered_bytes(out, inp, ws)


def test_dma_shard_capacities_bound_replay_padding():
    shard_numels = dma_shard_capacities(6144, 16384, 8, 2 << 20, 256 << 20)
    assert list(shard_numels) == sorted(set(shard_numels))
    # Verify fine-grained 128 KiB (64K BF16 elems) step exists <= 4 MiB shard.
    small_shards = [n for n in shard_numels if (128 << 10) <= n <= (2 << 20)]
    assert small_shards and max(
        b - a for a, b in zip(small_shards, small_shards[1:])
    ) <= (64 << 10)


def test_communicator_dispatches_pcie_ipc_before_dma_ring_and_falls_through(
    monkeypatch,
):
    """PCIe IPC calibrates against the DMA ring, so dim-0 AG/RS must try IPC
    first, fall through to the ring where IPC declines (large sizes or DBO
    steps), and fall back to PyNccl below the ring's curve."""
    monkeypatch.setattr(current_platform, "is_rocm", lambda: False)
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", False)

    ws = 4
    ring, dma_ag_calls = _fake_dma_ring(ws, sharded_min_bytes=16384)
    dma_rs_calls: list[torch.Tensor] = []

    def _ring_rs(inp: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
        dma_rs_calls.append(inp)
        return (
            torch.zeros((inp.shape[0] // ws, *inp.shape[1:]), dtype=inp.dtype)
            if out is None
            else out
        )

    ring.reduce_scatter = _ring_rs  # type: ignore[method-assign]
    ring.curves = {
        op: StrategyCurve.from_items([(16384, "dma_ring"), (65536, "dma_ring")])
        for op in ("all_gather", "reduce_scatter")
    }

    ipc_enabled = True
    ipc_ar = Mock()
    # IPC wins <= 64 local rows (32 KiB gathered), yields > 64 to the ring.
    ipc_ar.should_use_all_gather.side_effect = lambda inp, out=None, **_kw: (
        ipc_enabled and inp.shape[0] <= 64
    )
    ipc_ar.all_gather.side_effect = lambda inp, out=None: (
        torch.zeros((inp.shape[0] * ws, inp.shape[1]), dtype=inp.dtype)
        if out is None
        else out
    )
    ipc_ar.should_use_reduce_scatter.side_effect = lambda inp, **_kw: (
        ipc_enabled and (inp.shape[0] // ws) <= 64
    )
    ipc_ar.reduce_scatter.side_effect = lambda inp: torch.zeros(
        (inp.shape[0] // ws, inp.shape[1]), dtype=inp.dtype
    )

    comm = _fake_cuda_comm(
        ws,
        pcie_dma_ring=ring,
        _owns_pcie_dma_ring=True,
        fi_pcie_ipc_ar_comm=ipc_ar,
    )

    # 1. Small tensor (32 KiB full): inside BOTH IPC envelope and ring curve -> IPC.
    small_ag = torch.zeros(64, 64, dtype=torch.bfloat16)
    small_ag_out = torch.empty(64 * ws, 64, dtype=torch.bfloat16)
    small_rs = torch.zeros(64 * ws, 64, dtype=torch.bfloat16)
    comm.all_gather(small_ag, dim=0)
    comm.all_gather_into(small_ag_out, small_ag)
    comm.reduce_scatter(small_rs, dim=0)
    assert ipc_ar.all_gather.call_count == 2
    assert ipc_ar.reduce_scatter.call_count == 1
    assert not dma_ag_calls and not dma_rs_calls
    _as_mock(comm.pynccl_comm).all_gather.assert_not_called()
    _as_mock(comm.pynccl_comm).reduce_scatter.assert_not_called()

    # 2. Large tensor (64 KiB full): outside IPC envelope -> DMA ring.
    large_ag = torch.zeros(128, 64, dtype=torch.bfloat16)
    large_ag_out = torch.empty(128 * ws, 64, dtype=torch.bfloat16)
    large_rs = torch.zeros(128 * ws, 64, dtype=torch.bfloat16)
    comm.all_gather(large_ag, dim=0)
    comm.all_gather_into(large_ag_out, large_ag)
    comm.reduce_scatter(large_rs, dim=0)
    assert ipc_ar.all_gather.call_count == 2
    assert ipc_ar.reduce_scatter.call_count == 1
    assert len(dma_ag_calls) == 2 and len(dma_rs_calls) == 1
    _as_mock(comm.pynccl_comm).all_gather.assert_not_called()
    _as_mock(comm.pynccl_comm).reduce_scatter.assert_not_called()

    # 3. Small tensor when IPC declines (e.g. DBO step) -> DMA ring takes over.
    ipc_enabled = False
    comm.all_gather(small_ag, dim=0)
    comm.all_gather_into(small_ag_out, small_ag)
    comm.reduce_scatter(small_rs, dim=0)
    assert len(dma_ag_calls) == 4 and len(dma_rs_calls) == 2

    # 4. Tiny tensor below ring floor (8 KiB) with IPC off -> PyNccl.
    tiny_ag = torch.zeros(16, 64, dtype=torch.bfloat16)
    tiny_rs = torch.zeros(16 * ws, 64, dtype=torch.bfloat16)
    comm.all_gather(tiny_ag, dim=0)
    comm.reduce_scatter(tiny_rs, dim=0)
    assert _as_mock(comm.pynccl_comm).all_gather.call_count == 1
    assert _as_mock(comm.pynccl_comm).reduce_scatter.call_count == 1


@pytest.mark.parametrize("dtype", [torch.uint8, torch.int32, torch.float8_e4m3fn])
def test_all_gatherv_single_non_bf16_routes_through_dma(dtype):
    ws = 4
    ring, dma_calls = _fake_dma_ring(ws, sharded_min_bytes=4096)
    comm = _fake_cuda_comm(ws, pcie_dma_ring=ring, _owns_pcie_dma_ring=True)

    if dtype == torch.float8_e4m3fn:
        inp = torch.randn((32, 64)).to(dtype)
    else:
        inp = torch.randint(0, 127, (32, 64), dtype=dtype)

    out = comm.all_gatherv(inp, dim=0, sizes=[32] * ws)
    assert len(dma_calls) == 1
    _as_mock(comm.pynccl_comm).all_gather.assert_not_called()
    _assert_gathered_bytes(out, inp, ws)


def test_all_gatherv_ineligible_tensors_fall_back_without_recursion():
    ws = 4
    ring, dma_calls = _fake_dma_ring(ws, sharded_min_bytes=8192)
    comm = _fake_cuda_comm(ws, pcie_dma_ring=ring, _owns_pcie_dma_ring=True)

    # Tiny tensors below both DMA and PyNccl pack thresholds bypass pack/unpack
    # overhead and coalesce directly via pynccl group_start/group_end.
    small = [
        torch.zeros((8, 8), dtype=torch.int32),
        torch.zeros((8, 8), dtype=torch.float32),
    ]
    outs = comm.all_gatherv(small, dim=0)
    assert len(dma_calls) == 0 and len(outs) == 2
    assert _as_mock(comm.pynccl_comm).group_start.call_count == 1
    assert _as_mock(comm.pynccl_comm).all_gather.call_count == 2

    # Non-contiguous, odd-byte, and odd-storage-offset tensors skip DMA cleanly.
    non_contig = torch.zeros((128, 32), dtype=torch.uint8).t()
    odd_bytes = torch.zeros((33, 65), dtype=torch.uint8)
    odd_offset = torch.zeros(4097, dtype=torch.uint8)[1:]
    for bad in (non_contig, odd_bytes, odd_offset):
        comm.all_gatherv(bad, dim=0)
    assert len(dma_calls) == 0

    # Non-uniform sizes bypass DMA and use pynccl.all_gatherv.
    large = torch.zeros((32, 128), dtype=torch.uint8)
    comm.all_gatherv(large, dim=0, sizes=[32, 16, 32, 16])
    assert len(dma_calls) == 0
    assert _as_mock(comm.pynccl_comm).all_gatherv.call_count == 1


def test_all_gatherv_pack_unaligned_and_multi_dtype_roundtrip():
    ws = 4
    comm = _fake_cuda_comm(ws)
    m = 1025
    non_contig = torch.randint(0, 255, (7, m), dtype=torch.uint8).t()
    assert not non_contig.is_contiguous()
    inputs = [
        torch.randint(0, 255, (m,), dtype=torch.uint8),  # 1B/row (1D)
        torch.randint(-128, 127, (m, 3), dtype=torch.int8),  # 3B/row
        torch.randn((m, 3), dtype=torch.float16),  # 6B/row
        torch.randn((m, 1), dtype=torch.float32),  # 4B/row
        torch.randn((m, 2, 3), dtype=torch.bfloat16),  # 12B/row (3D)
        torch.randn((m, 5)).to(torch.float8_e4m3fn),  # 5B/row
        torch.randint(0, 1000, (m, 1), dtype=torch.int64),  # 8B/row
        non_contig,  # 7B/row (non-contiguous)
    ]

    outs = comm.all_gatherv(inputs, dim=0, sizes=[m] * ws)
    assert len(outs) == len(inputs)
    assert _as_mock(comm.pynccl_comm).all_gather.call_count == 1
    packed_arg = _as_mock(comm.pynccl_comm).all_gather.call_args.args[1]
    assert packed_arg.dtype == torch.uint8
    assert packed_arg.shape[0] == m
    assert packed_arg.shape[1] % 16 == 0
    for out, inp in zip(outs, inputs):
        assert out.is_contiguous()
        _assert_gathered_bytes(out, inp, ws)


def test_all_gatherv_routes_pcie_ipc_before_dma_and_respects_dbo(monkeypatch):
    ws = 4
    ring, dma_calls = _fake_dma_ring(ws, sharded_min_bytes=4096)
    ipc_calls: list[torch.Tensor] = []

    class _FakeIpcAg:
        def should_use(
            self,
            shard: torch.Tensor,
            out=None,
            *,
            context: TransportContext | None = None,
        ) -> bool:
            return shard.dim() == 2 and shard.shape[1] * shard.element_size() <= 1024

        def all_gather(self, shard: torch.Tensor, out=None) -> torch.Tensor:
            ipc_calls.append(shard)
            src = shard.contiguous().reshape(-1).view(torch.uint8)
            dst = torch.empty((ws, src.numel()), dtype=torch.uint8)
            for r in range(ws):
                dst[r].copy_(src ^ r)
            return (
                dst.reshape(-1)
                .view(shard.dtype)
                .view(shard.shape[0] * ws, shard.shape[1])
            )

    comm = _fake_cuda_comm(
        ws,
        pcie_dma_ring=ring,
        _owns_pcie_dma_ring=True,
        fi_pcie_ipc_ag_comm=_FakeIpcAg(),
    )
    t_small = torch.randint(0, 100, (32, 8), dtype=torch.int32)
    t_large = torch.randint(0, 255, (32, 2048), dtype=torch.uint8)

    # Non-DBO: single tensor hits PCIe IPC before DMA/PyNccl.
    monkeypatch.setattr("vllm.v1.worker.ubatching.dbo_enabled", lambda *_a: False)
    out = comm.all_gatherv(t_small, dim=0)
    assert len(ipc_calls) == 1
    assert len(dma_calls) == 0
    _as_mock(comm.pynccl_comm).all_gather.assert_not_called()
    _assert_gathered_bytes(out, t_small, ws)

    # Non-DBO list: eligible tensor hits PCIe IPC; ineligible large hits DMA.
    ipc_calls.clear()
    dma_calls.clear()
    outs = comm.all_gatherv([t_large, t_small], dim=0, sizes=[32] * ws)
    assert len(ipc_calls) == 1
    assert len(dma_calls) == 1
    _as_mock(comm.pynccl_comm).all_gather.assert_not_called()
    _assert_gathered_bytes(outs[0], t_large, ws)
    _assert_gathered_bytes(outs[1], t_small, ws)

    # DBO active: bypasses PCIe IPC completely, routes via DMA (if >= min) or PyNccl.
    ipc_calls.clear()
    dma_calls.clear()
    monkeypatch.setattr("vllm.v1.worker.ubatching.dbo_enabled", lambda *_a: True)
    out_dbo = comm.all_gatherv(t_small, dim=0)
    assert len(ipc_calls) == 0
    assert len(dma_calls) == 1
    _as_mock(comm.pynccl_comm).all_gather.assert_not_called()
    _assert_gathered_bytes(out_dbo, t_small, ws)

    t_tiny = torch.randint(0, 100, (8, 8), dtype=torch.int32)
    out_tiny = comm.all_gatherv(t_tiny, dim=0)
    assert len(ipc_calls) == 0
    assert _as_mock(comm.pynccl_comm).all_gather.call_count == 1
    _assert_gathered_bytes(out_tiny, t_tiny, ws)


@pytest.mark.parametrize(
    ("ranks", "rank_in_group", "dev", "tp_min_bytes", "tp_disabled", "shared"),
    [
        ([0, 1, 2, 3], 1, torch.device("cuda:1"), 1 << 20, False, True),
        ([0, 1], 1, torch.device("cuda:1"), 1 << 20, False, False),
        ([1, 0, 2, 3], 1, torch.device("cuda:1"), 1 << 20, False, False),
        ([0, 1, 2, 3], 2, torch.device("cuda:1"), 1 << 20, False, False),
        ([0, 1, 2, 3], 1, torch.device("cuda:0"), 1 << 20, False, False),
        ([0, 1, 2, 3], 1, torch.device("cuda:1"), 2 << 20, False, False),
        ([0, 1, 2, 3], 1, torch.device("cuda:1"), 1 << 20, True, False),
    ],
)
def test_dcp_shares_tp_pcie_dma_ring_only_on_exact_match_and_keeps_ownership(
    monkeypatch, ranks, rank_in_group, dev, tp_min_bytes, tp_disabled, shared
):
    tp_ring, _ = _fake_dma_ring(
        4,
        device=torch.device("cuda:1"),
        sharded_min_bytes=tp_min_bytes,
        all_reduce_min_bytes=16 << 20,
        disabled=tp_disabled,
    )
    tp_ring.all_reduce = Mock()  # type: ignore[method-assign]
    tp = _fake_cuda_comm(
        4,
        unique_name="tp:0",
        rank_in_group=1,
        device=torch.device("cuda:1"),
        pcie_dma_ring=tp_ring,
        _owns_pcie_dma_ring=True,
    )
    monkeypatch.setattr(
        parallel_state, "_TP", SimpleNamespace(device_communicator=tp, ranks=tp.ranks)
    )
    dcp = _fake_cuda_comm(
        len(ranks),
        unique_name="dcp:0",
        ranks=ranks,
        rank_in_group=rank_in_group,
        device=dev,
    )
    assert dcp._maybe_share_tp_pcie_dma_ring(1 << 20) is shared
    dcp.pcie = PcieCollectiveRouter(len(ranks), dcp.pcie_dma_ring)
    dcp.collectives = build_all_reduce_selector(dcp, CommConfig())
    assert (dcp.pcie_dma_ring is tp_ring) is shared
    assert dcp._owns_pcie_dma_ring is False
    if shared:
        # Borrowed ring must never run TP's INT8 all-reduce on DCP.
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
        tp_ring.should_use = Mock(return_value=True)  # type: ignore[method-assign]
        tp_ring.supports_sharded = Mock(return_value=False)  # type: ignore[method-assign]
        _as_mock(dcp.pynccl_comm).all_reduce.return_value = torch.zeros(
            4, dtype=torch.bfloat16
        )
        dcp.all_reduce(torch.zeros(4, dtype=torch.bfloat16))
        tp_ring.all_reduce.assert_not_called()

        # Destroying DCP clears its reference without destroying TP's ring.
        dcp.destroy()
        assert dcp.pcie_dma_ring is None
        _as_mock(tp_ring.destroy).assert_not_called()
        tp.destroy()
        _as_mock(tp_ring.destroy).assert_called_once()


@pytest.mark.parametrize(
    ("dcp_ranks", "expect_shared"), [([0, 1, 2, 3], True), ([0, 1], False)]
)
def test_dcp_init_reuses_tp_pcie_dma_ring_without_allocating_duplicate(
    monkeypatch, dcp_ranks, expect_shared
):
    tp_ring, _ = _fake_dma_ring(
        4, device=torch.device("cuda:0"), sharded_min_bytes=1 << 20
    )
    tp = _fake_cuda_comm(
        4,
        unique_name="tp:0",
        ranks=[0, 1, 2, 3],
        rank_in_group=0,
        device=torch.device("cuda:0"),
        pcie_dma_ring=tp_ring,
        _owns_pcie_dma_ring=True,
    )
    monkeypatch.setattr(
        parallel_state, "_TP", SimpleNamespace(device_communicator=tp, ranks=tp.ranks)
    )
    monkeypatch.setattr(envs, "VLLM_AG_RS_PCIE_DMA_MIN_MB", 1)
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
        self.ranks = list(dcp_ranks)
        self.world_size = len(dcp_ranks)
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
    fresh_ring = Mock(disabled=False, all_reduce_min_bytes=0, sharded_min_bytes=1 << 20)
    ring_ctor = Mock(return_value=fresh_ring)
    monkeypatch.setattr(pcie_dma_ring, "PcieDmaRing", ring_ctor)

    dcp = cuda_communicator.CudaCommunicator(
        cpu_group=object(),
        device=torch.device("cuda:0"),
        device_group=object(),
        unique_name="dcp:0",
    )
    if expect_shared:
        ring_ctor.assert_not_called()
        assert dcp.pcie_dma_ring is tp_ring
        assert dcp._owns_pcie_dma_ring is False
    else:
        ring_ctor.assert_called_once()
        assert dcp.pcie_dma_ring is fresh_ring
        assert dcp._owns_pcie_dma_ring is True


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, ""),
        ("", ""),
        ("bf16", "bf16"),
        ("BF16", "BF16"),
        ("i8_ring", "i8_ring"),
        ("i8_a2a", "i8_a2a"),
        ("I8_A2A", "I8_A2A"),
    ],
)
def test_rs_pcie_dma_codec_env_valid_values(
    monkeypatch: pytest.MonkeyPatch, raw: str | None, expected: str
) -> None:
    if raw is None:
        monkeypatch.delenv("VLLM_RS_PCIE_DMA_CODEC", raising=False)
    else:
        monkeypatch.setenv("VLLM_RS_PCIE_DMA_CODEC", raw)
    actual = envs.VLLM_RS_PCIE_DMA_CODEC
    assert actual == expected


def test_rs_pcie_dma_codec_env_rejects_invalid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_RS_PCIE_DMA_CODEC", "mx_ring")
    with pytest.raises(ValueError, match="VLLM_RS_PCIE_DMA_CODEC"):
        _ = envs.VLLM_RS_PCIE_DMA_CODEC


@pytest.mark.parametrize(
    ("rs_codec", "expected_rs_fp8", "expected_label", "expected_shards"),
    [
        ("", None, "BF16", (131072, 131080)),
        ("bf16", None, "BF16", (131072, 131080)),
        ("i8_ring", "i8_ring", "i8_ring", (131072,)),
        ("i8_a2a", "i8_a2a", "i8_a2a", (131072,)),
    ],
)
def test_pcie_dma_ring_wires_rs_codec_and_shard_alignment(
    monkeypatch: pytest.MonkeyPatch,
    rs_codec: str,
    expected_rs_fp8: str | None,
    expected_label: str,
    expected_shards: tuple[int, ...],
) -> None:
    import sys
    import types

    dma_calls: list[dict[str, Any]] = []
    sharded_calls: list[tuple[int, ...]] = []
    log_messages: list[str] = []

    class FakeRuntime:
        def __init__(self, **kwargs):
            dma_calls.append(kwargs)
            self.min_bytes = 0

        def prepare_eager_replay(self, dtype, *, plan, extra_elements=()):
            pass

        def prepare_sharded_replay(self, dtype, *, plan, shard_elements=()):
            sharded_calls.append(tuple(shard_elements))

    class FakeSession:
        def __init__(self, *, device, autotune):
            pass

        def prepare(self, reqs):
            return Mock()

        def capture(self):
            return nullcontext()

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
    fake_pcie_dma.SUPPORTED_WORLD_SIZES = (2, 4, 6, 8, 10)  # type: ignore[attr-defined]

    fake_prep = types.ModuleType("b12x.comm.pcie._dma_preparation")
    fake_prep.prepared_call = lambda state, inp, out: object()  # type: ignore[attr-defined]

    fake_preparation = types.ModuleType("b12x.preparation")
    fake_preparation.PreparationSession = FakeSession  # type: ignore[attr-defined]

    fake_b12x = types.ModuleType("b12x")
    fake_b12x.comm = fake_comm  # type: ignore[attr-defined]
    fake_b12x.preparation = fake_preparation  # type: ignore[attr-defined]

    for mod_name, mod in (
        ("b12x", fake_b12x),
        ("b12x.comm", fake_comm),
        ("b12x.comm.pcie", fake_pcie),
        ("b12x.comm.pcie.pcie_dma", fake_pcie_dma),
        ("b12x.comm.pcie._dma_preparation", fake_prep),
        ("b12x.preparation", fake_preparation),
    ):
        monkeypatch.setitem(sys.modules, mod_name, mod)

    monkeypatch.setattr(dist, "get_world_size", lambda group: 4)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda dev: None)
    monkeypatch.setattr(torch.cuda, "Stream", lambda device, priority: object())
    monkeypatch.setattr(
        pcie_dma_ring.logger,
        "info_once",
        lambda fmt, *args: log_messages.append(fmt % args),
    )

    ring = PcieDmaRing(
        group=object(),  # type: ignore[arg-type]
        device=_CPU,
        all_reduce_min_bytes=0,
        sharded_min_bytes=1 << 20,
        max_bytes=32 << 20,
        # 131072 * 4 * 2 = 1 MiB (% 128 == 0); 131080 (% 8 == 0, % 128 != 0)
        shard_numels=(131072, 131080),
        rs_codec=rs_codec,
    )
    assert not ring.disabled
    assert len(dma_calls) == 1
    if expected_rs_fp8 is None:
        assert "rs_fp8" not in dma_calls[0]
        assert ring.rs_codec == ""
    else:
        assert dma_calls[0]["rs_fp8"] == expected_rs_fp8
        assert ring.rs_codec == expected_rs_fp8
    assert sharded_calls == [expected_shards]
    assert any(f"{expected_label} reduce-scatter" in m for m in log_messages)


def test_pcie_dma_ring_rejects_invalid_rs_codec(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(dist, "get_world_size", lambda group: 4)
    with pytest.raises(ValueError, match="Unsupported PCIe DMA reduce-scatter codec"):
        PcieDmaRing(
            group=object(),  # type: ignore[arg-type]
            device=_CPU,
            all_reduce_min_bytes=0,
            sharded_min_bytes=1 << 20,
            max_bytes=32 << 20,
            rs_codec="fp8_ring",
        )


@pytest.mark.parametrize(
    ("dma_all_reduce", "ag_rs_min_mb", "env_codec", "expected_codec"),
    [
        (False, 1, "i8_ring", "i8_ring"),
        (False, 1, "i8_a2a", "i8_a2a"),
        (False, 1, "", ""),
        (True, 0, "i8_ring", ""),
    ],
)
def test_cuda_communicator_forwards_rs_codec_to_pcie_dma_ring(
    monkeypatch: pytest.MonkeyPatch,
    dma_all_reduce: bool,
    ag_rs_min_mb: int,
    env_codec: str,
    expected_codec: str,
) -> None:
    monkeypatch.setattr(envs, "VLLM_AG_RS_PCIE_DMA_MIN_MB", ag_rs_min_mb)
    monkeypatch.setattr(envs, "VLLM_RS_PCIE_DMA_CODEC", env_codec)
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", False)
    monkeypatch.setattr(envs, "VLLM_ALLREDUCE_USE_SYMM_MEM", False)
    monkeypatch.setattr(envs, "VLLM_ALLREDUCE_USE_FLASHINFER", False)
    monkeypatch.setattr(envs, "VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC", False)
    monkeypatch.setattr(parallel_state, "_ENABLE_CUSTOM_ALL_REDUCE", False)
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(current_platform, "is_rocm", lambda: False)
    config = SimpleNamespace(
        use_cumem_cudagraph_pool=False,
        comm_config=CommConfig(pcie_dma_all_reduce=dma_all_reduce),
        model_config=None,
        scheduler_config=None,
    )
    monkeypatch.setattr(
        cuda_communicator, "get_current_vllm_config_or_none", lambda: config
    )

    def _fake_base_init(
        self, cpu_group, device, device_group, unique_name, *args, **kwargs
    ):
        self.cpu_group = cpu_group
        self.device_group = device_group
        self.device = device
        self.unique_name = unique_name
        self.ranks = [0, 1, 2, 3]
        self.world_size = 4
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
    ring_ctor = Mock(
        return_value=Mock(
            disabled=False,
            all_reduce_min_bytes=PCIE_DMA_ALL_REDUCE_MIN_BYTES if dma_all_reduce else 0,
            sharded_min_bytes=ag_rs_min_mb << 20,
        )
    )
    monkeypatch.setattr(pcie_dma_ring, "PcieDmaRing", ring_ctor)

    cuda_communicator.CudaCommunicator(
        cpu_group=object(),
        device=torch.device("cuda:0"),
        device_group=object(),
        unique_name="tp:0",
    )
    ring_ctor.assert_called_once()
    assert ring_ctor.call_args.kwargs["rs_codec"] == expected_codec


def _all_gatherv_packed_worker(rank: int, rendezvous: str) -> None:
    from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator

    device = torch.device("cuda", rank)
    torch.accelerator.set_device_index(device)
    dist.init_process_group(
        "nccl",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=120),
        device_id=device,
    )
    cpu_group = dist.new_group(backend="gloo")
    pynccl = PyNcclCommunicator(group=cpu_group, device=device)
    ring = PcieDmaRing(
        dist.group.WORLD,
        device,
        all_reduce_min_bytes=0,
        sharded_min_bytes=1 << 20,
        max_bytes=32 << 20,
    )
    comm = _fake_cuda_comm(
        2,
        rank_in_group=rank,
        device=device,
        pynccl_comm=pynccl,
        pcie_dma_ring=ring,
        _owns_pcie_dma_ring=True,
    )
    try:
        assert not ring.disabled
        gen = torch.Generator(device=device).manual_seed(100 + rank)
        # Case 1: Large + small (NVFP4 MoE shapes, exercises packed DMA & hybrid).
        for m in (32, 512):
            inputs = [
                torch.randint(
                    0, 255, (m, 3072), generator=gen, dtype=torch.uint8, device=device
                ),
                torch.randn((m, 8), generator=gen, dtype=torch.float32, device=device),
                torch.randint(
                    0, 256, (m, 8), generator=gen, dtype=torch.int32, device=device
                ),
                torch.randn((m, 384), generator=gen, device=device).to(
                    torch.float8_e4m3fn
                ),
            ]
            outs = comm.all_gatherv(inputs, dim=0, sizes=[m, m])
            assert len(outs) == len(inputs)
            for out, inp in zip(outs, inputs):
                assert out.is_contiguous()
                expected = torch.empty(
                    (2 * m, *inp.shape[1:]), dtype=inp.dtype, device=device
                )
                dist.all_gather_single(
                    expected.view(torch.uint8), inp.contiguous().view(torch.uint8)
                )
                assert torch.equal(out.view(torch.uint8), expected.view(torch.uint8))
        # Case 2: Unaligned row-byte widths + 1D / 3D shapes (>= 512 KiB packed).
        m_u = 4097
        unaligned = [
            torch.randint(
                0, 255, (m_u,), generator=gen, dtype=torch.uint8, device=device
            ),
            torch.randn((m_u, 3), generator=gen, dtype=torch.float16, device=device),
            torch.randn(
                (m_u, 2, 3), generator=gen, dtype=torch.bfloat16, device=device
            ),
            torch.randint(
                0, 999, (m_u, 1), generator=gen, dtype=torch.int64, device=device
            ),
        ]
        outs_u = comm.all_gatherv(unaligned, dim=0, sizes=[m_u, m_u])
        for out, inp in zip(outs_u, unaligned):
            assert out.is_contiguous()
            expected = torch.empty(
                (2 * m_u, *inp.shape[1:]), dtype=inp.dtype, device=device
            )
            dist.all_gather_single(
                expected.view(torch.uint8), inp.contiguous().view(torch.uint8)
            )
            assert torch.equal(out.view(torch.uint8), expected.view(torch.uint8))
    finally:
        ring.destroy()
        pynccl.destroy()
        dist.destroy_process_group()


@pytest.mark.skipif(
    torch.accelerator.device_count() < 2
    or not current_platform.is_device_capability_family(120),
    reason="Requires two SM120/SM121 GPUs with FlashInfer B12X DMA",
)
def test_live_all_gatherv_packed_multi_dtype_2gpu(tmp_path):
    """Live 2-GPU packed CudaCommunicator.all_gatherv matches NCCL bit-exactly."""
    mp.spawn(
        _all_gatherv_packed_worker,
        args=(str(tmp_path / "rendezvous"),),
        nprocs=2,
    )


@pytest.mark.parametrize("context", list(TransportContext))
@pytest.mark.parametrize("winner", ["nccl", "dma_ring"])
@pytest.mark.parametrize("nbytes", [(128 << 10), (256 << 10), (5 << 20), (8 << 20)])
def test_transport_small_gathers_share_the_context_policy(context, winner, nbytes):
    """Small DMA gathers respect the floor's calibration and compute contention."""
    curve = StrategyCurve.from_items([(8 << 20, winner)])
    wins = context is TransportContext.SM_CONTENDED_DBO or winner == "dma_ring"
    assert dma_ring_wins(nbytes, 8 << 20, curve, context) == (
        nbytes >= (8 << 20) and wins
    )
    assert dma_ring_wins(nbytes, 8 << 20, curve, context, allow_subfloor=True) == (
        nbytes >= (256 << 10) and wins
    )
    assert not dma_ring_wins(nbytes, 0, curve, context, allow_subfloor=True)


@pytest.mark.parametrize(
    (
        "unique_name",
        "curve_winner",
        "ipc_accepts",
        "full_bytes",
        "dbo_active",
        "capturing",
        "expected",
    ),
    [
        ("dcp:0", "dma_ring", False, 5 << 20, False, False, "dma"),
        ("dcp:0", "dma_ring", False, 256 << 10, False, False, "dma"),
        ("dcp:0", "dma_ring", False, 128 << 10, False, False, "nccl"),
        ("dcp:0", "dma_ring", False, 8 << 20, False, False, "dma"),
        ("dcp:0", "dma_ring", True, 5 << 20, False, False, "ipc"),
        ("dcp:0", "dma_ring", True, 5 << 20, True, False, "dma"),
        ("dcp:0", "nccl", False, 5 << 20, False, False, "nccl"),
        ("dcp:0", "nccl", False, 5 << 20, True, False, "dma"),
        ("dcp:0", "dma_ring", False, 5 << 20, False, True, "nccl"),
        ("dcp:0", "dma_ring", False, 8 << 20, False, True, "dma"),
        ("tp:0", "dma_ring", False, 5 << 20, False, False, "nccl"),
        ("tp:0", "nccl", False, 5 << 20, True, False, "nccl"),
        ("tp:0", "dma_ring", False, 8 << 20, False, False, "dma"),
    ],
)
def test_dcp_all_gather_into_subfloor_routing(
    monkeypatch: pytest.MonkeyPatch,
    unique_name: str,
    curve_winner: str,
    ipc_accepts: bool,
    full_bytes: int,
    dbo_active: bool,
    capturing: bool,
    expected: str,
) -> None:
    """Exercise `dcp_all_gather_into` -> `CudaCommunicator.all_gather_into` ->
    `PcieCollectiveRouter.all_gather(..., allow_subfloor=...)` across DCP vs TP,
    IPC precedence, DBO override, idle curve, and CUDA Graph capture."""
    from vllm.model_executor.kernels.attention.dsa.dcp_topk_wire import (
        dcp_all_gather_into,
    )

    monkeypatch.setattr(current_platform, "is_rocm", lambda: False)
    monkeypatch.setattr("vllm.v1.worker.ubatching.dbo_enabled", lambda *_a: dbo_active)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)

    ws = 8
    cols = 1024
    rows_per_rank = full_bytes // (ws * cols * 4)
    inp = torch.randint(0, 255, (rows_per_rank, cols), dtype=torch.int32)
    out = torch.empty((ws * rows_per_rank, cols), dtype=torch.int32)
    assert out.nbytes == full_bytes

    ring, dma_calls = _fake_dma_ring(ws, sharded_min_bytes=8 << 20)
    ring.curves = {"all_gather": StrategyCurve.from_items([(8 << 20, curve_winner)])}

    ipc_calls: list[torch.Tensor] = []

    class _FakeIpcAg:
        def should_use(
            self,
            shard: torch.Tensor,
            out_buf: torch.Tensor | None = None,
            *,
            context: TransportContext | None = None,
        ) -> bool:
            return ipc_accepts and context is TransportContext.SM_FREE

        def all_gather(
            self, shard: torch.Tensor, out_buf: torch.Tensor | None = None
        ) -> torch.Tensor:
            ipc_calls.append(shard)
            src = shard.contiguous().reshape(-1).view(torch.uint8)
            assert out_buf is not None
            dst = out_buf.reshape(-1).view(torch.uint8).view(ws, -1)
            for r in range(ws):
                dst[r].copy_(src ^ r)
            return out_buf

    comm = _fake_cuda_comm(
        ws,
        unique_name=unique_name,
        pcie_dma_ring=ring,
        _owns_pcie_dma_ring=True,
        fi_pcie_ipc_ag_comm=_FakeIpcAg(),
    )
    group = parallel_state.GroupCoordinator.__new__(parallel_state.GroupCoordinator)
    group.world_size = ws
    group.device_communicator = comm

    dcp_all_gather_into(group, out, inp, use_handoff=False)

    assert len(ipc_calls) == (1 if expected == "ipc" else 0)
    assert len(dma_calls) == (1 if expected == "dma" else 0)
    assert _as_mock(comm.pynccl_comm).all_gather.call_count == (
        1 if expected == "nccl" else 0
    )
    _assert_gathered_bytes(out, inp, ws)


def test_all_gather_dim0_non_contiguous_hits_pcie_ipc_and_dma(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-contiguous dim-0 tensors materialize contiguously on CUDA so they
    still route through PCIe IPC and the DMA ring instead of falling to NCCL."""
    monkeypatch.setattr(current_platform, "is_rocm", lambda: False)
    ws = 4
    ring, dma_calls = _fake_dma_ring(ws, sharded_min_bytes=4096)
    ipc_calls: list[torch.Tensor] = []
    ipc_accepts = True

    class _FakeIpcAg:
        def should_use(
            self,
            shard: torch.Tensor,
            out=None,
            *,
            context: TransportContext | None = None,
        ) -> bool:
            return ipc_accepts and shard.is_contiguous()

        def all_gather(self, shard: torch.Tensor, out=None) -> torch.Tensor:
            ipc_calls.append(shard)
            src = shard.reshape(-1).view(torch.uint8)
            dst = torch.empty((ws, src.numel()), dtype=torch.uint8)
            for r in range(ws):
                dst[r].copy_(src ^ r)
            return (
                dst.reshape(-1)
                .view(shard.dtype)
                .view(shard.shape[0] * ws, shard.shape[1])
            )

    comm = _fake_cuda_comm(
        ws,
        pcie_dma_ring=ring,
        _owns_pcie_dma_ring=True,
        fi_pcie_ipc_ag_comm=_FakeIpcAg(),
    )
    non_contig = torch.randn((64, 32), dtype=torch.bfloat16).t()
    assert not non_contig.is_contiguous()

    out_ipc = comm.all_gather(non_contig, dim=0)
    assert len(ipc_calls) == 1 and not dma_calls
    _as_mock(comm.pynccl_comm).all_gather.assert_not_called()
    _assert_gathered_bytes(out_ipc, non_contig, ws)

    ipc_accepts = False
    out_dma = comm.all_gather(non_contig, dim=0)
    assert len(dma_calls) == 1
    _as_mock(comm.pynccl_comm).all_gather.assert_not_called()
    _assert_gathered_bytes(out_dma, non_contig, ws)


def test_all_gatherv_dbo_skips_small_packing_even_when_ipc_is_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Under DBO, IPC is disabled so <512 KiB non-DMA tensors coalesce via
    PyNccl group_start/group_end instead of wasting pack/unpack copies."""
    monkeypatch.setattr(current_platform, "is_rocm", lambda: False)
    monkeypatch.setattr("vllm.v1.worker.ubatching.dbo_enabled", lambda *_a: True)

    ws = 4
    ipc_ag = Mock()
    comm = _fake_cuda_comm(ws, fi_pcie_ipc_ag_comm=ipc_ag)
    small = [
        torch.randint(0, 100, (8, 8), dtype=torch.int32),
        torch.randn((8, 8), dtype=torch.float32),
    ]
    outs = comm.all_gatherv(small, dim=0)
    ipc_ag.should_use.assert_not_called()
    assert _as_mock(comm.pynccl_comm).group_start.call_count == 1
    assert _as_mock(comm.pynccl_comm).all_gather.call_count == 2
    for out, inp in zip(outs, small):
        _assert_gathered_bytes(out, inp, ws)


def test_destroy_resets_pcie_router_before_tearing_down_dma_ring() -> None:
    """Mid-teardown exception in `pcie_dma_ring.destroy()` must not leave a
    stale ring reference inside `self.pcie`."""
    ring, _ = _fake_dma_ring(4, sharded_min_bytes=8192)
    ring.destroy = Mock(side_effect=RuntimeError("boom"))  # type: ignore[method-assign]
    comm = _fake_cuda_comm(4, pcie_dma_ring=ring, _owns_pcie_dma_ring=True)
    assert comm.pcie.dma_ring is ring

    with pytest.raises(RuntimeError, match="boom"):
        comm.destroy()

    assert comm.pcie.dma_ring is None
    assert not comm.pcie.enabled


@pytest.mark.parametrize(
    ("tokens", "hidden", "override_mb", "expected_bytes"),
    [
        (1024, 5120, 0, 16 << 20),  # Decode: 10 MiB -> 16 MiB
        (64, 4096, 0, 16 << 20),  # Small decode floored at 16 MiB
        (2048, 4096, 0, 16 << 20),  # Exact pow2 stays 16 MiB
        (2048, 5120, 0, 32 << 20),  # 20 MiB -> 32 MiB
        (16384, 5120, 0, 256 << 20),  # Prefill: 160 MiB -> 256 MiB
        (32768, 8192, 0, 256 << 20),  # Capped at 256 MiB
        (1024, 5120, 32, 32 << 20),  # Explicit env override
        (16384, 5120, 8, 8 << 20),  # Explicit env override below floor
        (None, 5120, 0, 256 << 20),  # Missing tokens -> 256 MiB fallback
    ],
)
def test_resolve_pcie_dma_max_bytes(
    tokens: int | None, hidden: int, override_mb: int, expected_bytes: int
) -> None:
    cfg = SimpleNamespace(
        model_config=SimpleNamespace(get_hidden_size=lambda: hidden),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=tokens),
    )
    assert (
        pcie_dma_ring.resolve_pcie_dma_max_bytes(cfg, max_mb_override=override_mb)
        == expected_bytes
    )


def test_resolve_pcie_dma_max_bytes_fallbacks_and_validation() -> None:
    assert pcie_dma_ring.resolve_pcie_dma_max_bytes(None) == 256 << 20
    assert (
        pcie_dma_ring.resolve_pcie_dma_max_bytes(
            SimpleNamespace(model_config=None, scheduler_config=None)
        )
        == 256 << 20
    )
    assert (
        pcie_dma_ring.resolve_pcie_dma_max_bytes(None, max_mb_override=64) == 64 << 20
    )
    with pytest.raises(ValueError, match="VLLM_PCIE_DMA_MAX_MB"):
        pcie_dma_ring.resolve_pcie_dma_max_bytes(None, max_mb_override=-1)


@pytest.mark.parametrize(
    ("ar_codec", "expected_fp8", "expected_align", "expected_label"),
    [
        ("bf16", None, 4 * 8, "BF16"),
        ("i8", "i8", 4 * 128, "i8"),
        ("i8_ring", "i8_ring", 4 * 128, "i8_ring"),
        ("i8_a2a", "i8_a2a", 4 * 128, "i8_a2a"),
        ("i8h", "i8h", 4 * 128, "i8h"),
        ("i8h_ring", "i8h_ring", 4 * 128, "i8h_ring"),
        ("i8h_a2a", "i8h_a2a", 4 * 128, "i8h_a2a"),
        ("mx", "mx", 4 * 128, "mx"),
        ("mx_ring", "mx_ring", 4 * 128, "mx_ring"),
        ("mx_a2a", "mx_a2a", 4 * 128, "mx_a2a"),
    ],
)
def test_pcie_dma_ring_wires_ar_codec_and_alignment(
    monkeypatch: pytest.MonkeyPatch,
    ar_codec: str,
    expected_fp8: str | None,
    expected_align: int,
    expected_label: str,
) -> None:
    import sys
    import types

    dma_calls: list[dict[str, Any]] = []
    log_messages: list[str] = []

    class FakeRuntime:
        def __init__(self, **kwargs):
            dma_calls.append(kwargs)
            self.min_bytes = 0
            self.topology_mode = "hierarchical"
            self._hier_auto_max_wire_bytes = 6 << 20

        def prepare_eager_replay(self, dtype, *, plan, extra_elements=()):
            pass

    class FakeSession:
        def __init__(self, *, device, autotune):
            pass

        def prepare(self, reqs):
            return Mock()

        def capture(self):
            return nullcontext()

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
    fake_pcie_dma.SUPPORTED_WORLD_SIZES = (2, 4, 6, 8, 10)  # type: ignore[attr-defined]
    fake_prep = types.ModuleType("b12x.comm.pcie._dma_preparation")
    fake_prep.prepared_call = lambda state, inp, out: object()  # type: ignore[attr-defined]
    fake_preparation = types.ModuleType("b12x.preparation")
    fake_preparation.PreparationSession = FakeSession  # type: ignore[attr-defined]
    fake_b12x = types.ModuleType("b12x")
    fake_b12x.comm = fake_comm  # type: ignore[attr-defined]
    fake_b12x.preparation = fake_preparation  # type: ignore[attr-defined]

    for mod_name, mod in (
        ("b12x", fake_b12x),
        ("b12x.comm", fake_comm),
        ("b12x.comm.pcie", fake_pcie),
        ("b12x.comm.pcie.pcie_dma", fake_pcie_dma),
        ("b12x.comm.pcie._dma_preparation", fake_prep),
        ("b12x.preparation", fake_preparation),
    ):
        monkeypatch.setitem(sys.modules, mod_name, mod)

    monkeypatch.setattr(dist, "get_world_size", lambda group: 4)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda dev: None)
    monkeypatch.setattr(torch.cuda, "Stream", lambda device, priority: object())
    monkeypatch.setattr(
        pcie_dma_ring.logger,
        "info_once",
        lambda fmt, *args: log_messages.append(fmt % args),
    )

    min_bytes = int(round(1.5 * (1 << 20)))
    ring = PcieDmaRing(
        group=object(),  # type: ignore[arg-type]
        device=_CPU,
        all_reduce_min_bytes=min_bytes,
        sharded_min_bytes=0,
        max_bytes=16 << 20,
        ar_codec=ar_codec,
    )
    assert not ring.disabled
    assert len(dma_calls) == 1
    assert dma_calls[0]["fp8"] == expected_fp8
    assert dma_calls[0]["max_bytes"] == 16 << 20
    assert "rs_fp8" not in dma_calls[0]
    assert ring.ar_codec == ar_codec
    assert ring.alignment == expected_align
    assert any(f"{expected_label} all-reduce >= 1.5 MiB" in m for m in log_messages)
    assert f":ar={min_bytes}:{ar_codec}:{16 << 20}:hierarchical:{6 << 20}" in (
        ring.dispatch_signature()
    )

    # 8-elem/shard aligned (not 128-elem/shard aligned): only bf16 accepts it.
    eight_aligned = torch.zeros(786432 + 32, dtype=torch.bfloat16)
    assert ring.should_use(eight_aligned) is (ar_codec == "bf16")
    # 128-elem/shard aligned >= 1.5 MiB: all codecs accept it.
    quant_aligned = torch.zeros(786432, dtype=torch.bfloat16)
    assert ring.should_use(quant_aligned) is True


def test_pcie_dma_ring_rejects_invalid_ar_codec(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(dist, "get_world_size", lambda group: 4)
    with pytest.raises(ValueError, match="Unsupported PCIe DMA all-reduce codec"):
        PcieDmaRing(
            group=object(),  # type: ignore[arg-type]
            device=_CPU,
            all_reduce_min_bytes=1 << 20,
            sharded_min_bytes=0,
            max_bytes=16 << 20,
            ar_codec="fp8_ring",
        )


_DMA_AR = CommConfig(pcie_dma_all_reduce=True)
_LOSSY_DMA_AR = CommConfig(pcie_dma_all_reduce=True, lossy_all_reduce=True)


@pytest.mark.parametrize(
    (
        "tokens",
        "hidden",
        "comm_config",
        "max_mb_override",
        "expected_max_bytes",
        "expected_codec",
    ),
    [
        # Decode: tight sizing, lossless BF16 leg.
        (1024, 5120, _DMA_AR, 0, 16 << 20, "bf16"),
        # Prefill sizing with the INT8 all-gather leg of lossy all-reduces.
        (16384, 5120, _LOSSY_DMA_AR, 0, 256 << 20, "i8"),
        # Explicit VLLM_PCIE_DMA_MAX_MB override.
        (1024, 5120, _DMA_AR, 32, 32 << 20, "bf16"),
        # Without model or scheduler limits the ring falls back to 256 MiB.
        (None, None, _DMA_AR, 0, 256 << 20, "bf16"),
        # Lossy all-reduces alone do not build a ring.
        (1024, 5120, CommConfig(lossy_all_reduce=True), 0, None, ""),
    ],
)
def test_cuda_communicator_pcie_dma_all_reduce_sizing_and_codec(
    monkeypatch: pytest.MonkeyPatch,
    tokens: int | None,
    hidden: int | None,
    comm_config: CommConfig,
    max_mb_override: int,
    expected_max_bytes: int | None,
    expected_codec: str,
) -> None:
    monkeypatch.setenv("VLLM_PCIE_DMA_MAX_MB", str(max_mb_override))
    monkeypatch.setenv("VLLM_AG_RS_PCIE_DMA_MIN_MB", "0")
    monkeypatch.setenv("VLLM_AG_PCIE_DMA_DBO_MIN_KB", "0")
    monkeypatch.setenv("VLLM_RS_PCIE_DMA_CODEC", "")
    monkeypatch.setenv("VLLM_PCIE_DMA_AR_CODEC", "")
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "0")
    monkeypatch.setattr(envs, "VLLM_ALLREDUCE_USE_SYMM_MEM", False)
    monkeypatch.setattr(envs, "VLLM_ALLREDUCE_USE_FLASHINFER", False)
    monkeypatch.setattr(envs, "VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC", False)
    monkeypatch.setattr(parallel_state, "_ENABLE_CUSTOM_ALL_REDUCE", False)
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(current_platform, "is_rocm", lambda: False)

    fake_cfg = SimpleNamespace(
        use_cumem_cudagraph_pool=False,
        comm_config=comm_config,
        model_config=(
            None if hidden is None else SimpleNamespace(get_hidden_size=lambda: hidden)
        ),
        scheduler_config=(
            None if tokens is None else SimpleNamespace(max_num_batched_tokens=tokens)
        ),
    )
    monkeypatch.setattr(
        cuda_communicator, "get_current_vllm_config_or_none", lambda: fake_cfg
    )

    def _fake_base_init(
        self, cpu_group, device, device_group, unique_name, *args, **kwargs
    ):
        self.cpu_group = cpu_group
        self.device_group = device_group
        self.device = device
        self.unique_name = unique_name
        self.ranks = [0, 1, 2, 3, 4, 5, 6, 7]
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
    ring_ctor = Mock(
        return_value=Mock(
            disabled=False,
            all_reduce_min_bytes=PCIE_DMA_ALL_REDUCE_MIN_BYTES,
            sharded_min_bytes=0,
            ar_codec=expected_codec,
        )
    )
    monkeypatch.setattr(pcie_dma_ring, "PcieDmaRing", ring_ctor)

    comm = cuda_communicator.CudaCommunicator(
        cpu_group=object(),
        device=torch.device("cuda:0"),
        device_group=object(),
        unique_name="tp:0",
    )
    if expected_max_bytes is None:
        ring_ctor.assert_not_called()
        return
    ring_ctor.assert_called_once()
    kwargs = ring_ctor.call_args.kwargs
    assert kwargs["all_reduce_min_bytes"] == PCIE_DMA_ALL_REDUCE_MIN_BYTES
    assert kwargs["max_bytes"] == expected_max_bytes
    assert kwargs["ar_codec"] == expected_codec
    names = [backend.name for backend in comm.collectives.candidates]
    lossy = expected_codec != "bf16"
    assert ("pcie_dma_i8" if lossy else "pcie_dma") in names


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, ""),
        ("", ""),
        ("bf16", "bf16"),
        ("i8", "i8"),
        ("i8_ring", "i8_ring"),
        ("I8_RING", "I8_RING"),
        ("i8_a2a", "i8_a2a"),
        ("i8h", "i8h"),
        ("i8h_ring", "i8h_ring"),
        ("I8H_RING", "I8H_RING"),
        ("i8h_a2a", "i8h_a2a"),
        ("mx", "mx"),
        ("mx_ring", "mx_ring"),
        ("MX_RING", "MX_RING"),
        ("mx_a2a", "mx_a2a"),
    ],
)
def test_pcie_dma_ar_codec_env_valid_values(
    monkeypatch: pytest.MonkeyPatch, raw: str | None, expected: str
) -> None:
    if raw is None:
        monkeypatch.delenv("VLLM_PCIE_DMA_AR_CODEC", raising=False)
    else:
        monkeypatch.setenv("VLLM_PCIE_DMA_AR_CODEC", raw)
    actual = envs.VLLM_PCIE_DMA_AR_CODEC
    assert actual == expected


def test_pcie_dma_ar_codec_env_rejects_invalid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_PCIE_DMA_AR_CODEC", "invalid_ar_codec")
    with pytest.raises(ValueError, match="VLLM_PCIE_DMA_AR_CODEC"):
        _ = envs.VLLM_PCIE_DMA_AR_CODEC


@pytest.mark.parametrize(
    ("lossy", "min_bytes", "override", "expected"),
    [
        (True, PCIE_DMA_ALL_REDUCE_MIN_BYTES, "", "i8"),
        (True, PCIE_DMA_ALL_REDUCE_MIN_BYTES, "i8", "i8"),
        (True, PCIE_DMA_ALL_REDUCE_MIN_BYTES, "i8_ring", "i8_ring"),
        (True, PCIE_DMA_ALL_REDUCE_MIN_BYTES, "I8_RING", "i8_ring"),
        (True, PCIE_DMA_ALL_REDUCE_MIN_BYTES, "i8_a2a", "i8_a2a"),
        (True, PCIE_DMA_ALL_REDUCE_MIN_BYTES, "i8h", "i8h"),
        (True, PCIE_DMA_ALL_REDUCE_MIN_BYTES, "i8h_ring", "i8h_ring"),
        (True, PCIE_DMA_ALL_REDUCE_MIN_BYTES, "I8H_RING", "i8h_ring"),
        (True, PCIE_DMA_ALL_REDUCE_MIN_BYTES, "i8h_a2a", "i8h_a2a"),
        (True, PCIE_DMA_ALL_REDUCE_MIN_BYTES, "mx", "mx"),
        (True, PCIE_DMA_ALL_REDUCE_MIN_BYTES, "mx_ring", "mx_ring"),
        (True, PCIE_DMA_ALL_REDUCE_MIN_BYTES, "MX_RING", "mx_ring"),
        (True, PCIE_DMA_ALL_REDUCE_MIN_BYTES, "mx_a2a", "mx_a2a"),
        (True, PCIE_DMA_ALL_REDUCE_MIN_BYTES, "bf16", "bf16"),
        (False, PCIE_DMA_ALL_REDUCE_MIN_BYTES, "", "bf16"),
        (False, PCIE_DMA_ALL_REDUCE_MIN_BYTES, "bf16", "bf16"),
        # Lossless contract: lossy overrides are ignored when lossy_all_reduce=False.
        (False, PCIE_DMA_ALL_REDUCE_MIN_BYTES, "i8", "bf16"),
        (False, PCIE_DMA_ALL_REDUCE_MIN_BYTES, "i8_ring", "bf16"),
        (False, PCIE_DMA_ALL_REDUCE_MIN_BYTES, "i8_a2a", "bf16"),
        (False, PCIE_DMA_ALL_REDUCE_MIN_BYTES, "i8h", "bf16"),
        (False, PCIE_DMA_ALL_REDUCE_MIN_BYTES, "i8h_ring", "bf16"),
        (False, PCIE_DMA_ALL_REDUCE_MIN_BYTES, "i8h_a2a", "bf16"),
        (False, PCIE_DMA_ALL_REDUCE_MIN_BYTES, "mx", "bf16"),
        (False, PCIE_DMA_ALL_REDUCE_MIN_BYTES, "mx_ring", "bf16"),
        (False, PCIE_DMA_ALL_REDUCE_MIN_BYTES, "mx_a2a", "bf16"),
        (True, 0, "mx_ring", "bf16"),
        (True, 0, "i8h_ring", "bf16"),
    ],
)
def test_resolve_pcie_dma_ar_codec_and_lossless_guard(
    lossy: bool, min_bytes: int, override: str, expected: str
) -> None:
    assert (
        pcie_dma_ring.resolve_pcie_dma_ar_codec(
            lossy_all_reduce=lossy,
            all_reduce_min_bytes=min_bytes,
            codec_override=override,
        )
        == expected
    )


def test_resolve_pcie_dma_ar_codec_rejects_invalid() -> None:
    with pytest.raises(ValueError, match="Unsupported PCIe DMA all-reduce codec"):
        pcie_dma_ring.resolve_pcie_dma_ar_codec(
            lossy_all_reduce=True,
            all_reduce_min_bytes=PCIE_DMA_ALL_REDUCE_MIN_BYTES,
            codec_override="fp8_ring",
        )


@pytest.mark.parametrize(
    ("comm_config", "env_codec", "expected_codec", "expected_backend_name"),
    [
        (_LOSSY_DMA_AR, "", "i8", "pcie_dma_i8"),
        (_LOSSY_DMA_AR, "i8", "i8", "pcie_dma_i8"),
        (_LOSSY_DMA_AR, "i8_ring", "i8_ring", "pcie_dma_i8_ring"),
        (_LOSSY_DMA_AR, "I8_RING", "i8_ring", "pcie_dma_i8_ring"),
        (_LOSSY_DMA_AR, "i8_a2a", "i8_a2a", "pcie_dma_i8_a2a"),
        (_LOSSY_DMA_AR, "i8h", "i8h", "pcie_dma_i8h"),
        (_LOSSY_DMA_AR, "i8h_ring", "i8h_ring", "pcie_dma_i8h_ring"),
        (_LOSSY_DMA_AR, "I8H_RING", "i8h_ring", "pcie_dma_i8h_ring"),
        (_LOSSY_DMA_AR, "i8h_a2a", "i8h_a2a", "pcie_dma_i8h_a2a"),
        (_LOSSY_DMA_AR, "mx", "mx", "pcie_dma_mx"),
        (_LOSSY_DMA_AR, "mx_ring", "mx_ring", "pcie_dma_mx_ring"),
        (_LOSSY_DMA_AR, "mx_a2a", "mx_a2a", "pcie_dma_mx_a2a"),
        (_LOSSY_DMA_AR, "bf16", "bf16", "pcie_dma"),
        # Lossless contract: lossy codecs must not leak when lossy_all_reduce=False.
        (_DMA_AR, "i8_ring", "bf16", "pcie_dma"),
        (_DMA_AR, "i8h_ring", "bf16", "pcie_dma"),
        (_DMA_AR, "mx_ring", "bf16", "pcie_dma"),
        (_DMA_AR, "i8", "bf16", "pcie_dma"),
    ],
)
def test_cuda_communicator_forwards_ar_codec_override_to_pcie_dma_ring(
    monkeypatch: pytest.MonkeyPatch,
    comm_config: CommConfig,
    env_codec: str,
    expected_codec: str,
    expected_backend_name: str,
) -> None:
    monkeypatch.setenv("VLLM_PCIE_DMA_MAX_MB", "16")
    monkeypatch.setenv("VLLM_AG_RS_PCIE_DMA_MIN_MB", "0")
    monkeypatch.setenv("VLLM_AG_PCIE_DMA_DBO_MIN_KB", "0")
    monkeypatch.setenv("VLLM_RS_PCIE_DMA_CODEC", "")
    monkeypatch.setenv("VLLM_PCIE_DMA_AR_CODEC", env_codec)
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "0")
    monkeypatch.setattr(envs, "VLLM_ALLREDUCE_USE_SYMM_MEM", False)
    monkeypatch.setattr(envs, "VLLM_ALLREDUCE_USE_FLASHINFER", False)
    monkeypatch.setattr(envs, "VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC", False)
    monkeypatch.setattr(parallel_state, "_ENABLE_CUSTOM_ALL_REDUCE", False)
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(current_platform, "is_rocm", lambda: False)

    fake_cfg = SimpleNamespace(
        use_cumem_cudagraph_pool=False,
        comm_config=comm_config,
        model_config=SimpleNamespace(get_hidden_size=lambda: 5120),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=1024),
    )
    monkeypatch.setattr(
        cuda_communicator, "get_current_vllm_config_or_none", lambda: fake_cfg
    )

    def _fake_base_init(
        self, cpu_group, device, device_group, unique_name, *args, **kwargs
    ):
        self.cpu_group = cpu_group
        self.device_group = device_group
        self.device = device
        self.unique_name = unique_name
        self.ranks = [0, 1, 2, 3, 4, 5, 6, 7]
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
    ring_ctor = Mock(
        side_effect=lambda **kw: Mock(
            disabled=False,
            all_reduce_min_bytes=kw["all_reduce_min_bytes"],
            sharded_min_bytes=kw["sharded_min_bytes"],
            ar_codec=kw["ar_codec"],
        )
    )
    monkeypatch.setattr(pcie_dma_ring, "PcieDmaRing", ring_ctor)

    comm = cuda_communicator.CudaCommunicator(
        cpu_group=object(),
        device=torch.device("cuda:0"),
        device_group=object(),
        unique_name="tp:0",
    )
    ring_ctor.assert_called_once()
    assert ring_ctor.call_args.kwargs["ar_codec"] == expected_codec
    names = [backend.name for backend in comm.collectives.candidates]
    assert expected_backend_name in names


def test_ring_all_reduce_calibration_separates_i8_and_i8_ring_cache_keys(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """`PcieDmaRing.calibrate()` and `dispatch_signature()` isolate `i8` vs
    `i8_ring` so switching `VLLM_PCIE_DMA_AR_CODEC=i8_ring` never reuses stale
    `i8` curves."""
    ws = 8
    cache = tmp_path / "pcie_dma_ring_codecs.json"
    pynccl = Mock(disabled=False)
    pynccl.all_reduce.side_effect = lambda inp, out: None

    sigs: dict[str, str] = {}
    codec_timings = (
        ("i8", 350.0),
        ("i8_ring", 120.0),
        ("mx_ring", 130.0),
        ("i8h", 310.0),
        ("i8h_ring", 115.0),
        ("i8h_a2a", 125.0),
    )
    for codec, dma_us in codec_timings:
        ring, _ = _fake_dma_ring(
            ws, sharded_min_bytes=0, all_reduce_min_bytes=512 << 10
        )
        ring.ar_codec = codec
        ring.max_numel = (16 << 20) // 2
        ring.alignment = ws * 128

        latency_us: dict[str, float] = {}

        def _ring_ar(
            inp: torch.Tensor,
            *,
            out: torch.Tensor | None = None,
            use_eager_replay: bool = True,
            _dma_us: float = dma_us,
            _lat: dict[str, float] = latency_us,
        ) -> torch.Tensor:
            _lat["last"] = _dma_us
            return inp if out is None else out

        ring.all_reduce = _ring_ar  # type: ignore[method-assign]

        def _nccl_ar(inp, out, _lat=latency_us) -> None:
            _lat["last"] = 200.0

        pynccl.all_reduce.side_effect = _nccl_ar

        def _fake_cg(fn, dev, *, capture_stream=None, _lat=latency_us):
            fn()
            return _lat["last"]

        monkeypatch.setattr(pcie_dma_ring, "time_cuda_op_cudagraph", _fake_cg)
        ring.calibrate(pynccl, None, 0, cache, row_numel=5120, max_rows=1024)
        sigs[codec] = ring.dispatch_signature()
        expected_winner = "dma_ring" if dma_us < 200.0 else "nccl"
        assert all(c == expected_winner for c in ring.curves["all_reduce"].choices)

    expected_codecs = {c for c, _ in codec_timings}
    assert len(set(sigs.values())) == len(expected_codecs)
    for codec in expected_codecs:
        assert f":{codec}:" in sigs[codec]
    raw = json.loads(cache.read_text(encoding="utf-8"))
    assert len(raw) == len(expected_codecs)
    assert {entry["key"]["ar_codec"] for entry in raw.values()} == expected_codecs


def test_ring_calibration_and_signature_invalidate_on_b12x_transport_modes(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """Changing FlashInfer B12X transport knobs (`B12X_PCIE_DMA_STREAM_MEMOPS`,
    `B12X_PCIE_DMA_PIECES`, `B12X_PCIE_DMA_TOPOLOGY`,
    `B12X_PCIE_DMA_HIER_MAX_WIRE_MB`) changes `dispatch_signature()` and misses
    stale AR & sharded calibration cache entries."""
    ws = 8
    cache = tmp_path / "pcie_dma_ring_transport.json"
    pynccl = Mock(disabled=False)
    pynccl.all_reduce.side_effect = lambda inp, out: None
    pynccl.all_gather.side_effect = lambda out, inp: None
    pynccl.reduce_scatter.side_effect = lambda out, inp: None

    # Clean baseline env vars.
    for var in (
        "B12X_PCIE_DMA_STREAM_MEMOPS",
        "B12X_PCIE_DMA_STREAM_MEMOPS_FLUSH",
        "B12X_PCIE_DMA_PIECES",
        "B12X_PCIE_DMA_TOPOLOGY",
        "B12X_PCIE_DMA_HIER_MAX_WIRE_MB",
    ):
        monkeypatch.delenv(var, raising=False)

    timed_calls = 0

    def _run_cal(
        *,
        ar_codec: str = "mx_ring",
        runtime: Any = None,
        sharded_min_bytes: int = 2 << 20,
        all_reduce_min_bytes: int = 512 << 10,
    ) -> PcieDmaRing:
        ring, _ = _fake_dma_ring(
            ws,
            sharded_min_bytes=sharded_min_bytes,
            all_reduce_min_bytes=all_reduce_min_bytes,
        )
        ring.ar_codec = ar_codec if all_reduce_min_bytes > 0 else ""
        ring.max_numel = (16 << 20) // 2
        ring.alignment = ws * 128
        ring.runtime = runtime
        ring.all_reduce = lambda inp, *, out=None, use_eager_replay=True: (  # type: ignore[method-assign]
            inp if out is None else out
        )
        ring.all_gather = lambda inp, out=None: (  # type: ignore[method-assign]
            inp if out is None else out
        )
        ring.reduce_scatter = lambda inp, out=None: (  # type: ignore[method-assign]
            inp if out is None else out
        )

        def _timer(fn, _dev, *, capture_stream=None):
            nonlocal timed_calls
            timed_calls += 1
            fn()
            return 100.0

        monkeypatch.setattr(pcie_dma_ring, "time_cuda_op_cudagraph", _timer)
        ring.calibrate(
            pynccl, None, 0, cache, row_numel=5120, max_rows=1024, timer=_timer
        )
        return ring

    # 1. Baseline (memops=off, pieces=0) -> populates 3 entries (ag, rs, ar).
    r0 = _run_cal()
    sig0 = r0.dispatch_signature()
    assert timed_calls > 0
    raw0 = json.loads(cache.read_text(encoding="utf-8"))
    assert len(raw0) == 3
    for entry in raw0.values():
        assert entry["key"]["stream_memops_mode"] == "off"
        assert entry["key"]["pieces"] == 0

    # 2. Equivalent env alias ("0" / "false") hits cache with zero new timings.
    before = timed_calls
    monkeypatch.setenv("B12X_PCIE_DMA_STREAM_MEMOPS", "false")
    r0_alias = _run_cal()
    assert timed_calls == before
    assert r0_alias.dispatch_signature() == sig0

    # 3. Enabling B12X_PCIE_DMA_STREAM_MEMOPS=1 ("full") misses cache & changes sig.
    monkeypatch.setenv("B12X_PCIE_DMA_STREAM_MEMOPS", "1")
    r_full = _run_cal()
    sig_full = r_full.dispatch_signature()
    assert timed_calls > before
    assert sig_full != sig0
    assert ":full:0" in sig_full
    raw1 = json.loads(cache.read_text(encoding="utf-8"))
    assert len(raw1) == 6
    assert {e["key"]["stream_memops_mode"] for e in raw1.values()} == {"off", "full"}

    # Equivalent alias ("full") hits the "full" cache entry cleanly.
    before = timed_calls
    monkeypatch.setenv("B12X_PCIE_DMA_STREAM_MEMOPS", "full")
    r_full_alias = _run_cal()
    assert timed_calls == before
    assert r_full_alias.dispatch_signature() == sig_full

    # 4. Changing B12X_PCIE_DMA_PIECES=4 misses cache & changes signature.
    monkeypatch.setenv("B12X_PCIE_DMA_PIECES", "4")
    r_p4 = _run_cal()
    sig_p4 = r_p4.dispatch_signature()
    assert timed_calls > before
    assert sig_p4 != sig_full
    assert ":full:4" in sig_p4
    raw2 = json.loads(cache.read_text(encoding="utf-8"))
    assert len(raw2) == 9

    # 5. Effective runtime attributes override env vars (e.g. probe fell back to "off").
    rt_fallback = SimpleNamespace(
        topology_mode="hierarchical",
        _hier_auto_max_wire_bytes=6 << 20,
        stream_memops_mode="off",
        _stream_memops_flush=False,
        _pieces_override=2,
    )
    r_rt = _run_cal(runtime=rt_fallback)
    sig_rt = r_rt.dispatch_signature()
    assert ":hierarchical:6291456:off:2" in sig_rt
    assert sig_rt != sig_p4

    # 6. Sharded-only ring (all_reduce_min_bytes=0) also tracks memops & pieces.
    monkeypatch.setenv("B12X_PCIE_DMA_STREAM_MEMOPS", "0")
    monkeypatch.setenv("B12X_PCIE_DMA_PIECES", "1")
    sig_s0 = _run_cal(all_reduce_min_bytes=0).dispatch_signature()
    monkeypatch.setenv("B12X_PCIE_DMA_STREAM_MEMOPS", "write")
    monkeypatch.setenv("B12X_PCIE_DMA_PIECES", "4")
    sig_s1 = _run_cal(all_reduce_min_bytes=0).dispatch_signature()
    assert sig_s0 != sig_s1
    assert ":write:4" in sig_s1


def test_cuda_communicator_all_reduce_dispatch_order_ipc_dma_pynccl(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`all_reduce` routes FLASHINFER_PCIE_IPC -> PcieDmaRing -> PYNCCL."""
    monkeypatch.setattr(current_platform, "is_rocm", lambda: False)
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", False)
    monkeypatch.setattr("vllm.v1.worker.ubatching.dbo_enabled", lambda *_a: False)
    monkeypatch.setattr(
        cuda_communicator, "should_nccl_symm_mem_allreduce", lambda *_: False
    )

    ws = 8
    ring, _ = _fake_dma_ring(
        ws, sharded_min_bytes=0, all_reduce_min_bytes=1024 * 2 * 64
    )
    ring.alignment = ws * 8
    ring.ar_codec = "bf16"
    dma_ar_calls: list[torch.Tensor] = []

    def _ring_ar(inp: torch.Tensor, *, out=None, use_eager_replay: bool = True):
        dma_ar_calls.append(inp)
        return inp + 1

    ring.all_reduce = _ring_ar  # type: ignore[method-assign]

    ipc_ar = Mock()
    ipc_ar.should_use.side_effect = lambda inp, **_kw: inp.shape[0] <= 32
    ipc_ar.all_reduce.side_effect = lambda inp: inp + 2

    comm = _fake_cuda_comm(
        ws,
        pcie_dma_ring=ring,
        _owns_pcie_dma_ring=True,
        fi_pcie_ipc_ar_comm=ipc_ar,
    )
    _as_mock(comm.pynccl_comm).all_reduce.side_effect = lambda inp: inp + 3

    # 1. Small tensor within IPC envelope -> FLASHINFER_PCIE_IPC
    small = torch.zeros((32, 1024), dtype=torch.bfloat16)
    torch.testing.assert_close(comm.all_reduce(small), small + 2)
    assert ipc_ar.all_reduce.call_count == 1
    assert not dma_ar_calls
    _as_mock(comm.pynccl_comm).all_reduce.assert_not_called()

    # 2. Larger tensor outside IPC envelope & >= DMA min_bytes -> PcieDmaRing
    medium = torch.zeros((64, 1024), dtype=torch.bfloat16)
    torch.testing.assert_close(comm.all_reduce(medium), medium + 1)
    assert len(dma_ar_calls) == 1
    _as_mock(comm.pynccl_comm).all_reduce.assert_not_called()

    # 3. Outside IPC and below DMA min_bytes -> PYNCCL
    gap = torch.zeros((48, 1024), dtype=torch.bfloat16)
    torch.testing.assert_close(comm.all_reduce(gap), gap + 3)
    assert len(dma_ar_calls) == 1
    assert _as_mock(comm.pynccl_comm).all_reduce.call_count == 1


def test_ring_all_reduce_calibration_prevents_slow_dma_stealing_medium_sizes(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """`PcieDmaRing.calibrate()` calibrates `all_reduce` even when
    `sharded_min_bytes == 0`, persists the curve, keeps NCCL on sizes where
    DMA is slower (e.g. 320-row Draft AR and 1024-tok prefill), routes large
    DMA-winning sizes to DMA, and still enables DMA under DBO."""
    monkeypatch.setattr(current_platform, "is_rocm", lambda: False)
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", False)
    monkeypatch.setattr(
        cuda_communicator, "should_nccl_symm_mem_allreduce", lambda *_: False
    )

    ws = 8
    hidden = 5120
    dma_min = int(round(0.5 * (1 << 20)))
    ring, _ = _fake_dma_ring(ws, sharded_min_bytes=0, all_reduce_min_bytes=dma_min)
    ring.ar_codec = "i8"
    ring.max_numel = (16 << 20) // 2
    ring.alignment = ws * 128

    latency_us: dict[str, float] = {}
    dma_ar_calls: list[int] = []

    def _ring_ar(inp: torch.Tensor, *, out=None, use_eager_replay: bool = True):
        # Slow below 6 MiB (e.g. 3.125 MiB Draft AR -> 374 us vs NCCL 198 us),
        # faster at >= 6 MiB (e.g. 10 MiB -> 240 us vs NCCL 320 us).
        dma_ar_calls.append(inp.shape[0])
        latency_us["last"] = 374.0 if inp.nbytes < (6 << 20) else 240.0
        return inp + 1 if out is None else out

    def _nccl_ar(inp: torch.Tensor, out: torch.Tensor | None = None):
        latency_us["last"] = 198.0 if inp.nbytes < (6 << 20) else 320.0
        return inp + 3 if out is None else out

    ring.all_reduce = _ring_ar  # type: ignore[method-assign]
    pynccl = Mock(disabled=False)
    pynccl.all_reduce.side_effect = _nccl_ar

    timed = 0

    def timer(fn, _dev):
        nonlocal timed
        fn()
        timed += 1
        return latency_us["last"]

    cache = tmp_path / "pcie_dma_ring_ar.json"
    ring.calibrate(pynccl, None, 0, cache, row_numel=hidden, max_rows=1024, timer=timer)
    assert "all_reduce" in ring.curves
    assert "all_gather" not in ring.curves and "reduce_scatter" not in ring.curves
    curve = ring.curves["all_reduce"]
    # Peak 1024 rows (10 MiB) is probed directly.
    assert curve.points[-1] == 1024 * hidden * 2
    assert curve.lookup(320 * hidden * 2) == "nccl"
    assert curve.lookup(1024 * hidden * 2) == "dma_ring"

    # Second calibration hits disk cache with zero timer invocations.
    timed_before = timed
    again, _ = _fake_dma_ring(ws, sharded_min_bytes=0, all_reduce_min_bytes=dma_min)
    again.ar_codec = "i8"
    again.max_numel = ring.max_numel
    again.alignment = ring.alignment
    again.calibrate(
        pynccl, None, 0, cache, row_numel=hidden, max_rows=1024, timer=timer
    )
    assert timed == timed_before
    assert again.curves == ring.curves
    assert again.dispatch_signature() == ring.dispatch_signature()

    # Runtime 3-way dispatch: IPC (<= 288) -> calibrated DMA (>= 6 MiB) -> NCCL.
    dma_ar_calls.clear()
    pynccl.all_reduce.reset_mock()
    ipc_ar = Mock()
    ipc_ar.should_use.side_effect = lambda inp, **_kw: inp.shape[0] <= 288
    ipc_ar.all_reduce.side_effect = lambda inp: inp + 2

    comm = _fake_cuda_comm(
        ws,
        pynccl_comm=pynccl,
        pcie_dma_ring=ring,
        _owns_pcie_dma_ring=True,
        fi_pcie_ipc_ar_comm=ipc_ar,
    )

    monkeypatch.setattr("vllm.v1.worker.ubatching.dbo_enabled", lambda *_a: False)
    # 1. Small/target decode (192 rows) -> IPC.
    t_192 = torch.zeros((192, hidden), dtype=torch.bfloat16)
    torch.testing.assert_close(comm.all_reduce(t_192), t_192 + 2)
    assert ipc_ar.all_reduce.call_count == 1
    assert not dma_ar_calls
    pynccl.all_reduce.assert_not_called()

    # 2. Medium Draft AR (320 rows = 3.125 MiB): outside IPC and DMA curve says
    #    nccl -> MUST route to NCCL, never slow DMA!
    t_320 = torch.zeros((320, hidden), dtype=torch.bfloat16)
    torch.testing.assert_close(comm.all_reduce(t_320), t_320 + 3)
    assert not dma_ar_calls
    assert pynccl.all_reduce.call_count == 1

    # 3. Large (1024 rows = 10 MiB): DMA curve beats NCCL -> PcieDmaRing!
    t_1024 = torch.zeros((1024, hidden), dtype=torch.bfloat16)
    torch.testing.assert_close(comm.all_reduce(t_1024), t_1024 + 1)
    assert dma_ar_calls == [1024]
    assert pynccl.all_reduce.call_count == 1

    # 4. Under DBO compute contention, medium 320-row AR bypasses idle curve
    #    and uses copy-engine DMA to avoid stealing SMs.
    monkeypatch.setattr("vllm.v1.worker.ubatching.dbo_enabled", lambda *_a: True)
    torch.testing.assert_close(comm.all_reduce(t_320), t_320 + 1)
    assert dma_ar_calls == [1024, 320]


def test_ring_all_reduce_calibration_uses_cudagraph_timer_and_alignment(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """`PcieDmaRing.calibrate()` uses `time_cuda_op_cudagraph` for AR by
    default (isolated with `timing_mode='cudagraph'`), and
    `all_reduce_calibration_points` enforces `alignment` for non-multiple widths."""
    ws = 8
    ring, _ = _fake_dma_ring(ws, sharded_min_bytes=0, all_reduce_min_bytes=512 << 10)
    ring.ar_codec = "i8"
    ring.max_numel = (16 << 20) // 2
    ring.alignment = ws * 128  # 1024 elems

    # row_numel=2560 is not divisible by 1024 (gcd=512 -> row_align=2).
    pts = ring.all_reduce_calibration_points(row_numel=2560, max_rows=512)
    assert pts
    assert pts[0] >= 512 << 10
    assert pts[-1] == 512 * 2560 * 2
    for nbytes in pts:
        numel = nbytes // 2
        assert numel % 2560 == 0
        assert numel % ring.alignment == 0

    latency_us: dict[str, float] = {}

    def _slow_ring_ar(
        inp: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
        use_eager_replay: bool = True,
    ) -> torch.Tensor:
        latency_us["last"] = 350.0
        return inp if out is None else out

    ring.all_reduce = _slow_ring_ar  # type: ignore[method-assign]
    pynccl = Mock(disabled=False)
    pynccl.all_reduce.side_effect = lambda inp, out: latency_us.__setitem__(
        "last", 190.0
    )

    cg_calls = 0

    def _fail_eager(fn, dev):
        raise AssertionError("AR calibration must not call eager time_cuda_op")

    def _fake_cg(fn, dev, *, capture_stream=None):
        nonlocal cg_calls
        cg_calls += 1
        fn()
        return latency_us["last"]

    monkeypatch.setattr(pcie_dma_ring, "time_cuda_op", _fail_eager)
    monkeypatch.setattr(pcie_dma_ring, "time_cuda_op_cudagraph", _fake_cg)

    cache = tmp_path / "pcie_dma_ring_cg.json"
    ring.calibrate(pynccl, None, 0, cache, row_numel=5120, max_rows=1024)
    assert cg_calls == 2 * len(ring.all_reduce_calibration_points(5120, 1024))
    assert all(c == "nccl" for c in ring.curves["all_reduce"].choices)

    raw = json.loads(cache.read_text(encoding="utf-8"))
    assert len(raw) == 1
    entry = next(iter(raw.values()))
    assert entry["key"]["op_kind"] == "dma_ring_all_reduce"
    assert entry["key"]["timing_mode"] == "cudagraph"
    assert entry["key"]["ar_codec"] == "i8"


def test_ring_calibration_reprobes_isolated_outlier_and_keys_sharded_topology(
    tmp_path,
) -> None:
    """Transient single-point calibration spikes heal via lockstep confirmation
    rounds, genuine interior dips stay preserved, and sharded cache keys include
    `topology_mode` and `hier_auto_max_wire_bytes`."""
    ws = 8
    hidden = 5120
    ring, _ = _fake_dma_ring(ws, sharded_min_bytes=2 << 20)
    ring.runtime = SimpleNamespace(
        topology_mode="hierarchical", _hier_auto_max_wire_bytes=6 << 20
    )

    pts = ring.calibration_points(hidden, 8192)
    assert len(pts) >= 5
    spike_pt = pts[-2]
    dip_pt = pts[1]
    seen_counts: dict[tuple[str, int], int] = {}
    latency_us: dict[str, float] = {}

    def _make_ring_op(op_name: str):
        def _run(inp: torch.Tensor, out: torch.Tensor | None = None):
            assert out is not None
            nbytes = max(inp.numel(), out.numel()) * 2
            k = (op_name, nbytes)
            seen_counts[k] = seen_counts.get(k, 0) + 1
            if op_name == "all_gather" and nbytes == spike_pt and seen_counts[k] == 1:
                # One-off startup jitter spike on pass 1 only.
                latency_us["last"] = 2500.0
            elif op_name == "all_gather" and nbytes == dip_pt:
                # Genuine physical dip: stays slower across all confirmation rounds.
                latency_us["last"] = 900.0
            else:
                latency_us["last"] = 100.0
            return out

        return _run

    def _nccl_op(out: torch.Tensor, inp: torch.Tensor) -> None:
        latency_us["last"] = 500.0

    ring.all_gather = _make_ring_op("all_gather")  # type: ignore[method-assign]
    ring.reduce_scatter = _make_ring_op("reduce_scatter")  # type: ignore[method-assign]
    pynccl = Mock(disabled=False)
    pynccl.all_gather.side_effect = _nccl_op
    pynccl.reduce_scatter.side_effect = _nccl_op

    def timer(fn, _dev):
        fn()
        return latency_us["last"]

    cache = tmp_path / "pcie_dma_ring_sharded.json"
    ring.calibrate(pynccl, None, 0, cache, row_numel=hidden, max_rows=8192, timer=timer)

    ag_curve = ring.curves["all_gather"]
    # Transient outlier at spike_pt was re-probed (3 total trials) and healed!
    assert seen_counts[("all_gather", spike_pt)] == 3
    assert ag_curve.lookup(spike_pt) == "dma_ring"
    # Genuine dip at dip_pt was re-probed (3 total trials) and stayed nccl!
    assert seen_counts[("all_gather", dip_pt)] == 3
    assert ag_curve.lookup(dip_pt) == "nccl"
    # Monotonic reduce_scatter curve took zero extra confirmation probes.
    assert all(seen_counts[("reduce_scatter", p)] == 1 for p in pts)

    raw = json.loads(cache.read_text(encoding="utf-8"))
    assert len(raw) == 2
    for entry in raw.values():
        assert entry["key"]["topology_mode"] == "hierarchical"
        assert entry["key"]["hier_auto_max_wire_bytes"] == 6 << 20

    # Changing hier_auto_max_wire_bytes misses the old cache and re-calibrates.
    ring2, _ = _fake_dma_ring(ws, sharded_min_bytes=2 << 20)
    ring2.runtime = SimpleNamespace(
        topology_mode="hierarchical", _hier_auto_max_wire_bytes=12 << 20
    )
    ring2.all_gather = _make_ring_op("all_gather")  # type: ignore[method-assign]
    ring2.reduce_scatter = _make_ring_op("reduce_scatter")  # type: ignore[method-assign]
    ring2.calibrate(
        pynccl, None, 0, cache, row_numel=hidden, max_rows=8192, timer=timer
    )
    raw_after = json.loads(cache.read_text(encoding="utf-8"))
    assert len(raw_after) == 4


def test_dma_alignment_and_dtype_guards_reject_unaligned_and_complex_tensors():
    ws = 4
    ring, dma_calls = _fake_dma_ring(ws, sharded_min_bytes=4096)
    comm = _fake_cuda_comm(ws, pcie_dma_ring=ring, _owns_pcie_dma_ring=True)

    # 2-, 4-, and 8-byte storage offsets pass old `% 2` checks but violate the
    # 16-byte DMA alignment requirement; complex dtypes are rejected outright.
    u8_base = torch.zeros(4096 + 16, dtype=torch.uint8)
    fp8_base = torch.zeros(4096 + 16, dtype=torch.uint8).view(torch.float8_e4m3fn)
    e8m0_base = torch.zeros(4096 + 16, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    bf16_base = torch.zeros(2048 + 8, dtype=torch.bfloat16)
    bad_inputs = [
        u8_base[2 : 2 + 4096].view(32, 128),
        u8_base[8 : 8 + 4096].view(32, 128),
        fp8_base[4 : 4 + 4096].view(32, 128),
        e8m0_base[2 : 2 + 4096].view(32, 128),
        bf16_base[1 : 1 + 2048].view(32, 64),  # 2-byte offset
        torch.zeros((32, 32), dtype=torch.complex64),
    ]
    for bad in bad_inputs:
        assert not comm.pcie.can_dma_gather(bad, TransportContext.SM_FREE)
        assert comm.pcie.dma_gather(bad, TransportContext.SM_FREE) is None
    assert len(dma_calls) == 0

    # Unaligned output buffer skips DMA gather cleanly and falls back to PyNccl.
    aligned_in = torch.randint(0, 255, (32, 128), dtype=torch.uint8)
    unaligned_out = torch.zeros(4096 * ws + 16, dtype=torch.uint8)[
        4 : 4 + 4096 * ws
    ].view(32 * ws, 128)
    assert (
        comm.pcie.dma_gather(aligned_in, TransportContext.SM_FREE, out=unaligned_out)
        is None
    )
    assert len(dma_calls) == 0

    # reduce_scatter rejects dim-0 not divisible by world_size and unaligned inputs.
    rs_bad_shape = torch.zeros((33, 128), dtype=torch.bfloat16)
    rs_unaligned = torch.zeros(4096 + 8, dtype=torch.bfloat16)[2 : 2 + 4096].view(
        64, 64
    )
    assert comm.pcie.dma_scatter(rs_bad_shape, TransportContext.SM_FREE) is None
    assert comm.pcie.dma_scatter(rs_unaligned, TransportContext.SM_FREE) is None
    assert not ring.should_use(rs_unaligned)
    assert not ring.supports_sharded(rs_unaligned, rs_unaligned.numel(), min_bytes=1)


def test_dma_ring_sharded_retries_native_on_retargeted_replay_invalid_value(caplog):
    ring, _ = _fake_dma_ring(4, sharded_min_bytes=4096)
    ring.plan = object()
    ring._disable_sharded_eager_replay = False
    recorded_kwargs: list[dict[str, Any]] = []

    def flaky_op(inp: torch.Tensor, *, plan: Any, out: torch.Tensor, **kw: Any):
        recorded_kwargs.append(dict(kw))
        if kw.get("use_eager_replay", True):
            raise RuntimeError(
                "CUDA error: cudaErrorInvalidValue in "
                "cudaGraphExecMemcpyNodeSetParams1D"
            )
        out.fill_(7.0)
        return out

    ring.runtime = SimpleNamespace(all_gather=flaky_op, reduce_scatter=flaky_op)
    inp = torch.ones((32, 64), dtype=torch.bfloat16)
    out = torch.empty((128, 64), dtype=torch.bfloat16)

    with caplog.at_level("WARNING"):
        res = PcieDmaRing.all_gather(ring, inp, out=out)

    assert res is out
    assert torch.all(out == 7.0)
    assert ring._disable_sharded_eager_replay is True
    assert recorded_kwargs == [{}, {"use_eager_replay": False}]

    # Subsequent calls skip eager replay directly without hitting the error again.
    out.zero_()
    PcieDmaRing.all_gather(ring, inp, out=out)
    assert recorded_kwargs[-1] == {"use_eager_replay": False}
    assert torch.all(out == 7.0)


def test_router_falls_back_to_pynccl_on_dma_runtime_error():
    ws = 4
    ring, _ = _fake_dma_ring(ws, sharded_min_bytes=4096, all_reduce_min_bytes=4096)

    def _boom(*_args: Any, **_kwargs: Any) -> torch.Tensor:
        raise RuntimeError(
            "cudaErrorInvalidValue in cudaGraphExecMemcpyNodeSetParams1D"
        )

    ring.all_gather = _boom  # type: ignore[method-assign]
    ring.reduce_scatter = _boom  # type: ignore[method-assign]
    ring.all_reduce = _boom  # type: ignore[method-assign]
    comm = _fake_cuda_comm(ws, pcie_dma_ring=ring, _owns_pcie_dma_ring=True)

    # all_gatherv falls back to PyNccl cleanly when DMA raises RuntimeError.
    inp_u8 = torch.randint(0, 255, (32, 128), dtype=torch.uint8)
    out_u8 = comm.all_gatherv(inp_u8, dim=0, sizes=[32] * ws)
    assert _as_mock(comm.pynccl_comm).all_gather.call_count == 1
    _assert_gathered_bytes(out_u8, inp_u8, ws)

    # dma_scatter returns None (signaling PyNccl fallback).
    inp_bf16 = torch.ones((64, 64), dtype=torch.bfloat16)
    assert comm.pcie.dma_scatter(inp_bf16, TransportContext.SM_FREE) is None


@pytest.mark.parametrize("path", ["all_reduce", "reduce_scatter_all_gather"])
def test_all_reduce_falls_back_to_pynccl_on_dma_runtime_error(monkeypatch, path):
    """#370's fallback: a PCIe DMA all-reduce, or its eager RS+AG form, that
    raises leaves the call to upstream's chain, which ends in PyNccl."""
    monkeypatch.setattr(current_platform, "is_rocm", lambda: False)
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", False)
    monkeypatch.setattr("vllm.v1.worker.ubatching.dbo_enabled", lambda *_a: False)
    ws = 4
    ring, _ = _fake_dma_ring(
        ws,
        sharded_min_bytes=4096,
        all_reduce_min_bytes=4096 if path == "all_reduce" else 0,
    )
    ring.should_use_eager_replay = Mock(return_value=False)  # type: ignore[method-assign]
    failure = RuntimeError(
        "cudaErrorInvalidValue in cudaGraphExecMemcpyNodeSetParams1D"
    )
    ring_all_reduce = Mock(side_effect=failure)
    ring_reduce_scatter = Mock(side_effect=failure)
    ring.all_reduce = ring_all_reduce  # type: ignore[method-assign]
    ring.reduce_scatter = ring_reduce_scatter  # type: ignore[method-assign]
    comm = _fake_cuda_comm(ws, pcie_dma_ring=ring, _owns_pcie_dma_ring=True)
    nccl = _as_mock(comm.pynccl_comm).all_reduce
    nccl.side_effect = lambda inp: inp * ws

    inp = torch.ones((64, 64), dtype=torch.bfloat16)
    torch.testing.assert_close(comm.all_reduce(inp), inp * ws)
    if path == "all_reduce":
        # The ring is tried once; its RS+AG form never runs after a failure.
        assert ring_all_reduce.call_count == 1
        assert ring_reduce_scatter.call_count == 0
    else:
        assert ring_reduce_scatter.call_count == 1
    assert nccl.call_count == 1


@pytest.mark.parametrize("op_name", ["all_gather", "reduce_scatter"])
def test_dma_ring_sharded_capture_forks_high_priority_stream_without_record_stream(
    monkeypatch: pytest.MonkeyPatch,
    op_name: str,
) -> None:
    """Eager `_run_sharded` executes directly on the caller's stream, whereas
    CUDA-graph capture forks/joins onto `self.stream` (priority=-1) without
    eager `record_stream` pool retention."""
    from contextlib import contextmanager

    events: list[str] = []
    active_stream = ["caller"]

    class _FakeStream:
        def __init__(self, name: str) -> None:
            self.name = name

        def wait_stream(self, other: "_FakeStream") -> None:
            events.append(f"{self.name}.wait({other.name})")

    caller_stream = _FakeStream("caller")
    ring_stream = _FakeStream("ring_hp")

    @contextmanager
    def _fake_cuda_stream(s: _FakeStream):
        prev = active_stream[0]
        active_stream[0] = s.name
        events.append(f"enter:{s.name}")
        try:
            yield
        finally:
            events.append(f"exit:{s.name}")
            active_stream[0] = prev

    ring, _ = _fake_dma_ring(4, sharded_min_bytes=4096)
    ring.plan = object()
    ring.stream = ring_stream  # type: ignore[assignment]
    ring._disable_sharded_eager_replay = False

    def _op(inp: torch.Tensor, *, plan: Any, out: torch.Tensor, **kw: Any):
        del inp, plan, kw
        events.append(f"op:{op_name}@{active_stream[0]}")
        out.fill_(3.0)
        return out

    ring.runtime = SimpleNamespace(all_gather=_op, reduce_scatter=_op)

    class _NoRecordStreamTensor(torch.Tensor):
        def record_stream(self, stream: Any) -> None:  # type: ignore[override]
            raise AssertionError("record_stream must not be called in _run_sharded")

    if op_name == "all_gather":
        inp = torch.ones((16, 64), dtype=torch.bfloat16).as_subclass(
            _NoRecordStreamTensor
        )
        out = torch.empty((64, 64), dtype=torch.bfloat16).as_subclass(
            _NoRecordStreamTensor
        )
        call = PcieDmaRing.all_gather
    else:
        inp = torch.ones((64, 64), dtype=torch.bfloat16).as_subclass(
            _NoRecordStreamTensor
        )
        out = torch.empty((16, 64), dtype=torch.bfloat16).as_subclass(
            _NoRecordStreamTensor
        )
        call = PcieDmaRing.reduce_scatter

    monkeypatch.setattr(
        torch.accelerator, "current_stream", lambda _d=None: caller_stream
    )
    monkeypatch.setattr(torch.cuda, "stream", _fake_cuda_stream)

    # 1. Eager: runs directly on caller's stream (no fork/join, no record_stream).
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    call(ring, inp, out=out)
    assert events == [f"op:{op_name}@caller"]
    assert torch.all(out == 3.0)

    # 2. Capture: forks onto ring_hp, runs op, joins back, zero record_stream.
    events.clear()
    out.zero_()
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    call(ring, inp, out=out)
    assert events == [
        "ring_hp.wait(caller)",
        "enter:ring_hp",
        f"op:{op_name}@ring_hp",
        "exit:ring_hp",
        "caller.wait(ring_hp)",
    ]
    assert torch.all(out == 3.0)


# ---------------------------------------------------------------------------
# Track C: Padded non-uniform all_gatherv & reduce_scatterv over PcieDmaRing
# ---------------------------------------------------------------------------


def _make_simulated_group(
    world_size: int,
    *,
    sharded_min_bytes: int = 4096,
    max_numel: int = 16 << 20,
    rs_codec: str = "",
    curves: dict[str, StrategyCurve[str]] | None = None,
) -> tuple[
    list[cuda_communicator.CudaCommunicator],
    list[tuple[int, torch.Tensor, torch.Tensor]],
    list[tuple[int, torch.Tensor]],
]:
    """Build `world_size` CPU `CudaCommunicator` instances backed by a
    synchronized mock DMA ring and PyNccl communicator."""
    dma_ag_log: list[tuple[int, torch.Tensor, torch.Tensor]] = []
    dma_rs_log: list[tuple[int, torch.Tensor]] = []
    comms: list[cuda_communicator.CudaCommunicator] = []
    for r in range(world_size):
        ring, _ = _fake_dma_ring(
            world_size, sharded_min_bytes=sharded_min_bytes, all_reduce_min_bytes=0
        )
        ring.max_numel = max_numel
        ring.rs_codec = rs_codec
        if curves is not None:
            ring.curves = dict(curves)
        comm = _fake_cuda_comm(
            world_size, rank_in_group=r, pcie_dma_ring=ring, _owns_pcie_dma_ring=True
        )
        comms.append(comm)
    return comms, dma_ag_log, dma_rs_log


def _run_collective_all_gatherv(
    comms: list[cuda_communicator.CudaCommunicator],
    per_rank_inputs: list[torch.Tensor | list[torch.Tensor]],
    sizes: list[int],
) -> tuple[list[Any], int, int]:
    """Execute `all_gatherv` across all ranks in lockstep with true cross-rank
    data exchange on both DMA ring and PyNccl."""
    ws = len(comms)
    dma_calls = 0
    nccl_uniform_calls = 0

    # Two-phase capture: each rank calls into the same collective sequence.
    # For deterministic multi-rank CPU simulation, collect each rank's padded
    # payload per step and assemble the exact concatenated gathered tensor.
    step_payloads_dma: list[list[torch.Tensor]] = []
    step_payloads_nccl: list[list[torch.Tensor]] = []

    def _run_rank_pass(rank_idx: int, populate: bool) -> Any:
        nonlocal dma_calls, nccl_uniform_calls
        comm = comms[rank_idx]
        ring = comm.pcie_dma_ring
        assert ring is not None
        dma_step = 0
        nccl_step = 0

        def _dma_ag(inp: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
            nonlocal dma_step, dma_calls
            assert out is not None
            if populate:
                if dma_step == len(step_payloads_dma):
                    step_payloads_dma.append([torch.empty(0)] * ws)
                step_payloads_dma[dma_step][rank_idx] = (
                    inp.reshape(-1).view(torch.uint8).clone()
                )
            else:
                dma_calls += 1
                dst = out.reshape(-1).view(torch.uint8).view(ws, -1)
                for src_r in range(ws):
                    dst[src_r].copy_(step_payloads_dma[dma_step][src_r])
            dma_step += 1
            return out

        def _nccl_ag(output: torch.Tensor, inp: torch.Tensor) -> None:
            nonlocal nccl_step, nccl_uniform_calls
            if populate:
                if nccl_step == len(step_payloads_nccl):
                    step_payloads_nccl.append([torch.empty(0)] * ws)
                step_payloads_nccl[nccl_step][rank_idx] = (
                    inp.contiguous().reshape(-1).view(torch.uint8).clone()
                )
            else:
                nccl_uniform_calls += 1
                dst = output.reshape(-1).view(torch.uint8).view(ws, -1)
                for src_r in range(ws):
                    dst[src_r].copy_(step_payloads_nccl[nccl_step][src_r])
            nccl_step += 1

        ring.all_gather = _dma_ag  # type: ignore[method-assign]
        _as_mock(comm.pynccl_comm).all_gather.side_effect = _nccl_ag
        return comm.all_gatherv(per_rank_inputs[rank_idx], dim=0, sizes=sizes)

    # Pass 1: record all ranks' send buffers (verifies every rank enters same ops).
    for r in range(ws):
        _run_rank_pass(r, populate=True)
    # Pass 2: replay with true cross-rank gathered buffers.
    outputs = [_run_rank_pass(r, populate=False) for r in range(ws)]
    assert dma_calls % ws == 0
    assert nccl_uniform_calls % ws == 0
    return outputs, dma_calls // ws, nccl_uniform_calls // ws


@pytest.mark.parametrize(
    "sizes",
    [
        [64, 32, 16, 0],
        [48, 48, 48, 4],
        [13, 0, 7, 1],
    ],
)
def test_padded_nonuniform_all_gatherv_single_and_list_exact_equivalence(
    monkeypatch: pytest.MonkeyPatch, sizes: list[int]
) -> None:
    """With `VLLM_PCIE_DMA_PAD_NONUNIFORM_AG_RS=1`, non-uniform single-tensor
    and mixed-dtype list `all_gatherv` (including `sizes[r]==0` and odd `max_s`)
    route through `PcieDmaRing` and match exact concatenation bit-for-bit."""
    monkeypatch.setattr("vllm.v1.worker.ubatching.dbo_enabled", lambda *_a: False)
    monkeypatch.setattr(envs, "VLLM_PCIE_DMA_PAD_NONUNIFORM_AG_RS", True)
    monkeypatch.setattr(envs, "VLLM_PCIE_DMA_PAD_NONUNIFORM_MAX_RATIO", 8.0)

    ws = len(sizes)
    comms, _, _ = _make_simulated_group(ws, sharded_min_bytes=4096)

    # 1. Single BF16 tensor (including non-contiguous input on one rank).
    gen = torch.Generator().manual_seed(123)
    single_inputs: list[torch.Tensor] = []
    for r, s in enumerate(sizes):
        t = torch.randn((s, 128), generator=gen, dtype=torch.bfloat16)
        if r == 2 and s > 0:
            t = t.t().contiguous().t()
            assert not t.is_contiguous()
        single_inputs.append(t)
    expected_single = torch.cat([t.contiguous() for t in single_inputs], dim=0)

    single_outs, dma_cnt, _ = _run_collective_all_gatherv(comms, single_inputs, sizes)
    assert dma_cnt == 1
    for r, out in enumerate(single_outs):
        assert out.is_contiguous()
        assert torch.equal(out, expected_single), f"rank {r} mismatch"
        _as_mock(comms[r].pynccl_comm).all_gatherv.assert_not_called()

    # 2. Mixed-dtype list mirroring Track C MoE dispatch:
    #    [a1q(fp8), topk_w(fp32), topk_i(i32), a1_scale(i32)].
    list_inputs: list[list[torch.Tensor]] = []
    for s in sizes:
        a1q = torch.randn((s, 256), generator=gen).to(torch.float8_e4m3fn)
        topk_w = torch.randn((s, 8), generator=gen, dtype=torch.float32)
        topk_i = torch.randint(0, 64, (s, 8), generator=gen, dtype=torch.int32)
        scale = torch.randint(0, 255, (s, 2), generator=gen, dtype=torch.int32)
        list_inputs.append([a1q, topk_w, topk_i, scale])
    expected_list = [
        torch.cat([list_inputs[r][i] for r in range(ws)], dim=0) for i in range(4)
    ]

    list_outs, dma_cnt_list, _ = _run_collective_all_gatherv(comms, list_inputs, sizes)
    assert dma_cnt_list >= 1
    for r, outs in enumerate(list_outs):
        assert len(outs) == 4
        for i, (actual, ref) in enumerate(zip(outs, expected_list)):
            assert actual.is_contiguous()
            assert actual.dtype == ref.dtype and actual.shape == ref.shape
            assert torch.equal(actual.view(torch.uint8), ref.view(torch.uint8)), (
                f"rank {r} tensor {i} mismatch"
            )
        _as_mock(comms[r].pynccl_comm).all_gatherv.assert_not_called()


@pytest.mark.parametrize("use_prealloc_out", [False, True])
@pytest.mark.parametrize("rs_codec", ["", "i8_ring"])
@pytest.mark.parametrize(
    ("sizes", "hidden"),
    [
        ([48, 16, 0, 32], 128),
        ([32, 32, 32, 4], 128),
        # Odd max_s with hidden=64 tests 128-elem shard alignment for i8_ring!
        ([13, 0, 5, 3], 64),
    ],
)
def test_padded_nonuniform_reduce_scatterv_zero_pad_prevents_nan_corruption(
    monkeypatch: pytest.MonkeyPatch,
    use_prealloc_out: bool,
    rs_codec: str,
    sizes: list[int],
    hidden: int,
) -> None:
    """Padded non-uniform `_reduce_scatterv` zero-fills all unused padding rows
    even when `torch.empty` returns NaN-poisoned memory, aligns shards for
    `i8_ring`, supports preallocated `output` and `sizes[r]==0`, and matches
    exact per-rank sums."""
    monkeypatch.setattr("vllm.v1.worker.ubatching.dbo_enabled", lambda *_a: False)
    monkeypatch.setattr(envs, "VLLM_PCIE_DMA_PAD_NONUNIFORM_AG_RS", True)
    monkeypatch.setattr(envs, "VLLM_PCIE_DMA_PAD_NONUNIFORM_MAX_RATIO", 8.0)

    ws = len(sizes)
    comms, _, _ = _make_simulated_group(ws, sharded_min_bytes=1024, rs_codec=rs_codec)

    gen = torch.Generator().manual_seed(456)
    total_rows = sum(sizes)
    rank_inputs = [
        torch.randn((total_rows, hidden), generator=gen, dtype=torch.bfloat16)
        for _ in range(ws)
    ]
    ref_sum = sum(x.float() for x in rank_inputs).to(torch.bfloat16)

    # Poison torch.empty inside pcie_all_gatherv so any unzeroed padding leaks NaN!
    real_empty = torch.empty

    def _nan_empty(*args: Any, **kwargs: Any) -> torch.Tensor:
        t = real_empty(*args, **kwargs)
        if t.is_floating_point() and t.numel() > 0:
            t.fill_(float("nan"))
        return t

    monkeypatch.setattr(
        "vllm.distributed.device_communicators.pcie_all_gatherv.torch.empty",
        _nan_empty,
    )

    # Pass 1: capture every rank's padded_in and validate zero-padding & alignment.
    captured_padded: list[torch.Tensor] = [torch.empty(0)] * ws
    for r in range(ws):
        ring = comms[r].pcie_dma_ring
        assert ring is not None

        def _capture_rs(
            inp: torch.Tensor,
            out: torch.Tensor | None = None,
            _r: int = r,
        ) -> torch.Tensor:
            assert torch.isfinite(inp).all(), "NaN/Inf leaked into padded RS input!"
            pad_rows = inp.shape[0] // ws
            shard_elems = pad_rows * hidden
            if rs_codec:
                assert shard_elems % 128 == 0
            else:
                assert shard_elems % 8 == 0
            for peer_r, s in enumerate(sizes):
                if s < pad_rows:
                    tail_slice = inp[peer_r * pad_rows + s : (peer_r + 1) * pad_rows]
                    assert torch.all(tail_slice == 0), (
                        f"rank {_r} peer {peer_r} padding tail was not zeroed!"
                    )
            captured_padded[_r] = inp.clone()
            res = (
                real_empty((pad_rows, hidden), dtype=inp.dtype) if out is None else out
            )
            return res

        ring.reduce_scatter = _capture_rs  # type: ignore[method-assign]
        if use_prealloc_out:
            pre = real_empty((sizes[r], hidden), dtype=torch.bfloat16)
            comms[r].reduce_scatterv_into_output(
                rank_inputs[r], pre, dim=0, sizes=sizes
            )
        else:
            comms[r].reduce_scatterv(rank_inputs[r], dim=0, sizes=sizes)

    # Verify all ranks produced identical padded shape.
    assert len({tuple(t.shape) for t in captured_padded}) == 1
    pad_rows = captured_padded[0].shape[0] // ws

    # Pass 2: perform true cross-rank sum over the zero-padded inputs and check
    # exact equivalence (including block-128 amax finiteness check for i8_ring).
    full_padded_sum = sum(t.float() for t in captured_padded).to(torch.bfloat16)
    assert torch.isfinite(full_padded_sum).all()
    if rs_codec == "i8_ring":
        # Verify block-128 amax of every shard is finite and unaffected by padding.
        blocks = full_padded_sum.reshape(-1, 128).abs().amax(dim=1)
        assert torch.isfinite(blocks).all()

    offset = 0
    for r, s in enumerate(sizes):
        ring = comms[r].pcie_dma_ring
        assert ring is not None

        def _real_rs(
            inp: torch.Tensor,
            out: torch.Tensor | None = None,
            _r: int = r,
        ) -> torch.Tensor:
            chunk = full_padded_sum[_r * pad_rows : (_r + 1) * pad_rows]
            if out is None:
                return chunk.clone()
            out.copy_(chunk)
            return out

        ring.reduce_scatter = _real_rs  # type: ignore[method-assign]
        expected = ref_sum[offset : offset + s]
        offset += s
        if use_prealloc_out:
            pre = real_empty((s, hidden), dtype=torch.bfloat16)
            actual = comms[r].reduce_scatterv_into_output(
                rank_inputs[r], pre, dim=0, sizes=sizes
            )
            assert actual is pre
        else:
            actual = comms[r].reduce_scatterv(rank_inputs[r], dim=0, sizes=sizes)
        assert actual.is_contiguous()
        assert actual.shape == (s, hidden)
        assert torch.equal(actual, expected), f"rank {r} RS mismatch"
        _as_mock(comms[r].pynccl_comm).reduce_scatterv.assert_not_called()


def test_padded_nonuniform_collective_agreement_and_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every rank computes the exact same padded-DMA decision solely from
    collective metadata, regardless of rank-local row count or storage layout,
    and respects feature flag, max ratio, capacity, and batch-invariant guards."""
    monkeypatch.setattr("vllm.v1.worker.ubatching.dbo_enabled", lambda *_a: False)
    ws = 4
    comms, _, _ = _make_simulated_group(
        ws, sharded_min_bytes=4096, max_numel=(64 << 10) // 2
    )
    sizes = [64, 0, 16, 32]
    ctx = TransportContext.SM_FREE

    # Construct deliberately asymmetric rank-local layouts for all_gatherv.
    raw_u8 = torch.zeros(64 * 128 + 32, dtype=torch.uint8)
    rank_ag_tensors = [
        torch.zeros((64, 128), dtype=torch.uint8),  # rank 0: full, aligned
        torch.zeros((0, 128), dtype=torch.uint8),  # rank 1: 0 rows!
        torch.zeros((128, 16), dtype=torch.uint8).t(),  # rank 2: non-contiguous!
        raw_u8[3 : 3 + 32 * 128].view(32, 128),  # rank 3: unaligned offset!
    ]
    rs_inp = torch.zeros((sum(sizes), 64), dtype=torch.bfloat16)

    # 1. Default OFF: all ranks agree on None.
    monkeypatch.setattr(envs, "VLLM_PCIE_DMA_PAD_NONUNIFORM_AG_RS", False)
    assert [
        c.pcie.pad_nonuniform_gather_rows((rank_ag_tensors[r],), sizes, ctx)
        for r, c in enumerate(comms)
    ] == [None] * ws
    assert [c.pcie.pad_nonuniform_scatter_rows(rs_inp, sizes, ctx) for c in comms] == [
        None
    ] * ws

    # 2. Enabled with ratio=8.0: ALL ranks agree on pad_rows=64 despite
    #    rank 1 having 0 rows, rank 2 non-contiguous, rank 3 unaligned!
    monkeypatch.setattr(envs, "VLLM_PCIE_DMA_PAD_NONUNIFORM_AG_RS", True)
    monkeypatch.setattr(envs, "VLLM_PCIE_DMA_PAD_NONUNIFORM_MAX_RATIO", 8.0)
    assert [
        c.pcie.pad_nonuniform_gather_rows((rank_ag_tensors[r],), sizes, ctx)
        for r, c in enumerate(comms)
    ] == [64] * ws
    assert [c.pcie.pad_nonuniform_scatter_rows(rs_inp, sizes, ctx) for c in comms] == [
        64
    ] * ws

    # 3. Tight max ratio (2.0 < 256/112 = 2.28): all ranks agree on None.
    monkeypatch.setattr(envs, "VLLM_PCIE_DMA_PAD_NONUNIFORM_MAX_RATIO", 2.0)
    assert [
        c.pcie.pad_nonuniform_gather_rows((rank_ag_tensors[r],), sizes, ctx)
        for r, c in enumerate(comms)
    ] == [None] * ws
    assert [c.pcie.pad_nonuniform_scatter_rows(rs_inp, sizes, ctx) for c in comms] == [
        None
    ] * ws

    # 4. VLLM_BATCH_INVARIANT=1: all ranks agree on None.
    monkeypatch.setattr(envs, "VLLM_PCIE_DMA_PAD_NONUNIFORM_MAX_RATIO", 8.0)
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True)
    assert [
        c.pcie.pad_nonuniform_gather_rows((rank_ag_tensors[r],), sizes, ctx)
        for r, c in enumerate(comms)
    ] == [None] * ws
    assert [c.pcie.pad_nonuniform_scatter_rows(rs_inp, sizes, ctx) for c in comms] == [
        None
    ] * ws
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", False)

    # 5. Exceeds DMA ring max_bytes (64 KiB): all ranks agree on None.
    huge_sizes = [256, 64, 64, 64]
    huge_ag = [torch.zeros((s, 128), dtype=torch.uint8) for s in huge_sizes]
    huge_rs = torch.zeros((sum(huge_sizes), 128), dtype=torch.bfloat16)
    assert [
        c.pcie.pad_nonuniform_gather_rows((huge_ag[r],), huge_sizes, ctx)
        for r, c in enumerate(comms)
    ] == [None] * ws
    assert [
        c.pcie.pad_nonuniform_scatter_rows(huge_rs, huge_sizes, ctx) for c in comms
    ] == [None] * ws


def test_pcie_dma_hier_retire_flush_and_capture_scope_registry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify creation-ordered active-ring registration, pre-replay flush,
    multi-ring capture scope, older-FlashInfer compatibility, and destroy."""
    from contextlib import contextmanager

    monkeypatch.setattr(pcie_dma_ring, "_ACTIVE_DMA_RINGS", [])
    events: list[str] = []

    def _make_ring(name: str, *, with_hooks: bool = True) -> PcieDmaRing:
        ring = PcieDmaRing.__new__(PcieDmaRing)
        ring.disabled = False
        ring.stream = SimpleNamespace(synchronize=lambda: events.append(f"{name}:sync"))
        ring.prepared = SimpleNamespace(close=lambda: events.append(f"{name}:pclose"))
        ring.session = SimpleNamespace(close=lambda: events.append(f"{name}:sclose"))

        class _Rt:
            def close(self) -> None:
                events.append(f"{name}:rclose")

        rt = _Rt()
        if with_hooks:
            rt.flush_hier_retire = lambda: events.append(f"{name}:flush")  # type: ignore[attr-defined]

            @contextmanager
            def _scope():
                events.append(f"{name}:enter")
                try:
                    yield
                finally:
                    events.append(f"{name}:exit")

            rt.hier_capture_scope = _scope  # type: ignore[attr-defined]
        ring.runtime = rt
        pcie_dma_ring._register_active_dma_ring(ring)
        return ring

    # Empty registry is a zero-cost no-op.
    pcie_dma_ring.flush_pending_pcie_dma_retire()
    with pcie_dma_ring.pcie_dma_hier_capture_scope():
        events.append("body0")
    assert events == ["body0"]
    events.clear()

    r1 = _make_ring("tp")
    r_old = _make_ring("legacy", with_hooks=False)
    r2 = _make_ring("dp")
    # Re-registering does not duplicate entries.
    pcie_dma_ring._register_active_dma_ring(r1)

    pcie_dma_ring.flush_pending_pcie_dma_retire()
    assert events == ["tp:flush", "dp:flush"]
    events.clear()

    with pcie_dma_ring.pcie_dma_hier_capture_scope():
        events.append("capture_body")
    assert events == ["tp:enter", "dp:enter", "capture_body", "dp:exit", "tp:exit"]
    events.clear()

    # Destroying r1 unregisters it so future flushes only touch r2.
    r1.destroy()
    assert r1.disabled is True
    events.clear()
    pcie_dma_ring.flush_pending_pcie_dma_retire()
    assert events == ["dp:flush"]
    assert r_old.disabled is False
    assert r2.disabled is False
