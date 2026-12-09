# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU mock unit tests for CUDA Green Context SM partitioning (#389)."""

from __future__ import annotations

import gc
import math
import sys
import types
from collections.abc import Generator
from contextlib import nullcontext
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from vllm.utils import cuda_green_ctx as gc_mod
from vllm.utils.cuda_green_ctx import (
    CommComputeGreenCtx,
    align_comm_green_ctx_sms,
    get_comm_compute_green_ctx,
    get_sm_count_constraint,
    maybe_create_comm_compute_green_ctx,
    min_comm_sms_for_rdma_legacy,
    reset_comm_compute_green_ctx_cache,
    resolve_requested_comm_sms,
)
from vllm.v1.worker.ubatching import dbo_green_ctx_streams


@pytest.fixture(autouse=True)
def _clean_green_ctx_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> Generator[None, None, None]:
    reset_comm_compute_green_ctx_cache()
    monkeypatch.delenv("VLLM_DBO_GREEN_CTX", raising=False)
    monkeypatch.delenv("VLLM_COMM_GREEN_CTX_SMS", raising=False)
    monkeypatch.delenv("VLLM_DBO_COMM_SMS", raising=False)
    yield
    reset_comm_compute_green_ctx_cache()


class _FakeStream:
    def __init__(self, tag: str, device: Any = None) -> None:
        self.tag = tag
        self.device = device
        self.waited_streams: list[Any] = []

    def wait_stream(self, other: Any) -> None:
        self.waited_streams.append(other)


def _fake_sm_resource(sm_count: int) -> SimpleNamespace:
    return SimpleNamespace(sm=SimpleNamespace(smCount=sm_count))


def _patch_cuda_device(
    monkeypatch: pytest.MonkeyPatch,
    *,
    total_sms: int = 188,
    major: int = 12,
    minor: int = 0,
    device_index: int = 0,
) -> list[Any]:
    entered_devices: list[Any] = []
    monkeypatch.setattr(gc_mod.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: device_index)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev: SimpleNamespace(
            multi_processor_count=total_sms,
            major=major,
            minor=minor,
        ),
    )

    def _device_ctx(dev_idx: Any):
        entered_devices.append(dev_idx)
        return nullcontext()

    monkeypatch.setattr(torch.accelerator, "device_index", _device_ctx)
    return entered_devices


@pytest.mark.parametrize(
    ("major", "minor", "expected"),
    [
        (6, 0, (1, 1)),
        (7, 5, (2, 2)),
        (8, 0, (4, 2)),
        (8, 9, (4, 2)),
        (9, 0, (8, 8)),
        (10, 0, (8, 8)),
        (10, 3, (8, 8)),
        (12, 0, (8, 8)),
    ],
)
def test_sm_count_constraints(
    major: int, minor: int, expected: tuple[int, int]
) -> None:
    assert get_sm_count_constraint(major, minor) == expected


def test_sm_count_constraint_rejects_pre_pascal() -> None:
    with pytest.raises(ValueError, match="Unsupported CUDA capability"):
        get_sm_count_constraint(5, 2)


@pytest.mark.parametrize(
    ("num_experts", "expected_min"),
    [
        (0, 0),
        (16, 2),
        (256, 19),
        (288, 21),
        (384, 28),
        (448, 32),
    ],
)
def test_min_comm_sms_for_rdma_legacy(num_experts: int, expected_min: int) -> None:
    min_sms = min_comm_sms_for_rdma_legacy(num_experts)
    assert min_sms == expected_min
    if num_experts > 0:
        assert math.ceil(num_experts / min_sms) < 15


@pytest.mark.parametrize(
    ("requested", "total", "major", "minor", "experts", "legacy", "expected"),
    [
        # SM120 RTX PRO 6000 (188 SMs, align 8)
        (32, 188, 12, 0, 384, True, (32, 156)),
        (20, 188, 12, 0, None, False, (24, 164)),
        # Legacy E=384 needs >= 28 SMs -> rounded up to 32
        (16, 188, 12, 0, 384, True, (32, 156)),
        # Legacy E=288 needs >= 21 SMs -> rounded up to 24
        (16, 188, 12, 0, 288, True, (24, 164)),
        # Coalesced mode does not impose legacy floor
        (16, 188, 12, 0, 384, False, (16, 172)),
        # SM120 RTX 6000D (156 SMs)
        (32, 156, 12, 0, 288, True, (32, 124)),
        # SM90 H100 (132 SMs, align 8)
        (10, 132, 9, 0, None, False, (16, 116)),
        # SM80 A100 (108 SMs, min 4 align 2)
        (3, 108, 8, 0, None, False, (4, 104)),
        (5, 108, 8, 0, None, False, (6, 102)),
    ],
)
def test_align_comm_green_ctx_sms(
    requested: int,
    total: int,
    major: int,
    minor: int,
    experts: int | None,
    legacy: bool,
    expected: tuple[int, int],
) -> None:
    comm, compute = align_comm_green_ctx_sms(
        requested, total, major, minor, num_experts=experts, rdma_legacy_mode=legacy
    )
    assert (comm, compute) == expected
    assert comm + compute == total
    if legacy and experts:
        assert math.ceil(experts / comm) < 15


def test_align_comm_green_ctx_sms_rejects_insufficient_mig_sms() -> None:
    with pytest.raises(ValueError, match="Cannot partition 16 SMs"):
        align_comm_green_ctx_sms(16, 16, 12, 0)
    with pytest.raises(ValueError, match="comm_sms must be positive"):
        align_comm_green_ctx_sms(0, 188, 12, 0)


def test_resolve_requested_comm_sms_precedence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_DBO_COMM_SMS", "20")
    assert resolve_requested_comm_sms(all2all_backend="deepep_low_latency") == 20
    assert resolve_requested_comm_sms(all2all_backend="flashinfer_rdma") == 32

    monkeypatch.setenv("VLLM_COMM_GREEN_CTX_SMS", "24")
    assert resolve_requested_comm_sms(all2all_backend="flashinfer_rdma") == 24
    assert (
        resolve_requested_comm_sms(comm_sms=40, all2all_backend="flashinfer_rdma") == 40
    )

    monkeypatch.setenv("VLLM_COMM_GREEN_CTX_SMS", "0")
    assert resolve_requested_comm_sms(all2all_backend="flashinfer_rdma") is None


def test_disabled_by_default_returns_none() -> None:
    assert maybe_create_comm_compute_green_ctx() is None
    assert get_comm_compute_green_ctx() is None
    assert dbo_green_ctx_streams() is None


def test_flashinfer_backend_partitions_and_caches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entered_devices = _patch_cuda_device(
        monkeypatch, total_sms=188, major=12, minor=0, device_index=2
    )
    monkeypatch.setenv("VLLM_DBO_GREEN_CTX", "1")

    calls: list[tuple[torch.device, int, int]] = []
    comm_s = _FakeStream("fi-comm", torch.device("cuda", 2))
    comp_s = _FakeStream("fi-compute", torch.device("cuda", 2))

    fake_fi_green_ctx = types.ModuleType("flashinfer.green_ctx")

    def _split_device_green_ctx(dev: torch.device, num_groups: int, min_count: int):
        calls.append((dev, num_groups, min_count))
        return (
            [comm_s, comp_s],
            [_fake_sm_resource(min_count), _fake_sm_resource(188 - min_count)],
        )

    fake_fi_green_ctx.split_device_green_ctx = _split_device_green_ctx  # type: ignore[attr-defined]
    fake_fi = types.ModuleType("flashinfer")
    fake_fi.green_ctx = fake_fi_green_ctx  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "flashinfer", fake_fi)
    monkeypatch.setitem(sys.modules, "flashinfer.green_ctx", fake_fi_green_ctx)

    ctx = maybe_create_comm_compute_green_ctx(
        torch.device("cuda"),
        all2all_backend="flashinfer_rdma",
        num_experts=384,
        rdma_legacy_mode=True,
    )
    assert ctx is not None
    assert ctx.device_index == 2
    assert ctx.comm_sms == 32
    assert ctx.compute_sms == 156
    assert ctx.total_sms == 188
    assert ctx.backend == "flashinfer"
    assert ctx.stream_pair == (comm_s, comp_s)
    assert calls == [(torch.device("cuda", 2), 1, 32)]
    assert entered_devices == [2]

    # Cached retrieval does not re-split.
    ctx2 = maybe_create_comm_compute_green_ctx(2, all2all_backend="flashinfer_rdma")
    assert ctx2 is ctx
    assert len(calls) == 1
    assert get_comm_compute_green_ctx(2) is ctx
    assert dbo_green_ctx_streams(2) == (comm_s, comp_s)


def test_cuda_driver_fallback_partitions_and_cleans_up_on_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_cuda_device(monkeypatch, total_sms=188, major=12, minor=0, device_index=0)
    monkeypatch.setenv("VLLM_DBO_GREEN_CTX", "1")
    monkeypatch.setenv("VLLM_COMM_GREEN_CTX_SMS", "32")

    # Force ImportError on flashinfer.green_ctx.
    monkeypatch.setitem(sys.modules, "flashinfer", None)  # type: ignore[arg-type]
    monkeypatch.setitem(sys.modules, "flashinfer.green_ctx", None)  # type: ignore[arg-type]

    stream_priorities: list[int] = []
    destroyed_ctxs: list[int] = []
    destroyed_streams: list[int] = []
    next_id = [100]

    def _alloc_id() -> int:
        next_id[0] += 1
        return next_id[0]

    fake_driver = types.ModuleType("cuda.bindings.driver")
    fake_driver.CUdevResourceType = SimpleNamespace(CU_DEV_RESOURCE_TYPE_SM=1)  # type: ignore[attr-defined]
    fake_driver.CUgreenCtxCreate_flags = SimpleNamespace(  # type: ignore[attr-defined]
        CU_GREEN_CTX_DEFAULT_STREAM=1
    )
    fake_driver.CUstream_flags = SimpleNamespace(CU_STREAM_NON_BLOCKING=1)  # type: ignore[attr-defined]
    fake_driver.cuDeviceGet = lambda idx: (0, idx)  # type: ignore[attr-defined]
    fake_driver.cuDeviceGetDevResource = lambda dev, typ: (0, _fake_sm_resource(188))  # type: ignore[attr-defined]
    fake_driver.cuDevSmResourceSplitByCount = lambda n, res, flags, min_c: (  # type: ignore[attr-defined]
        0,
        [_fake_sm_resource(min_c)],
        n,
        _fake_sm_resource(188 - min_c),
    )
    fake_driver.cuDevResourceGenerateDesc = lambda res_list, count: (0, _alloc_id())  # type: ignore[attr-defined]
    fake_driver.cuGreenCtxCreate = lambda desc, dev, flags: (0, _alloc_id())  # type: ignore[attr-defined]

    def _create_stream(gctx: int, flags: int, priority: int):
        stream_priorities.append(priority)
        return (0, _alloc_id())

    def _destroy_ctx(gctx: int) -> int:
        destroyed_ctxs.append(gctx)
        return 0

    def _destroy_stream(s: int) -> int:
        destroyed_streams.append(s)
        return 0

    fake_driver.cuGreenCtxStreamCreate = _create_stream  # type: ignore[attr-defined]
    fake_driver.cuGreenCtxDestroy = _destroy_ctx  # type: ignore[attr-defined]
    fake_driver.cuStreamDestroy = _destroy_stream  # type: ignore[attr-defined]

    fake_bindings = types.ModuleType("cuda.bindings")
    fake_bindings.driver = fake_driver  # type: ignore[attr-defined]
    fake_cuda = types.ModuleType("cuda")
    fake_cuda.bindings = fake_bindings  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "cuda", fake_cuda)
    monkeypatch.setitem(sys.modules, "cuda.bindings", fake_bindings)
    monkeypatch.setitem(sys.modules, "cuda.bindings.driver", fake_driver)

    monkeypatch.setattr(
        torch.cuda,
        "ExternalStream",
        lambda ptr, device=None: _FakeStream(f"ext-{ptr}", device=device),
    )

    ctx = maybe_create_comm_compute_green_ctx(0, comm_priority=-1)
    assert ctx is not None
    assert ctx.backend == "cuda_driver"
    assert ctx.comm_sms == 32
    assert ctx.compute_sms == 156
    assert stream_priorities == [-1, 0]
    assert len(ctx._handles) == 4

    # Verify rollback cleans up already-created resources on partial failure.
    reset_comm_compute_green_ctx_cache()
    fail_on_second = [0]

    def _failing_stream(gctx: int, flags: int, priority: int):
        fail_on_second[0] += 1
        if fail_on_second[0] == 2:
            return (915, 0)
        return (0, _alloc_id())

    fake_driver.cuGreenCtxStreamCreate = _failing_stream  # type: ignore[attr-defined]
    failed_ctx = maybe_create_comm_compute_green_ctx(0, comm_priority=-1)
    assert failed_ctx is None
    assert len(destroyed_streams) == 1
    assert len(destroyed_ctxs) == 2


def test_fail_open_when_backends_or_sms_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_cuda_device(monkeypatch, total_sms=16, major=12, minor=0)
    monkeypatch.setenv("VLLM_DBO_GREEN_CTX", "1")
    monkeypatch.setenv("VLLM_COMM_GREEN_CTX_SMS", "16")
    # Too few SMs (MIG slice): fails open cleanly.
    assert maybe_create_comm_compute_green_ctx(0) is None

    # Both backends missing: fails open cleanly.
    _patch_cuda_device(monkeypatch, total_sms=188, major=12, minor=0)
    monkeypatch.setenv("VLLM_COMM_GREEN_CTX_SMS", "32")
    monkeypatch.setitem(sys.modules, "flashinfer", None)  # type: ignore[arg-type]
    monkeypatch.setitem(sys.modules, "flashinfer.green_ctx", None)  # type: ignore[arg-type]
    monkeypatch.setitem(sys.modules, "cuda", None)  # type: ignore[arg-type]
    monkeypatch.setitem(sys.modules, "cuda.bindings", None)  # type: ignore[arg-type]
    monkeypatch.setitem(sys.modules, "cuda.bindings.driver", None)  # type: ignore[arg-type]
    assert maybe_create_comm_compute_green_ctx(0) is None


def test_flashinfer_rdma_manager_caps_num_sms_under_green_ctx(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.distributed.device_communicators import all2all as a2a_mod

    @dataclass(frozen=True)
    class _FakeRdmaConfig:
        communication_dtype: str = "bf16"
        communication_mode: str = "auto"
        traffic_class: int | None = None
        combine_reduction: str = "bf16_local_partial_planned"
        dispatch_dtype: str | None = None
        num_sms: int | None = None

    created_configs: list[_FakeRdmaConfig] = []

    class _FakeRdmaAlltoAll:
        def __init__(self, **kwargs: Any) -> None:
            created_configs.append(kwargs["config"])

        def close(self) -> None:
            pass

    fake_comm = types.ModuleType("flashinfer.comm")
    fake_comm.RdmaMoeAlltoAllConfig = _FakeRdmaConfig  # type: ignore[attr-defined]
    fake_comm.RdmaMoeAlltoAll = _FakeRdmaAlltoAll  # type: ignore[attr-defined]
    fake_fi = types.ModuleType("flashinfer")
    fake_fi.comm = fake_comm  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "flashinfer", fake_fi)
    monkeypatch.setitem(sys.modules, "flashinfer.comm", fake_comm)
    monkeypatch.setattr(a2a_mod, "has_flashinfer_rdma_moe_alltoall", lambda: True)
    monkeypatch.setattr(
        a2a_mod.All2AllManagerBase,
        "__init__",
        lambda self, cpu_group, tcp_store_group=None: setattr(
            self, "cpu_group", cpu_group
        ),
    )

    # Disabled: config stays auto / num_sms=None.
    monkeypatch.setenv("VLLM_DBO_GREEN_CTX", "0")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_COMM_MODE", "auto")
    mgr = a2a_mod.FlashInferRdmaAll2AllManager(cpu_group=object())
    mgr.get_handle(
        dict(
            num_max_dispatch_tokens_per_rank=64,
            hidden=7168,
            num_experts=384,
            dispatch_dtype="bf16",
            slot_id=0,
        )
    )
    assert created_configs[-1].num_sms is None
    assert created_configs[-1].communication_mode == "auto"
    assert mgr.max_sms_used() is None

    # Enabled: caps num_sms to comm_sms=32 and resolves auto -> legacy (E=384, C=64).
    monkeypatch.setenv("VLLM_DBO_GREEN_CTX", "1")
    fake_gctx = CommComputeGreenCtx(
        device_index=0,
        comm_stream=_FakeStream("comm"),  # type: ignore[arg-type]
        compute_stream=_FakeStream("compute"),  # type: ignore[arg-type]
        comm_sms=32,
        compute_sms=156,
        total_sms=188,
        backend="flashinfer",
    )
    monkeypatch.setattr(
        gc_mod, "maybe_create_comm_compute_green_ctx", lambda **_kw: fake_gctx
    )
    mgr2 = a2a_mod.FlashInferRdmaAll2AllManager(cpu_group=object())
    mgr2.get_handle(
        dict(
            num_max_dispatch_tokens_per_rank=64,
            hidden=7168,
            num_experts=384,
            dispatch_dtype="bf16",
            slot_id=0,
        )
    )
    assert created_configs[-1].num_sms == 32
    assert created_configs[-1].communication_mode == "legacy"
    assert mgr2.max_sms_used() == 32

    # nvfp4 small capacity (<= 32) resolves auto -> coalesced.
    mgr2.get_handle(
        dict(
            num_max_dispatch_tokens_per_rank=16,
            hidden=7168,
            num_experts=384,
            dispatch_dtype="nvfp4",
            slot_id=1,
        )
    )
    assert created_configs[-1].num_sms == 32
    assert created_configs[-1].communication_mode == "coalesced"


def test_ubatch_runner_wires_green_ctx_streams_and_eager_sync(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.v1.worker.gpu import ubatch_utils as gpu_ubatch

    comm_s = _FakeStream("g-comm")
    comp_s = _FakeStream("g-compute")
    caller_s = _FakeStream("caller")
    fake_gctx = CommComputeGreenCtx(
        device_index=0,
        comm_stream=comm_s,  # type: ignore[arg-type]
        compute_stream=comp_s,  # type: ignore[arg-type]
        comm_sms=32,
        compute_sms=156,
        total_sms=188,
        backend="flashinfer",
    )

    sm_control_overrides: list[int | None] = []
    prepared_streams: list[tuple[Any, ...]] = []

    monkeypatch.setattr(
        gpu_ubatch,
        "maybe_create_comm_compute_green_ctx",
        lambda *_a, **_kw: fake_gctx,
    )
    monkeypatch.setattr(gpu_ubatch, "current_stream", lambda: caller_s)

    def _fake_sm_control(_pc: Any, *, comm_sms_override: int | None = None):
        sm_control_overrides.append(comm_sms_override)
        return nullcontext()

    monkeypatch.setattr(
        gpu_ubatch,
        "create_sm_control_context",
        _fake_sm_control,
    )
    monkeypatch.setattr(
        gpu_ubatch.current_platform,
        "prepare_ubatch_streams",
        lambda _dev, streams, _n: prepared_streams.append(tuple(streams)),
    )

    vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            num_ubatches=2,
            decode_context_parallel_size=1,
            cp_kv_cache_interleave_size=1,
            dbo_schedule="dispatch-combine-overlap",
            all2all_backend="flashinfer_rdma",
        ),
        model_config=SimpleNamespace(
            is_moe=True,
            hf_text_config=SimpleNamespace(num_experts=384),
            dtype=torch.bfloat16,
        ),
    )

    runner = gpu_ubatch.UBatchRunner(
        vllm_config=vllm_config,  # type: ignore[arg-type]
        device=torch.device("cpu"),
        model_state=SimpleNamespace(request_inputs={}, request_history_inputs={}),  # type: ignore[arg-type]
        attn_groups=[],
        kv_cache_config=None,  # type: ignore[arg-type]
        max_num_reqs=4,
    )
    assert runner.green_ctx is fake_gctx
    assert runner.comm_stream is comm_s
    assert runner.capture_stream is comp_s
    assert runner.compute_stream is comp_s
    assert sm_control_overrides == [32]
    assert prepared_streams == [(caller_s, comp_s, comm_s)]

    # Verify eager begin_capturable_run brackets compute_stream with wait_stream.
    captured_contexts: list[tuple[Any, Any]] = []

    class _FakeWorker:
        def __init__(self) -> None:
            self.is_busy = False
            self.failed = False

        def submit(self, job: Any) -> None:
            captured_contexts.append(
                (job.compute_stream, job.ubatch_context.comm_stream)
            )
            job.outputs[job.ubatch_context.id] = torch.zeros(1)

        def wait_done(self) -> None:
            pass

        def join(self) -> None:
            pass

    workers = [_FakeWorker(), _FakeWorker()]
    monkeypatch.setattr(runner, "_ensure_workers", lambda: workers)
    monkeypatch.setattr(
        runner, "ready_barrier", SimpleNamespace(broken=False, wait=lambda: None)
    )
    monkeypatch.setattr(gpu_ubatch, "slice_model_inputs", lambda inp, *_a, **_kw: inp)
    monkeypatch.setattr(gpu_ubatch, "merge_ubatch_outputs", lambda outs: outs[0])

    ubatch_state = SimpleNamespace(
        slices=[
            SimpleNamespace(token_slice=slice(0, 1)),
            SimpleNamespace(token_slice=slice(1, 2)),
        ],
        forward_contexts=[SimpleNamespace(), SimpleNamespace()],
        continued_tokens=[0, 0],
    )
    finish = runner.begin_capturable_run(
        model=None,
        model_inputs={},
        ubatch_state=ubatch_state,  # type: ignore[arg-type]
        for_capture=False,
    )
    assert comp_s.waited_streams == [caller_s]
    assert caller_s.waited_streams == []
    assert captured_contexts == [(comp_s, comm_s), (comp_s, comm_s)]

    finish()
    assert caller_s.waited_streams == [comp_s]


@pytest.mark.parametrize(
    ("combine_reduction", "comm_dtype"),
    [
        ("bf16_local_partial_planned", "bf16"),
        ("bf16", "nvfp4"),
    ],
)
def test_flashinfer_rdma_dbo_green_ctx_uses_comm_stream(
    monkeypatch: pytest.MonkeyPatch,
    combine_reduction: str,
    comm_dtype: str,
) -> None:
    from vllm.model_executor.layers.fused_moe.config import (
        FUSED_MOE_UNQUANTIZED_CONFIG,
    )
    from vllm.model_executor.layers.fused_moe.prepare_finalize import (
        flashinfer_rdma as rdma_pf_mod,
    )
    from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
        TopKWeightAndReduceDelegate,
    )

    events: list[str] = []
    dispatch_kwargs: list[dict[str, Any]] = []
    combine_kwargs: list[dict[str, Any]] = []

    class _FakeRdmaBuffer:
        dispatch_dtype = "bf16"
        communication_dtype = comm_dtype

        def __init__(self) -> None:
            self.combine_reduction = combine_reduction

        def dispatch(
            self, x: torch.Tensor, topk_ids: torch.Tensor, **kwargs: Any
        ) -> Any:
            events.append(f"dispatch(hook={kwargs['return_recv_hook']})")
            dispatch_kwargs.append(kwargs)
            return SimpleNamespace(
                data=torch.zeros(2, 4, x.size(1), dtype=torch.bfloat16),
                scales=torch.ones(2, 4, 1, dtype=torch.float32),
                counts=torch.tensor([2, 2], dtype=torch.int32),
                handle="fake-handle",
                recv_hook=None if not kwargs["return_recv_hook"] else (lambda: None),
            )

        def combine(self, expert_out: torch.Tensor, handle: Any, **kwargs: Any) -> Any:
            events.append(f"combine(hook={kwargs['return_recv_hook']})")
            combine_kwargs.append(kwargs)
            return SimpleNamespace(
                recv_hook=None if not kwargs["return_recv_hook"] else (lambda: None),
            )

    comm_s = _FakeStream("comm")
    comp_s = _FakeStream("compute")
    monkeypatch.setattr(rdma_pf_mod, "dbo_enabled", lambda: True)
    monkeypatch.setattr(rdma_pf_mod, "_is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(rdma_pf_mod, "dbo_green_ctx_streams", lambda: (comm_s, comp_s))
    monkeypatch.setattr(rdma_pf_mod, "dbo_current_ubatch_id", lambda: 0)
    monkeypatch.setattr(
        rdma_pf_mod,
        "dbo_maybe_run_recv_hook",
        lambda: events.append("maybe_run_recv_hook"),
    )
    monkeypatch.setattr(
        rdma_pf_mod,
        "dbo_switch_to_comm_sync",
        lambda: events.append("switch_to_comm_sync"),
    )
    monkeypatch.setattr(
        rdma_pf_mod,
        "dbo_switch_to_comm",
        lambda: events.append("switch_to_comm"),
    )
    monkeypatch.setattr(
        rdma_pf_mod,
        "dbo_switch_to_compute",
        lambda: events.append("switch_to_compute"),
    )
    monkeypatch.setattr(
        rdma_pf_mod,
        "dbo_yield_and_switch_from_comm_to_compute",
        lambda: events.append("yield_comm_to_compute"),
    )

    pf = rdma_pf_mod.FlashInferRdmaPrepareAndFinalize(
        buffers=(_FakeRdmaBuffer(), _FakeRdmaBuffer()),
        max_tokens_per_rank=4,
        num_dispatchers=8,
    )
    a1 = torch.zeros(4, 4096, dtype=torch.bfloat16)
    topk_weights = torch.ones(4, 2, dtype=torch.float32)
    topk_ids = torch.zeros(4, 2, dtype=torch.int32)
    qcfg = FUSED_MOE_UNQUANTIZED_CONFIG

    prep_ret = pf.prepare_async(
        a1, topk_weights, topk_ids, 16, None, False, qcfg, defer_input_quant=True
    )
    assert callable(prep_ret) and not isinstance(prep_ret, tuple)
    assert dispatch_kwargs[-1]["return_recv_hook"] is False
    assert "out" in dispatch_kwargs[-1]
    assert len(dispatch_kwargs[-1]["out"]) == 5
    assert events == ["switch_to_comm_sync", "dispatch(hook=False)"]

    expert_x, expert_x_scale, meta, _, _ = prep_ret()
    assert expert_x.shape == (2, 4, 4096)
    assert expert_x_scale is None
    assert meta is not None
    assert events == [
        "switch_to_comm_sync",
        "dispatch(hook=False)",
        "yield_comm_to_compute",
    ]

    events.clear()
    out = torch.empty_like(a1)
    fin_ret = pf.finalize_async(
        out,
        expert_x,
        topk_weights,
        topk_ids,
        False,
        TopKWeightAndReduceDelegate(),
    )
    assert callable(fin_ret) and not isinstance(fin_ret, tuple)
    assert combine_kwargs[-1]["return_recv_hook"] is False
    # Switched back to compute_stream immediately for parallel shared_experts.
    assert events == [
        "switch_to_comm_sync",
        "combine(hook=False)",
        "switch_to_compute",
    ]
    assert "maybe_run_recv_hook" not in events

    events.append("shared_experts_on_compute")
    fin_ret()
    assert events == [
        "switch_to_comm_sync",
        "combine(hook=False)",
        "switch_to_compute",
        "shared_experts_on_compute",
        "switch_to_comm",
        "yield_comm_to_compute",
    ]


@pytest.mark.parametrize("capturing", [False, True])
def test_flashinfer_rdma_without_green_ctx_or_during_capture_keeps_recv_hook(
    monkeypatch: pytest.MonkeyPatch, capturing: bool
) -> None:
    from vllm.model_executor.layers.fused_moe.config import (
        FUSED_MOE_UNQUANTIZED_CONFIG,
    )
    from vllm.model_executor.layers.fused_moe.prepare_finalize import (
        flashinfer_rdma as rdma_pf_mod,
    )
    from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
        TopKWeightAndReduceDelegate,
    )

    events: list[str] = []
    dispatch_kwargs: list[dict[str, Any]] = []

    class _FakeRdmaBuffer:
        dispatch_dtype = "bf16"
        communication_dtype = "bf16"
        combine_reduction = "bf16_local_partial_planned"

        def dispatch(
            self, x: torch.Tensor, topk_ids: torch.Tensor, **kwargs: Any
        ) -> Any:
            events.append(f"dispatch(hook={kwargs['return_recv_hook']})")
            dispatch_kwargs.append(kwargs)
            return SimpleNamespace(
                data=torch.zeros(2, 4, x.size(1), dtype=torch.bfloat16),
                scales=torch.ones(2, 4, 1, dtype=torch.float32),
                counts=torch.tensor([2, 2], dtype=torch.int32),
                handle="fake-handle",
                recv_hook=lambda: events.append("dispatch_recv_hook"),
            )

        def combine(self, expert_out: torch.Tensor, handle: Any, **kwargs: Any) -> Any:
            events.append(f"combine(hook={kwargs['return_recv_hook']})")
            return SimpleNamespace(
                recv_hook=lambda: events.append("combine_recv_hook"),
            )

    comm_s = _FakeStream("comm")
    comp_s = _FakeStream("compute")
    monkeypatch.setattr(rdma_pf_mod, "dbo_enabled", lambda: True)
    monkeypatch.setattr(rdma_pf_mod, "_is_current_stream_capturing", lambda: capturing)
    monkeypatch.setattr(
        rdma_pf_mod,
        "dbo_green_ctx_streams",
        (lambda: (comm_s, comp_s)) if capturing else (lambda: None),
    )
    monkeypatch.setattr(rdma_pf_mod, "dbo_current_ubatch_id", lambda: 0)
    monkeypatch.setattr(
        rdma_pf_mod,
        "dbo_maybe_run_recv_hook",
        lambda: events.append("maybe_run_recv_hook"),
    )
    for forbidden in (
        "dbo_switch_to_comm_sync",
        "dbo_switch_to_comm",
        "dbo_switch_to_compute",
        "dbo_yield_and_switch_from_comm_to_compute",
    ):
        monkeypatch.setattr(
            rdma_pf_mod,
            forbidden,
            lambda name=forbidden: pytest.fail(f"{name} must not run"),
        )

    pf = rdma_pf_mod.FlashInferRdmaPrepareAndFinalize(
        buffers=(_FakeRdmaBuffer(), _FakeRdmaBuffer()),
        max_tokens_per_rank=4,
        num_dispatchers=8,
    )
    a1 = torch.zeros(4, 4096, dtype=torch.bfloat16)
    topk_weights = torch.ones(4, 2, dtype=torch.float32)
    topk_ids = torch.zeros(4, 2, dtype=torch.int32)
    qcfg = FUSED_MOE_UNQUANTIZED_CONFIG

    prep_ret = pf.prepare_async(
        a1, topk_weights, topk_ids, 16, None, False, qcfg, defer_input_quant=True
    )
    assert isinstance(prep_ret, tuple)
    hook, receiver = prep_ret
    hook()
    expert_x, _, _, _, _ = receiver()

    out = torch.empty_like(a1)
    fin_ret = pf.finalize_async(
        out,
        expert_x,
        topk_weights,
        topk_ids,
        False,
        TopKWeightAndReduceDelegate(),
    )
    assert isinstance(fin_ret, tuple)
    fin_hook, fin_receiver = fin_ret
    fin_hook()
    fin_receiver()

    assert events == [
        "dispatch(hook=True)",
        "dispatch_recv_hook",
        "maybe_run_recv_hook",
        "combine(hook=True)",
        "combine_recv_hook",
    ]
    assert "out" not in dispatch_kwargs[-1]


def test_flashinfer_rdma_dbo_dispatch_out_prealloc_and_layer_reuse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.model_executor.layers.fused_moe.config import (
        FUSED_MOE_UNQUANTIZED_CONFIG,
    )
    from vllm.model_executor.layers.fused_moe.prepare_finalize import (
        flashinfer_rdma as rdma_pf_mod,
    )

    stream_state = {"current": "compute"}
    alloc_streams: list[str] = []
    orig_empty = torch.empty

    def _tracking_empty(*args: Any, **kwargs: Any) -> torch.Tensor:
        alloc_streams.append(stream_state["current"])
        return orig_empty(*args, **kwargs)

    class _FakeRdmaBuffer:
        dispatch_dtype = "bf16"
        communication_dtype = "nvfp4"
        combine_reduction = "fp32"
        num_experts = 16
        num_ranks = 8
        num_max_dispatch_tokens_per_rank = 4
        hidden = 4096

        def __init__(self) -> None:
            self.seen_outs: list[tuple[torch.Tensor, ...]] = []

        def dispatch(
            self, x: torch.Tensor, topk_ids: torch.Tensor, **kwargs: Any
        ) -> Any:
            assert stream_state["current"] == "comm"
            out = kwargs["out"]
            self.seen_outs.append(out)
            return SimpleNamespace(
                data=out[0],
                scales=out[1],
                counts=out[2],
                handle="fake-handle",
                recv_hook=None,
            )

    ubatch_state = {"id": 0}
    comm_s = _FakeStream("comm")
    comp_s = _FakeStream("compute")
    monkeypatch.setattr(rdma_pf_mod, "dbo_enabled", lambda: True)
    monkeypatch.setattr(rdma_pf_mod, "_is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(rdma_pf_mod, "dbo_green_ctx_streams", lambda: (comm_s, comp_s))
    monkeypatch.setattr(
        rdma_pf_mod, "dbo_current_ubatch_id", lambda: ubatch_state["id"]
    )
    monkeypatch.setattr(
        rdma_pf_mod,
        "dbo_switch_to_comm_sync",
        lambda: stream_state.__setitem__("current", "comm"),
    )
    monkeypatch.setattr(
        rdma_pf_mod,
        "dbo_yield_and_switch_from_comm_to_compute",
        lambda: stream_state.__setitem__("current", "compute"),
    )
    monkeypatch.setattr(rdma_pf_mod.torch, "empty", _tracking_empty)

    buf0 = _FakeRdmaBuffer()
    buf1 = _FakeRdmaBuffer()
    shared_cache: dict[tuple[Any, ...], tuple[torch.Tensor, ...]] = {}
    layer0 = rdma_pf_mod.FlashInferRdmaPrepareAndFinalize(
        buffers=(buf0, buf1),
        max_tokens_per_rank=4,
        num_dispatchers=8,
        dispatch_out_cache=shared_cache,
    )
    layer1 = rdma_pf_mod.FlashInferRdmaPrepareAndFinalize(
        buffers=(buf0, buf1),
        max_tokens_per_rank=4,
        num_dispatchers=8,
        dispatch_out_cache=shared_cache,
    )

    a1 = torch.zeros(4, 4096, dtype=torch.bfloat16)
    topk_weights = torch.ones(4, 2, dtype=torch.float32)
    topk_ids = torch.zeros(4, 2, dtype=torch.int32)
    qcfg = FUSED_MOE_UNQUANTIZED_CONFIG

    # Layer 0, ubatch 0 -> allocates 5 tensors on compute_stream (0 on comm).
    ubatch_state["id"] = 0
    recv0 = layer0.prepare_async(
        a1, topk_weights, topk_ids, 16, None, False, qcfg, defer_input_quant=True
    )
    assert callable(recv0)
    recv0()
    assert alloc_streams == ["compute"] * 5
    alloc_streams.clear()

    # Layer 1, ubatch 0 -> ZERO new allocations; reuses exact same tensors!
    recv1 = layer1.prepare_async(
        a1, topk_weights, topk_ids, 16, None, False, qcfg, defer_input_quant=True
    )
    assert callable(recv1)
    recv1()
    assert alloc_streams == []
    assert len(buf0.seen_outs) == 2
    for t0, t1 in zip(buf0.seen_outs[0], buf0.seen_outs[1], strict=True):
        assert t0 is t1

    # Layer 0, ubatch 1 -> allocates 5 disjoint tensors on compute_stream for buf1.
    ubatch_state["id"] = 1
    recv2 = layer0.prepare_async(
        a1, topk_weights, topk_ids, 16, None, False, qcfg, defer_input_quant=True
    )
    assert callable(recv2)
    recv2()
    assert alloc_streams == ["compute"] * 5
    alloc_streams.clear()

    # Layer 1, ubatch 1 -> ZERO new allocations; reuses buf1 tensors!
    recv3 = layer1.prepare_async(
        a1, topk_weights, topk_ids, 16, None, False, qcfg, defer_input_quant=True
    )
    assert callable(recv3)
    recv3()
    assert alloc_streams == []
    assert len(buf1.seen_outs) == 2
    for t0, t1 in zip(buf1.seen_outs[0], buf1.seen_outs[1], strict=True):
        assert t0 is t1

    # buf0 (ubatch 0) and buf1 (ubatch 1) buffers must be strictly disjoint.
    for t_u0, t_u1 in zip(buf0.seen_outs[0], buf1.seen_outs[0], strict=True):
        assert t_u0 is not t_u1
        if t_u0.numel() > 0:
            assert t_u0.data_ptr() != t_u1.data_ptr()

    assert len(shared_cache) == 2


@pytest.mark.parametrize(
    ("dispatch_dtype", "wire_fp8", "exp_shapes", "exp_dtypes"),
    [
        (
            "bf16",
            False,
            ((2, 32, 4096), (2, 32, 0), (2,), (2, 32), (2, 8)),
            (torch.bfloat16, torch.uint8, torch.int32, torch.int32, torch.int64),
        ),
        (
            "fp8",
            True,
            ((2, 32, 4096), (2, 32, 32), (2,), (2, 32), (2, 8)),
            (torch.uint8, torch.float32, torch.int32, torch.int32, torch.int64),
        ),
        (
            "fp8",
            False,
            ((2, 32, 4096), (2, 32, 0), (2,), (2, 32), (2, 8)),
            (torch.bfloat16, torch.uint8, torch.int32, torch.int32, torch.int64),
        ),
        (
            "nvfp4",
            False,
            ((2, 32, 4096), (2, 32, 0), (2,), (2, 32), (2, 8)),
            (torch.bfloat16, torch.uint8, torch.int32, torch.int32, torch.int64),
        ),
    ],
)
def test_flashinfer_rdma_dbo_dispatch_out_shapes_and_dtypes(
    monkeypatch: pytest.MonkeyPatch,
    dispatch_dtype: str,
    wire_fp8: bool,
    exp_shapes: tuple[tuple[int, ...], ...],
    exp_dtypes: tuple[torch.dtype, ...],
) -> None:
    from vllm.model_executor.layers.fused_moe.config import (
        FUSED_MOE_UNQUANTIZED_CONFIG,
        FusedMoEQuantConfig,
    )
    from vllm.model_executor.layers.fused_moe.prepare_finalize import (
        flashinfer_rdma as rdma_pf_mod,
    )

    captured_outs: list[tuple[torch.Tensor, ...]] = []

    class _FakeRdmaBuffer:
        communication_dtype = "nvfp4"
        combine_reduction = "fp32"
        num_experts = 16
        num_ranks = 8
        num_max_dispatch_tokens_per_rank = 4
        hidden = 4096

        def __init__(self) -> None:
            self.dispatch_dtype = dispatch_dtype

        def dispatch(
            self,
            x: torch.Tensor,
            topk_ids: torch.Tensor,
            *,
            out: tuple[torch.Tensor, ...] | None = None,
            **kwargs: Any,
        ) -> Any:
            assert out is not None
            captured_outs.append(out)
            return SimpleNamespace(
                data=out[0],
                scales=out[1],
                counts=out[2],
                handle="fake-handle",
                recv_hook=None,
            )

    comm_s = _FakeStream("comm")
    comp_s = _FakeStream("compute")
    monkeypatch.setattr(rdma_pf_mod, "dbo_enabled", lambda: True)
    monkeypatch.setattr(rdma_pf_mod, "_is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(rdma_pf_mod, "dbo_green_ctx_streams", lambda: (comm_s, comp_s))
    monkeypatch.setattr(rdma_pf_mod, "dbo_current_ubatch_id", lambda: 0)
    monkeypatch.setattr(rdma_pf_mod, "dbo_switch_to_comm_sync", lambda: None)
    monkeypatch.setattr(
        rdma_pf_mod, "dbo_yield_and_switch_from_comm_to_compute", lambda: None
    )

    pf = rdma_pf_mod.FlashInferRdmaPrepareAndFinalize(
        buffers=(_FakeRdmaBuffer(), _FakeRdmaBuffer()),
        max_tokens_per_rank=4,
        num_dispatchers=8,
        dispatch_out_cache={},
    )
    a1 = torch.zeros(4, 4096, dtype=torch.bfloat16)
    topk_weights = torch.ones(4, 2, dtype=torch.float32)
    topk_ids = torch.zeros(4, 2, dtype=torch.int32)
    if wire_fp8:
        monkeypatch.setattr(
            rdma_pf_mod.current_platform,
            "fp8_dtype",
            lambda: torch.float8_e4m3fn,
        )
        qcfg = FusedMoEQuantConfig.make(
            quant_dtype=torch.float8_e4m3fn,
            block_shape=[128, 128],
        )
    else:
        qcfg = FUSED_MOE_UNQUANTIZED_CONFIG

    recv = pf.prepare_async(
        a1,
        topk_weights,
        topk_ids,
        16,
        None,
        False,
        qcfg,
        defer_input_quant=not wire_fp8,
    )
    assert callable(recv)
    assert len(captured_outs) == 1
    out_tuple = captured_outs[0]
    assert tuple(tuple(t.shape) for t in out_tuple) == exp_shapes
    assert tuple(t.dtype for t in out_tuple) == exp_dtypes


def test_flashinfer_rdma_dispatch_out_fallback_weakref_and_legacy_buf_compat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.distributed.device_communicators.all2all import (
        FlashInferRdmaAll2AllManager,
    )
    from vllm.model_executor.layers.fused_moe.config import (
        FUSED_MOE_UNQUANTIZED_CONFIG,
    )
    from vllm.model_executor.layers.fused_moe.prepare_finalize import (
        flashinfer_rdma as rdma_pf_mod,
    )

    class _ModernBuf:
        dispatch_dtype = "bf16"
        communication_dtype = "bf16"
        combine_reduction = "fp32"

        def __init__(self) -> None:
            self.outs: list[tuple[torch.Tensor, ...]] = []

        def dispatch(
            self,
            x: torch.Tensor,
            topk_ids: torch.Tensor,
            *,
            out: tuple[torch.Tensor, ...] | None = None,
            **kwargs: Any,
        ) -> Any:
            assert out is not None
            self.outs.append(out)
            return SimpleNamespace(
                data=out[0],
                scales=out[1],
                counts=out[2],
                handle="h",
                recv_hook=None,
            )

    class _LegacyBufNoOut:
        dispatch_dtype = "bf16"
        communication_dtype = "bf16"
        combine_reduction = "fp32"

        def __init__(self) -> None:
            self.called = False

        def dispatch(
            self,
            x: torch.Tensor,
            topk_ids: torch.Tensor,
            *,
            input_dtype: str = "bf16",
            output_dtype: str = "bf16",
            nvfp4_global_scale: float = 256.0,
            topk_weights: torch.Tensor | None = None,
            return_recv_hook: bool = False,
        ) -> Any:
            self.called = True
            return SimpleNamespace(
                data=torch.zeros(2, 32, x.size(1), dtype=torch.bfloat16),
                scales=torch.empty(2, 32, 0, dtype=torch.uint8),
                counts=torch.zeros(2, dtype=torch.int32),
                handle="h",
                recv_hook=None,
            )

    comm_s = _FakeStream("comm")
    comp_s = _FakeStream("compute")
    monkeypatch.setattr(rdma_pf_mod, "dbo_enabled", lambda: True)
    monkeypatch.setattr(rdma_pf_mod, "_is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(rdma_pf_mod, "dbo_green_ctx_streams", lambda: (comm_s, comp_s))
    monkeypatch.setattr(rdma_pf_mod, "dbo_current_ubatch_id", lambda: 0)
    monkeypatch.setattr(rdma_pf_mod, "dbo_switch_to_comm_sync", lambda: None)
    monkeypatch.setattr(
        rdma_pf_mod, "dbo_yield_and_switch_from_comm_to_compute", lambda: None
    )

    a1 = torch.zeros(4, 4096, dtype=torch.bfloat16)
    topk_weights = torch.ones(4, 2, dtype=torch.float32)
    topk_ids = torch.zeros(4, 2, dtype=torch.int32)
    qcfg = FUSED_MOE_UNQUANTIZED_CONFIG

    # 1. Without explicit dispatch_out_cache, layers sharing buf0 still share
    # the cached out= tuple via WeakKeyDictionary, and eviction occurs on GC.
    buf0 = _ModernBuf()
    buf1 = _ModernBuf()
    pf0 = rdma_pf_mod.FlashInferRdmaPrepareAndFinalize(
        buffers=(buf0, buf1), max_tokens_per_rank=4, num_dispatchers=8
    )
    pf1 = rdma_pf_mod.FlashInferRdmaPrepareAndFinalize(
        buffers=(buf0, buf1), max_tokens_per_rank=4, num_dispatchers=8
    )
    pf0.prepare_async(a1, topk_weights, topk_ids, 16, None, False, qcfg, True)
    pf1.prepare_async(a1, topk_weights, topk_ids, 16, None, False, qcfg, True)
    assert len(buf0.outs) == 2
    for t0, t1 in zip(buf0.outs[0], buf0.outs[1], strict=True):
        assert t0 is t1
    assert buf0 in rdma_pf_mod._FALLBACK_DISPATCH_OUT_CACHE

    del pf0, pf1, buf0, buf1
    gc.collect()
    assert len(rdma_pf_mod._FALLBACK_DISPATCH_OUT_CACHE) == 0

    # 2. Legacy buffer without `out` parameter falls back gracefully.
    legacy = _LegacyBufNoOut()
    pf_legacy = rdma_pf_mod.FlashInferRdmaPrepareAndFinalize(
        buffers=(legacy, legacy), max_tokens_per_rank=4, num_dispatchers=8
    )
    pf_legacy.prepare_async(a1, topk_weights, topk_ids, 16, None, False, qcfg, True)
    assert legacy.called is True

    # 3. FlashInferRdmaAll2AllManager.destroy() clears its dispatch_out_cache.
    mgr = FlashInferRdmaAll2AllManager.__new__(FlashInferRdmaAll2AllManager)
    from vllm.distributed.device_communicators.all2all import Cache

    mgr.handle_cache = Cache()
    mgr._dispatch_out_cache = {("k",): (torch.zeros(1),)}
    assert mgr.get_dispatch_out_cache() is mgr._dispatch_out_cache
    mgr.destroy()
    assert mgr.get_dispatch_out_cache() == {}


def test_flashinfer_rdma_eager_prealloc_in_init_when_green_ctx_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.model_executor.layers.fused_moe.config import (
        FUSED_MOE_UNQUANTIZED_CONFIG,
        FusedMoEQuantConfig,
    )
    from vllm.model_executor.layers.fused_moe.prepare_finalize import (
        flashinfer_rdma as rdma_pf_mod,
    )

    alloc_calls = 0
    orig_empty = torch.empty

    def _counting_empty(*args: Any, **kwargs: Any) -> torch.Tensor:
        nonlocal alloc_calls
        alloc_calls += 1
        return orig_empty(*args, **kwargs)

    class _FakeRdmaBuffer:
        dispatch_dtype = "fp8"
        communication_dtype = "nvfp4"
        combine_reduction = "fp32"
        num_experts = 16
        num_ranks = 8
        num_max_dispatch_tokens_per_rank = 4
        hidden = 4096
        device = torch.device("cpu")

        def __init__(self) -> None:
            self.seen_outs: list[tuple[torch.Tensor, ...]] = []

        def dispatch(
            self, x: torch.Tensor, topk_ids: torch.Tensor, **kwargs: Any
        ) -> Any:
            out = kwargs["out"]
            self.seen_outs.append(out)
            return SimpleNamespace(
                data=out[0],
                scales=out[1],
                counts=out[2],
                handle="h",
                recv_hook=None,
            )

    monkeypatch.setattr(
        rdma_pf_mod.current_platform,
        "fp8_dtype",
        lambda: torch.float8_e4m3fn,
    )
    fp8_qcfg = FusedMoEQuantConfig.make(
        quant_dtype=torch.float8_e4m3fn,
        block_shape=[128, 128],
    )
    resolve_out = rdma_pf_mod.FlashInferRdmaPrepareAndFinalize.resolve_output_dtype
    assert resolve_out("fp8", fp8_qcfg) == "wire"
    assert resolve_out("fp8", FUSED_MOE_UNQUANTIZED_CONFIG) == "bf16"
    assert resolve_out("bf16", fp8_qcfg) == "bf16"
    assert resolve_out("nvfp4", FUSED_MOE_UNQUANTIZED_CONFIG) == "bf16"

    monkeypatch.setattr(rdma_pf_mod.torch, "empty", _counting_empty)

    # 1. With VLLM_DBO_GREEN_CTX=0 (default), __init__ allocates nothing.
    monkeypatch.setenv("VLLM_DBO_GREEN_CTX", "0")
    disabled_cache: dict[tuple[Any, ...], tuple[torch.Tensor, ...]] = {}
    rdma_pf_mod.FlashInferRdmaPrepareAndFinalize(
        buffers=(_FakeRdmaBuffer(), _FakeRdmaBuffer()),
        max_tokens_per_rank=4,
        num_dispatchers=8,
        dispatch_out_cache=disabled_cache,
        prealloc_output_dtype="wire",
    )
    assert alloc_calls == 0
    assert disabled_cache == {}

    # 2. With VLLM_DBO_GREEN_CTX=1 and non-DBO single buffer, __init__ skips prealloc.
    monkeypatch.setenv("VLLM_DBO_GREEN_CTX", "1")
    single_cache: dict[tuple[Any, ...], tuple[torch.Tensor, ...]] = {}
    rdma_pf_mod.FlashInferRdmaPrepareAndFinalize(
        buffers=_FakeRdmaBuffer(),
        max_tokens_per_rank=4,
        num_dispatchers=8,
        dispatch_out_cache=single_cache,
        prealloc_output_dtype="wire",
    )
    assert alloc_calls == 0
    assert single_cache == {}

    # 3. With VLLM_DBO_GREEN_CTX=1 and two DBO buffers, layer 0 __init__ eagerly
    # pre-allocates BOTH buf0 and buf1 before determine_available_memory().
    buf0 = _FakeRdmaBuffer()
    buf1 = _FakeRdmaBuffer()
    shared_cache: dict[tuple[Any, ...], tuple[torch.Tensor, ...]] = {}
    layer0 = rdma_pf_mod.FlashInferRdmaPrepareAndFinalize(
        buffers=(buf0, buf1),
        max_tokens_per_rank=4,
        num_dispatchers=8,
        dispatch_out_cache=shared_cache,
        prealloc_output_dtype="wire",
    )
    assert alloc_calls == 10  # 5 tensors for buf0 + 5 tensors for buf1
    assert len(shared_cache) == 2

    # Layer 1 __init__ reuses the same shared cache -> 0 new allocations.
    layer1 = rdma_pf_mod.FlashInferRdmaPrepareAndFinalize(
        buffers=(buf0, buf1),
        max_tokens_per_rank=4,
        num_dispatchers=8,
        dispatch_out_cache=shared_cache,
        prealloc_output_dtype="wire",
    )
    assert alloc_calls == 10

    # Runtime prepare_async during warmup / forward allocates ZERO new tensors
    # for both ubatches across all layers!
    ubatch_state = {"id": 0}
    comm_s = _FakeStream("comm")
    comp_s = _FakeStream("compute")
    monkeypatch.setattr(rdma_pf_mod, "dbo_enabled", lambda: True)
    monkeypatch.setattr(rdma_pf_mod, "_is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(rdma_pf_mod, "dbo_green_ctx_streams", lambda: (comm_s, comp_s))
    monkeypatch.setattr(
        rdma_pf_mod, "dbo_current_ubatch_id", lambda: ubatch_state["id"]
    )
    monkeypatch.setattr(rdma_pf_mod, "dbo_switch_to_comm_sync", lambda: None)
    monkeypatch.setattr(
        rdma_pf_mod, "dbo_yield_and_switch_from_comm_to_compute", lambda: None
    )

    a1 = torch.zeros(4, 4096, dtype=torch.bfloat16)
    topk_weights = torch.ones(4, 2, dtype=torch.float32)
    topk_ids = torch.zeros(4, 2, dtype=torch.int32)
    alloc_calls = 0

    for uid in (0, 1):
        ubatch_state["id"] = uid
        for layer in (layer0, layer1):
            recv = layer.prepare_async(
                a1, topk_weights, topk_ids, 16, None, False, fp8_qcfg, False
            )
            assert callable(recv)
            recv()

    assert alloc_calls == 0
    assert len(buf0.seen_outs) == 2 and len(buf1.seen_outs) == 2
    for t0, t1 in zip(buf0.seen_outs[0], buf0.seen_outs[1], strict=True):
        assert t0 is t1
    for t0, t1 in zip(buf1.seen_outs[0], buf1.seen_outs[1], strict=True):
        assert t0 is t1
    for t_u0, t_u1 in zip(buf0.seen_outs[0], buf1.seen_outs[0], strict=True):
        assert t_u0 is not t_u1
        if t_u0.numel() > 0:
            assert t_u0.data_ptr() != t_u1.data_ptr()
