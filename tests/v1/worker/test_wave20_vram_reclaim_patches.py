# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for Wave 20 VRAM reclamation patches (Patches 1-5):
1. gpu_worker: enforce_eager empty_cache() after warmup + dummy sampler
2. flashinfer_rdma: 3-slot full-duplex compact 2-slot recv_x/recv_scales reuse,
   slot mapping, zero-aliasing, CUDA event ordering, and acyclic DAG proof
3. pcie_dma_ring: skip/cap prepare_eager_replay when sharded replay is off
4. sparse_mla_attention + dcp_indexer_kv_gather: VLLM_DCP_GATHER_MAX_TOKENS
5. gpu_worker: physical GPU memory readout in post-warmup startup log
"""

from __future__ import annotations

import contextlib
import sys
import types
from collections import defaultdict, deque
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any, NamedTuple
from unittest import mock
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.config import CacheConfig, ParallelConfig
from vllm.distributed.device_communicators import pcie_dma_ring
from vllm.distributed.device_communicators.pcie_dma_ring import PcieDmaRing
from vllm.model_executor.kernels.attention.dsa.dcp_indexer_kv_gather import (
    IndexerDCPGatherWorkspace,
    dcp_indexer_gather_shard_rows,
)
from vllm.model_executor.layers.attention.sparse_mla_attention import (
    DCPGatherWorkspace,
    dcp_prefill_gather_shard_rows,
)
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FUSED_MOE_UNQUANTIZED_CONFIG,
    FusedMoEConfig,
    FusedMoEParallelConfig,
    RoutingMethodType,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize.flashinfer_rdma import (
    FlashInferRdmaPrepareAndFinalize,
    flush_pending_chunk_combine,
    has_pending_chunk_combine,
    pop_pending_chunk_combine,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceDelegate,
)
from vllm.v1.worker import gpu_worker

# ---------------------------------------------------------------------------
# Patch 1 + Patch 5: gpu_worker eager empty_cache & physical memory telemetry
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("enforce_eager", [True, False])
def test_gpu_worker_eager_empty_cache_and_physical_memory_log(
    monkeypatch: pytest.MonkeyPatch, enforce_eager: bool
) -> None:
    empty_cache_calls: list[str] = []
    info_logs: list[str] = []

    monkeypatch.setattr(
        gpu_worker, "get_pp_group", lambda: SimpleNamespace(is_last_rank=True)
    )
    monkeypatch.setattr(gpu_worker, "kernel_warmup", lambda worker: None)
    monkeypatch.setattr(gpu_worker, "freeze_gc_heap", lambda: None)
    monkeypatch.setattr(gpu_worker, "set_random_seed", lambda *args: None)
    monkeypatch.setattr(gpu_worker, "log_cute_dsl_cache_stats", lambda: None)
    monkeypatch.setattr(gpu_worker, "enable_gpu_sync_check", lambda: None)
    monkeypatch.setattr(gpu_worker, "maybe_attach_gc_debug_callback", lambda: None)
    monkeypatch.setattr(gpu_worker, "maybe_save_startup_plan", lambda *args: None)
    monkeypatch.setattr(
        torch.accelerator,
        "empty_cache",
        lambda: empty_cache_calls.append("empty_cache"),
    )

    GiB = 1024**3
    monkeypatch.setattr(
        gpu_worker, "device_memory_info", lambda dev: (12 * GiB, 95 * GiB)
    )
    monkeypatch.setattr(
        torch.accelerator, "memory_allocated", lambda dev=None: 74 * GiB
    )
    monkeypatch.setattr(
        torch.accelerator, "memory_reserved", lambda dev=None: 76 * GiB
    )
    monkeypatch.setattr(
        gpu_worker.logger,
        "info",
        lambda msg, *args: info_logs.append(msg % args if args else str(msg)),
    )

    compilation_config = SimpleNamespace(
        mode=gpu_worker.CompilationMode.NONE,
        compilation_time=0.0,
        encoder_compilation_time=0.0,
    )
    worker = SimpleNamespace(
        device=torch.device("cpu"),
        vllm_config=SimpleNamespace(
            compilation_config=compilation_config,
            kernel_config=SimpleNamespace(enable_jit_warmup=False),
        ),
        cache_config=SimpleNamespace(
            enable_extensible_kv_cache=False,
            kv_cache_memory_bytes=None,
            resolved_gpu_memory_utilization=0.848,
        ),
        model_config=SimpleNamespace(enforce_eager=enforce_eager, seed=0),
        parallel_config=SimpleNamespace(data_parallel_index=0),
        scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=64),
        compilation_config=compilation_config,
        gc_controller=SimpleNamespace(freeze_enabled=False),
        init_snapshot=SimpleNamespace(free_memory=90 * GiB, total_memory=95 * GiB),
        requested_memory=80 * GiB,
        total_consumed=75 * GiB,
        peak_activation_memory=1 * GiB,
        available_kv_cache_memory_bytes=4 * GiB,
        model_runner=SimpleNamespace(
            is_pooling_model=False,
            maybe_remove_all_loras=lambda lora_config: None,
            lora_config=None,
            capture_model=lambda: 0,
            _dummy_run=lambda num_tokens, skip_eplb: (None, torch.zeros(num_tokens)),
            _dummy_sampler_run=lambda hidden_states: None,
        ),
        _get_cudagraph_capture_context=lambda: nullcontext(),
        _maybe_activate_jit_monitor=lambda: None,
    )

    gpu_worker.Worker._compile_or_warm_up_model(worker)

    if enforce_eager:
        assert len(empty_cache_calls) == 2
    else:
        assert len(empty_cache_calls) == 0

    mem_logs = [m for m in info_logs if "Actual usage is" in m]
    assert len(mem_logs) == 1
    assert (
        "Post-warmup physical memory: 83.0/95.0 GiB used "
        "(12.0 GiB free; init baseline=5.0 GiB, "
        "torch allocated=74.0 GiB, torch reserved=76.0 GiB)."
    ) in mem_logs[0]


# ---------------------------------------------------------------------------
# Patch 2: 3-slot full-duplex compact 2-slot recv_x / recv_scales reuse
# ---------------------------------------------------------------------------


class _CompactDispatchResult(NamedTuple):
    data: torch.Tensor
    scales: torch.Tensor
    counts: torch.Tensor
    handle: Any
    recv_hook: Any


class _CompactCombineResult(NamedTuple):
    data: torch.Tensor
    recv_hook: Any


class _SimCompactHandle:
    def __init__(
        self,
        src_info: torch.Tensor,
        ranges: torch.Tensor,
        expert_offsets: torch.Tensor,
    ):
        self.src_info = src_info
        self.ranges = ranges
        self.expert_offsets = expert_offsets


class _SimCompactRdmaBuffer:
    """Compact-capable CPU simulator for FlashInfer RdmaMoeAlltoAll."""

    def __init__(
        self,
        *,
        capacity: int,
        hidden: int,
        num_experts: int,
        slot_name: str,
        timeline: list[tuple[Any, ...]] | None = None,
        active_stream_getter: Any = None,
    ):
        self.num_ranks = 1
        self.num_max_dispatch_tokens_per_rank = capacity
        self.hidden = hidden
        self.num_experts = num_experts
        self.dispatch_dtype = "bf16"
        self.communication_dtype = "bf16"
        self.combine_reduction = "fp32"
        self.dispatch_layout = None
        self.device = torch.device("cpu")
        self.slot_name = slot_name
        self._timeline = timeline
        self._active_stream_getter = active_stream_getter
        self.dispatch_out_ptrs: list[tuple[int, int, int, int]] = []
        self.combine_calls: int = 0

    def _stream(self) -> str:
        return (
            "default"
            if self._active_stream_getter is None
            else str(self._active_stream_getter())
        )

    def dispatch(
        self,
        x: torch.Tensor,
        topk_idx: torch.Tensor,
        *,
        x_scales: torch.Tensor | None = None,
        input_dtype: str = "bf16",
        output_dtype: str = "wire",
        nvfp4_global_scale: float = 256.0,
        topk_weights: torch.Tensor | None = None,
        out: tuple[torch.Tensor, ...] | None = None,
        return_recv_hook: bool = False,
        compact: bool = False,
    ) -> _CompactDispatchResult:
        assert compact is True
        assert out is not None and len(out) == 6
        recv_x, recv_scales, counts, src_info, ranges, expert_offsets = out
        self.dispatch_out_ptrs.append(
            (
                recv_x.data_ptr(),
                recv_scales.data_ptr(),
                src_info.data_ptr(),
                expert_offsets.data_ptr(),
            )
        )
        if self._timeline is not None:
            self._timeline.append(
                (
                    "dispatch",
                    self._stream(),
                    self.slot_name,
                    recv_x.data_ptr(),
                    src_info.data_ptr(),
                )
            )

        counts.zero_()
        src_info.fill_(-1)
        ranges.zero_()
        # Populate compact rows grouped by expert e in [0, num_experts).
        per_expert_rows: list[list[int]] = [[] for _ in range(self.num_experts)]
        for t in range(x.shape[0]):
            for k in range(topk_idx.shape[1]):
                e = int(topk_idx[t, k].item())
                if 0 <= e < self.num_experts:
                    per_expert_rows[e].append(t)

        offset = 0
        expert_offsets[0] = 0
        for e in range(self.num_experts):
            toks = per_expert_rows[e]
            counts[e] = len(toks)
            ranges[e, 0] = len(toks)
            for t in toks:
                recv_x[offset].copy_(x[t])
                src_info[offset] = t
                offset += 1
            expert_offsets[e + 1] = offset

        handle = _SimCompactHandle(src_info, ranges, expert_offsets)
        return _CompactDispatchResult(recv_x, recv_scales, counts, handle, None)

    def combine(
        self,
        x: torch.Tensor,
        handle: _SimCompactHandle,
        *,
        topk_idx: torch.Tensor | None = None,
        topk_weights: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
        accumulate: bool = False,
        return_recv_hook: bool = False,
        **kwargs: Any,
    ) -> _CompactCombineResult:
        # Combine reads ONLY down_output `x` and `handle.(src_info, expert_offsets)`,
        # NEVER `recv_x` or `recv_scales`.
        assert topk_idx is not None and topk_weights is not None
        self.combine_calls += 1
        if self._timeline is not None:
            self._timeline.append(
                (
                    "combine",
                    self._stream(),
                    self.slot_name,
                    handle.src_info.data_ptr(),
                )
            )
        assert out is not None
        acc = (
            out.float().clone()
            if accumulate
            else torch.zeros(out.shape, dtype=torch.float32, device=out.device)
        )
        for e in range(self.num_experts):
            s = int(handle.expert_offsets[e].item())
            end = int(handle.expert_offsets[e + 1].item())
            for r in range(s, end):
                tok = int(handle.src_info[r].item())
                w = 0.0
                for k in range(topk_idx.shape[1]):
                    if int(topk_idx[tok, k].item()) == e:
                        w += float(topk_weights[tok, k].item())
                acc[tok] += x[r].float() * w
        out.copy_(acc.to(out.dtype))
        return _CompactCombineResult(out, None)


class _CompactBatchedExperts(mk.FusedMoEExpertsModular):
    """Minimal compact-layout batched MoE experts for CPU parity tests."""

    def __init__(
        self,
        moe_config: FusedMoEConfig,
        compact_rows: int,
        *,
        timeline: list[tuple[Any, ...]] | None = None,
        active_stream_getter: Any = None,
    ):
        super().__init__(
            moe_config,
            FUSED_MOE_UNQUANTIZED_CONFIG,
            max_num_tokens=compact_rows,
            num_dispatchers=1,
        )
        self._compact_rows = compact_rows
        self._timeline = timeline
        self._active_stream_getter = active_stream_getter

    @staticmethod
    def activation_format():
        return mk.FusedMoEActivationFormat.BatchedExperts

    @staticmethod
    def _supports_current_device() -> bool:
        return True

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return True

    @staticmethod
    def _supports_quant_scheme(*args: Any, **kwargs: Any) -> bool:
        return True

    @staticmethod
    def _supports_activation(*args: Any, **kwargs: Any) -> bool:
        return True

    @staticmethod
    def _supports_parallel_config(*args: Any, **kwargs: Any) -> bool:
        return True

    def supports_chunking(self) -> bool:
        return False

    def supports_expert_map(self) -> bool:
        return False

    def finalize_weight_and_reduce_impl(self):
        return TopKWeightAndReduceDelegate()

    def moe_problem_size(
        self,
        a1: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> tuple[int, int, int, int, int]:
        return (w1.size(0), a1.size(0), w1.size(1), a1.size(-1), topk_ids.size(1))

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
    ):
        return (
            (self._compact_rows, K),
            (self._compact_rows, N),
            (self._compact_rows, K),
        )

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
    ) -> torch.Tensor:
        assert expert_tokens_meta is not None
        assert expert_tokens_meta.expert_offsets is not None
        if self._timeline is not None:
            s = (
                "default"
                if self._active_stream_getter is None
                else str(self._active_stream_getter())
            )
            self._timeline.append(("moe", s, hidden_states.data_ptr()))
        offsets = expert_tokens_meta.expert_offsets
        for e in range(global_num_experts):
            s = int(offsets[e].item())
            end = int(offsets[e + 1].item())
            if end > s:
                # Deterministic per-expert linear transform: y = x * (1 + 0.1*e)
                output[s:end].copy_(
                    (hidden_states[s:end].float() * (1.0 + 0.1 * e)).to(output.dtype)
                )
        return output


def _make_compact_moe_config(
    num_experts: int, top_k: int, hidden: int, inter: int, max_tokens: int
) -> FusedMoEConfig:
    return FusedMoEConfig(
        num_experts=num_experts,
        experts_per_token=top_k,
        hidden_dim=hidden,
        intermediate_size=inter,
        intermediate_size_per_partition=inter,
        num_local_experts=num_experts,
        num_logical_experts=num_experts,
        activation=MoEActivation.SILU,
        device=torch.device("cpu"),
        routing_method=RoutingMethodType.Renormalize,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        in_dtype=torch.bfloat16,
        max_num_tokens=max_tokens,
    )


def test_full_duplex_2slot_recv_payload_prealloc_dedup_and_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """3-slot full-duplex compact preallocation allocates ONLY 2 recv_x/recv_scales
    payload tensors and 3 metadata tuples across 20 shared layers, and cleans up
    all keys on `_disable_compact_dispatch()`."""
    monkeypatch.setattr(
        FlashInferRdmaPrepareAndFinalize,
        "supports_compact_dispatch",
        staticmethod(lambda: True),
    )
    chunk_cap = 4
    hidden = 4096
    num_experts = 8
    top_k = 2
    shared_cache: dict[tuple[Any, ...], tuple[torch.Tensor, ...]] = {}
    bufs = tuple(
        _SimCompactRdmaBuffer(
            capacity=chunk_cap,
            hidden=hidden,
            num_experts=num_experts,
            slot_name=f"s{i}",
        )
        for i in range(3)
    )
    layers = [
        FlashInferRdmaPrepareAndFinalize(
            buffers=bufs,
            max_tokens_per_rank=chunk_cap,
            num_dispatchers=1,
            chunk_pipeline=True,
            compact_dispatch=True,
            experts_per_token=top_k,
            pipeline_dispatch_out_cache=shared_cache,
        )
        for _ in range(20)
    ]

    payload_keys = [k for k in shared_cache if k[0] == "__fd_recv_payload__"]
    meta_keys = [k for k in shared_cache if k[0] == "__fd_recv_meta__"]
    assert len(payload_keys) == 2
    assert len(meta_keys) == 3
    assert len(shared_cache) == 5

    # Verify recv_x payload pointers are distinct across the 2 payload slots,
    # and meta src_info pointers are distinct across all 3 buffer slots.
    p0 = shared_cache[payload_keys[0]][0].data_ptr()
    p1 = shared_cache[payload_keys[1]][0].data_ptr()
    assert p0 != p1
    meta_src_ptrs = {shared_cache[k][1].data_ptr() for k in meta_keys}
    assert len(meta_src_ptrs) == 3

    # Fallback cleanup pops all compact prealloc entries.
    layers[0]._disable_compact_dispatch_fallback("test fallback")
    assert all(k[0] != "__fd_recv_payload__" for k in shared_cache)
    assert all(k[0] != "__fd_recv_meta__" for k in shared_cache)


@pytest.mark.parametrize("num_chunks", [1, 2, 3, 4, 5])
def test_full_duplex_2slot_recv_payload_bit_exact_and_slot_mapping(
    monkeypatch: pytest.MonkeyPatch, num_chunks: int
) -> None:
    """Verify bit-exact output and exact (buf_slot=c%3, recv_slot=c%2) mapping
    for c=0..num_chunks-1 with zero aliasing."""
    monkeypatch.setattr(
        FlashInferRdmaPrepareAndFinalize,
        "supports_compact_dispatch",
        staticmethod(lambda: True),
    )
    if num_chunks == 1:
        monkeypatch.setenv("VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_SINGLE_CHUNK", "1")
    torch.manual_seed(100 + num_chunks)
    chunk_cap = 4
    num_tokens = chunk_cap * num_chunks
    hidden = 4096
    inter = 32
    num_experts = 8
    top_k = 2
    compact_rows = FlashInferRdmaPrepareAndFinalize.compact_output_rows(
        num_experts=num_experts, world_size=1, capacity=chunk_cap, top_k=top_k
    )

    a1 = torch.randn((num_tokens, hidden), dtype=torch.bfloat16) * 0.25
    w1 = torch.zeros((num_experts, inter, hidden), dtype=torch.bfloat16)
    w2 = torch.zeros((num_experts, hidden, inter), dtype=torch.bfloat16)
    topk_ids = torch.stack(
        [
            torch.arange(num_tokens, dtype=torch.int32) % num_experts,
            (torch.arange(num_tokens, dtype=torch.int32) + 3) % num_experts,
        ],
        dim=-1,
    )
    topk_weights = torch.softmax(torch.randn((num_tokens, top_k)), dim=-1)

    # Exact FP32-accumulated reference computed directly without chunking
    ref = torch.zeros_like(a1)
    for t in range(num_tokens):
        acc = torch.zeros(hidden, dtype=torch.float32)
        for e in range(num_experts):
            w = 0.0
            for k in range(top_k):
                if int(topk_ids[t, k].item()) == e:
                    w += float(topk_weights[t, k].item())
            if w != 0.0:
                y = (a1[t].float() * (1.0 + 0.1 * e)).to(torch.bfloat16)
                acc += y.float() * w
        ref[t] = acc.to(torch.bfloat16)

    timeline: list[tuple[Any, ...]] = []
    cache: dict[tuple[Any, ...], tuple[torch.Tensor, ...]] = {}
    bufs = tuple(
        _SimCompactRdmaBuffer(
            capacity=chunk_cap,
            hidden=hidden,
            num_experts=num_experts,
            slot_name=f"s{i}",
            timeline=timeline,
        )
        for i in range(3)
    )
    pf = FlashInferRdmaPrepareAndFinalize(
        buffers=bufs,
        max_tokens_per_rank=chunk_cap,
        num_dispatchers=1,
        chunk_pipeline=True,
        compact_dispatch=True,
        experts_per_token=top_k,
        pipeline_dispatch_out_cache=cache,
    )
    moe_cfg = _make_compact_moe_config(num_experts, top_k, hidden, inter, num_tokens)
    experts = _CompactBatchedExperts(moe_cfg, compact_rows, timeline=timeline)
    out = torch.empty_like(a1)
    pf.run_chunk_pipeline(
        output=out,
        a1=a1,
        w1=w1,
        w2=w2,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        activation=MoEActivation.SILU,
        global_num_experts=num_experts,
        local_num_experts=num_experts,
        expert_map=None,
        fused_experts=experts,
        chunk_cap=chunk_cap,
        num_chunks=num_chunks,
    )

    torch.testing.assert_close(out, ref, rtol=0.0, atol=0.0)

    # Extract dispatch events in step order and verify exact (c%3, c%2) mapping
    dispatches = [e for e in timeline if e[0] == "dispatch"]
    assert len(dispatches) == num_chunks
    payload_ptrs = {
        k[1]: v[0].data_ptr() for k, v in cache.items() if k[0] == "__fd_recv_payload__"
    }
    meta_src_ptrs = {
        id(bufs[i]): next(
            v[1].data_ptr()
            for k, v in cache.items()
            if k[0] == "__fd_recv_meta__" and k[1] == id(bufs[i])
        )
        for i in range(3)
    }
    for c, ev in enumerate(dispatches):
        _, _, slot_name, recv_ptr, src_ptr = ev
        assert slot_name == f"s{c % 3}"
        assert recv_ptr == payload_ptrs[c % 2]
        assert src_ptr == meta_src_ptrs[id(bufs[c % 3])]


@pytest.mark.parametrize("use_moe_green_stream", [False, True])
def test_full_duplex_2slot_recv_payload_event_ordering_and_acyclic_dag(
    monkeypatch: pytest.MonkeyPatch, use_moe_green_stream: bool
) -> None:
    """Verify exact CUDA stream/event ordering for c=0,1,2,3,4 under 2-slot
    recv_x/recv_scales reuse:
    - Every D(k) for k>=2 waits on ev_moe[k-2] AFTER ev_moe[k-2] is recorded
    - Every D(k) for k>=3 waits on ev_c[k-3] AFTER ev_c[k-3] is recorded
    - Full intra-stream + inter-stream dependency graph is a strict DAG (0 cycles).
    """
    monkeypatch.setattr(
        FlashInferRdmaPrepareAndFinalize,
        "supports_compact_dispatch",
        staticmethod(lambda: True),
    )
    chunk_cap = 4
    num_chunks = 5
    num_tokens = chunk_cap * num_chunks
    hidden = 4096
    inter = 32
    num_experts = 8
    top_k = 2
    compact_rows = FlashInferRdmaPrepareAndFinalize.compact_output_rows(
        num_experts=num_experts, world_size=1, capacity=chunk_cap, top_k=top_k
    )

    a1 = torch.randn((num_tokens, hidden), dtype=torch.bfloat16) * 0.2
    w1 = torch.zeros((num_experts, inter, hidden), dtype=torch.bfloat16)
    w2 = torch.zeros((num_experts, hidden, inter), dtype=torch.bfloat16)
    topk_ids = torch.stack(
        [
            torch.arange(num_tokens, dtype=torch.int32) % num_experts,
            (torch.arange(num_tokens, dtype=torch.int32) + 1) % num_experts,
        ],
        dim=-1,
    )
    topk_weights = torch.full((num_tokens, top_k), 0.5, dtype=torch.float32)

    trace: list[tuple[Any, ...]] = []
    active_stream = ["compute"]

    class _FakeEvent:
        def __init__(self, name: str):
            self.name = name

        def record(self, stream: Any) -> None:
            trace.append(("record", stream.name, self.name))

        def wait(self) -> None:
            trace.append(("wait_fn", "compute", self.name))

    class _FakeStream:
        def __init__(self, name: str):
            self.name = name

        def wait_event(self, ev: _FakeEvent) -> None:
            trace.append(("wait", self.name, ev.name))

    @contextlib.contextmanager
    def _fake_stream_ctx(s: _FakeStream):
        prev = active_stream[0]
        active_stream[0] = s.name
        try:
            yield
        finally:
            active_stream[0] = prev

    comp_s = _FakeStream("compute")
    disp_s = _FakeStream("disp")
    comb_s = _FakeStream("comb")
    moe_s = _FakeStream("moe") if use_moe_green_stream else None

    bufs = tuple(
        _SimCompactRdmaBuffer(
            capacity=chunk_cap,
            hidden=hidden,
            num_experts=num_experts,
            slot_name=f"s{i}",
            timeline=trace,
            active_stream_getter=lambda: active_stream[0],
        )
        for i in range(3)
    )
    cache: dict[tuple[Any, ...], tuple[torch.Tensor, ...]] = {}
    pf = FlashInferRdmaPrepareAndFinalize(
        buffers=bufs,
        max_tokens_per_rank=chunk_cap,
        num_dispatchers=1,
        chunk_pipeline=True,
        compact_dispatch=True,
        experts_per_token=top_k,
        pipeline_comm_stream=disp_s,  # type: ignore[arg-type]
        pipeline_combine_stream=comb_s,  # type: ignore[arg-type]
        pipeline_moe_stream=moe_s,  # type: ignore[arg-type]
        pipeline_comm_disjoint=use_moe_green_stream,
        pipeline_dispatch_out_cache=cache,
    )
    pf._ev_prep_done = _FakeEvent("ev_prep")  # type: ignore[assignment]
    pf._ev_rest_quant_done = _FakeEvent("ev_rest_q")  # type: ignore[assignment]
    pf._ev_moe_entry = _FakeEvent("ev_moe_entry")  # type: ignore[assignment]
    pf._ev_chunk_d = [_FakeEvent(f"ev_d{i}") for i in range(num_chunks)]  # type: ignore[assignment]
    pf._ev_chunk_moe = [_FakeEvent(f"ev_moe{i}") for i in range(num_chunks)]  # type: ignore[assignment]
    pf._ev_chunk_c = [_FakeEvent(f"ev_c{i}") for i in range(num_chunks)]  # type: ignore[assignment]

    moe_cfg = _make_compact_moe_config(num_experts, top_k, hidden, inter, num_tokens)
    experts = _CompactBatchedExperts(
        moe_cfg,
        compact_rows,
        timeline=trace,
        active_stream_getter=lambda: active_stream[0],
    )
    out = torch.empty_like(a1)
    with (
        mock.patch.object(pf, "_use_pipeline_cuda_streams", return_value=True),
        mock.patch(
            "vllm.model_executor.layers.fused_moe.prepare_finalize.flashinfer_rdma."
            "current_stream",
            return_value=comp_s,
        ),
        mock.patch("torch.cuda.stream", side_effect=_fake_stream_ctx),
    ):
        res = pf.run_chunk_pipeline(
            output=out,
            a1=a1,
            w1=w1,
            w2=w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=MoEActivation.SILU,
            global_num_experts=num_experts,
            local_num_experts=num_experts,
            expert_map=None,
            fused_experts=experts,
            chunk_cap=chunk_cap,
            num_chunks=num_chunks,
            defer_last_combine=True,
        )

    assert res is out

    # 1. Verify every wait_event happens STRICTLY AFTER its matching record
    #    (proving no unrecorded/stale CUDA event waits).
    recorded_at: dict[str, int] = {}
    for idx, entry in enumerate(trace):
        if entry[0] == "record":
            recorded_at[entry[2]] = idx
        elif entry[0] == "wait":
            ev_name = entry[2]
            assert ev_name in recorded_at, f"waited on unrecorded event {ev_name}"
            assert recorded_at[ev_name] < idx, (
                f"waited on {ev_name} at {idx} before record at {recorded_at[ev_name]}"
            )

    # 2. Verify exact WAR waits before each D(k) for k in {2, 3, 4}:
    dispatch_indices = [i for i, e in enumerate(trace) if e[0] == "dispatch"]
    assert len(dispatch_indices) == num_chunks
    for k in range(2, num_chunks):
        wait_moe = ("wait", "disp", f"ev_moe{k - 2}")
        assert wait_moe in trace
        assert trace.index(wait_moe) < dispatch_indices[k]
    for k in range(3, num_chunks):
        wait_c = ("wait", "disp", f"ev_c{k - 3}")
        assert wait_c in trace
        assert trace.index(wait_c) < dispatch_indices[k]

    # 3. Formal DAG acyclicity check via Kahn's topological sort over all
    #    intra-stream FIFO edges + inter-stream record->wait edges.
    adj: dict[int, list[int]] = defaultdict(list)
    indeg: dict[int, int] = {i: 0 for i in range(len(trace))}
    last_on_stream: dict[str, int] = {}
    last_record_of: dict[str, int] = {}

    def _add_edge(u: int, v: int) -> None:
        adj[u].append(v)
        indeg[v] += 1

    for idx, entry in enumerate(trace):
        stream_name = entry[1]
        if stream_name in last_on_stream:
            _add_edge(last_on_stream[stream_name], idx)
        last_on_stream[stream_name] = idx
        if entry[0] == "record":
            last_record_of[entry[2]] = idx
        elif entry[0] == "wait":
            _add_edge(last_record_of[entry[2]], idx)

    q = deque(i for i, d in indeg.items() if d == 0)
    visited = 0
    while q:
        u = q.popleft()
        visited += 1
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    assert visited == len(trace), "Dependency graph has a deadlock cycle!"

    assert has_pending_chunk_combine()
    pending = pop_pending_chunk_combine(res)
    assert pending is not None and pending.done_event.name == "ev_c4"
    flush_pending_chunk_combine()


# ---------------------------------------------------------------------------
# Patch 3: PcieDmaRing eager replay trimming under eager_epoch / non-DBO
# ---------------------------------------------------------------------------


def _install_fake_b12x(
    monkeypatch: pytest.MonkeyPatch,
    *,
    eager_epoch_enabled: bool,
    accept_max_elements: bool = True,
) -> tuple[list[dict[str, Any]], list[tuple[int, ...]]]:
    eager_calls: list[dict[str, Any]] = []
    sharded_calls: list[tuple[int, ...]] = []

    class FakeRuntime:
        def __init__(self, **kwargs):
            self.min_bytes = 0
            self.eager_epoch_enabled = eager_epoch_enabled

        if accept_max_elements:

            def prepare_eager_replay(
                self, dtype, *, plan, max_elements=None, extra_elements=()
            ):
                eager_calls.append(
                    {
                        "dtype": dtype,
                        "max_elements": max_elements,
                        "extra_elements": tuple(extra_elements),
                    }
                )

        else:

            def prepare_eager_replay(self, dtype, *, plan, extra_elements=()):
                eager_calls.append(
                    {
                        "dtype": dtype,
                        "max_elements": None,
                        "extra_elements": tuple(extra_elements),
                    }
                )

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
    fake_pcie_dma.SUPPORTED_WORLD_SIZES = (2, 4, 8)  # type: ignore[attr-defined]
    fake_prep = types.ModuleType("b12x.comm.pcie._dma_preparation")
    fake_prep.prepared_call = lambda state, inp, out: object()  # type: ignore[attr-defined]
    fake_preparation = types.ModuleType("b12x.preparation")
    fake_preparation.PreparationSession = FakeSession  # type: ignore[attr-defined]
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

    monkeypatch.setattr(dist, "get_world_size", lambda group: 8)
    monkeypatch.setattr(
        dist,
        "all_gather_object",
        lambda out, obj, group=None: out.__setitem__(slice(None), [False] * len(out)),
    )
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda dev: None)
    monkeypatch.setattr(torch.cuda, "Stream", lambda device, priority: object())
    monkeypatch.setattr(
        pcie_dma_ring, "_probe_sharded_retarget_host_only", lambda *args: False
    )
    return eager_calls, sharded_calls


def test_pcie_dma_ring_skips_eager_replay_when_ar_off_and_eager_epoch_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("VLLM_PCIE_DMA_SHARDED_EAGER_REPLAY", raising=False)
    eager_calls, sharded_calls = _install_fake_b12x(
        monkeypatch, eager_epoch_enabled=True
    )
    ring = PcieDmaRing(
        group=object(),  # type: ignore[arg-type]
        device=torch.device("cpu"),
        all_reduce_min_bytes=0,
        sharded_min_bytes=1 << 20,
        max_bytes=256 << 20,
        shard_numels=(2048 * 7168,),
        rs_codec="fp4_ring",
        ag_codec="fp4_ring",
        allow_large_ar_eager_replay=False,
    )
    assert not ring.disabled
    assert ring._disable_sharded_eager_replay is True
    assert sharded_calls == []
    assert eager_calls == []


def test_pcie_dma_ring_caps_ar_eager_replay_to_small_buckets_on_non_dbo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Production 4P config (all_reduce=True, eager_epoch=True, enable_dbo=False):
    skips sharded replay and caps prepare_eager_replay to <=40 MiB small buckets
    (28 MiB x 2 = 56 MiB instead of 512 MiB, saving 456 MiB)."""
    monkeypatch.delenv("VLLM_PCIE_DMA_SHARDED_EAGER_REPLAY", raising=False)
    eager_calls, sharded_calls = _install_fake_b12x(
        monkeypatch, eager_epoch_enabled=True
    )
    hidden = 7168
    replay_numels = tuple(hidden * (1 << i) for i in range(15))
    ring = PcieDmaRing(
        group=object(),  # type: ignore[arg-type]
        device=torch.device("cpu"),
        all_reduce_min_bytes=512 << 10,
        sharded_min_bytes=1 << 20,
        max_bytes=256 << 20,
        replay_numels=replay_numels,
        shard_numels=(2048 * hidden,),
        rs_codec="fp4_ring",
        ag_codec="fp4_ring",
        ar_codec="i8",
        allow_large_ar_eager_replay=False,
    )
    assert not ring.disabled
    assert ring._disable_sharded_eager_replay is True
    assert sharded_calls == []
    assert len(eager_calls) == 1
    assert eager_calls[0]["max_elements"] == 2048 * hidden  # 28 MiB, not 256 MiB
    assert all(n * 2 <= (40 << 20) for n in eager_calls[0]["extra_elements"])


def test_pcie_dma_ring_preserves_full_replay_for_dbo_and_env_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. DBO enabled -> keeps full max_elements=None even when sharded replay off
    monkeypatch.delenv("VLLM_PCIE_DMA_SHARDED_EAGER_REPLAY", raising=False)
    eager_calls, sharded_calls = _install_fake_b12x(
        monkeypatch, eager_epoch_enabled=True
    )
    hidden = 7168
    PcieDmaRing(
        group=object(),  # type: ignore[arg-type]
        device=torch.device("cpu"),
        all_reduce_min_bytes=512 << 10,
        sharded_min_bytes=1 << 20,
        max_bytes=256 << 20,
        replay_numels=(2048 * hidden, 8192 * hidden),
        shard_numels=(2048 * hidden,),
        rs_codec="fp4_ring",
        ar_codec="i8",
        allow_large_ar_eager_replay=True,
    )
    assert sharded_calls == []
    assert len(eager_calls) == 1
    assert eager_calls[0]["max_elements"] is None
    assert 8192 * hidden in eager_calls[0]["extra_elements"]

    # 2. Explicit VLLM_PCIE_DMA_SHARDED_EAGER_REPLAY=1 overrides eager_epoch auto-off
    monkeypatch.setenv("VLLM_PCIE_DMA_SHARDED_EAGER_REPLAY", "1")
    eager_calls2, sharded_calls2 = _install_fake_b12x(
        monkeypatch, eager_epoch_enabled=True
    )
    PcieDmaRing(
        group=object(),  # type: ignore[arg-type]
        device=torch.device("cpu"),
        all_reduce_min_bytes=0,
        sharded_min_bytes=1 << 20,
        max_bytes=256 << 20,
        shard_numels=(2048 * hidden,),
        rs_codec="fp4_ring",
        allow_large_ar_eager_replay=False,
    )
    assert sharded_calls2 == [(2048 * hidden,)]
    assert len(eager_calls2) == 1
    assert eager_calls2[0]["max_elements"] is None


# ---------------------------------------------------------------------------
# Patch 4: VLLM_DCP_GATHER_MAX_TOKENS caps MLA + Indexer DCP workspaces
# ---------------------------------------------------------------------------


def test_dcp_gather_max_tokens_caps_initial_alloc_and_preserves_growth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=1_048_576),
        cache_config=CacheConfig(block_size=64),
        kv_transfer_config=None,
        parallel_config=ParallelConfig(
            tensor_parallel_size=8,
            decode_context_parallel_size=8,
            cp_kv_cache_interleave_size=64,
            _allow_auto_resolve_cp_interleave_size=False,
            distributed_executor_backend="external_launcher",
        ),
    )

    # Default cap = 262144 -> 32768 + 1024 = 33792 shard rows (~234 MiB combined
    # vs ~894 MiB at 1M, saving ~660 MiB).
    monkeypatch.delenv("VLLM_DCP_GATHER_MAX_TOKENS", raising=False)
    mla_256k = dcp_prefill_gather_shard_rows(cfg)  # type: ignore[arg-type]
    idx_256k = dcp_indexer_gather_shard_rows(cfg)  # type: ignore[arg-type]
    assert mla_256k == 33_792
    assert idx_256k == 33_792

    # Uncapped (=0) -> full 1M context (131072 + 1024 = 132096 shard rows).
    monkeypatch.setenv("VLLM_DCP_GATHER_MAX_TOKENS", "0")
    assert dcp_prefill_gather_shard_rows(cfg) == 132_096  # type: ignore[arg-type]
    assert dcp_indexer_gather_shard_rows(cfg) == 132_096  # type: ignore[arg-type]

    # Custom cap (=524288) -> 65536 + 1024 = 66560 shard rows.
    monkeypatch.setenv("VLLM_DCP_GATHER_MAX_TOKENS", "524288")
    assert dcp_prefill_gather_shard_rows(cfg) == 66_560  # type: ignore[arg-type]
    assert dcp_indexer_gather_shard_rows(cfg) == 66_560  # type: ignore[arg-type]

    # Verify both workspaces still grow cleanly beyond the initial cap on demand.
    mla_ws = DCPGatherWorkspace(
        shard_rows=64, world_size=8, row_bytes=16, slots=1, device="cpu"
    )
    shard, gathered = mla_ws.get_slot(0, 192)
    assert shard.shape == (192, 16)
    assert gathered.shape == (8 * 192, 16)

    idx_ws = IndexerDCPGatherWorkspace(
        shard_rows=64, world_size=8, row_bytes=16, slots=1, device="cpu"
    )
    idx_shard, idx_gathered = idx_ws.get_slot(0, 192)
    assert idx_shard.shape == (192, 16)
    assert idx_gathered.shape == (8 * 192, 16)
