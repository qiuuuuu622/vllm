# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for SM120 DSA MLA KV all_gather_into overlap."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

import vllm.envs as envs
from vllm.config import CUDAGraphMode
from vllm.model_executor.kernels.attention.dsa.dcp_indexer_kv_gather import (
    DCPIndexerKVGatherMetadata,
)
from vllm.model_executor.layers.attention.sparse_mla_attention import (
    DCPPrefillGather,
)
from vllm.model_executor.layers.sparse_indexer import prefill_gather
from vllm.model_executor.layers.sparse_indexer.scorer import IndexerScorer
from vllm.v1.attention.backends.mla import flashinfer_mla_sparse_sm120 as sm120_mod
from vllm.v1.attention.backends.mla.flashinfer_mla_sparse_sm120 import (
    FlashInferMLASparseSM120Impl,
    _DCPGatherWorkspace,
    _PendingDcpKvGather,
    sm120_mla_kv_gather_scope,
)


class _FakeStream:
    def __init__(self, name: str, trace: list[str]) -> None:
        self.name = name
        self.trace = trace

    def wait_event(self, ev: _FakeEvent) -> None:
        self.trace.append(f"{self.name}.wait_event({ev.name})")


class _FakeEvent:
    def __init__(self, name: str, trace: list[str]) -> None:
        self.name = name
        self.trace = trace

    def record(self, stream: _FakeStream) -> None:
        self.trace.append(f"{self.name}.record({stream.name})")


class _TrackedTensor:
    """Thin proxy recording `.record_stream(...)` calls on CPU unit tests."""

    def __init__(self, tensor: torch.Tensor, name: str, trace: list[str]) -> None:
        self.tensor = tensor
        self.name = name
        self.trace = trace
        self.device = tensor.device

    def record_stream(self, stream: _FakeStream) -> None:
        self.trace.append(f"{self.name}.record_stream({stream.name})")


def test_env_flag_default_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VLLM_SM120_DSA_OVERLAP_MLA_KV_GATHER", raising=False)
    assert envs.VLLM_SM120_DSA_OVERLAP_MLA_KV_GATHER is False


def test_pending_gather_stream_event_order_and_fallback() -> None:
    trace: list[str] = []
    main_stream = _FakeStream("main", trace)
    ring_stream = _FakeStream("ring", trace)
    cur_stream = [main_stream]

    @contextmanager
    def _stream_ctx(s: _FakeStream):
        prev = cur_stream[0]
        cur_stream[0] = s
        trace.append(f"enter({s.name})")
        try:
            yield
        finally:
            cur_stream[0] = prev
            trace.append(f"exit({s.name})")

    shard = _TrackedTensor(torch.zeros((64, 16), dtype=torch.uint8), "shard", trace)
    gathered = _TrackedTensor(
        torch.zeros((256, 16), dtype=torch.uint8), "gathered", trace
    )

    class _FakeRouter:
        def __init__(self, succeed: bool) -> None:
            self.succeed = succeed

        def _dma_gather_unchecked(self, s, g):
            trace.append(f"dma_ag_on({cur_stream[0].name})")
            return g if self.succeed else None

    ring = SimpleNamespace(stream=ring_stream, disabled=False)
    impl = SimpleNamespace(_pending_dcp_gather=None)
    gather = SimpleNamespace(shard_rows=64)

    with (
        patch.object(
            torch.cuda, "current_stream", side_effect=lambda _dev: cur_stream[0]
        ),
        patch.object(torch.cuda, "stream", side_effect=_stream_ctx),
    ):
        pending = _PendingDcpKvGather(
            impl=impl,  # type: ignore[arg-type]
            gather=gather,  # type: ignore[arg-type]
            shard=shard,  # type: ignore[arg-type]
            gathered=gathered,  # type: ignore[arg-type]
            ring=ring,
            router=_FakeRouter(succeed=True),
            ev_start=_FakeEvent("ev_start", trace),  # type: ignore[arg-type]
            ev_done=_FakeEvent("ev_done", trace),  # type: ignore[arg-type]
        )
        pending.start()
        pending.join()
        assert pending.started and pending.joined and pending.ok
        assert trace == [
            "ev_start.record(main)",
            "ring.wait_event(ev_start)",
            "enter(ring)",
            "dma_ag_on(ring)",
            "shard.record_stream(ring)",
            "gathered.record_stream(ring)",
            "ev_done.record(ring)",
            "exit(ring)",
            "main.wait_event(ev_done)",
            "gathered.record_stream(main)",
        ]

        # Fallback path when _dma_gather_unchecked returns None
        fb_calls: list[str] = []
        dcp_group = SimpleNamespace(
            all_gather_into=lambda g, s: fb_calls.append("fallback_ag")
        )
        pending_fb = _PendingDcpKvGather(
            impl=impl,  # type: ignore[arg-type]
            gather=gather,  # type: ignore[arg-type]
            shard=shard,  # type: ignore[arg-type]
            gathered=gathered,  # type: ignore[arg-type]
            ring=ring,
            router=_FakeRouter(succeed=False),
            ev_start=_FakeEvent("ev_s", trace),  # type: ignore[arg-type]
            ev_done=_FakeEvent("ev_d", trace),  # type: ignore[arg-type]
        )
        pending_fb.start()
        pending_fb.finish(dcp_group)
        assert fb_calls == ["fallback_ag"]


def test_prefill_gather_window_a_deep_gemm_vs_sm120_cooperative(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DEEP_GEMM overlaps MLA KV gather between DMA #1 and DMA #2;
    SM120 cooperative scorer MUST NOT launch concurrent DMA."""
    monkeypatch.setenv("VLLM_SM120_DSA_OVERLAP_MLA_KV_GATHER", "1")
    events: list[str] = []

    class _MockPending:
        def __init__(self) -> None:
            self.started = False
            self.joined = False

        def start(self) -> None:
            self.started = True
            events.append("mla_kv_dma_start")

        def join(self) -> None:
            self.joined = True
            events.append("mla_kv_dma_join")

    def _run_case(scorer_choice: IndexerScorer) -> _MockPending:
        events.clear()
        pending = _MockPending()
        kv_gather = DCPIndexerKVGatherMetadata(
            shard_req_starts=torch.tensor([0, 4], dtype=torch.int32),
            num_shard_rows=4,
            shard_rows=4,
            local_q_start=0,
            local_q_end=4,
            shard_q_rows=4,
            local_cu_seqlen_ks=torch.zeros(4, dtype=torch.int32),
            local_cu_seqlen_ke=torch.full((4,), 8, dtype=torch.int32),
            local_cu_seqlens_q=torch.tensor([0, 4], dtype=torch.int32),
            local_q_causal_offsets=torch.tensor([0], dtype=torch.int64),
            compress_ratio=1,
            cp_interleave=1,
        )
        chunk = SimpleNamespace(
            dcp_kv_gather=kv_gather,
            token_start=0,
            token_end=16,
            total_seq_lens=8,
            skip_kv_gather=False,
            block_table=torch.zeros((1, 1), dtype=torch.int32),
            local_cu_seq_lens=torch.tensor([0, 4], dtype=torch.int32),
            cu_seq_lens=torch.tensor([0, 8], dtype=torch.int32),
            max_global_seqlen_k=8,
            max_seqlen_k=8,
        )
        dcp_group = SimpleNamespace(unique_name="dcp:0", world_size=4)
        ws = SimpleNamespace(
            get_slot=lambda _slot, rows: (
                torch.zeros((rows, 132), dtype=torch.uint8),
                torch.zeros((4 * rows, 132), dtype=torch.uint8),
            )
        )

        def _fake_score(*_args, **_kwargs) -> None:
            events.append(f"score_{scorer_choice.name}")

        with (
            patch.object(prefill_gather, "get_dcp_group", return_value=dcp_group),
            patch.object(
                prefill_gather,
                "get_indexer_dcp_gather_workspace",
                return_value=ws,
            ),
            patch.object(prefill_gather, "pack_local_indexer_kv"),
            patch.object(
                prefill_gather,
                "dcp_all_gather_into",
                side_effect=lambda *a, **kw: events.append("dma1_idx_kv_ag"),
            ),
            patch.object(prefill_gather, "deinterleave_indexer_kv"),
            patch.object(
                prefill_gather,
                "all_gather_topk_indices",
                side_effect=lambda *a, **kw: events.append("dma2_topk_ag"),
            ),
            patch.object(prefill_gather, "dbo_enabled", return_value=False),
            patch.object(prefill_gather, "dbo_current_ubatch_id", return_value=0),
            patch.object(prefill_gather, "dbo_yield_count", return_value=0),
            patch.object(
                prefill_gather, "mqa_logits_use_mx_scales", return_value=False
            ),
            patch.object(
                IndexerScorer, "for_gathered_prefill", return_value=scorer_choice
            ),
            patch.object(
                IndexerScorer, "score_gathered_prefill", side_effect=_fake_score
            ),
            sm120_mla_kv_gather_scope(pending),  # type: ignore[arg-type]
        ):
            prefill_gather._run_dcp_kv_gathered_prefill_chunk(
                chunk=chunk,
                kv_cache=torch.zeros((1, 64, 132), dtype=torch.uint8),
                k_quant_full=torch.zeros((16, 128), dtype=torch.uint8),
                k_scale_full=torch.zeros((16, 4), dtype=torch.uint8),
                q_slice=torch.zeros((4, 32, 128), dtype=torch.uint8),
                q_scale_slice=None,
                weights_slice=torch.zeros((4, 32), dtype=torch.float32),
                topk_indices=torch.zeros((16, 8), dtype=torch.int32),
                quant_block_size=128,
                topk_tokens=8,
                head_dim=128,
                max_model_len=1024,
                use_fp4_cache=False,
                dcp_world_size=4,
                topk_backend="auto",
                logits_dtype=torch.float32,
                k_gathered_at=None,
                q_is_local=True,
            )
        return pending

    p_dg = _run_case(IndexerScorer.DEEP_GEMM)
    assert p_dg.started and p_dg.joined
    assert events == [
        "dma1_idx_kv_ag",
        "mla_kv_dma_start",
        "score_DEEP_GEMM",
        "mla_kv_dma_join",
        "dma2_topk_ag",
    ]

    p_coop = _run_case(IndexerScorer.SM120)
    assert not p_coop.started and not p_coop.joined
    assert events == ["dma1_idx_kv_ag", "score_SM120", "dma2_topk_ag"]


def test_resolve_guards_edge_cases(monkeypatch: pytest.MonkeyPatch) -> None:
    """Guard against CG capture/warmup, DCP=1, mixed batch, missing ring, IPC."""
    monkeypatch.setenv("VLLM_SM120_DSA_OVERLAP_MLA_KV_GATHER", "1")
    impl = FlashInferMLASparseSM120Impl.__new__(FlashInferMLASparseSM120Impl)
    impl.dcp_world_size = 4
    impl.dcp_gather_workspace = _DCPGatherWorkspace(
        shard_rows=64, world_size=4, row_bytes=528, slots=1, device="cpu"
    )
    impl._pending_dcp_gather = None
    impl._dcp_overlap_events = None

    gather = DCPPrefillGather(
        workspace_starts=torch.zeros(1, dtype=torch.int32),
        local_blocks=torch.zeros(4, dtype=torch.int32),
        local_offsets=torch.arange(4, dtype=torch.int32),
        num_rows=4,
        shard_rows=64,
        num_decode_tokens=0,
    )
    meta = SimpleNamespace(
        dcp_prefill_gather=gather, shardq=None, block_size=64
    )
    layer = SimpleNamespace(
        layer_name="layer.0",
        use_pcp=False,
        hisparse_cache=None,
        writes_kv_cache=True,
        kv_cache=torch.zeros((2, 64, 528), dtype=torch.uint8),
        _use_sparse_mha=lambda _m: False,
        projection=SimpleNamespace(kv_cache_written=lambda: False),
        _vllm_config=SimpleNamespace(kv_transfer_config=None),
    )
    fc = SimpleNamespace(
        cudagraph_runtime_mode=CUDAGraphMode.NONE,
        attn_metadata={"layer.0": meta},
        slot_mapping={"layer.0": torch.arange(4, dtype=torch.int64)},
    )
    router = SimpleNamespace(
        has_ipc=False,
        ipc_all_reduce=None,
        ipc_all_gather=None,
        can_dma_gather=lambda *_a, **_kw: True,
    )
    ring = SimpleNamespace(disabled=False, stream=None)
    dcp_group = SimpleNamespace(
        device_communicator=SimpleNamespace(pcie_dma_ring=ring, pcie=router)
    )

    with (
        patch.object(sm120_mod, "dbo_enabled", return_value=False),
        patch.object(sm120_mod, "in_cudagraph_capture_or_warmup", return_value=False),
        patch.object(sm120_mod.current_platform, "is_cuda", return_value=True),
        patch.object(
            sm120_mod.current_platform,
            "is_device_capability_family",
            return_value=True,
        ),
        patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
        patch.object(sm120_mod, "get_forward_context", return_value=fc),
        patch.object(sm120_mod, "has_kv_transfer_group", return_value=False),
        patch.object(sm120_mod, "get_dcp_group", return_value=dcp_group),
        patch.object(sm120_mod, "_is_dma_aligned_bytes", return_value=True),
    ):
        assert impl.can_overlap_dcp_kv_gather(layer) is True

        # CG warmup/capture guard
        with patch.object(
            sm120_mod, "in_cudagraph_capture_or_warmup", return_value=True
        ):
            assert impl.can_overlap_dcp_kv_gather(layer) is False

        # Mixed step guard
        meta.dcp_prefill_gather = DCPPrefillGather(
            workspace_starts=gather.workspace_starts,
            local_blocks=gather.local_blocks,
            local_offsets=gather.local_offsets,
            num_rows=4,
            shard_rows=64,
            num_decode_tokens=2,
        )
        assert impl.can_overlap_dcp_kv_gather(layer) is False
        meta.dcp_prefill_gather = gather

        # DCP=1 guard
        impl.dcp_world_size = 1
        assert impl.can_overlap_dcp_kv_gather(layer) is False
        impl.dcp_world_size = 4

        # Disabled ring guard
        ring.disabled = True
        assert impl.can_overlap_dcp_kv_gather(layer) is False
        ring.disabled = False

        # Env off guard
        monkeypatch.setenv("VLLM_SM120_DSA_OVERLAP_MLA_KV_GATHER", "0")
        assert impl.can_overlap_dcp_kv_gather(layer) is False
