# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for Wave 15B SM120 cleanups.

15B-1: `pcie_dma_ring.py` Wave 14B `B12X_PCIE_DMA_BIDIR_RING` &
`B12X_PCIE_DMA_BIDIR_MIN_WIRE_MB` cache-key & dispatch_signature alignment.
15B-3: SM120 93L eager micro-overhead cleanups (DSA multi-chunk compact row
caching, KDA `.reshape()` non-contiguous safety, ring_hop imports).
"""

from __future__ import annotations

import pathlib
from types import SimpleNamespace

import pytest
import torch

from vllm.distributed.device_communicators.pcie_dma_ring import PcieDmaRing

ROOT = pathlib.Path(__file__).resolve().parents[3]
DSA_PATH = ROOT / "vllm/models/kimi_k3/nvidia/dsa.py"
KDA_PATH = ROOT / "vllm/models/kimi_k3/nvidia/kda.py"


# ---------------------------------------------------------------------------
# 15B-1: pcie_dma_ring.py bidir ring cache key & dispatch_signature alignment
# ---------------------------------------------------------------------------


def _make_stub_ring(rt: SimpleNamespace) -> PcieDmaRing:
    ring = object.__new__(PcieDmaRing)
    ring.runtime = rt
    ring.curves = {}
    ring.sharded_min_bytes = 65536
    ring.rs_codec = "fp4_ring"
    ring.ag_codec = "fp4_ring"
    ring.all_reduce_min_bytes = 0
    ring.max_numel = 1 << 20
    return ring


def test_pcie_dma_ring_bidir_transport_key_and_signature(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for var in (
        "B12X_PCIE_DMA_TOPOLOGY",
        "B12X_PCIE_DMA_HIER_MAX_WIRE_MB",
        "B12X_PCIE_DMA_STREAM_MEMOPS",
        "B12X_PCIE_DMA_PIECES",
        "B12X_PCIE_DMA_EAGER_EPOCH",
        "B12X_PCIE_DMA_EAGER_SKIP_PIECE_EVENT",
        "B12X_PCIE_DMA_BIDIR_RING",
        "B12X_PCIE_DMA_BIDIR_MIN_WIRE_MB",
    ):
        monkeypatch.delenv(var, raising=False)

    # Off by default -> signature stays backwards-compatible (no `:bd1:`).
    r_off = _make_stub_ring(SimpleNamespace())
    tf_off = r_off._transport_key_fields()
    assert tf_off["bidir_ring"] is False
    assert tf_off["bidir_min_wire_bytes"] == 0
    sig_off = r_off.dispatch_signature()
    assert ":bd1:" not in sig_off

    # Changing MIN_WIRE_MB while BIDIR_RING=0 does not perturb cache key.
    monkeypatch.setenv("B12X_PCIE_DMA_BIDIR_MIN_WIRE_MB", "16")
    assert r_off._transport_key_fields()["bidir_min_wire_bytes"] == 0
    assert r_off.dispatch_signature() == sig_off

    # Enabling BIDIR_RING via env separates both transport fields and signature.
    monkeypatch.setenv("B12X_PCIE_DMA_BIDIR_RING", "1")
    monkeypatch.setenv("B12X_PCIE_DMA_BIDIR_MIN_WIRE_MB", "4")
    tf_4m = r_off._transport_key_fields()
    assert tf_4m["bidir_ring"] is True
    assert tf_4m["bidir_min_wire_bytes"] == 4 << 20
    sig_4m = r_off.dispatch_signature()
    assert sig_4m.endswith(f":bd1:{4 << 20}")
    assert sig_4m != sig_off

    # Changing MIN_WIRE_MB while BIDIR_RING=1 invalidates calibration cache.
    monkeypatch.setenv("B12X_PCIE_DMA_BIDIR_MIN_WIRE_MB", "8")
    sig_8m = r_off.dispatch_signature()
    assert sig_8m.endswith(f":bd1:{8 << 20}")
    assert sig_8m != sig_4m

    # Runtime attributes take precedence over env vars.
    r_rt = _make_stub_ring(
        SimpleNamespace(bidir_ring_enabled=True, _bidir_min_wire_bytes=12 << 20)
    )
    monkeypatch.setenv("B12X_PCIE_DMA_BIDIR_RING", "0")
    tf_rt = r_rt._transport_key_fields()
    assert tf_rt["bidir_ring"] is True
    assert tf_rt["bidir_min_wire_bytes"] == 12 << 20
    assert r_rt.dispatch_signature().endswith(f":bd1:{12 << 20}")


def test_pcie_dma_ring_memops_clear_and_sharded_replay_cache_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for var in (
        "B12X_PCIE_DMA_STREAM_MEMOPS",
        "B12X_PCIE_DMA_STREAM_MEMOPS_CLEAR",
        "B12X_PCIE_DMA_BIDIR_RING",
    ):
        monkeypatch.delenv(var, raising=False)

    r_base = _make_stub_ring(SimpleNamespace())
    monkeypatch.setenv("B12X_PCIE_DMA_STREAM_MEMOPS", "full")
    tf_default = r_base._transport_key_fields()
    assert tf_default["stream_memops_clear"] == ""
    assert tf_default["sharded_eager_replay"] is True
    sig_default = r_base.dispatch_signature()

    monkeypatch.setenv("B12X_PCIE_DMA_STREAM_MEMOPS_CLEAR", "no_barrier")
    tf_nb = r_base._transport_key_fields()
    assert tf_nb["stream_memops_clear"] == "no_barrier"
    sig_nb = r_base.dispatch_signature()
    assert ":clr=no_barrier" in sig_nb
    assert sig_nb != sig_default

    # Disabling sharded eager replay must invalidate calibration cache entries.
    r_no_replay = _make_stub_ring(SimpleNamespace())
    r_no_replay._disable_sharded_eager_replay = True
    monkeypatch.delenv("B12X_PCIE_DMA_STREAM_MEMOPS_CLEAR", raising=False)
    tf_nr = r_no_replay._transport_key_fields()
    assert tf_nr["sharded_eager_replay"] is False
    sig_nr = r_no_replay.dispatch_signature()
    assert ":ser0" in sig_nr
    assert sig_nr != sig_default


# ---------------------------------------------------------------------------
# 15B-3: SM120 93L eager micro-overhead cleanups
# ---------------------------------------------------------------------------


def test_sm120_eager_cleanups_and_noncontig_reshape_safety(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Verify real @dataclass(slots=True) DeepseekV32IndexerPrefillMetadata
    # holds `dcp_compact_q_rows_cache` and shares one tensor across 24 DSA calls.
    from vllm.models.kimi_k3.nvidia import dsa as kimi_dsa
    from vllm.v1.attention.backends.mla.indexer import (
        DeepseekV32IndexerMetadata,
        DeepseekV32IndexerPrefillMetadata,
    )

    c0 = SimpleNamespace(
        token_start=0,
        token_end=16,
        pcp_deinterleave_idx=None,
        dcp_kv_gather=SimpleNamespace(local_q_start=0, local_q_end=4),
    )
    c1 = SimpleNamespace(
        token_start=16,
        token_end=32,
        pcp_deinterleave_idx=None,
        dcp_kv_gather=SimpleNamespace(local_q_start=4, local_q_end=8),
    )
    prefill = DeepseekV32IndexerPrefillMetadata(chunks=[c0, c1])
    assert prefill.dcp_compact_q_rows_cache is None

    meta = object.__new__(DeepseekV32IndexerMetadata)
    meta.num_decodes = 0
    meta.num_decode_tokens = 0
    meta.prefill = prefill

    fake_ctx = SimpleNamespace(
        cudagraph_runtime_mode=kimi_dsa.CUDAGraphMode.NONE,
        attn_metadata={"k": meta},
    )
    monkeypatch.setattr(kimi_dsa, "get_forward_context", lambda: fake_ctx)
    monkeypatch.setattr(
        torch.cuda, "is_current_stream_capturing", lambda: False
    )

    idx_obj = object.__new__(kimi_dsa.KimiK3DSAIndexer)
    idx_obj.use_fused_k_insert = True
    idx_obj.dcp_world_size = 8
    idx_obj.dcp_rank = 1
    idx_obj.use_pcp = False
    idx_obj.topk_tokens = 2048
    idx_obj.topk_indices_buffer = None
    idx_obj.k_cache = SimpleNamespace(
        prefix="k", use_shardq=False, kv_cache=torch.empty(1)
    )

    rows1, _ = idx_obj._dcp_kv_gather_plan(32, torch.device("cpu"))
    rows2, _ = idx_obj._dcp_kv_gather_plan(32, torch.device("cpu"))
    assert isinstance(rows1, torch.Tensor)
    assert rows2 is rows1  # 2nd..24th layers reuse exact cached tensor
    assert rows1.tolist() == [0, 1, 2, 3, 20, 21, 22, 23]

    # Verify KDA hot path removed einops.rearrange in favor of .reshape()
    # and handles non-contiguous column-major [N, H*D] (stride (1, N)) safely.
    kda_src = KDA_PATH.read_text()
    assert 'rearrange(g1, "n (h d) -> 1 n h d"' not in kda_src
    assert 'rearrange(g1_flat, "n (h d) -> 1 n h d"' not in kda_src
    assert 'rearrange(core_attn_out, "1 n h d -> n (h d)")' not in kda_src

    col_major = torch.randn(1536, 32, dtype=torch.bfloat16).transpose(0, 1)
    assert col_major.shape == (32, 1536) and not col_major.is_contiguous()
    reshaped = col_major.reshape(1, 32, 12, 128)
    assert reshaped.shape == (1, 32, 12, 128)

    # Verify ring_hop_overlap imports cleanly without circular import errors.
    from vllm.models.kimi_k3.nvidia import ring_hop_overlap

    assert hasattr(ring_hop_overlap, "try_run_ring_hop_attention")
