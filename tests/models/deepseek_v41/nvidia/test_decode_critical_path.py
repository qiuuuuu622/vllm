# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for D25-C (engine/vllm#17) SM120 88K decode critical-path fixes:
1. CAKE fused_mxfp8 fallback fixes (splits override, D25-B max_chunks, mixed
   decode+prefill + PIECEWISE Boundary Decoder + BreakableCG weak-ref).
2. FULL decode AttnMetadataCudaGraphs coverage under DP > 1, K=5, varlen decode.
3. Startup JIT warmups for all 5 scoring-window spikes (D16 LMHead, topk_topp
   BF16 _levels/_filter/_CAPACITY, BF16 rejection _resample, boundary_cache load).
4. 3-Wave RDMA asymmetric Comm GreenCtx, C_last stream selection, and
   VLLM_DSV41_OVERLAP_INDEXER_WQ_B=4 3-stream DAG overlap.
"""

from __future__ import annotations

import sys
import types
from contextlib import contextmanager
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from vllm.compilation.breakable_cudagraph import (
    BreakableCUDAGraphCapture,
    _weak_ref_capture_arg,
)
from vllm.config import CUDAGraphMode
from vllm.model_executor.kernels.linear.cute_dsl import sm120_bf16_lmhead
from vllm.models.deepseek_v41 import attention as attn_mod
from vllm.models.deepseek_v41 import boundary_cache as bc_mod
from vllm.models.deepseek_v41.nvidia import flashinfer_sparse as fs_mod
from vllm.models.deepseek_v41.nvidia.specialized_decode.runtime.metadata_graphs import (
    AttnMetadataCudaGraphs,
)
from vllm.utils.cuda_green_ctx import plan_disjoint_comm_group_sms
from vllm.v1.sample.ops import topk_topp_triton
from vllm.v1.worker.gpu import warmup as warmup_mod


# ---------------------------------------------------------------------------
# 1. CAKE fused_mxfp8 fallbacks & BreakableCUDAGraph MXFP8Rows weak-ref
# ---------------------------------------------------------------------------


@dataclass
class _FakeMXFP8Rows:
    values: torch.Tensor
    scale_rows: torch.Tensor
    scale_mma: torch.Tensor


def test_cake_max_chunks_fallback_and_detection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Without D25-B export: safely falls back to 16.
    fake_cake = types.ModuleType("flashinfer.mla._sparse_mla_sm120.cake_dsv41_mixed")
    monkeypatch.setitem(
        sys.modules, "flashinfer.mla._sparse_mla_sm120.cake_dsv41_mixed", fake_cake
    )
    assert fs_mod._cake_fused_mxfp8_max_chunks() == 16
    assert fs_mod._cake_fused_mxfp8_width_ok(128, 512, 16)
    assert not fs_mod._cake_fused_mxfp8_width_ok(128, 1024, 16)
    assert not fs_mod._cake_fused_mxfp8_width_ok(256, 512, 16)

    # With D25-B FLASHINFER_CAKE_FUSED_LONG_TOPK=1 returning 128:
    fake_cake.cake_sparse_mla_sm120_dsv41_mixed_fused_mxfp8_max_chunks = (  # type: ignore[attr-defined]
        lambda: 128
    )
    assert fs_mod._cake_fused_mxfp8_max_chunks() == 128
    assert fs_mod._cake_fused_mxfp8_width_ok(128, 2048, 128)
    assert fs_mod._cake_fused_mxfp8_width_ok(256, 4096, 128)
    assert not fs_mod._cake_fused_mxfp8_width_ok(128, 8192, 128)  # 2+128=130 > 128
    assert not fs_mod._cake_fused_mxfp8_width_ok(126, 512, 128)  # %4 != 0


def test_cake_splits_ok_respects_min_tokens_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Emulate SM120 plan_splits returning splits=2 in the T=200..234 valley and T=32.
    def _fake_plan_splits(*, num_tokens: int, **kwargs: Any) -> tuple[int, int]:
        if num_tokens in (32, 128, 210, 228):
            return (2, 5)
        return (1, 10)

    monkeypatch.delenv("VLLM_CAKE_FUSED_MXFP8_MIN_TOKENS", raising=False)
    assert not fs_mod._cake_fused_mxfp8_splits_ok(
        210, 128, 512, 188, False, _fake_plan_splits, max_chunks=16
    )
    assert fs_mod._cake_fused_mxfp8_splits_ok(
        240, 128, 512, 188, False, _fake_plan_splits, max_chunks=16
    )

    monkeypatch.setenv("VLLM_CAKE_FUSED_MXFP8_MIN_TOKENS", "64")
    # T=210, 228, 128 now stay on fused_mxfp8; tiny T=32 still splits.
    assert fs_mod._cake_fused_mxfp8_splits_ok(
        210, 128, 512, 188, False, _fake_plan_splits, max_chunks=16
    )
    assert fs_mod._cake_fused_mxfp8_splits_ok(
        128, 128, 512, 188, False, _fake_plan_splits, max_chunks=16
    )
    assert not fs_mod._cake_fused_mxfp8_splits_ok(
        32, 128, 512, 188, False, _fake_plan_splits, max_chunks=16
    )
    # allow_small_for_min_tokens=True must override MIN_TOKENS=64 so PIECEWISE /
    # mixed small batches are not silently blocked by MIN_TOKENS.
    assert fs_mod._cake_fused_mxfp8_splits_ok(
        32,
        128,
        512,
        188,
        False,
        _fake_plan_splits,
        max_chunks=16,
        allow_small_for_min_tokens=True,
    )


@pytest.mark.parametrize(
    "start_row, end_row, total_rows",
    [
        (0, 64, 64),
        (1, 64, 64),
        (31, 64, 64),
        (32, 128, 128),
        (127, 257, 288),
        (200, 288, 288),
        (224, 288, 288),
        (33, 35, 128),
        (128, 128, 256),
    ],
)
def test_fill_swizzled_scale_tail_rows_exact(
    start_row: int, end_row: int, total_rows: int
) -> None:
    m_tiles = (total_rows + 127) // 128
    # Shape: (8, m_tiles, k_tiles=2, row32=32, row4=4, k4=4)
    scale = torch.full((8, m_tiles, 2, 32, 4, 4), 5, dtype=torch.uint8)
    fs_mod._fill_swizzled_scale_tail_rows(scale, start_row, end_row)

    for r in range(m_tiles * 128):
        val = scale[:, r >> 7, :, r & 31, (r >> 5) & 3, :]
        expected = 127 if start_row <= r < end_row else 5
        assert bool((val == expected).all()), f"mismatch at row {r}"


def test_breakable_cudagraph_weak_ref_mxfp8_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_ptrs: list[int] = []

    def _fake_weak_ref(t: Any) -> Any:
        if isinstance(t, torch.Tensor):
            seen_ptrs.append(t.data_ptr())
            return t.clone()
        return t

    monkeypatch.setattr(
        "vllm.compilation.breakable_cudagraph.weak_ref_tensor", _fake_weak_ref
    )
    vals = torch.zeros((16, 4096, 8), dtype=torch.float8_e4m3fn)
    vals._m16_logical_m = 10  # type: ignore[attr-defined]
    vals._m16_scales_clean = True  # type: ignore[attr-defined]
    s_rows = torch.empty((0,), dtype=torch.uint8)
    s_mma = torch.zeros((32, 4, 1, 4, 32, 8), dtype=torch.uint8)
    rows = _FakeMXFP8Rows(values=vals, scale_rows=s_rows, scale_mma=s_mma)

    weak_rows = _weak_ref_capture_arg(rows)
    assert isinstance(weak_rows, _FakeMXFP8Rows)
    assert len(seen_ptrs) == 3
    assert getattr(weak_rows.values, "_m16_logical_m", None) == 10
    assert getattr(weak_rows.values, "_m16_scales_clean", None) is True


def test_cake_mixed_forward_sparse_impl_offsets_and_tail_zeroing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    total_tokens = 256
    num_decode = 180
    num_prefill = 20
    active_tokens = num_decode + num_prefill
    m_tiles = (total_tokens + 127) // 128

    values_base = torch.ones((8, total_tokens, 4096), dtype=torch.float8_e4m3fn)
    scale_phys = torch.full((8, m_tiles, 32, 32, 4, 4), 7, dtype=torch.uint8)
    values = values_base.as_strided(
        (total_tokens, 4096, 8), (4096, 1, total_tokens * 4096)
    )
    scale_mma = scale_phys.view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0)
    out = _FakeMXFP8Rows(
        values=values,
        scale_rows=torch.empty((0,), dtype=torch.float8_e8m0fnu),
        scale_mma=scale_mma,
    )

    monkeypatch.setattr(
        fs_mod, "_is_b12x_mxfp8_rows", lambda obj: isinstance(obj, _FakeMXFP8Rows)
    )

    fused_calls: list[dict[str, Any]] = []

    def _fake_fused_fn(**kwargs: Any) -> None:
        fused_calls.append(kwargs)

    monkeypatch.setattr(
        fs_mod,
        "_get_cake_fused_fns",
        lambda: (
            lambda: True,
            _fake_fused_fn,
            lambda **kw: (1, 10),
            lambda *a, **kw: (1, 64, 1),
        ),
    )
    monkeypatch.setattr(
        fs_mod,
        "compute_global_topk_indices_and_lens",
        lambda local_idx, *a, **kw: (
            torch.zeros_like(local_idx),
            torch.full((local_idx.shape[0],), 512, dtype=torch.int32),
        ),
    )

    layer = object.__new__(fs_mod.DeepseekV4FlashInferSM120Attention)
    torch.nn.Module.__init__(layer)
    layer.compress_ratio = 4
    layer.index_source_layer_id = 0
    layer.kv_mxfp8 = True
    layer.kv_footer_scales = True
    layer._kv_cache_format = "fp8_dsv41_fp4_ca"
    layer.topk_indices_buffer = torch.zeros((total_tokens, 512), dtype=torch.int32)
    layer.swa_cache_layer = SimpleNamespace(
        kv_cache=torch.zeros((2, 64, 528), dtype=torch.uint8)
    )
    layer.rotary_emb = SimpleNamespace(
        cos_sin_cache=torch.zeros((1024, 64), dtype=torch.float32)
    )
    layer.scale = 1.0
    layer.attn_sink = torch.zeros(64, dtype=torch.float32)
    layer._as_sparse_cache = lambda x: x  # type: ignore[method-assign]

    swa_meta = SimpleNamespace(
        num_decodes=30,
        num_decode_tokens=num_decode,
        num_prefills=2,
        num_prefill_tokens=num_prefill,
        decode_swa_indices=torch.zeros((num_decode, 1, 128), dtype=torch.int32),
        decode_swa_lens=torch.full((num_decode,), 128, dtype=torch.int32),
        prefill_swa_indices=torch.zeros((num_prefill, 1, 128), dtype=torch.int32),
        prefill_swa_lens=torch.full((num_prefill,), 128, dtype=torch.int32),
        query_start_loc_cpu=np.array(
            [*(i * 6 for i in range(31)), num_decode + 8, num_decode + num_prefill],
            dtype=np.int32,
        ),
        token_to_req_indices=torch.zeros(total_tokens, dtype=torch.int32),
        is_valid_token=torch.ones(total_tokens, dtype=torch.bool),
    )
    mla_meta = SimpleNamespace(
        block_table=torch.zeros((32, 4), dtype=torch.int32),
        block_size=64,
        decode_global_topk={},
        prefill_global_topk={},
    )
    q = torch.zeros((total_tokens, 64, 512), dtype=torch.bfloat16)
    positions = torch.arange(total_tokens, dtype=torch.int64)
    compressed_kv = torch.zeros((2, 64, 288), dtype=torch.uint8)

    layer._forward_sparse_impl(
        q=q,
        output=out,
        flashmla_metadata=mla_meta,
        swa_metadata=swa_meta,
        self_kv_cache=compressed_kv,
        swa_kv_cache=layer.swa_cache_layer.kv_cache,
        swa_only=False,
        positions=positions,
    )

    assert len(fused_calls) == 2
    # Call 0: Decode writes [0, 180) with total_tokens=256.
    assert fused_calls[0]["token_offset"] == 0
    assert fused_calls[0]["total_tokens"] == total_tokens
    assert fused_calls[0]["q"].shape[0] == num_decode
    # Call 1: Prefill writes [180, 200) with token_offset=180 and total_tokens=256.
    assert fused_calls[1]["token_offset"] == num_decode
    assert fused_calls[1]["total_tokens"] == total_tokens
    assert fused_calls[1]["q"].shape[0] == num_prefill
    # Padding rows [200, 256) zeroed in values and filled with 127 in scale_phys.
    assert bool((values_base[:, active_tokens:, :].to(torch.float32) == 0).all())
    for r in range(active_tokens, total_tokens):
        assert bool((scale_phys[:, r >> 7, :, r & 31, (r >> 5) & 3, :] == 127).all())

    # Empty active_tokens == 0: zero values + 127 scales without launching kernel.
    fused_calls.clear()
    empty_swa = SimpleNamespace(num_decode_tokens=0, num_prefill_tokens=0)
    layer._forward_sparse_impl(
        q=q,
        output=out,
        flashmla_metadata=mla_meta,
        swa_metadata=empty_swa,
        self_kv_cache=compressed_kv,
        swa_kv_cache=layer.swa_cache_layer.kv_cache,
        swa_only=False,
        positions=positions,
    )
    assert len(fused_calls) == 0
    assert bool((values_base.to(torch.float32) == 0).all())
    assert bool((scale_phys == 127).all())


# ---------------------------------------------------------------------------
# 2. FULL decode AttnMetadataCudaGraphs DP > 1 + K=5 + varlen coverage
# ---------------------------------------------------------------------------


def _make_vllm_config(
    *,
    dp_size: int = 1,
    max_num_seqs: int = 64,
    decode_req_sizes: list[int] | None = None,
    query_lens: dict[int, int] | None = None,
    varlen_sizes: list[int] | None = None,
    max_decode_tokens: int | None = 384,
) -> Any:
    req_sizes = decode_req_sizes or [1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64]
    ql_map = query_lens or {6: max_num_seqs}
    vl_sizes = (
        varlen_sizes
        if varlen_sizes is not None
        else [8, 16, 32, 48, 64, 96, 128, 192, 256, 320, 384]
    )
    comp = SimpleNamespace(
        decode_cudagraph_capture_request_sizes=req_sizes,
        max_decode_cudagraph_capture_requests=max(req_sizes),
        max_decode_cudagraph_capture_tokens=max_decode_tokens,
        cudagraph_capture_sizes=vl_sizes,
        max_cudagraph_capture_size=max(vl_sizes) if vl_sizes else 0,
    )
    return SimpleNamespace(
        compilation_config=comp,
        scheduler_config=SimpleNamespace(max_num_seqs=max_num_seqs),
        parallel_config=SimpleNamespace(data_parallel_size=dp_size),
        get_decode_cudagraph_query_lens=lambda q: ql_map,
        get_varlen_decode_cudagraph_token_sizes=lambda q: vl_sizes,
    )


def test_metadata_graphs_dp16_k5_zero_misses() -> None:
    cfg = _make_vllm_config(dp_size=16, max_num_seqs=64)
    graphs = AttnMetadataCudaGraphs(cfg, decode_query_len=6)
    keys = set(graphs.capture_keys())

    # 1. Cross-bucket uniform decode under DP=16 (e.g. rank has 35 reqs while
    #    another rank pushes padded bucket to 48 -> (35, 48, 210, 288)).
    for padded in [1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64]:
        for n in range(1, padded + 1):
            assert (n, padded, n * 6, padded * 6) in keys

    # 2. Uniform rank (q=6 or q=1) synced into ANY varlen FULL decode graph
    #    because another DP rank admitted a new request or had mixed drafts.
    for padded_tokens in [8, 16, 32, 48, 64, 96, 128, 192, 256, 320, 384]:
        padded_reqs = min(padded_tokens, 64)
        for q in (1, 6):
            for n in range(1, min(padded_reqs, padded_tokens // q) + 1):
                assert (n, padded_reqs, n * q, padded_tokens) in keys

    # Explicit trace examples from c33 4P+4D (2xEP16, K=5).
    assert (35, 48, 210, 288) in keys
    assert (40, 64, 240, 256) in keys
    assert (1, 64, 1, 256) in keys


def test_metadata_graphs_dp1_stays_compact_and_respects_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg_dp1 = _make_vllm_config(dp_size=1, max_num_seqs=64)
    graphs_dp1 = AttnMetadataCudaGraphs(cfg_dp1, decode_query_len=6)
    keys_dp1 = set(graphs_dp1.capture_keys())
    # Exact bucket for n=35 is padded=40 (not cross-bucket 48 on DP=1).
    assert (35, 40, 210, 240) in keys_dp1
    assert (35, 48, 210, 288) not in keys_dp1
    # Uniform q=1 admission maps to smallest varlen bucket.
    assert (1, 8, 1, 8) in keys_dp1
    assert (35, 48, 35, 48) in keys_dp1

    # Huge max_num_seqs under DP=16 respects VLLM_DSV41_METADATA_GRAPH_MAX_DP_KEYS.
    monkeypatch.setenv("VLLM_DSV41_METADATA_GRAPH_MAX_DP_KEYS", "2000")
    cfg_big = _make_vllm_config(
        dp_size=16,
        max_num_seqs=256,
        decode_req_sizes=list(range(8, 257, 8)),
        query_lens={6: 256},
        varlen_sizes=list(range(32, 1537, 64)),
        max_decode_tokens=1536,
    )
    keys_big = AttnMetadataCudaGraphs(cfg_big, decode_query_len=6).capture_keys()
    assert len(keys_big) <= 2000


def test_metadata_graphs_empty_batch_key_returns_none() -> None:
    empty_batch = SimpleNamespace(
        num_reqs=0,
        num_reqs_after_padding=0,
        num_tokens=0,
        num_tokens_after_padding=0,
        num_scheduled_tokens=np.array([], dtype=np.int32),
        decode_graph_eligible=True,
        max_query_len=None,
    )
    assert AttnMetadataCudaGraphs.key(empty_batch, CUDAGraphMode.FULL) is None


# ---------------------------------------------------------------------------
# 3. Eliminate all 5 runtime JIT spikes
# ---------------------------------------------------------------------------


def test_lmhead_tile_configs_and_warmup(monkeypatch: pytest.MonkeyPatch) -> None:
    cfgs_m2 = sm120_bf16_lmhead.bf16_lm_head_tile_configs(129280, 7168, mode=2)
    cfgs_m3 = sm120_bf16_lmhead.bf16_lm_head_tile_configs(129280, 7168, mode=3)
    assert len(cfgs_m2) == 8
    assert len(cfgs_m3) == 7
    assert sm120_bf16_lmhead.bf16_lm_head_tile_configs(129280, 7168, mode=1) == []

    # Verify warm_bf16_lm_head compiles every unique config via mock.
    monkeypatch.setattr(sm120_bf16_lmhead, "_lmhead_registered_layers", [])
    monkeypatch.setattr(sm120_bf16_lmhead, "_lmhead_registered_shapes", set())
    monkeypatch.setattr(sm120_bf16_lmhead, "_cute_compiled_cache", {})
    monkeypatch.setattr(sm120_bf16_lmhead, "is_cutedsl_available", lambda _name: True)

    fake_weight = SimpleNamespace(
        ndim=2,
        shape=(129280, 7168),
        dtype=torch.bfloat16,
        is_cuda=True,
        device=SimpleNamespace(index=0),
        is_contiguous=lambda: True,
    )
    # Register standalone shape directly and mock allocations + kernel launch.
    sm120_bf16_lmhead._lmhead_registered_shapes.add((0, 129280, 7168, 2))
    launched_cfgs: list[Any] = []
    monkeypatch.setattr(
        torch,
        "empty",
        lambda shape, **kw: torch.zeros(shape, dtype=kw.get("dtype", torch.bfloat16)),
    )
    monkeypatch.setattr(
        torch,
        "zeros",
        lambda shape, **kw: torch.ones(shape, dtype=kw.get("dtype", torch.bfloat16)),
    )

    def _fake_run(x: Any, w: Any, *, cfg: Any = None, out: Any = None) -> Any:
        launched_cfgs.append(cfg)
        sm120_bf16_lmhead._cute_compiled_cache[(129280, 7168, cfg)] = object()
        return out

    monkeypatch.setattr(sm120_bf16_lmhead, "run_sm120_cute_bf16_lmhead", _fake_run)
    # Keep tiny shape so CPU allocation is instant.
    sm120_bf16_lmhead._lmhead_registered_shapes.clear()
    sm120_bf16_lmhead._lmhead_registered_shapes.add((0, 256, 64, 2))

    def _fake_run_small(x: Any, w: Any, *, cfg: Any = None, out: Any = None) -> Any:
        launched_cfgs.append(cfg)
        sm120_bf16_lmhead._cute_compiled_cache[(256, 64, cfg)] = object()
        return out

    monkeypatch.setattr(
        sm120_bf16_lmhead, "run_sm120_cute_bf16_lmhead", _fake_run_small
    )
    compiled = sm120_bf16_lmhead.warm_bf16_lm_head()
    assert compiled == len(sm120_bf16_lmhead.bf16_lm_head_tile_configs(256, 64, 2))
    assert len(launched_cfgs) == compiled
    # Second call is a zero-work cache hit.
    assert sm120_bf16_lmhead.warm_bf16_lm_head() == 0
    # Opt-out flag disables warmup.
    monkeypatch.setenv("VLLM_SM120_BF16_LMHEAD_WARMUP", "0")
    assert sm120_bf16_lmhead.warm_bf16_lm_head() == 0
    del fake_weight


def test_topk_topp_warmup_inputs_include_bf16(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = SimpleNamespace(
        model_config=SimpleNamespace(
            get_vocab_size=lambda: 129280,
            dtype=torch.bfloat16,
        )
    )
    cases = topk_topp_triton._warmup_inputs(cfg)
    assert isinstance(cases, list)
    dtypes = [c["logits"].dtype for c in cases]
    assert torch.float32 in dtypes
    assert torch.bfloat16 in dtypes

    # Even with float32 model_config.dtype, VLLM_BF16_SAMPLER=1 warms bf16.
    monkeypatch.setenv("VLLM_BF16_SAMPLER", "1")
    cfg_fp32 = SimpleNamespace(
        model_config=SimpleNamespace(get_vocab_size=lambda: 129280, dtype=torch.float32)
    )
    dtypes_env = [c["logits"].dtype for c in topk_topp_triton._warmup_inputs(cfg_fp32)]
    assert dtypes_env == [torch.float32, torch.bfloat16]


def test_boundary_cache_warmup_load_uses_pad_slot_and_both_dtypes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache = object.__new__(bc_mod.DeepseekV4BoundaryCache)
    # Fake a CUDA-like 4D uint8 kv_cache tensor by subclassing/mocking attributes.
    raw_kv = torch.zeros((2, 1, 4, 64), dtype=torch.uint8)
    fake_kv = SimpleNamespace(
        numel=raw_kv.numel,
        is_cuda=True,
        ndim=4,
        dtype=torch.uint8,
        stride=raw_kv.stride,
        device=torch.device("cpu"),
    )
    cache.kv_cache = fake_kv  # type: ignore[assignment]
    cache.hc_mult = 4
    cache.local_hidden_size = 16
    cache.shard_hidden_size = 16
    cache.local_shards = 1
    cache.block_size = 4
    cache.pre_mix_offset = 32
    cache.pre_mix_bytes = 16
    cache.model_dtype = torch.bfloat16

    monkeypatch.setattr(bc_mod, "HAS_TRITON", True)
    monkeypatch.setattr(bc_mod.envs, "VLLM_DSV41_BOUNDARY_LOAD_FUSED", True)
    calls: list[tuple[torch.dtype, int]] = []

    def _fake_launch(kv, res_shard, pre_mix, slot_mapping, **kw: Any) -> None:
        calls.append((slot_mapping.dtype, int(slot_mapping[0].item())))

    monkeypatch.setattr(bc_mod, "launch_boundary_cache_load", _fake_launch)

    assert cache.warmup_load() == 2
    assert calls == [
        (torch.int64, -1),
        (torch.int32, -1),
    ]

    # Runner collector finds cache on model_state and deduplicates.
    runner = SimpleNamespace(
        model_state=SimpleNamespace(_boundary_cache=cache),
        model=SimpleNamespace(modules=lambda: [cache]),
    )
    calls.clear()
    assert warmup_mod._warmup_boundary_cache_loaders(runner) == 2  # type: ignore[arg-type]
    assert len(calls) == 2


def test_warmup_bf16_sampler_and_rejection_covers_all_variants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(warmup_mod, "HAS_TRITON", True)
    monkeypatch.setattr(topk_topp_triton, "_supported_device", lambda: True)

    cap_calls: list[tuple[Any, int, tuple[torch.dtype, ...]]] = []
    topk_calls: list[tuple[torch.dtype, bool]] = []
    gumbel_calls: list[dict[str, Any]] = []
    rej_calls: list[dict[str, Any]] = []

    def _fake_warmup_capacity(
        dev: Any, vocab: int, dtypes: tuple[torch.dtype, ...]
    ) -> int:
        cap_calls.append((dev, vocab, dtypes))
        return 2

    def _fake_apply_topk_topp(
        logits: torch.Tensor, k: Any, p: Any, temperature: Any = None
    ) -> torch.Tensor:
        topk_calls.append((logits.dtype, temperature is not None))
        return logits

    def _fake_gumbel(
        logits: torch.Tensor,
        idx_mapping: torch.Tensor,
        temp: torch.Tensor,
        seeds: torch.Tensor,
        pos: torch.Tensor,
        *,
        apply_temperature: bool,
        is_drafting: bool,
        use_fp64: bool = False,
        **_kw: Any,
    ) -> torch.Tensor:
        gumbel_calls.append(
            {
                "logits_dtype": logits.dtype,
                "idx_mapping_dtype": idx_mapping.dtype,
                "pos_dtype": pos.dtype,
                "temp_dtype": temp.dtype,
                "seeds_dtype": seeds.dtype,
                "apply_temperature": apply_temperature,
                "is_drafting": is_drafting,
                "use_fp64": use_fp64,
            }
        )
        return torch.zeros(logits.shape[0], dtype=torch.int64)

    def _fake_rejection_sample(
        target_logits: torch.Tensor,
        draft_logits: Any,
        draft_sampled: torch.Tensor,
        cu_num_logits: Any,
        pos: torch.Tensor,
        idx_mapping: torch.Tensor,
        exp_idx: Any,
        exp_pos: Any,
        temp: Any,
        seeds: Any,
        num_spec: Any,
        *a: Any,
        **kw: Any,
    ) -> tuple[None, None]:
        rej_calls.append(
            {
                "logits_dtype": target_logits.dtype,
                "draft_sampled_dtype": draft_sampled.dtype,
                "idx_mapping_dtype": idx_mapping.dtype,
                "pos_dtype": pos.dtype,
                "apply_target_temp": kw["apply_target_temp"],
                "skip_masked_vocab_blocks": kw["skip_masked_vocab_blocks"],
            }
        )
        return (None, None)

    monkeypatch.setattr(topk_topp_triton, "warmup_capacity", _fake_warmup_capacity)
    monkeypatch.setattr(
        topk_topp_triton, "apply_top_k_top_p_triton", _fake_apply_topk_topp
    )
    monkeypatch.setattr(
        "vllm.v1.worker.gpu.sample.gumbel.gumbel_sample",
        _fake_gumbel,
    )
    monkeypatch.setattr(
        "vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils.rejection_sample",
        _fake_rejection_sample,
    )

    # Mock device.type == "cuda" while keeping real CPU tensor allocation.
    fake_device = SimpleNamespace(type="cuda")
    orig_zeros = torch.zeros
    orig_full = torch.full
    orig_arange = torch.arange
    monkeypatch.setattr(
        torch,
        "zeros",
        lambda *a, device=None, **kw: orig_zeros(
            *a, device=torch.device("cpu") if device is fake_device else device, **kw
        ),
    )
    monkeypatch.setattr(
        torch,
        "full",
        lambda *a, device=None, **kw: orig_full(
            *a, device=torch.device("cpu") if device is fake_device else device, **kw
        ),
    )
    monkeypatch.setattr(
        torch,
        "arange",
        lambda *a, device=None, **kw: orig_arange(
            *a, device=torch.device("cpu") if device is fake_device else device, **kw
        ),
    )

    runner = SimpleNamespace(
        is_last_pp_rank=True,
        is_pooling_model=False,
        sampler=SimpleNamespace(use_fp64_gumbel=False),
        device=fake_device,
        model_config=SimpleNamespace(dtype=torch.bfloat16, get_vocab_size=lambda: 128),
        scheduler_config=SimpleNamespace(max_num_seqs=64),
        speculative_config=SimpleNamespace(prefill_context_kv_only=False),
        speculator=SimpleNamespace(draft_logits=None),
        rejection_sampler=SimpleNamespace(
            num_speculative_steps=5,
            watermark_key=None,
            synthetic_conditional_rates=None,
            sampler=SimpleNamespace(use_fp64_gumbel=False),
            use_block_verification=False,
            fly_window_size=0,
            fly_entropy_threshold=0.3,
            fly_entropy_top_k=3,
        ),
    )

    compiled = warmup_mod._warmup_bf16_sampler_and_rejection_kernels(runner)  # type: ignore[arg-type]
    assert compiled == 7
    assert cap_calls == [(fake_device, 128, (torch.float32, torch.bfloat16))]
    assert topk_calls == [(torch.bfloat16, True), (torch.bfloat16, False)]
    assert [(c["apply_temperature"], c["is_drafting"]) for c in gumbel_calls] == [
        (True, False),
        (False, False),
    ]
    for c in gumbel_calls:
        assert c["logits_dtype"] == torch.bfloat16
        assert c["idx_mapping_dtype"] == torch.int64
        assert c["pos_dtype"] == torch.int64
        assert c["temp_dtype"] == torch.float32
        assert c["seeds_dtype"] == torch.int64
        assert c["use_fp64"] is False
    assert [
        (c["apply_target_temp"], c["skip_masked_vocab_blocks"]) for c in rej_calls
    ] == [
        (True, True),
        (False, True),
        (True, False),
    ]
    for c in rej_calls:
        assert c["logits_dtype"] == torch.bfloat16
        assert c["draft_sampled_dtype"] == torch.int32
        assert c["idx_mapping_dtype"] == torch.int64
        assert c["pos_dtype"] == torch.int64


def test_sm120_gate_tile_configs_cover_every_reachable_m_bucket(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.model_executor.kernels.linear.cute_dsl import sm120_gate_gemm as gate

    monkeypatch.setenv("VLLM_SM120_GATE_GEMM", "atomic")
    monkeypatch.setenv("VLLM_SM120_GATE_GEMM_MAX_DECODE_M", "768")
    monkeypatch.setenv("VLLM_SM120_GATE_GEMM_MIN_PREFILL_M", "3072")
    monkeypatch.delenv("VLLM_SM120_GATE_GEMM_CONFIG", raising=False)
    monkeypatch.delenv("VLLM_SM120_GATE_GEMM_MIN_M", raising=False)

    max_tokens = 11151
    n, k = 384, 5120
    configs = gate.sm120_gate_tile_configs(
        n, k, mode="atomic", out_is_fp32=True, max_tokens=max_tokens, sm_count=188
    )
    warmed_keys = {
        (cfg, use_coop, eff_atomic) for _, cfg, use_coop, eff_atomic in configs
    }
    # Must cover all decode atomic split-K buckets + all prefill persistent TMA buckets
    # up to 11151 (including M=4096, 5364, 8192, 11151).
    assert len(warmed_keys) == 10
    for m in (*range(1, 770), 3072, 4096, 5120, 5364, 8192, 9216, 9217, 11150, 11151):
        if not gate.cute_gate_shape_eligible(
            m, n, k, min_m=1, max_decode_m=768, min_prefill_m=3072
        ):
            continue
        cfg = gate.select_sm120_gate_config(m, n, k, atomic_mode=True)
        eff_atomic = cfg.split_k > 1
        assert (cfg, False, eff_atomic) in warmed_keys, f"missed M={m} -> {cfg}"


def test_warm_sm120_gate_gemm_compiles_registered_shapes_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.model_executor.kernels.linear.cute_dsl import sm120_gate_gemm as gate

    monkeypatch.setenv("VLLM_SM120_GATE_GEMM", "atomic")
    monkeypatch.setenv("VLLM_SM120_GATE_GEMM_MAX_DECODE_M", "768")
    monkeypatch.setenv("VLLM_SM120_GATE_GEMM_MIN_PREFILL_M", "3072")
    monkeypatch.delenv("VLLM_SM120_GATE_GEMM_CONFIG", raising=False)
    monkeypatch.delenv("VLLM_SM120_GATE_GEMM_MIN_M", raising=False)

    monkeypatch.setattr(gate, "is_cutedsl_available", lambda _name: True)
    monkeypatch.setattr(gate, "_sm_count", lambda _dev: 188)
    monkeypatch.setattr(gate, "_cute_gate_compiled_cache", {})
    monkeypatch.setattr(gate, "_gate_registered_layers", [])
    monkeypatch.setattr(gate, "_gate_registered_shapes", {(0, 384, 5120, True)})

    partials_buf = torch.empty(128 * 192, dtype=torch.float32)
    counters_buf = torch.empty(64, dtype=torch.int32)
    monkeypatch.setattr(
        gate, "ensure_gate_workspace", lambda _dev: (partials_buf, counters_buf)
    )
    zero_pdl_calls: list[int] = []
    monkeypatch.setattr(
        gate, "ensure_zero_pdl_compiled", lambda dev: zero_pdl_calls.append(dev)
    )

    class _NoopCtx:
        def __enter__(self):
            return None

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(torch.accelerator, "device_index", lambda _dev: _NoopCtx())
    orig_empty = torch.empty
    monkeypatch.setattr(
        torch,
        "empty",
        lambda *a, device=None, **kw: orig_empty(*a, device=torch.device("cpu"), **kw),
    )

    compiled_keys: list[tuple[Any, ...]] = []

    def fake_compile(**kw: Any) -> object:
        assert kw["x"].shape == (3, 5120)
        assert kw["out"].shape == (3, 384)
        compiled_keys.append(
            (
                kw["n"],
                kw["k"],
                kw["out_is_fp32"],
                kw["cfg"],
                kw["use_coop"],
                kw["eff_atomic"],
            )
        )
        return object()

    monkeypatch.setattr(gate, "_compile_sm120_cute_gate_kernel", fake_compile)

    n1 = gate.warm_sm120_gate_gemm(max_tokens=11151)
    assert n1 == 10
    assert zero_pdl_calls == [0]
    assert len(compiled_keys) == 10
    # Second call is a no-op because all 10 keys are cached.
    assert gate.warm_sm120_gate_gemm(max_tokens=11151) == 0


@pytest.mark.parametrize("use_fp4", [True, False])
def test_dsv41_indexer_registers_fused_indexer_q_warmup(
    monkeypatch: pytest.MonkeyPatch,
    use_fp4: bool,
) -> None:
    import sys
    import types

    from vllm.models.deepseek_v41 import attention as dsv41_attn

    registered: list[str] = []

    fake_mod = types.ModuleType(
        "vllm.models.deepseek_v4.nvidia.ops.fused_indexer_q_cutedsl"
    )
    fake_mod._INDEXER_Q_MXFP4_KERNEL = SimpleNamespace(
        register_warmup=lambda: registered.append("mxfp4")
    )
    fake_mod._INDEXER_Q_FP8_KERNEL = SimpleNamespace(
        register_warmup=lambda: registered.append("fp8")
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.models.deepseek_v4.nvidia.ops.fused_indexer_q_cutedsl",
        fake_mod,
    )
    monkeypatch.setattr(dsv41_attn, "_indexer_uses_fp4", lambda _cfg: use_fp4)
    monkeypatch.setattr(dsv41_attn.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr("vllm.utils.import_utils.has_cutedsl", lambda: True)

    class _StopAfterWarmup(Exception):
        pass

    def _stop(*_a: Any, **_kw: Any) -> Any:
        raise _StopAfterWarmup

    monkeypatch.setattr(dsv41_attn, "ReplicatedLinear", _stop)

    vllm_config = SimpleNamespace(
        kernel_config=SimpleNamespace(enable_jit_warmup=True),
    )
    hf_config = SimpleNamespace(
        index_topk=2048,
        index_n_heads=32,
        index_head_dim=128,
        qk_rope_head_dim=64,
    )
    with pytest.raises(_StopAfterWarmup):
        dsv41_attn.DeepseekV4Indexer(
            vllm_config=vllm_config,  # type: ignore[arg-type]
            config=hf_config,  # type: ignore[arg-type]
            hidden_size=5120,
            q_lora_rank=1280,
            quant_config=None,
            cache_config=None,
            topk_indices_buffer=None,
            compress_ratio=1,
            prefix="layers.0.indexer",
            owns_k=False,
            k_cache=None,  # type: ignore[arg-type]
            main_head_dim=512,
        )
    assert registered == ["mxfp4" if use_fp4 else "fp8"]


# ---------------------------------------------------------------------------
# 4. 3-Wave RDMA asymmetric Comm GreenCtx & VLLM_DSV41_OVERLAP_INDEXER_WQ_B=4
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "total_comm, disp, comb, expected",
    [
        # Bug fix: (12, 20) within 32 SMs preserves comb > disp as (8, 24) instead of (16, 16)!
        (32, 12, 20, (8, 24)),
        (32, 8, 24, (8, 24)),
        (32, 10, 22, (8, 24)),
        (32, 16, 24, (8, 24)),
        # Opposite asymmetry preserves disp > comb:
        (32, 20, 12, (24, 8)),
        # Equal requests stay symmetric:
        (32, 16, 16, (16, 16)),
        (32, 20, 20, (16, 16)),
        (32, None, None, (16, 16)),
        # Odd multiple of 8 (24 SMs): favors combine.
        (24, None, None, (8, 16)),
        (24, 10, 14, (8, 16)),
        # Single-sided override:
        (32, 8, None, (8, 24)),
        (32, None, 24, (8, 24)),
        # Insufficient SMs (< 16 on SM120):
        (8, 4, 4, None),
    ],
)
def test_plan_disjoint_comm_group_sms_asymmetric(
    total_comm: int,
    disp: int | None,
    comb: int | None,
    expected: tuple[int, int] | None,
) -> None:
    assert (
        plan_disjoint_comm_group_sms(
            total_comm, disp_sms=disp, comb_sms=comb, major=12, minor=0
        )
        == expected
    )


def test_overlap_v4_3stream_dag_ordering_and_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    timeline: list[tuple[str, str]] = []
    cur_stream = ["main"]

    class _FakeStream:
        def __init__(self, name: str) -> None:
            self.name = name

        def wait_event(self, ev: _FakeEvent) -> None:
            timeline.append((self.name, f"wait:{ev.name}"))

    class _FakeEvent:
        def __init__(self, name: str) -> None:
            self.name = name

        def record(self, stream: _FakeStream) -> None:
            timeline.append((stream.name, f"record:{self.name}"))

    @contextmanager
    def _fake_stream_ctx(stream: _FakeStream):
        prev = cur_stream[0]
        cur_stream[0] = stream.name
        try:
            yield
        finally:
            cur_stream[0] = prev

    main_s = _FakeStream("main")
    aux0_s = _FakeStream("aux0")
    aux1_s = _FakeStream("aux1")
    events: list[Any] = [_FakeEvent(f"ev{i}") for i in range(5)]

    monkeypatch.setattr(attn_mod, "current_stream", lambda: main_s)
    monkeypatch.setattr(torch.cuda, "stream", _fake_stream_ctx)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(attn_mod, "in_cudagraph_capture_warmup", lambda: False)
    monkeypatch.setattr(attn_mod, "dbo_should_serialize_comm", lambda: False)
    monkeypatch.setattr(
        attn_mod,
        "get_forward_context",
        lambda: SimpleNamespace(
            attn_metadata={"k_cache": SimpleNamespace(max_seq_len=88000)}
        ),
    )

    def _op(label: str, ret: Any = None):
        def _fn(*args: Any, **kwargs: Any) -> Any:
            timeline.append((cur_stream[0], label))
            return ret

        return _fn

    class _ConcreteAttn(attn_mod.DeepseekV4Attention):
        def _o_proj(self, attn_out, positions):
            raise NotImplementedError

        def forward_mqa(self, q, kv, positions, output):
            raise NotImplementedError

        @classmethod
        def get_padded_num_q_heads(cls, num_heads: int) -> int:
            return num_heads

    layer = object.__new__(_ConcreteAttn)
    layer.use_pcp = False
    layer.n_local_heads = 64
    layer.head_dim = 512
    aux_streams: list[Any] = [aux0_s, aux1_s]
    layer.aux_stream_list = aux_streams
    layer.ln_events = events
    layer.rotary_emb = object()
    layer.indexer_rotary_emb = object()

    comp = SimpleNamespace(
        __call__=_op("compressor", torch.zeros(4, 16)),
        insert_cache=_op("compressor.insert_cache"),
    )

    # Callable SimpleNamespace requires a tiny class wrapper.
    class _FakeCompressor:
        def __call__(self, kv_score, positions):
            timeline.append((cur_stream[0], "compressor"))
            return torch.zeros(4, 16)

        def insert_cache(self, latent, positions, rotary_emb):
            timeline.append((cur_stream[0], "compressor.insert_cache"))

    class _FakeIndexer:
        owns_k = True
        compress_ratio = 4
        topk_tokens = 512
        k_cache = SimpleNamespace(prefix="k_cache")
        topk_indices_buffer = torch.zeros((4, 512), dtype=torch.int32)

        def weights_proj(self, h):
            timeline.append((cur_stream[0], "indexer.weights_proj"))
            return torch.zeros(4, 32), None

        def _produce_k(self, latent, positions, rotary_emb):
            timeline.append((cur_stream[0], "indexer._produce_k"))

        def forward_q(self, qr, qr_scale, w, positions, rotary_emb):
            timeline.append((cur_stream[0], "indexer.forward_q"))
            return torch.zeros(4, 32), None, w

        def indexer_op(self, h, q, k, w):
            timeline.append((cur_stream[0], "indexer.indexer_op"))

    del comp
    layer.compressor = _FakeCompressor()  # type: ignore[assignment]
    layer.indexer = _FakeIndexer()  # type: ignore[assignment]
    layer._compressor_kv_score = _op("compressor.kv_score", torch.zeros(4, 16))  # type: ignore[method-assign]
    layer._fused_wqa_wkv_gemm = _op("fused_wqa_wkv", torch.zeros(4, 32))  # type: ignore[method-assign]
    layer._split_qkv_and_norm = _op(  # type: ignore[method-assign]
        "split_qkv_norm", (torch.zeros(4, 16), None, torch.zeros(4, 16))
    )
    layer._try_prefill_wq_b_rope = lambda qr, pos: None  # type: ignore[method-assign]
    layer._wq_b_proj = _op("wq_b", torch.zeros(4, 64 * 512))  # type: ignore[method-assign]
    layer._fused_qnorm_rope_kv_insert = _op(  # type: ignore[method-assign]
        "qnorm_rope_kv_insert", torch.zeros(4, 64, 512)
    )
    layer._alloc_attn_out = _op("alloc_attn_out", torch.zeros(4, 64, 512))  # type: ignore[method-assign]
    layer._sparse_indexer_and_attn = _op("forward_mqa")  # type: ignore[method-assign]
    layer._o_proj = _op("o_proj", torch.zeros(4, 16))  # type: ignore[method-assign]

    h = torch.zeros(4, 16)
    pos = torch.arange(4)

    # Guard off when env != 4.
    monkeypatch.setenv("VLLM_DSV41_OVERLAP_INDEXER_WQ_B", "2")
    assert not layer._can_use_overlap_v4(h)

    # Guard on when env == 4 and outside BreakableCUDAGraphCapture.
    monkeypatch.setenv("VLLM_DSV41_OVERLAP_INDEXER_WQ_B", "4")
    assert layer._can_use_overlap_v4(h)

    # Guard off inside BreakableCUDAGraphCapture (PIECEWISE safety).
    monkeypatch.setattr(
        BreakableCUDAGraphCapture, "current", staticmethod(lambda: object())
    )
    assert not layer._can_use_overlap_v4(h)
    monkeypatch.setattr(
        BreakableCUDAGraphCapture, "current", staticmethod(lambda: None)
    )

    out = layer._forward_overlap_v4(h, pos)
    assert out.shape == (4, 16)

    # Verify strict causal ordering on each stream:
    # 1. aux0: _produce_k happens BEFORE record:ev4 (k_ready), which happens BEFORE insert_cache!
    aux0_ops = [op for s, op in timeline if s == "aux0"]
    assert aux0_ops == [
        "wait:ev0",
        "compressor.kv_score",
        "compressor",
        "indexer._produce_k",
        "record:ev4",
        "compressor.insert_cache",
        "record:ev1",
    ]
    # 2. aux1: weights_proj overlaps fused_wqa_wkv, waits ev3 (qr_ready), runs
    #    forward_q, waits ev4 (k_ready), runs indexer_op, records ev2!
    aux1_ops = [op for s, op in timeline if s == "aux1"]
    assert aux1_ops == [
        "wait:ev0",
        "indexer.weights_proj",
        "wait:ev3",
        "indexer.forward_q",
        "wait:ev4",
        "indexer.indexer_op",
        "record:ev2",
    ]
    # 3. main: splits and records ev3 BEFORE wq_b, then joins ev1 & ev2 BEFORE forward_mqa!
    main_ops = [op for s, op in timeline if s == "main"]
    assert main_ops == [
        "record:ev0",
        "fused_wqa_wkv",
        "split_qkv_norm",
        "record:ev3",
        "wq_b",
        "qnorm_rope_kv_insert",
        "alloc_attn_out",
        "wait:ev1",
        "wait:ev2",
        "forward_mqa",
        "o_proj",
    ]

    # Non-compressor layer (compressor=None, owns_k=False): aux0 is skipped completely!
    timeline.clear()
    layer.compressor = None
    layer.indexer.owns_k = False
    layer._forward_overlap_v4(h, pos)
    assert [op for s, op in timeline if s == "aux0"] == []
    assert [op for s, op in timeline if s == "aux1"] == [
        "wait:ev0",
        "indexer.weights_proj",
        "wait:ev3",
        "indexer.forward_q",
        "indexer.indexer_op",
        "record:ev2",
    ]
    assert "wait:ev1" not in [op for s, op in timeline if s == "main"]


def test_cake_mixed_piecewise_vl_guard_and_expansion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_CAKE_FUSED_MXFP8", "1")
    monkeypatch.setenv("VLLM_CAKE_FUSED_MXFP8_DECODE", "1")
    monkeypatch.setenv("VLLM_CAKE_FUSED_MXFP8_MIXED", "1")
    monkeypatch.setenv("VLLM_CAKE_FUSED_MXFP8_MIN_TOKENS", "64")

    layer = object.__new__(fs_mod.DeepseekV4FlashInferSM120Attention)
    torch.nn.Module.__init__(layer)
    layer.window_size = 128
    layer.swa_cache_layer = SimpleNamespace(prefix="swa")
    layer.compressed_cache_prefix = "mla"

    fake_fns = (
        lambda: True,
        lambda **kw: None,
        lambda **kw: (1, 10),
        lambda *a, **kw: (1, 64, 1),
    )
    monkeypatch.setattr(
        layer, "_can_use_cake_fused_mxfp8_static", lambda n, h: (fake_fns, 512)
    )
    monkeypatch.setattr(fs_mod, "_get_device_facts", lambda _dev: (188, False))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(
        fs_mod,
        "get_forward_context",
        lambda: SimpleNamespace(
            cudagraph_runtime_mode=CUDAGraphMode.PIECEWISE,
            attn_metadata=None,
        ),
    )

    h = torch.zeros((256, 512), dtype=torch.bfloat16)

    # Text-only model: allowed in PIECEWISE at max_chunks=16.
    monkeypatch.setattr(fs_mod, "_cake_fused_mxfp8_max_chunks", lambda: 16)
    monkeypatch.setattr(
        fs_mod,
        "get_current_vllm_config_or_none",
        lambda: SimpleNamespace(
            model_config=SimpleNamespace(hf_config=SimpleNamespace(vision_n_layers=0))
        ),
    )
    assert layer._can_use_cake_fused_mxfp8_mixed(256, h)

    # VL model with vision_max_n_token=256 (prefill width 384 > 128): rejected at max_chunks=16.
    monkeypatch.setattr(
        fs_mod,
        "get_current_vllm_config_or_none",
        lambda: SimpleNamespace(
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(vision_n_layers=4, vision_max_n_token=256)
            )
        ),
    )
    assert not layer._can_use_cake_fused_mxfp8_mixed(256, h)

    # With D25-B max_chunks=128: VL prefill width 384 (6 chunks) + 512 (8 chunks) = 14 <= 128 -> allowed!
    monkeypatch.setattr(fs_mod, "_cake_fused_mxfp8_max_chunks", lambda: 128)
    assert layer._can_use_cake_fused_mxfp8_mixed(256, h)


def test_cake_mixed_rejects_full_warmup_and_matches_piecewise_warmup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.forward_context import cudagraph_capture_warmup

    monkeypatch.setenv("VLLM_CAKE_FUSED_MXFP8", "1")
    monkeypatch.setenv("VLLM_CAKE_FUSED_MXFP8_DECODE", "1")
    monkeypatch.setenv("VLLM_CAKE_FUSED_MXFP8_MIXED", "1")
    monkeypatch.setenv("VLLM_CAKE_FUSED_MXFP8_MIN_TOKENS", "64")

    layer = object.__new__(fs_mod.DeepseekV4FlashInferSM120Attention)
    torch.nn.Module.__init__(layer)
    layer.window_size = 128
    layer.swa_cache_layer = SimpleNamespace(prefix="swa")
    layer.compressed_cache_prefix = "mla"

    # Emulate splits=2 for small T=32 so allow_small_for_min_tokens is exercised.
    fake_fns = (
        lambda: True,
        lambda **kw: None,
        lambda **kw: (2, 5),
        lambda *a, **kw: (1, 64, 1),
    )
    monkeypatch.setattr(
        layer, "_can_use_cake_fused_mxfp8_static", lambda n, h: (fake_fns, 512)
    )
    monkeypatch.setattr(fs_mod, "_get_device_facts", lambda _dev: (188, False))
    monkeypatch.setattr(fs_mod, "_cake_fused_mxfp8_max_chunks", lambda: 16)
    monkeypatch.setattr(
        fs_mod,
        "get_current_vllm_config_or_none",
        lambda: SimpleNamespace(
            model_config=SimpleNamespace(hf_config=SimpleNamespace(vision_n_layers=0))
        ),
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    pure_decode_swa = SimpleNamespace(
        num_decode_tokens=32,
        num_prefill_tokens=0,
        num_decodes=32,
        num_prefills=0,
        decode_swa_indices=torch.zeros((32, 128), dtype=torch.int32),
        decode_swa_lens=torch.ones((32,), dtype=torch.int32),
        prefill_swa_indices=None,
        prefill_swa_lens=None,
        query_start_loc_cpu=None,
        token_to_req_indices=None,
        is_valid_token=torch.ones((32,), dtype=torch.bool),
    )
    mixed_swa = SimpleNamespace(
        num_decode_tokens=16,
        num_prefill_tokens=16,
        num_decodes=16,
        num_prefills=1,
        decode_swa_indices=torch.zeros((16, 128), dtype=torch.int32),
        decode_swa_lens=torch.ones((16,), dtype=torch.int32),
        prefill_swa_indices=torch.zeros((16, 128), dtype=torch.int32),
        prefill_swa_lens=torch.ones((16,), dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 16], dtype=torch.int32),
        token_to_req_indices=torch.zeros((16,), dtype=torch.int32),
        is_valid_token=torch.ones((32,), dtype=torch.bool),
    )
    meta_pure_decode = {"swa": pure_decode_swa, "mla": SimpleNamespace()}
    meta_mixed = {"swa": mixed_swa, "mla": SimpleNamespace()}
    h = torch.zeros((32, 512), dtype=torch.bfloat16)

    monkeypatch.setattr(
        fs_mod,
        "get_forward_context",
        lambda: SimpleNamespace(
            cudagraph_runtime_mode=CUDAGraphMode.NONE,
            attn_metadata=meta_pure_decode,
        ),
    )
    # 1. FULL CG warmup must reject mixed path (never warm MXFP8 before BF16
    # FULL capture).
    with cudagraph_capture_warmup(CUDAGraphMode.FULL):
        assert not layer._can_use_cake_fused_mxfp8_mixed(32, h)

    # 2. PIECEWISE CG warmup must match PIECEWISE capture even for T=32 < MIN_TOKENS=64.
    with cudagraph_capture_warmup(CUDAGraphMode.PIECEWISE):
        assert layer._can_use_cake_fused_mxfp8_mixed(32, h)

    # 3. Eager pure-decode outside PIECEWISE must not hijack decode MIN_TOKENS policy.
    assert not layer._can_use_cake_fused_mxfp8_mixed(32, h)

    # 4. Eager mixed batch (prefill_tokens > 0) stays eligible even at
    # T=32 < MIN_TOKENS=64.
    monkeypatch.setattr(
        fs_mod,
        "get_forward_context",
        lambda: SimpleNamespace(
            cudagraph_runtime_mode=CUDAGraphMode.NONE,
            attn_metadata=meta_mixed,
        ),
    )
    assert layer._can_use_cake_fused_mxfp8_mixed(32, h)


def test_rdma_c_last_stream_mode_selection_and_comm_sync(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.model_executor.layers.fused_moe.prepare_finalize import (
        flashinfer_rdma as rdma_mod,
    )

    # Verify FlashInferRdmaPrepareAndFinalize stores pipeline_comm_green_sms cleanly
    # and routes C_last according to VLLM_FLASHINFER_RDMA_C_LAST_STREAM ("auto"|"primary"|"comm").
    timeline: list[tuple[str, str]] = []
    cur_stream = ["compute"]

    class _FakeStream:
        def __init__(self, name: str) -> None:
            self.name = name

        def wait_event(self, ev: Any) -> None:
            timeline.append((self.name, f"wait:{ev.name}"))

    class _FakeEvent:
        def __init__(self, name: str) -> None:
            self.name = name

        def record(self, stream: Any) -> None:
            timeline.append((stream.name, f"record:{self.name}"))

    @contextmanager
    def _fake_stream_ctx(stream: Any):
        prev = cur_stream[0]
        cur_stream[0] = stream.name
        try:
            yield
        finally:
            cur_stream[0] = prev

    class _FakeBuf:
        def __init__(self, slot: int, comb_sms: int) -> None:
            self.slot = slot
            self.communication_dtype = "nvfp4"
            self.dispatch_dtype = "mxfp8"
            self.combine_reduction = "nvfp4_local_partial_planned"
            self.config = SimpleNamespace(dispatch_num_sms=12, combine_num_sms=comb_sms)
            self.num_max_dispatch_tokens_per_rank = 64

        def dispatch(self, x, topk_ids, **kw):
            timeline.append((cur_stream[0], f"D{self.slot}"))
            return SimpleNamespace(
                data=torch.zeros((2, 4, 4096), dtype=torch.bfloat16),
                scales=None,
                counts=torch.zeros(2, dtype=torch.int32),
                handle=SimpleNamespace(),
            )

        def combine(self, expert_out, handle, **kw):
            timeline.append((cur_stream[0], f"C{self.slot}"))
            return SimpleNamespace(recv_hook=None)

    class _FakeExperts:
        a2_scale = None
        quant_config = None
        expects_unquantized_inputs = False
        quant_dtype = torch.bfloat16

        def finalize_weight_and_reduce_impl(self):
            return rdma_mod.TopKWeightAndReduceDelegate()

        def moe_problem_size(self, a1, w1, w2, topk_ids):
            return (1, a1.shape[0], 4096, 4096, topk_ids.shape[1])

        def workspace_shapes(self, *a, **kw):
            return ((4, 4), (4, 4), (2, 4, 4096))

        def workspace_dtype(self, dt):
            return torch.bfloat16

        def apply_expert_slice(self, **kw):
            timeline.append(
                (cur_stream[0], f"MoE:{kw['expert_start']}..{kw['expert_end']}")
            )

    compute_s = _FakeStream("compute")
    disp_s = _FakeStream("disp")
    comb_s = _FakeStream("comb")
    moe_s = _FakeStream("moe")
    c_last_s = _FakeStream("c_last")

    monkeypatch.setattr(rdma_mod, "current_stream", lambda: compute_s)
    monkeypatch.setattr(torch.cuda, "stream", _fake_stream_ctx)
    monkeypatch.setattr(rdma_mod, "_add_wave_combine_outputs", lambda out, stages: None)
    monkeypatch.setattr(rdma_mod, "_unchain_combine_mode", lambda: "all")
    monkeypatch.setattr(rdma_mod, "_dispatch_before_shared_mode", lambda: "off")
    monkeypatch.setattr(rdma_mod.current_platform, "is_cuda", lambda: False)

    bufs = (_FakeBuf(0, 20), _FakeBuf(1, 20), _FakeBuf(2, 32))
    pf = rdma_mod.FlashInferRdmaPrepareAndFinalize(
        buffers=bufs,
        max_tokens_per_rank=64,
        num_dispatchers=2,
        expert_pipeline=True,
        pipeline_comm_stream=disp_s,  # type: ignore[arg-type]
        pipeline_comm_stream_wave1=comb_s,  # type: ignore[arg-type]
        pipeline_combine_stream=comb_s,  # type: ignore[arg-type]
        pipeline_moe_stream=moe_s,  # type: ignore[arg-type]
        pipeline_moe_green_sms=156,
        pipeline_comm_green_sms=32,
        pipeline_last_combine_stream=c_last_s,  # type: ignore[arg-type]
        pipeline_wave_local_counts=(2, 2, 2),
        pipeline_comm_disjoint=False,
        pipeline_disp_can_run_combine=True,
    )
    pf._ev_prep_done = _FakeEvent("prep")  # type: ignore[assignment]
    pf._ev_moe_entry = _FakeEvent("moe_entry")  # type: ignore[assignment]
    ev_wave_d: list[Any] = [_FakeEvent(f"d{i}") for i in range(3)]
    ev_wave_moe: list[Any] = [_FakeEvent(f"m{i}") for i in range(3)]
    ev_wave_c: list[Any] = [_FakeEvent(f"c{i}") for i in range(3)]
    pf._ev_wave_d = ev_wave_d
    pf._ev_wave_moe = ev_wave_moe
    pf._ev_wave_c = ev_wave_c
    monkeypatch.setattr(pf, "_ensure_wave_events", lambda _n: None)
    monkeypatch.setattr(pf, "_get_wave_dispatch_out", lambda *a, **kw: None)
    monkeypatch.setattr(
        pf,
        "_allocate_n_wave_pipeline_buffers",
        lambda *a, **kw: (
            torch.zeros(1),
            torch.zeros(1),
            (
                torch.zeros((2, 4, 4096), dtype=torch.bfloat16),
                torch.zeros((2, 4, 4096), dtype=torch.bfloat16),
                torch.zeros((2, 4, 4096), dtype=torch.bfloat16),
            ),
        ),
    )
    monkeypatch.setattr(
        pf,
        "_get_combine_stage_outs",
        lambda num_stages, num_tokens, hidden_size, dtype, device: tuple(
            torch.zeros((num_tokens, hidden_size), dtype=dtype)
            for _ in range(num_stages)
        ),
    )
    monkeypatch.setattr(pf, "_supports_expert_slice_num_sms", lambda _fe: False)
    monkeypatch.setattr(pf, "_postprocess_recv", lambda d, s, *a: (d, s))

    class _CudaLikeTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:  # type: ignore[override]
            return True

    a1 = torch.zeros((4, 4096), dtype=torch.bfloat16).as_subclass(_CudaLikeTensor)
    out = torch.zeros((4, 4096), dtype=torch.bfloat16)
    topk_ids = torch.zeros((4, 2), dtype=torch.int32)
    topk_w = torch.ones((4, 2), dtype=torch.float32)

    def _run_mode(mode: str) -> list[tuple[str, str]]:
        timeline.clear()
        monkeypatch.setenv("VLLM_FLASHINFER_RDMA_C_LAST_STREAM", mode)
        pf.run_expert_pipeline(
            fused_experts=_FakeExperts(),  # type: ignore[arg-type]
            output=out,
            a1=a1,
            w1=torch.zeros(6, 1, 1),
            w2=torch.zeros(6, 1, 1),
            topk_weights=topk_w,
            topk_ids=topk_ids,
            activation=rdma_mod.MoEActivation.SILU,
            global_num_experts=12,
            local_num_experts=6,
            expert_map=None,
        )
        return list(timeline)

    # "auto": C2 runs on moe_stream (156 compute SMs), no wait on c1.
    tl_auto = _run_mode("auto")
    assert ("moe", "C2") in tl_auto

    # "primary": C2 runs on c_last_stream (primary 188-SM context).
    tl_primary = _run_mode("primary")
    assert ("c_last", "C2") in tl_primary

    # "comm": C2 borrows shared 32-SM disp_stream AND waits on ALL prior wave
    # combines (c0 on comb_stream AND c1 on disp_stream) before launching!
    tl_comm = _run_mode("comm")
    assert ("disp", "C2") in tl_comm
    c2_idx = tl_comm.index(("disp", "C2"))
    wait_c0_idx = tl_comm.index(("disp", "wait:c0"))
    wait_c1_idx = tl_comm.index(("disp", "wait:c1"))
    assert wait_c0_idx < c2_idx
    assert wait_c1_idx < c2_idx


def test_all2all_utils_exact_asym_shared_comm_switch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.model_executor.layers.fused_moe import all2all_utils
    from vllm.model_executor.layers.fused_moe.prepare_finalize import (
        flashinfer_rdma as rdma_mod,
    )
    from vllm.utils import cuda_green_ctx

    captured_green_calls: list[dict[str, Any]] = []
    captured_handles: list[dict[str, Any]] = []

    class _FakeGreenCtx:
        def __init__(
            self,
            comm_sms: int,
            compute_sms: int,
            disjoint: tuple[int, ...] = (),
        ) -> None:
            self.comm_sms = comm_sms
            self.compute_sms = compute_sms
            self.disjoint_comm_sms = disjoint
            self.has_disjoint_comm_ctxs = len(disjoint) >= 2
            self.comm_stream = object()
            self.compute_stream = object()
            self.disjoint_comm_streams = tuple(object() for _ in disjoint)

    def _fake_create_green_ctx(
        *,
        comm_sms: int,
        comm_group_sms: tuple[int, ...] | None = None,
        force_enable: bool = False,
    ) -> _FakeGreenCtx:
        captured_green_calls.append(
            {"comm_sms": comm_sms, "comm_group_sms": comm_group_sms}
        )
        if comm_group_sms:
            return _FakeGreenCtx(comm_sms, 188 - comm_sms, comm_group_sms)
        return _FakeGreenCtx(comm_sms, 188 - comm_sms)

    monkeypatch.setattr(
        cuda_green_ctx,
        "resolve_disjoint_comm_group_sms",
        lambda total, *, disp_sms=None, comb_sms=None, device=None: (
            plan_disjoint_comm_group_sms(
                total, disp_sms=disp_sms, comb_sms=comb_sms, major=12, minor=0
            )
        ),
    )
    monkeypatch.setattr(
        cuda_green_ctx, "maybe_create_comm_compute_green_ctx", _fake_create_green_ctx
    )
    monkeypatch.setattr(all2all_utils, "get_or_create_compute_aux_stream", lambda: None)
    monkeypatch.setattr(
        all2all_utils,
        "get_or_create_comm_green_streams",
        lambda count=2, priority=-1: (object(), object()),
    )
    monkeypatch.setattr(
        rdma_mod.FlashInferRdmaPrepareAndFinalize,
        "supports_combine_accumulate",
        staticmethod(lambda: True),
    )
    monkeypatch.setattr(
        all2all_utils,
        "get_current_vllm_config",
        lambda: SimpleNamespace(parallel_config=SimpleNamespace(use_ubatching=False)),
    )

    class _FakeA2A:
        world_size = 16

        def get_handle(self, args: dict[str, Any]) -> Any:
            captured_handles.append(dict(args))
            return SimpleNamespace(
                config=SimpleNamespace(
                    dispatch_num_sms=args["dispatch_num_sms"],
                    combine_num_sms=args["combine_num_sms"],
                ),
                communication_dtype="nvfp4",
                combine_reduction="nvfp4_local_partial_planned",
                dispatch_dtype="mxfp8",
                num_max_dispatch_tokens_per_rank=args[
                    "num_max_dispatch_tokens_per_rank"
                ],
            )

        def get_pipeline_comm_stream(self, priority: int = -1, slot: int = 0) -> Any:
            return object()

    class _FakeMoe:
        use_fi_rdma_kernels = True
        max_num_tokens = 256
        hidden_dim = 7168
        num_experts = 384
        num_local_experts = 24
        experts_per_token = 8
        moe_parallel_config = SimpleNamespace(
            ep_rank=0,
            sp_size=1,
            is_sequence_parallel=False,
            use_passthrough_all2all=False,
            use_all2all_kernels=True,
        )

        def __getattr__(self, name: str) -> Any:
            if name.startswith("use_") and name.endswith("_kernels"):
                return False
            raise AttributeError(name)

    moe = _FakeMoe()
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE", "1")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_WAVES", "3")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_GREEN_CTX", "32")
    monkeypatch.setenv(
        "VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_DISJOINT_COMM_GREEN_CTX", "1"
    )
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_PIPELINE_DISPATCH_SMS", "12")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_PIPELINE_COMBINE_SMS", "20")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_PIPELINE_FULL_SMS", "64")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_ALLOW_UNEVEN", "1")

    # Mode 0 (default): uses hardware-disjoint (8, 24) GreenCtx -> disp clamped to 8, comb=20.
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_EXACT_ASYM_SHARED_COMM", "0")
    pf_disjoint = all2all_utils.maybe_make_prepare_finalize(
        moe,  # type: ignore[arg-type]
        quant_config=None,
        allow_new_interface=True,
        all2all_manager=_FakeA2A(),
    )
    assert captured_green_calls[-1]["comm_group_sms"] == (8, 24)
    assert captured_handles[0]["dispatch_num_sms"] == 8
    assert captured_handles[0]["combine_num_sms"] == 20
    assert captured_handles[2]["combine_num_sms"] == 64
    assert pf_disjoint._pipeline_comm_disjoint is True  # type: ignore[union-attr]
    assert pf_disjoint._pipeline_comm_green_sms == 32  # type: ignore[union-attr]

    # Mode 1: switches to shared 32-SM Comm GreenCtx so exact (12, 20) runs unclamped!
    captured_green_calls.clear()
    captured_handles.clear()
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_EXACT_ASYM_SHARED_COMM", "1")
    pf_shared = all2all_utils.maybe_make_prepare_finalize(
        moe,  # type: ignore[arg-type]
        quant_config=None,
        allow_new_interface=True,
        all2all_manager=_FakeA2A(),
    )
    assert captured_green_calls[-1]["comm_group_sms"] is None
    assert captured_handles[0]["dispatch_num_sms"] == 12
    assert captured_handles[0]["combine_num_sms"] == 20
    assert pf_shared._pipeline_comm_disjoint is False  # type: ignore[union-attr]
    assert pf_shared._pipeline_comm_green_sms == 32  # type: ignore[union-attr]


def test_wqb4_guards_b12x_splitk_zero_elim_without_per_stream_sem(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import vllm.model_executor.kernels.linear.mxfp8.b12x as b12x_mod
    from vllm.models.deepseek_v41.attention import DeepseekV4Attention

    class _DummyAttn:
        indexer = object()
        use_pcp = False
        aux_stream_list = [object(), object()]
        ln_events = [object(), object(), object(), object(), object()]

    fake_ctx = SimpleNamespace(attn_metadata={"k": object()})
    monkeypatch.setattr(
        "vllm.models.deepseek_v41.attention.get_forward_context",
        lambda: fake_ctx,
    )
    monkeypatch.setattr(
        "vllm.models.deepseek_v41.attention.dbo_should_serialize_comm",
        lambda: False,
    )
    monkeypatch.setenv("VLLM_DSV41_OVERLAP_INDEXER_WQ_B", "4")
    x = torch.empty((16, 64))

    # 1. Default B12X_SPLITK_ZERO_ELIM=off -> allowed regardless of b12x flag.
    monkeypatch.setenv("B12X_SPLITK_ZERO_ELIM", "off")
    monkeypatch.setattr(b12x_mod, "_get_b12x_dense_gemm_mod", lambda: SimpleNamespace())
    assert DeepseekV4Attention._can_use_overlap_v4(_DummyAttn(), x) is True

    # 2. Active zero-elim with legacy b12x (no per-stream sem) -> safely rejected.
    monkeypatch.setenv("B12X_SPLITK_ZERO_ELIM", "k0_early_reset")
    monkeypatch.setattr(b12x_mod, "_get_b12x_dense_gemm_mod", lambda: SimpleNamespace())
    assert DeepseekV4Attention._can_use_overlap_v4(_DummyAttn(), x) is False

    # 3. Active zero-elim with patched b12x (_SPLITK_PER_STREAM_SEM=True) -> allowed.
    monkeypatch.setattr(
        b12x_mod,
        "_get_b12x_dense_gemm_mod",
        lambda: SimpleNamespace(_SPLITK_PER_STREAM_SEM=True),
    )
    assert DeepseekV4Attention._can_use_overlap_v4(_DummyAttn(), x) is True


def test_gate_gemm_workspace_per_stream_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.model_executor.kernels.linear.cute_dsl import sm120_gate_gemm as gate

    cur_stream = [1001]
    monkeypatch.setattr(
        torch.cuda,
        "current_stream",
        lambda dev=None: SimpleNamespace(cuda_stream=cur_stream[0]),
    )
    k1 = gate._gate_stream_key(0)
    cur_stream[0] = 2002
    k2 = gate._gate_stream_key(0)
    assert k1 == (0, 1001)
    assert k2 == (0, 2002)
    assert k1 != k2

    # Verify _CublasLtGateEngine._workspace_for_stream isolates distinct streams
    # and never allocates while capturing.
    eng = object.__new__(gate._CublasLtGateEngine)
    eng.device = torch.device("cpu")
    eng.workspace_bytes = 64
    eng._workspace = torch.empty(64, dtype=torch.uint8)
    eng._workspaces = {}

    class _NoOpDevice:
        def __init__(self, dev: Any) -> None:
            pass

        def __enter__(self) -> None:
            pass

        def __exit__(self, *args: Any) -> None:
            pass

    monkeypatch.setattr(torch.cuda, "device", _NoOpDevice)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    ws1 = eng._workspace_for_stream(1001)
    assert ws1 is eng._workspace
    ws2 = eng._workspace_for_stream(2002)
    assert ws2 is not None and ws2 is not ws1
    assert eng._workspace_for_stream(2002) is ws2

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert eng._workspace_for_stream(3003) is None
    assert eng._workspace_for_stream(2002) is ws2
