# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for vllm#60732 (DBO/GreenCtx DSA indexer SM count planning)
and vllm#71152 (load-time mHC boundary warmup)."""

import importlib
import sys
import types
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from vllm.config import CUDAGraphMode
from vllm.model_executor.layers.sparse_indexer import decode as sparse_decode
from vllm.models.deepseek_v41.nvidia import model as dsv41_model
from vllm.v1.attention.backends.mla import indexer as indexer_module
from vllm.v1.worker.gpu import ubatch_utils as gpu_ubatch_utils
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.ubatch_utils import UBatchSlice

pytestmark = pytest.mark.cpu_test


def _noop_decorator(fn=None, **_kwargs):
    if fn is not None:
        return fn
    return lambda inner: inner


def _mk_module(mod_name: str, **attrs: Any) -> types.ModuleType:
    mod = types.ModuleType(mod_name)
    for k, v in attrs.items():
        setattr(mod, k, v)
    return mod


def _import_mhc_boundary(monkeypatch):
    """Import mhc_boundary on CPU, stubbing cutlass only if absent."""
    mod_name = "vllm.models.deepseek_v41.nvidia.ops.mhc_boundary"
    if importlib.util.find_spec("cutlass") is not None:
        return importlib.import_module(mod_name)

    fake_cute = _mk_module(
        "cutlass.cute",
        jit=_noop_decorator,
        kernel=_noop_decorator,
        Tensor=object,
        Pointer=object,
        struct=_noop_decorator,
        runtime=types.SimpleNamespace(make_fake_stream=lambda **_k: None),
    )
    fake_cutlass = _mk_module(
        "cutlass",
        Float32=float,
        Int32=int,
        Int64=int,
        Uint32=int,
        const_expr=lambda x: x,
        cute=fake_cute,
    )
    fake_dialects = _mk_module(
        "cutlass._mlir.dialects",
        llvm=types.SimpleNamespace(AsmDialect=types.SimpleNamespace(AD_ATT=0)),
    )
    fake_mlir = _mk_module("cutlass._mlir", dialects=fake_dialects)
    fake_dsl = _mk_module(
        "cutlass.cutlass_dsl",
        T=types.SimpleNamespace(),
        dsl_user_op=_noop_decorator,
    )
    fake_mem = _mk_module("cutlass.memory", SmemAllocator=object)
    fake_cvt = _mk_module("vllm.cute_utils.cvt", fp32x2_to_bf16x2=lambda *a, **k: None)

    for name, mod in (
        ("cutlass", fake_cutlass),
        ("cutlass.cute", fake_cute),
        ("cutlass._mlir", fake_mlir),
        ("cutlass._mlir.dialects", fake_dialects),
        ("cutlass.cutlass_dsl", fake_dsl),
        ("cutlass.memory", fake_mem),
        ("vllm.cute_utils.cvt", fake_cvt),
    ):
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.delitem(sys.modules, mod_name, raising=False)
    return importlib.import_module(mod_name)


def test_indexer_build_uses_dynamic_deep_gemm_num_sms(monkeypatch):
    """DeepseekV32IndexerMetadataBuilder.build() queries deep_gemm.get_num_sms()
    rather than a cached full-GPU SM count (vllm#60732)."""
    active_sms = {"count": 156}
    recorded_sms: list[int] = []

    monkeypatch.setattr(indexer_module.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(indexer_module, "has_deep_gemm", lambda: True)
    monkeypatch.setattr(indexer_module, "get_num_sms", lambda: active_sms["count"])

    def fake_schedule(seq_lens, page_size, num_sms, indices=None):
        recorded_sms.append(num_sms)
        return torch.arange((num_sms + 1) * 2, dtype=torch.int32).view(num_sms + 1, 2)

    monkeypatch.setattr(
        indexer_module, "get_paged_mqa_logits_metadata", fake_schedule
    )

    builder = object.__new__(indexer_module.DeepseekV32IndexerMetadataBuilder)
    builder.device = torch.device("cpu")
    builder.dcp_world_size = 1
    builder.dcp_rank = 0
    builder.use_pcp = False
    builder.compress_ratio = 1
    builder.supports_varlen = False
    builder.use_flattening = False
    builder.indexer_uses_fp4 = False
    builder.cp_kv_cache_interleave_size = 1
    builder.kv_cache_spec = SimpleNamespace(num_states=64)
    builder.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
        speculative_config=None,
    )
    builder.reorder_batch_threshold = 1
    builder.decode_threshold = 1
    builder.use_shardq = False
    builder.pcp_world_size = 1
    builder.num_speculative_tokens = 0
    builder.varlen_decode_graphs = False
    builder.scheduler_metadata_buffer = torch.zeros((188 + 1, 2), dtype=torch.int32)
    builder.decode_lens_buffer = torch.zeros(16, dtype=torch.int32)
    builder.per_req_decode_lens_buffer = torch.zeros(16, dtype=torch.int32)
    builder.decode_seq_lens_buffer = torch.zeros(16, dtype=torch.int32)
    builder.global_decode_seq_lens_buffer = torch.zeros(16, dtype=torch.int32)
    builder.decode_indices_buffer = torch.zeros(16, dtype=torch.int32)
    builder.arange_buffer = torch.arange(16, dtype=torch.int32)
    builder.offsets_buffer = torch.arange(1, dtype=torch.int32)
    builder.expanded_block_table_buffer = torch.zeros((16, 4), dtype=torch.int32)
    builder.expanded_seq_lens_buffer = torch.zeros(16, dtype=torch.int32)
    builder.should_build_custom_decode_rows = lambda *_a, **_k: False

    common = SimpleNamespace(
        num_reqs=2,
        num_actual_tokens=2,
        max_query_len=1,
        max_seq_len=64,
        query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 1, 2], dtype=torch.int32),
        seq_lens=torch.tensor([32, 48], dtype=torch.int32),
        _seq_lens_cpu=torch.tensor([32, 48], dtype=torch.int32),
        seq_lens_cpu_upper_bound=torch.tensor([32, 48], dtype=torch.int32),
        block_table_tensor=torch.zeros((2, 4), dtype=torch.int32),
        slot_mapping=torch.tensor([0, 1], dtype=torch.int64),
        causal=True,
        dcp_local_seq_lens=None,
    )

    # Under DBO / GreenCtx SM cap (156 SMs).
    meta_capped = builder.build(0, common)
    assert meta_capped.decode is not None
    assert meta_capped.decode.schedule_metadata.shape == (157, 2)
    assert recorded_sms == [156]

    # Outside SM cap (full 188 SMs).
    active_sms["count"] = 188
    meta_full = builder.build(0, common)
    assert meta_full.decode is not None
    assert meta_full.decode.schedule_metadata.shape == (189, 2)
    assert recorded_sms == [156, 188]


def test_indexer_draft_decode_update_preserves_schedule_sm_count(monkeypatch):
    """update_draft_decode_metadata() reuses decode.schedule_metadata.shape[0] - 1
    so draft steps match the microbatch SM count (vllm#60732)."""
    recorded_sms: list[int] = []
    monkeypatch.setattr(indexer_module.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(indexer_module, "has_deep_gemm", lambda: True)

    def fake_schedule(seq_lens, page_size, num_sms, indices=None):
        recorded_sms.append(num_sms)
        return torch.full((num_sms + 1, 2), 7, dtype=torch.int32)

    monkeypatch.setattr(
        indexer_module, "get_paged_mqa_logits_metadata", fake_schedule
    )

    builder = object.__new__(indexer_module.DeepseekV32IndexerMetadataBuilder)
    builder.dcp_world_size = 1
    builder.compress_ratio = 1
    builder.arange_buffer = torch.arange(8, dtype=torch.int32)
    builder.kv_cache_spec = SimpleNamespace(num_states=64)

    capped_sms = 156
    decode = indexer_module.DeepSeekV32IndexerDecodeMetadata(
        block_table=torch.zeros((2, 4), dtype=torch.int32),
        seq_lens=torch.zeros((2, 1), dtype=torch.int32),
        decode_lens=torch.zeros(2, dtype=torch.int32),
        requires_padding=False,
        schedule_metadata=torch.zeros((capped_sms + 1, 2), dtype=torch.int32),
        indices=None,
    )
    metadata = indexer_module.DeepseekV32IndexerMetadata(
        seq_lens=torch.tensor([32, 48], dtype=torch.int32),
        max_seq_len=64,
        slot_mapping=torch.zeros(2, dtype=torch.int64),
        num_decodes=2,
        num_decode_tokens=2,
        num_prefills=0,
        num_prefill_tokens=0,
        decode=decode,
        block_table=torch.zeros((2, 4), dtype=torch.int32),
    )

    builder.update_draft_decode_metadata(metadata)
    assert recorded_sms == [capped_sms]
    assert torch.all(decode.schedule_metadata == 7)


@pytest.mark.parametrize(
    ("has_green_ctx", "use_for_capture", "cg_mode", "for_capture", "expect_active"),
    [
        # No GreenCtx: always enter sm_control (matches upstream vllm#60732).
        (False, False, CUDAGraphMode.NONE, False, True),
        (False, False, CUDAGraphMode.FULL, True, True),
        (False, False, CUDAGraphMode.FULL, False, True),
        # GreenCtx enabled for capture too: always enter sm_control.
        (True, True, CUDAGraphMode.NONE, False, True),
        (True, True, CUDAGraphMode.FULL, True, True),
        (True, True, CUDAGraphMode.FULL, False, True),
        # GreenCtx disabled for capture (e.g. flashinfer_rdma): eager uses
        # sm_control; capture and FULL replay stay on full-GPU SMs.
        (True, False, CUDAGraphMode.NONE, False, True),
        (True, False, CUDAGraphMode.FULL, True, False),
        (True, False, CUDAGraphMode.FULL, False, False),
    ],
)
def test_ubatch_prepare_wraps_prepare_attn_with_sm_control(
    monkeypatch, has_green_ctx, use_for_capture, cg_mode, for_capture, expect_active
):
    """UBatchRunner.prepare() activates self.sm_control during prepare_attn()
    whenever the microbatch will execute under self.sm_control."""
    sm_state = {"active": False, "enters": 0, "exits": 0}
    seen_active: list[bool] = []

    class _FakeSMControl:
        def __enter__(self):
            sm_state["active"] = True
            sm_state["enters"] += 1

        def __exit__(self, *_exc):
            sm_state["active"] = False
            sm_state["exits"] += 1

    runner = object.__new__(gpu_ubatch_utils.UBatchRunner)
    runner.num_ubatches = 2
    runner.dcp_size = 1
    runner.dcp_rank = 0
    runner.cp_interleave = 1
    runner.green_ctx = object() if has_green_ctx else None
    runner._use_green_ctx_for_capture = use_for_capture
    runner.sm_control = _FakeSMControl()
    runner.ubatch_query_start_loc = [
        torch.zeros(4, dtype=torch.int32),
        torch.zeros(4, dtype=torch.int32),
    ]
    runner.ubatch_seq_lens = [
        torch.zeros(4, dtype=torch.int32),
        torch.zeros(4, dtype=torch.int32),
    ]
    runner.ubatch_dcp_local_seq_lens = [None, None]
    runner.attn_groups = []
    runner.kv_cache_config = SimpleNamespace(kv_cache_groups=[])
    runner.parallel_config = SimpleNamespace(data_parallel_size=1)
    runner.vllm_config = SimpleNamespace()
    runner._make_forward_contexts = lambda *a, **k: []

    def fake_prepare_attn(*args, **kwargs):
        seen_active.append(sm_state["active"])
        return {}

    runner.model_state = SimpleNamespace(prepare_attn=fake_prepare_attn)

    slices = [
        UBatchSlice(request_slice=slice(0, 1), token_slice=slice(0, 1)),
        UBatchSlice(request_slice=slice(1, 2), token_slice=slice(1, 2)),
    ]
    monkeypatch.setattr(
        gpu_ubatch_utils, "create_ubatch_slices", lambda *a, **k: slices
    )
    monkeypatch.setattr(
        gpu_ubatch_utils,
        "_slice_input_batch",
        lambda *a, **k: SimpleNamespace(is_padding=None),
    )
    monkeypatch.setattr(
        gpu_ubatch_utils, "build_slot_mappings_by_layer", lambda *a, **k: {}
    )
    monkeypatch.setattr(
        gpu_ubatch_utils, "continued_tokens", lambda *a, **k: [0, 0]
    )

    input_batch = SimpleNamespace(num_scheduled_tokens=np.array([1, 1]))
    block_tables = (torch.zeros((2, 4), dtype=torch.int32),)
    slot_mappings = torch.zeros((1, 2), dtype=torch.int64)
    desc = BatchExecutionDescriptor(
        cg_mode, 2, 2, uniform_token_count=1, num_ubatches=2
    )

    runner.prepare(
        input_batch,
        block_tables,
        slot_mappings,
        desc,
        for_capture=for_capture,
    )

    assert seen_active == [expect_active, expect_active]
    assert sm_state["active"] is False
    expected_entries = 2 if expect_active else 0
    assert sm_state["enters"] == expected_entries
    assert sm_state["exits"] == expected_entries


def test_sparse_decode_tp_split_uses_deep_gemm_get_num_sms(monkeypatch):
    """_decode_topk_tp_split uses deep_gemm.get_num_sms() instead of static
    num_compute_units so TP-split decode obeys DBO/GreenCtx SM caps."""
    recorded_sms: list[int] = []
    monkeypatch.setattr(
        sparse_decode, "get_tensor_model_parallel_world_size", lambda: 1
    )
    monkeypatch.setattr(sparse_decode, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(sparse_decode, "get_num_sms", lambda: 140)

    def fake_schedule(seq_lens, page_size, num_sms):
        recorded_sms.append(num_sms)
        return torch.zeros((num_sms + 1, 2), dtype=torch.int32)

    monkeypatch.setattr(sparse_decode, "get_paged_mqa_logits_metadata", fake_schedule)
    monkeypatch.setattr(
        sparse_decode,
        "fp8_fp4_paged_mqa_logits",
        lambda *a, **k: torch.zeros((2, 8), dtype=torch.float32),
    )

    class _Selector:
        def takes_bf16_logits(self, *_a):
            return True

        def __call__(self, _logits, _sl, _nn, out, _topk, _max_sl):
            out.fill_(1)

    monkeypatch.setattr(sparse_decode, "get_indexer_topk", lambda _b: _Selector())
    monkeypatch.setattr(
        "vllm.models.common.ops.sequence_parallel.tp_all_gather", lambda x: x
    )

    q = torch.zeros((2, 1, 4, 8), dtype=torch.float32)
    weights = torch.zeros((2, 4), dtype=torch.float32)
    kv_cache = torch.zeros((1, 64, 8), dtype=torch.uint8)
    seq_lens = torch.tensor([[16], [16]], dtype=torch.int32)
    block_table = torch.zeros((2, 2), dtype=torch.int32)
    topk_dst = torch.full((2, 4), -1, dtype=torch.int32)

    sparse_decode._decode_topk_tp_split(
        (q, None),
        weights,
        kv_cache,
        seq_lens,
        block_table,
        topk_dst,
        topk_tokens=4,
        max_model_len=64,
        max_seq_len=64,
        logits_dtype=torch.float32,
        topk_backend="auto",
    )
    assert recorded_sms == [140]
    assert torch.all(topk_dst == 1)


def test_warmup_mhc_boundary_precompiles_unique_tiles_within_max_tokens(monkeypatch):
    """warmup_mhc_boundary compiles each distinct boundary_tile(tokens) once
    for 0 < tokens <= MAX_TOKENS and skips out-of-range sizes (vllm#71152)."""
    mhc_boundary = _import_mhc_boundary(monkeypatch)
    compiled_keys: list[tuple[int, int, int]] = []
    monkeypatch.setattr(mhc_boundary, "_KERNELS", {})
    def _fake_compile(hidden: int, iters: int, tile: int):
        compiled_keys.append((hidden, iters, tile))
        return lambda *_a: None

    monkeypatch.setattr(mhc_boundary, "_compile", _fake_compile)

    sizes = [
        0,
        -4,
        1,
        2,
        16,
        29,
        32,
        mhc_boundary.MAX_TOKENS,
        mhc_boundary.MAX_TOKENS + 1,
    ]
    mhc_boundary.warmup_mhc_boundary(5120, 20, sizes)

    expected_tiles = sorted(
        {
            mhc_boundary.boundary_tile(t)
            for t in sizes
            if 0 < t <= mhc_boundary.MAX_TOKENS
        }
    )
    assert sorted(t for _, _, t in compiled_keys) == expected_tiles
    assert len(compiled_keys) == len(expected_tiles)

    # Second call with overlapping sizes must reuse cached _KERNELS entries.
    mhc_boundary.warmup_mhc_boundary(5120, 20, sizes)
    assert len(compiled_keys) == len(expected_tiles)


@pytest.mark.parametrize("pre_processed", [False, True])
@pytest.mark.parametrize("enable_jit_warmup", [False, True])
def test_dsv41_process_weights_after_loading_triggers_mhc_boundary_warmup(
    monkeypatch, pre_processed, enable_jit_warmup
):
    """DeepseekV4DecoderLayer and DeepseekV4EncoderBoundaryLayer invoke
    warmup_mhc_boundary at load time when enable_jit_warmup is True (vllm#71152)."""
    mhc_boundary = _import_mhc_boundary(monkeypatch)
    prepared: list[torch.Tensor] = []
    warmed: list[tuple[int, int, list[int]]] = []

    def _fake_prepare_boundary_weight(fn: torch.Tensor) -> torch.Tensor:
        prepared.append(fn)
        return torch.ones(4)

    monkeypatch.setattr(
        mhc_boundary,
        "prepare_boundary_weight",
        _fake_prepare_boundary_weight,
    )
    def _fake_warmup(h: int, iters: int, sizes: Any) -> None:
        warmed.append((h, iters, list(sizes)))

    monkeypatch.setattr(mhc_boundary, "warmup_mhc_boundary", _fake_warmup)
    monkeypatch.setattr(dsv41_model, "is_weights_pre_processed", lambda: pre_processed)
    cfg = SimpleNamespace(
        kernel_config=SimpleNamespace(enable_jit_warmup=enable_jit_warmup),
        compilation_config=SimpleNamespace(cudagraph_capture_sizes=[1, 16, 64]),
    )
    monkeypatch.setattr(dsv41_model, "get_current_vllm_config_or_none", lambda: cfg)

    dec_layer = object.__new__(dsv41_model.DeepseekV4DecoderLayer)
    dec_layer.ffn = SimpleNamespace(take_mxfp8_rows=lambda: None)
    dec_layer._maybe_enable_b12x_wo_b_prequantized = lambda: None
    dec_layer._maybe_enable_b12x_wqa_prequantized = lambda: None
    dec_layer._maybe_enable_b12x_wqb_prequantized = lambda: None
    dec_layer.hc_attn_boundary_weight = torch.zeros(4)
    dec_layer.hc_ffn_boundary_weight = torch.zeros(4)
    dec_layer.hc_attn_fn = torch.zeros(4)
    dec_layer.hc_ffn_fn = torch.zeros(4)
    dec_layer.hidden_size = 5120
    dec_layer.hc_sinkhorn_iters = 20

    dec_layer.process_weights_after_loading()
    assert len(prepared) == (0 if pre_processed else 2)
    assert warmed == ([(5120, 20, [1, 16, 64])] if enable_jit_warmup else [])

    prepared.clear()
    warmed.clear()
    enc_layer = object.__new__(dsv41_model.DeepseekV4EncoderBoundaryLayer)
    enc_layer.hc_attn_boundary_weight = torch.zeros(4)
    enc_layer.hc_attn_fn = torch.zeros(4)
    enc_layer.hidden_size = 5120
    enc_layer.hc_sinkhorn_iters = 20

    enc_layer.process_weights_after_loading()
    assert len(prepared) == (0 if pre_processed else 1)
    assert warmed == ([(5120, 20, [1, 16, 64])] if enable_jit_warmup else [])
