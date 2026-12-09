# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for DeepSeek-V4.1 21L encoder-only prefill on 2x(DP4+EP4, TP=1)
paired with 1x(DP16+EP16, TP=1) Decode + SM120 Cake footer KV + nvfp4_local_partial
(GitLab #400).
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from vllm.config import (
    CacheConfig,
    CUDAGraphMode,
    KVTransferConfig,
    VllmConfig,
)
from vllm.config.cache import KVCacheLayout
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
    NixlBaseConnectorWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    compute_nixl_compatibility_hash,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.validation import (
    validate_remote_agent_handshake,
)
from vllm.forward_context import (
    BatchDescriptor,
    ForwardContext,
    cudagraph_capture_warmup,
    get_forward_context,
    in_cudagraph_capture_warmup,
    in_piecewise_cudagraph_capture_warmup,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize.flashinfer_rdma import (
    FlashInferRdmaPrepareAndFinalize,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceDelegate,
)
from vllm.models.deepseek_v41.boundary_cache import (
    BoundarySkipBatch,
    DeepseekV4BoundaryCache,
    boundary_cache_layout,
)
from vllm.models.deepseek_v41.common.engram import DEAD_ID
from vllm.models.deepseek_v41.nvidia.model import (
    DeepseekV4Model,
    is_dsv41_encoder_only_unused_weight,
)
from vllm.models.deepseek_v41.nvidia.model_state import DeepseekV41ModelState
from vllm.utils.b12x import b12x_plan_capacity
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_planning import (
    get_global_kv_cache_groups,
    get_kv_cache_configs,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    DFlashSlidingWindowManager,
    FullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheGroup,
    KVCacheLayerConfig,
    MLAAttentionSpec,
)
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]


def _build_dsv41_tp1_layer_configs(
    *,
    is_producer: bool,
    encoder_only_handoff: bool,
    kv_format: str = "nvfp4_fp8idx",
    with_dspark: bool = True,
    max_concurrent_batches: int = 1,
) -> dict[str, KVCacheLayerConfig]:
    layers: dict[str, KVCacheLayerConfig] = {}
    if kv_format == "nvfp4_fp8idx":
        cache_dtype = "nvfp4_ds_mla"
        main_content_bytes = 288
        idx_head_size = 132
        swa_content_bytes = 528
    elif kv_format == "nvfp4_mxfp4idx":
        cache_dtype = "nvfp4_ds_mla"
        main_content_bytes = 288
        idx_head_size = 68
        swa_content_bytes = 528
    else:
        cache_dtype = "fp8_ds_mla"
        main_content_bytes = 528
        idx_head_size = 132
        swa_content_bytes = 528

    swa_stride_align = math.lcm(swa_content_bytes, main_content_bytes)
    for lid, ratio in ((2, 2), (8, 2), (14, 2), (20, 1)):
        layers[f"language_model.model.layers.{lid}.attn"] = (
            FullAttentionManager.layer_config(
                MLAAttentionSpec(
                    block_size=64,
                    num_kv_heads=1,
                    max_tp_shards=1,
                    head_size=512,
                    dtype=torch.uint8,
                    tokens_per_state=ratio,
                    cache_dtype_str=cache_dtype,
                    alignment=512,
                    model_version="deepseek_v4",
                    state_content_bytes=main_content_bytes,
                )
            )
        )
        layers[f"language_model.model.layers.{lid}.attn.indexer.k_cache"] = (
            FullAttentionManager.layer_config(
                MLAAttentionSpec(
                    block_size=64,
                    num_kv_heads=1,
                    max_tp_shards=1,
                    head_size=idx_head_size,
                    dtype=torch.uint8,
                    tokens_per_state=ratio,
                    alignment=512,
                    block_stride_alignment=256,
                )
            )
        )
        if ratio > 1:
            layers[f"language_model.model.layers.{lid}.attn.compressor.state_cache"] = (
                CircularBufferManager.layer_config(
                    AttentionSpec(
                        block_size=8,
                        num_kv_heads=1,
                        max_tp_shards=1,
                        head_size=513,
                        head_size_v=0,
                        dtype=torch.float32,
                    )
                )
            )

    num_swa = 20 if is_producer else (43 if with_dspark else 40)
    for lid in range(num_swa):
        partition = ""
        extra_retained = 0
        if encoder_only_handoff:
            partition = "encoder_swa" if lid < 20 else "decoder_swa"
            extra_retained = 1
        layers[f"language_model.model.layers.{lid}.attn.swa_cache"] = (
            SlidingWindowManager.layer_config(
                MLAAttentionSpec(
                    block_size=32,
                    num_kv_heads=1,
                    max_tp_shards=1,
                    head_size=512,
                    dtype=torch.uint8,
                    cache_dtype_str=cache_dtype,
                    state_content_bytes=swa_content_bytes,
                    alignment=512,
                    block_stride_alignment=swa_stride_align,
                    model_version="deepseek_v4",
                ),
                sliding_window=128,
                extra_retained_tokens=extra_retained,
                bounded_replay=True,
                transfer_partition=partition,
            )
        )

    if encoder_only_handoff:
        bc = DeepseekV4BoundaryCache(
            hidden_size=5120,
            hc_mult=4,
            window_size=128,
            model_dtype=torch.bfloat16,
            prefix="language_model.model.layers.20.boundary_cache",
            tp_size=1,
            tp_rank=0,
            register_context=False,
        )
        layers[bc.prefix] = bc.get_kv_cache_config(
            cast(
                VllmConfig,
                SimpleNamespace(max_concurrent_batches=max_concurrent_batches),
            )
        )

    if not is_producer and with_dspark:
        for dlid in range(3):
            layers[f"draft_model.layers.{dlid}.attn"] = (
                DFlashSlidingWindowManager.layer_config(
                    AttentionSpec(
                        block_size=32,
                        num_kv_heads=1,
                        head_size=512,
                        head_size_v=0,
                        dtype=torch.uint8,
                        state_content_bytes=swa_content_bytes,
                    ),
                    sliding_window=128,
                    num_speculative_tokens=3,
                    max_in_flight_steps=2,
                    num_lookahead_tokens=3,
                    rebuilt_by_replay=True,
                )
            )
    return layers


def _make_hma_tp1_vllm_config(
    *,
    is_producer: bool,
    encoder_only_handoff: bool,
    dp_size: int,
    max_num_batched_tokens: int,
) -> Any:
    hf_config = SimpleNamespace(
        num_hidden_layers=40,
        kv_source_layer_ids=[2, 8, 14, 20],
        index_source_layer_ids=[2, 8, 14, 20, 24, 28, 32, 36],
        compress_ratios=[0, 0, 2, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 1]
        + [0] * 19,
        engram_layer_ids=[1, 14],
        sliding_window=128,
        hidden_size=5120,
        hc_mult=4,
    )
    kv_transfer_config = (
        KVTransferConfig(
            kv_connector="NixlConnector",
            kv_role="kv_producer" if is_producer else "kv_consumer",
            dsv41_encoder_only_prefill=encoder_only_handoff,
        )
        if encoder_only_handoff
        else None
    )
    cache_cfg = CacheConfig(
        block_size=64,
        enable_prefix_caching=True,
        swa_bounded_replay=True,
    )
    cache_cfg.get_resolved_kv_cache_layout = (  # type: ignore[method-assign]
        lambda: KVCacheLayout.BLHNC
    )
    return SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=hf_config,
            hf_text_config=hf_config,
            max_model_len=1_048_576,
            original_max_model_len=1_048_576,
            dtype=torch.bfloat16,
            is_hybrid=False,
            is_multimodal_model=False,
            is_encoder_decoder=False,
            use_mla=True,
            supports_kv_cache_grouping=False,
            get_num_layers_by_block_type=lambda *_args, **_kw: 0,
        ),
        cache_config=cache_cfg,
        scheduler_config=SimpleNamespace(
            disable_hybrid_kv_cache_manager=False,
            max_num_seqs=16 if is_producer else 64,
            max_num_batched_tokens=max_num_batched_tokens,
            max_num_scheduled_tokens=max_num_batched_tokens,
            max_num_encoder_input_tokens=max_num_batched_tokens,
            enable_chunked_prefill=True,
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            data_parallel_size=dp_size,
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
            enable_expert_parallel=True,
        ),
        kv_transfer_config=kv_transfer_config,
        attention_config=SimpleNamespace(hisparse_config=None),
        mamba_config=SimpleNamespace(
            mamba_block_size=None,
            mamba_cache_mode="none",
        ),
        speculative_config=None,
        uses_dsv41_encoder_only_handoff=encoder_only_handoff,
        is_dsv41_encoder_only_prefill=encoder_only_handoff and is_producer,
        num_lookahead_tokens=0,
        num_scheduled_spec_tokens=0,
        num_reprefillable_tokens=0,
        max_in_flight_tokens=max_num_batched_tokens,
        max_concurrent_batches=1,
    )


@pytest.mark.parametrize("kv_format", ["nvfp4_fp8idx", "nvfp4_mxfp4idx", "fp8_fp8idx"])
def test_hma_ep4_tp1_p_to_ep16_tp1_d_parity_zero_inflation_and_bounded_admission(
    kv_format: str,
) -> None:
    """2x(DP4+EP4, TP=1) 21L P -> 1x(DP16+EP16, TP=1) 40L D HMA planning:
    - Zero bytes_per_block inflation vs baseline without boundary cache.
    - Exact 1-to-1 transfer_groups parity (Global, L0..19 SWA, L2/8/14 rings,
      L20 boundary cache at block_size=1).
    - Boundary cache sets uses_input_block_table=False so BlockTables never
      allocates or gathers a 1M-column input_block_table at TP=1.
    - Tail-only SlidingWindowManager caps per-request admission at 258 blocks
      (vs 6,273 unclipped blocks) for batch=6144.
    """
    kv_mem_35gib = 35 * 1024**3
    p_cfg = _make_hma_tp1_vllm_config(
        is_producer=True,
        encoder_only_handoff=True,
        dp_size=4,
        max_num_batched_tokens=6144,
    )
    d_cfg = _make_hma_tp1_vllm_config(
        is_producer=False,
        encoder_only_handoff=True,
        dp_size=16,
        max_num_batched_tokens=1024,
    )
    d_base_cfg = _make_hma_tp1_vllm_config(
        is_producer=False,
        encoder_only_handoff=False,
        dp_size=16,
        max_num_batched_tokens=1024,
    )

    p_layers = _build_dsv41_tp1_layer_configs(
        is_producer=True, encoder_only_handoff=True, kv_format=kv_format
    )
    d_layers = _build_dsv41_tp1_layer_configs(
        is_producer=False,
        encoder_only_handoff=True,
        kv_format=kv_format,
        with_dspark=True,
    )
    d_base_layers = _build_dsv41_tp1_layer_configs(
        is_producer=False,
        encoder_only_handoff=False,
        kv_format=kv_format,
        with_dspark=True,
    )

    p_groups = get_global_kv_cache_groups(p_cfg, [p_layers])
    d_groups = get_global_kv_cache_groups(d_cfg, [d_layers])
    d_base_groups = get_global_kv_cache_groups(d_base_cfg, [d_base_layers])
    p_kv = get_kv_cache_configs(p_cfg, [p_layers], [kv_mem_35gib], p_groups)[0]
    d_kv = get_kv_cache_configs(d_cfg, [d_layers], [kv_mem_35gib], d_groups)[0]
    d_base_kv = get_kv_cache_configs(
        d_base_cfg, [d_base_layers], [kv_mem_35gib], d_base_groups
    )[0]

    p_bpb = p_kv.kv_cache_tensors[0].size // p_kv.num_blocks
    d_bpb = d_kv.kv_cache_tensors[0].size // d_kv.num_blocks
    d_base_bpb = d_base_kv.kv_cache_tensors[0].size // d_base_kv.num_blocks
    assert p_bpb == d_bpb == d_base_bpb
    assert p_kv.num_blocks == d_kv.num_blocks == d_base_kv.num_blocks

    assert len(p_kv.transfer_groups) == len(d_kv.transfer_groups) >= 4
    for pg, dg in zip(p_kv.transfer_groups, d_kv.transfer_groups, strict=True):
        assert pg.layer_names == dg.layer_names
        assert pg.block_size == dg.block_size
        assert pg.prefix_cacheable == dg.prefix_cacheable
        assert pg.manager_config == dg.manager_config

    assert len(p_kv.prefix_cacheable_group_ids) == 1
    assert len(d_kv.prefix_cacheable_group_ids) == 1

    boundary_group = next(
        g
        for g in p_kv.transfer_groups
        if "language_model.model.layers.20.boundary_cache" in g.layer_names
    )
    assert boundary_group.block_size == 1
    assert boundary_group.uses_slot_mapping is True
    assert boundary_group.uses_input_block_table is False
    for g in p_kv.transfer_groups:
        if g is not boundary_group:
            assert g.uses_input_block_table is True

    admission_blocks = boundary_group.manager_cls.max_admission_blocks(
        boundary_group.manager_config,
        block_size=boundary_group.block_size,
        max_in_flight_tokens=6144,
        max_model_len=1_048_576,
    )
    assert admission_blocks == 258


def test_tail_only_boundary_cache_chunked_prefill_zero_leak_and_nixl_parity() -> None:
    """TP=1 block_size=1 boundary cache backs only trailing 128 tokens per chunk,
    frees superseded chunk tails across null gaps, preserves partial final chunks,
    and matches D's allocate_external_computed_blocks layout bit-for-bit."""
    bc = DeepseekV4BoundaryCache(
        hidden_size=5120,
        hc_mult=4,
        window_size=128,
        model_dtype=torch.bfloat16,
        prefix="language_model.model.layers.20.boundary_cache",
        tp_size=1,
        tp_rank=0,
        register_context=False,
    )
    layer_cfg = bc.get_kv_cache_config(
        cast(VllmConfig, SimpleNamespace(max_concurrent_batches=2))
    )
    group = KVCacheGroup.from_layers({bc.prefix: layer_cfg})
    max_adm = SlidingWindowManager.max_admission_blocks(
        group.manager_config,
        block_size=1,
        max_in_flight_tokens=6144,
        max_model_len=1_048_576,
    )
    assert max_adm == 387

    pool = BlockPool(num_gpu_blocks=1000, enable_caching=False, hash_block_size=64)
    mgr = SlidingWindowManager(
        group,
        kv_cache_group_id=0,
        block_pool=pool,
        enable_caching=False,
        scheduler_block_size=64,
        dcp_world_size=1,
        needs_kv_cache_zeroing=False,
        max_admission_blocks_per_request=max_adm,
    )
    initial_free = pool.get_num_free_blocks()
    req_id = "p-chunked-req"

    # Chunk 1: [0..6144)
    assert mgr.get_num_blocks_to_reserve(req_id, 6144) == 387
    mgr.allocate_new_blocks(req_id, num_tokens=6144, num_tokens_main_model=6144)
    held_after_c1 = initial_free - pool.get_num_free_blocks()
    assert held_after_c1 == 128

    # Chunk 2 scheduled while Chunk 1 is still in flight (async): [6144..12288)
    mgr.allocate_new_blocks(req_id, num_tokens=12288, num_tokens_main_model=12288)
    held_overlap = initial_free - pool.get_num_free_blocks()
    assert held_overlap == 256
    assert mgr.get_num_blocks_to_reserve(req_id, 18432) == 387 - 256

    # Chunk 1 completes, Chunk 2 completes: remove_skipped_blocks must free
    # Chunk 1's [6016..6143] across the [6144..12159] null gap (zero leak!).
    mgr.remove_skipped_blocks(req_id, processed_computed_tokens=12288)
    assert initial_free - pool.get_num_free_blocks() == 128

    # Final tiny 8-token chunk: [12288..12296)
    mgr.allocate_new_blocks(req_id, num_tokens=12296, num_tokens_main_model=12296)
    p_blocks = mgr.req_to_blocks[req_id]
    assert len(p_blocks) == 12296
    # All trailing 128 tokens [12168..12295] must be backed by real blocks.
    assert all(not b.is_null for b in p_blocks[12168:12296])

    # D-side external load for the same 12296-token prompt backs exact tail.
    d_pool = BlockPool(num_gpu_blocks=1000, enable_caching=False, hash_block_size=64)
    d_mgr = SlidingWindowManager(
        group,
        kv_cache_group_id=0,
        block_pool=d_pool,
        enable_caching=False,
        scheduler_block_size=64,
        dcp_world_size=1,
        needs_kv_cache_zeroing=False,
        max_admission_blocks_per_request=max_adm,
    )
    d_mgr.add_local_computed_blocks(
        "d-req", [], num_local_computed_tokens=0, num_external_computed_tokens=12296
    )
    d_mgr.allocate_external_computed_blocks(
        "d-req",
        num_local_computed_tokens=0,
        num_external_computed_tokens=12296,
        num_tokens_main_model=12296,
    )
    d_blocks = d_mgr.req_to_blocks["d-req"]
    assert len(d_blocks) == 12296
    assert all(b.is_null for b in d_blocks[:12168])
    assert all(not b.is_null for b in d_blocks[12168:12296])

    mgr.free(req_id)
    d_mgr.free("d-req")
    assert pool.get_num_free_blocks() == initial_free
    assert d_pool.get_num_free_blocks() == initial_free


def test_cake_encoder_only_nixl_hash_tp1_roundtrip_and_unused_weights() -> None:
    """Verify P(EP4/TP=1, 21L, cake) <-> D(EP16/TP=1, 40L, cake, DSpark K<=6)
    NIXL hash match, handshake validation, TP=1 boundary roundtrip, and
    context_wkv_proj unused weight filtering."""

    def _cfg(
        *,
        is_producer: bool,
        sparse_kernel: str = "cake",
        with_dspark: bool = False,
        num_spec: int = 0,
    ) -> Any:
        return SimpleNamespace(
            model_config=SimpleNamespace(
                model="deepseek-ai/DeepSeek-V4.1-Flash",
                dtype=torch.bfloat16,
                use_mla=True,
                is_hybrid=False,
                get_head_size=lambda: 512,
                get_total_num_kv_heads=lambda: 1,
                get_total_num_hidden_layers=lambda: 40,
            ),
            cache_config=SimpleNamespace(
                cache_dtype="nvfp4_ds_mla",
                block_size=64,
                get_resolved_kv_cache_layout=lambda: "BLHNC",
            ),
            kernel_config=SimpleNamespace(
                flashinfer_sparse_mla_kernel=sparse_kernel,
            ),
            scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
            parallel_config=SimpleNamespace(
                tensor_parallel_size=1,
                decode_context_parallel_size=1,
                pipeline_parallel_size=1,
            ),
            kv_transfer_config=KVTransferConfig(
                kv_connector="NixlConnector",
                kv_role="kv_producer" if is_producer else "kv_consumer",
                dsv41_encoder_only_prefill=True,
            ),
            speculative_config=(
                SimpleNamespace(
                    method="dspark",
                    uses_target_hidden_states=True,
                    parallel_drafting=False,
                    kv_cache_dtype=None,
                    draft_model_config=SimpleNamespace(
                        model="dspark",
                        revision=None,
                        code_revision=None,
                        hf_config=SimpleNamespace(),
                    ),
                )
                if with_dspark
                else None
            ),
            num_speculative_tokens=num_spec,
            uses_dsv41_encoder_only_handoff=True,
        )

    h_p_cake = compute_nixl_compatibility_hash(
        _cfg(is_producer=True, sparse_kernel="cake"), "FLASHINFER_MLA"
    )
    h_d_cake_k3 = compute_nixl_compatibility_hash(
        _cfg(is_producer=False, sparse_kernel="cake", with_dspark=True, num_spec=3),
        "FLASHINFER_MLA",
    )
    h_d_cake_k5 = compute_nixl_compatibility_hash(
        _cfg(is_producer=False, sparse_kernel="cake", with_dspark=True, num_spec=5),
        "FLASHINFER_MLA",
    )
    h_d_non_cake = compute_nixl_compatibility_hash(
        _cfg(is_producer=False, sparse_kernel="auto", with_dspark=True, num_spec=3),
        "FLASHINFER_MLA",
    )
    h_d_cake_k7 = compute_nixl_compatibility_hash(
        _cfg(is_producer=False, sparse_kernel="cake", with_dspark=True, num_spec=7),
        "FLASHINFER_MLA",
    )
    assert h_p_cake == h_d_cake_k3 == h_d_cake_k5
    assert h_p_cake != h_d_non_cake
    assert h_p_cake != h_d_cake_k7

    # Handshake accepts TP=1 -> TP=1 with DCP=1.
    worker = NixlBaseConnectorWorker.__new__(NixlBaseConnectorWorker)
    worker.vllm_config = cast(
        VllmConfig, SimpleNamespace(uses_dsv41_encoder_only_handoff=True)
    )
    worker.dcp_size = 1
    worker.block_size = 64
    worker._physical_blocks_per_logical_kv_block = 1
    worker._has_mamba = False
    worker._dcp_replicated_groups = set()
    worker._TRANSFER_MODE = "pull"
    worker._decoupled_ssm_num_blocks = None
    worker.use_host_buffer = False
    worker.kv_cache_layout = "BLHNC"
    worker._layer_specs = {}
    worker.backend_name = "FLASHINFER_MLA"
    worker.dst_num_blocks = {"p-ep4-tp1": 128}
    worker._groups_match = lambda _eid: True  # type: ignore[method-assign]
    worker.transfer_topo = cast(
        Any,
        SimpleNamespace(
            tp_size=1,
            tp_ratio=lambda _r_tp: 1,
            block_size_ratio=lambda _bs: 1,
            get_engine_info=lambda _eid: SimpleNamespace(
                remote_tp_size=1, remote_dcp_size=1
            ),
        ),
    )
    agent_meta = cast(
        Any,
        SimpleNamespace(
            engine_id="p-ep4-tp1",
            block_size=64,
            physical_blocks_per_group=[1],
            ssm_num_blocks=None,
            kv_cache_layout="BLHNC",
            attn_backend_name="FLASHINFER_MLA",
            num_blocks=128,
            kv_caches_base_addr=[0],
            region_num_blocks=None,
            block_strides=[45_056],
            region_group_ids=None,
            region_mem_types=None,
        ),
    )
    validate_remote_agent_handshake(
        worker, agent_meta, remote_tp_size=1, remote_dcp_size=1
    )

    # TP=1 boundary cache layout + exact store/load roundtrip + null-slot safety.
    layout = boundary_cache_layout(5120, 4, torch.bfloat16, tp_size=1)
    assert layout.canonical_shards == 8
    assert layout.local_shards == 8
    assert layout.block_size == 1
    assert layout.shard_row_bytes == 5632
    assert layout.local_shards * layout.block_size * layout.shard_row_bytes == 45_056

    bc = DeepseekV4BoundaryCache(
        hidden_size=5120,
        hc_mult=4,
        window_size=128,
        model_dtype=torch.bfloat16,
        prefix="language_model.model.layers.20.boundary_cache",
        tp_size=1,
        tp_rank=0,
        register_context=False,
    )
    buf = torch.zeros(
        (8, bc.local_shards, bc.block_size, bc.row_bytes), dtype=torch.uint8
    )
    bc.bind_kv_cache(buf)
    res_in = torch.randn((4, 4, 5120), dtype=torch.bfloat16)
    pm_in = torch.randn((4, 4), dtype=torch.float32)
    # Slot 0 (null block) and -1 (PAD_SLOT_ID) must leave block 0 zeroed.
    bc.store(res_in, pm_in, torch.tensor([0, -1, 3, 6], dtype=torch.int64))
    assert int(buf[0].sum().item()) == 0
    res_out, pm_out = bc.load_full(torch.tensor([3, 6], dtype=torch.int64))
    torch.testing.assert_close(res_out, res_in[2:])
    torch.testing.assert_close(pm_out, pm_in[2:])

    # DSpark context_wkv_proj weights are filtered out on encoder-only P.
    assert is_dsv41_encoder_only_unused_weight("context_wkv_proj.weight", 20) is True
    assert (
        is_dsv41_encoder_only_unused_weight("model.context_wkv_proj.weight", 20) is True
    )


def test_dp16_boundary_skip_idle_dummy_rank_and_full_encoder_cg_preservation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify DP=16 Decode boundary-skip coordination with idle dummy ranks:
    1. When Rank 0 has a pure boundary arrival and Ranks 1..15 are idle dummy
       batches, `any_runs_encoder` stays False (no wasted L0..19) and L20..39
       keeps idle tokens masked (`is_padding=True`).
    2. When Ranks 1..14 decode with uniform q=4, Rank 0 has pure boundary arrival,
       and Rank 15 is idle dummy (q=6), `enc_pure_decode` stays True and
       `enc_uniform_q` stays 4, AND both Rank 0 and Rank 15 dispatch FULL
       encoder graphs in lockstep with `is_padding=True` and `PAD_SLOT_ID`.
    """
    from vllm.models.deepseek_v41.nvidia import model_state as ms_mod

    monkeypatch.setattr(ms_mod, "should_skip_dp_coordination", lambda: True)
    monkeypatch.setattr(
        ms_mod, "build_attn_metadata", lambda **kwargs: {"built": kwargs}
    )
    monkeypatch.setattr(
        ms_mod, "build_slot_mappings_by_layer", lambda sm, _kv: {"sm": sm}
    )
    monkeypatch.setattr(
        ms_mod,
        "create_forward_context",
        lambda attn_md, _cfg, **kw: SimpleNamespace(attn_metadata=attn_md, **kw),
    )

    # Case 1: Rank 0 has pure boundary arrival, Ranks 1..15 are idle dummy.
    # Simulate the DP all_reduce result directly via a fake cpu_group.
    def _make_state(dp_rank: int, dp_size: int = 16) -> DeepseekV41ModelState:
        st = DeepseekV41ModelState.__new__(DeepseekV41ModelState)
        st.device = torch.device("cpu")
        st.vllm_config = cast(
            VllmConfig,
            SimpleNamespace(
                parallel_config=SimpleNamespace(
                    data_parallel_size=dp_size,
                    data_parallel_rank=dp_rank,
                    is_moe_model=True,
                    use_sequence_parallel_moe=False,
                ),
                compilation_config=SimpleNamespace(
                    static_forward_context={},
                    fast_moe_cold_start=False,
                ),
            ),
        )
        st._boundary_cache = cast(Any, SimpleNamespace(window_size=128))
        st._boundary_group_id = 0
        st._boundary_replay_end_np = np.array([128, 0, 0, 0], dtype=np.int32)
        st.mm_prefix_ranges = None
        st._encoder_prefix_attn_groups = [[]]
        st._boundary_decoder_attn_groups = [[]]
        st._encoder_prefix_metadata_prefixes = set()
        st._decoder_boundary_metadata_prefixes = set()
        st.boundary_encoder_cudagraphs = []
        st.boundary_decoder_cudagraphs = []
        st.model = cast(
            Any,
            SimpleNamespace(set_boundary_skip_batch=Mock()),
        )
        return st

    # Verify InputBatch.make_dummy sets is_dummy=True.
    bufs = InputBuffers(max_num_reqs=4, max_num_tokens=32, device=torch.device("cpu"))
    dummy_batch = InputBatch.make_dummy(1, 6, bufs, is_padding=True)
    assert dummy_batch.is_dummy is True

    # Simulate DP all-reduce for Case 1: rank 0 boundary only, ranks 1..15 idle.
    def _fake_all_reduce_case1(tensor: torch.Tensor, group: Any = None) -> None:
        tensor[:, 0] = torch.tensor([1, 0, 1, 128, 0, 1, 0, 0, 0], dtype=torch.int32)
        for r in range(1, 16):
            tensor[:, r] = torch.tensor([0, 0, 1, 6, 0, 1, 0, 0, 0], dtype=torch.int32)

    monkeypatch.setattr(ms_mod, "should_skip_dp_coordination", lambda: False)
    monkeypatch.setattr(
        ms_mod,
        "get_dp_group",
        lambda: SimpleNamespace(cpu_group=object()),
    )
    monkeypatch.setattr(ms_mod.dist, "all_reduce", _fake_all_reduce_case1)

    dec_cg = SimpleNamespace(
        dispatch=lambda _reqs, tok, _uq, _loras: BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.PIECEWISE, num_tokens=128, num_reqs=None
        ),
        set_slot_mappings=lambda sm, pad: torch.full(
            (sm.shape[0], pad), -1, dtype=sm.dtype
        ),
        set_positions=lambda pos, pad: torch.zeros(pad, dtype=pos.dtype),
        set_query_start_loc=lambda qsl, _pad: qsl,
        set_padding_mask=lambda real, pad: torch.arange(pad) >= real,
        run=Mock(),
    )

    idle_state = _make_state(dp_rank=15)
    idle_state.boundary_decoder_cudagraphs = [cast(Any, dec_cg)]
    bt = (torch.zeros((1, 4), dtype=torch.int32),)
    sm = torch.full((1, 6), -1, dtype=torch.int64)
    batch_idle = idle_state._prepare_boundary_skip_batch(
        dummy_batch,
        CUDAGraphMode.NONE,
        bt,
        sm,
        [[]],
        cast(Any, SimpleNamespace()),
        None,
    )
    assert batch_idle is not None
    assert batch_idle.full_forward_context is None
    assert batch_idle.decoder_forward_context is not None
    assert batch_idle.decoder_forward_context.is_padding is not None
    assert bool(batch_idle.decoder_forward_context.is_padding.all())

    # Case 2: Rank 0 pure boundary, Ranks 1..14 decode q=4, Rank 15 idle (q=6).
    def _fake_all_reduce_case2(tensor: torch.Tensor, group: Any = None) -> None:
        tensor[:, 0] = torch.tensor([1, 0, 1, 128, 0, 1, 0, 0, 0], dtype=torch.int32)
        for r in range(1, 15):
            tensor[:, r] = torch.tensor(
                [0, 1, 40, 40, 0, 10, 4, 4, 0], dtype=torch.int32
            )
        tensor[:, 15] = torch.tensor([0, 0, 1, 6, 0, 1, 0, 0, 0], dtype=torch.int32)

    monkeypatch.setattr(ms_mod.dist, "all_reduce", _fake_all_reduce_case2)

    enc_cg = SimpleNamespace(
        dispatch=lambda reqs, tok, uq, _loras, max_query_len=None: (
            BatchExecutionDescriptor(
                cg_mode=CUDAGraphMode.FULL,
                num_reqs=12,
                num_tokens=48,
                uniform_token_count=uq,
                max_query_len=max_query_len,
            )
            if uq == 4 and reqs == 10 and tok == 40
            else BatchExecutionDescriptor(
                cg_mode=CUDAGraphMode.NONE, num_tokens=tok, num_reqs=reqs
            )
        ),
        set_block_tables=lambda bts, pad_reqs, row_indices=None, active_groups=None: (
            tuple(torch.zeros((pad_reqs, t.shape[1]), dtype=t.dtype) for t in bts)
        ),
        set_slot_mappings=lambda s, pad: torch.full(
            (s.shape[0], pad), -1, dtype=s.dtype
        ),
        set_positions=lambda pos, pad: torch.zeros(pad, dtype=pos.dtype),
        set_query_start_loc=lambda qsl, _pad, num_reqs_padded=None: torch.full(
            ((num_reqs_padded or 1) + 1,), int(qsl[-1].item()), dtype=torch.int32
        ),
        set_seq_lens=lambda sl, pad_reqs: torch.cat(
            [sl, torch.zeros(pad_reqs - sl.shape[0], dtype=sl.dtype)]
        ),
        set_replay_start=lambda rs, pad_reqs: torch.zeros(pad_reqs, dtype=rs.dtype),
        set_prompt_lens=lambda pl, pad_reqs: None,
        set_padding_mask=lambda real, pad: torch.arange(pad) >= real,
        run=Mock(),
    )

    idle_state2 = _make_state(dp_rank=15)
    idle_state2.boundary_encoder_cudagraphs = [cast(Any, enc_cg)]
    idle_state2.boundary_decoder_cudagraphs = [cast(Any, dec_cg)]
    batch_idle2 = idle_state2._prepare_boundary_skip_batch(
        dummy_batch,
        CUDAGraphMode.NONE,
        bt,
        sm,
        [[]],
        cast(Any, SimpleNamespace()),
        None,
    )
    assert batch_idle2 is not None
    assert batch_idle2.full_is_dummy is True
    assert batch_idle2.full_forward_context is not None
    assert batch_idle2.full_forward_context.cudagraph_runtime_mode == CUDAGraphMode.FULL
    assert batch_idle2.full_forward_context.is_padding is not None
    assert bool(batch_idle2.full_forward_context.is_padding.all())
    assert batch_idle2.encoder_run_graph is not None


def test_flashinfer_rdma_nvfp4_local_partial_skips_global_scale(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """nvfp4_local_partial computes dynamic per-row scales in registers and must
    not allocate or pass global_scale to buf.combine()."""
    from vllm.model_executor.layers.fused_moe.prepare_finalize import (
        flashinfer_rdma as rdma_mod,
    )

    monkeypatch.setattr(rdma_mod, "dbo_current_ubatch_id", lambda: 0)
    monkeypatch.setattr(rdma_mod, "dbo_enabled", lambda: False)
    monkeypatch.setattr(rdma_mod, "dbo_maybe_run_recv_hook", lambda: None)

    combine_calls: list[dict[str, Any]] = []

    def _make_buf(reduction: str) -> Any:
        def _combine(expert_out: Any, handle: Any, **kwargs: Any) -> Any:
            combine_calls.append(kwargs)
            return SimpleNamespace(recv_hook=None)

        return SimpleNamespace(
            communication_dtype="nvfp4",
            combine_reduction=reduction,
            combine=_combine,
        )

    pf = FlashInferRdmaPrepareAndFinalize.__new__(FlashInferRdmaPrepareAndFinalize)
    pf.handles = [object()]
    pf.nvfp4_global_scale = 256.0
    pf._combine_global_scale = None
    pf._map_global_to_physical_ids = lambda ids: ids  # type: ignore[method-assign]

    buf_lp = _make_buf("nvfp4_local_partial")
    pf._buffer = lambda _idx: buf_lp  # type: ignore[method-assign]
    assert pf._needs_combine_global_scale(buf_lp) is False

    pf.finalize(
        output=torch.zeros((2, 8), dtype=torch.bfloat16),
        fused_expert_output=torch.zeros((4, 8, 8), dtype=torch.bfloat16),
        topk_weights=torch.ones((2, 2), dtype=torch.float32),
        topk_ids=torch.zeros((2, 2), dtype=torch.int32),
        apply_router_weight_on_input=False,
        weight_and_reduce_impl=TopKWeightAndReduceDelegate(),
    )
    assert len(combine_calls) == 1
    assert combine_calls[0]["global_scale"] is None
    assert pf._combine_global_scale is None

    buf_fp32 = _make_buf("fp32")
    pf._buffer = lambda _idx: buf_fp32  # type: ignore[method-assign]
    assert pf._needs_combine_global_scale(buf_fp32) is True
    pf.finalize(
        output=torch.zeros((2, 8), dtype=torch.bfloat16),
        fused_expert_output=torch.zeros((4, 8, 8), dtype=torch.bfloat16),
        topk_weights=torch.ones((2, 2), dtype=torch.float32),
        topk_ids=torch.zeros((2, 2), dtype=torch.int32),
        apply_router_weight_on_input=False,
        weight_and_reduce_impl=TopKWeightAndReduceDelegate(),
    )
    assert combine_calls[1]["global_scale"] is not None
    assert combine_calls[1]["global_scale"].shape == (4, 8, 1)


def test_b12x_capture_warmup_context_and_release_inner_cudagraphs() -> None:
    """Verify cudagraph_capture_warmup context tracking, b12x_plan_capacity
    under FULL_DECODE_ONLY, and replay_cudagraphs release."""
    assert not in_cudagraph_capture_warmup()
    assert not in_piecewise_cudagraph_capture_warmup()
    with cudagraph_capture_warmup(CUDAGraphMode.PIECEWISE):
        assert in_cudagraph_capture_warmup()
        assert in_piecewise_cudagraph_capture_warmup()
    assert not in_cudagraph_capture_warmup()
    assert not in_piecewise_cudagraph_capture_warmup()

    with cudagraph_capture_warmup(CUDAGraphMode.FULL):
        assert in_cudagraph_capture_warmup()
        assert not in_piecewise_cudagraph_capture_warmup()
    assert not in_cudagraph_capture_warmup()

    # release_inner_cudagraphs releases replay + boundary encoder + boundary decoder.
    st = DeepseekV41ModelState.__new__(DeepseekV41ModelState)
    replay_cg = SimpleNamespace(release_graphs=Mock())
    enc_cg = SimpleNamespace(release_graphs=Mock())
    dec_cg = SimpleNamespace(release_graphs=Mock())
    st.replay_cudagraphs = [cast(Any, replay_cg)]
    st.boundary_encoder_cudagraphs = [cast(Any, enc_cg)]
    st.boundary_decoder_cudagraphs = [cast(Any, dec_cg)]
    st.release_inner_cudagraphs()
    replay_cg.release_graphs.assert_called_once()
    enc_cg.release_graphs.assert_called_once()
    dec_cg.release_graphs.assert_called_once()

    # b12x_plan_capacity covers boundary subgraph sizes under FULL_DECODE_ONLY.
    cfg = SimpleNamespace(
        uses_dsv41_encoder_only_handoff=True,
        is_dsv41_encoder_only_prefill=False,
        num_scheduled_spec_tokens=5,
        model_config=SimpleNamespace(
            enforce_eager=False,
            hf_text_config=SimpleNamespace(sliding_window=128),
        ),
        scheduler_config=SimpleNamespace(
            max_num_seqs=32,
            max_num_batched_tokens=1024,
            max_num_scheduled_tokens=None,
        ),
        compilation_config=SimpleNamespace(
            cudagraph_capture_sizes=[1, 2, 4, 8, 16, 32],
            decoder_replay_cudagraph_capture_sizes=None,
        ),
        kv_transfer_config=None,
    )
    cap, exact_m = b12x_plan_capacity(cast(VllmConfig, cfg))
    assert cap == 1024
    assert 160 in exact_m and 256 in exact_m and 384 in exact_m


def test_boundary_skip_dummy_inputs_embeds_graph_replay_and_eager_padding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression test for live 64-GPU idle DP rank crash in
    `_forward_with_boundary_skip` when `_dummy_run()` passes `inputs_embeds`
    with `input_ids=None`:
    1. `full_is_dummy=True` with captured `encoder_run_graph` synthesizes
       zero `dec_input_ids` and replays the FULL encoder CUDA graph in lockstep,
       and `decoder_run_graph` synthesizes zero `input_ids` to replay the
       PIECEWISE decoder CUDA graph instead of falling back to unpadded eager.
    2. When eager fallback is actually taken under a padded CUDA graph
       ForwardContext, both encoder L0..19 and decoder L20..39 pad inputs to
       `fc.batch_descriptor.num_tokens` (matching `slot_mapping`) and slice
       outputs back to the unpadded token count.
    """
    from vllm.models.deepseek_v41.nvidia import model as model_mod

    monkeypatch.setattr(
        model_mod,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    monkeypatch.setattr(
        model_mod,
        "mhc_post_tilelang",
        lambda _x, res, _pm, _rm: res,
    )
    monkeypatch.setattr(
        model_mod,
        "hc_collapse_triton",
        lambda h, _pm: h.mean(dim=1),
    )

    hc_mult, hidden_size = 4, 16

    def _make_model() -> DeepseekV4Model:
        m = DeepseekV4Model.__new__(DeepseekV4Model)
        torch.nn.Module.__init__(m)
        m.boundary_cache = cast(
            Any,
            SimpleNamespace(
                load_full=lambda slots: (
                    torch.zeros(
                        (slots.shape[0], hc_mult, hidden_size), dtype=torch.bfloat16
                    ),
                    torch.zeros((slots.shape[0], hc_mult), dtype=torch.float32),
                )
            ),
        )
        m.boundary_layer_idx = 20
        m.start_layer = 0
        m.use_native_mega_moe = False
        m.use_sequence_parallel = False
        m.fuse_mhc_all_reduce = False
        m.hc_mult = hc_mult
        m.config = cast(Any, SimpleNamespace(hidden_size=hidden_size))
        m.engram_hash = cast(
            Any,
            SimpleNamespace(
                ensure_cache=lambda: False,
                dummy_hashes=lambda ids: (
                    torch.full((ids.shape[0], 2, 4), DEAD_ID, dtype=torch.int32),
                    torch.zeros((ids.shape[0],), dtype=torch.bool),
                ),
            ),
        )
        m._mtp_hidden_buffer = None
        m.norm = cast(Any, lambda x: x)
        return m

    # Case A: idle DP rank `_dummy_run(inputs_embeds=..., input_ids=None)`
    # replays both FULL encoder graph and PIECEWISE decoder graph in lockstep.
    model_a = _make_model()
    enc_calls: list[tuple[torch.Tensor, ...]] = []
    dec_calls: list[tuple[torch.Tensor, ...]] = []

    def _enc_graph(inputs: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
        enc_calls.append(inputs)
        n = inputs[0].shape[0]
        return (
            torch.zeros((n, hc_mult, hidden_size), dtype=torch.bfloat16),
            torch.zeros((n, hc_mult), dtype=torch.float32),
        )

    def _dec_graph(inputs: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
        dec_calls.append(inputs)
        n = inputs[0].shape[0]
        return (
            torch.zeros((n, hc_mult, hidden_size), dtype=torch.bfloat16),
            torch.zeros((n, hc_mult), dtype=torch.float32),
        )

    model_a._run_layers = cast(  # type: ignore[method-assign]
        Any, Mock(side_effect=AssertionError("should replay enc graph"))
    )
    model_a._run_boundary_decoder_subgraph = cast(  # type: ignore[method-assign]
        Any, Mock(side_effect=AssertionError("should replay dec graph"))
    )

    enc_fc = ForwardContext(
        no_compile_layers={},
        attn_metadata={},
        slot_mapping={},
        cudagraph_runtime_mode=CUDAGraphMode.FULL,
        batch_descriptor=BatchDescriptor(num_tokens=6, num_reqs=1, uniform=True),
        is_padding=torch.ones(6, dtype=torch.bool),
    )
    dec_fc = ForwardContext(
        no_compile_layers={},
        attn_metadata={},
        slot_mapping={},
        cudagraph_runtime_mode=CUDAGraphMode.PIECEWISE,
        batch_descriptor=BatchDescriptor(num_tokens=160),
        is_padding=torch.ones(160, dtype=torch.bool),
    )
    bs_a = BoundarySkipBatch(
        boundary_rows=torch.empty(0, dtype=torch.int64),
        boundary_slots=torch.empty(0, dtype=torch.int64),
        full_rows=None,
        full_forward_context=enc_fc,
        full_is_dummy=True,
        encoder_run_graph=cast(Any, _enc_graph),
        decoder_forward_context=dec_fc,
        decoder_run_graph=cast(Any, _dec_graph),
    )
    out_a = model_a._forward_with_boundary_skip(
        bs_a,
        input_ids=None,
        positions=torch.zeros(6, dtype=torch.int64),
        inputs_embeds=torch.zeros((6, hidden_size), dtype=torch.bfloat16),
        lookback_token_ids=None,
    )
    assert isinstance(out_a, torch.Tensor)
    assert out_a.shape == (6, hidden_size)
    assert len(enc_calls) == 1
    assert len(enc_calls[0]) == 4
    assert enc_calls[0][0].shape == (1,) and enc_calls[0][0].dtype == torch.int32
    assert enc_calls[0][1].shape == (1,)
    assert enc_calls[0][2].shape == (1, 2, 4)
    assert enc_calls[0][3].shape == (1,)
    assert len(dec_calls) == 1
    assert dec_calls[0][0].shape == (6, hc_mult, hidden_size)
    assert dec_calls[0][1].shape == (6,)
    assert dec_calls[0][2].shape == (6,) and dec_calls[0][2].dtype == torch.int32
    assert dec_calls[0][3].shape == (6, hc_mult)

    # Case B: eager fallback under padded CUDA graph ForwardContext pads both
    # encoder (2 -> 6) and decoder (4 -> 16) inputs and slices outputs back.
    model_b = _make_model()
    engram_prep_shapes: list[tuple[int, ...]] = []
    enc_layer_obs: dict[str, Any] = {}
    dec_sub_obs: dict[str, Any] = {}

    def _prep_engram(hashes: torch.Tensor, _layer_end: int) -> None:
        engram_prep_shapes.append(tuple(hashes.shape))

    def _run_layers_spy(
        _layer_ids: range,
        hidden: torch.Tensor,
        positions: torch.Tensor,
        input_ids: torch.Tensor | None,
        *_rest: Any,
    ) -> tuple[torch.Tensor, ...]:
        active = get_forward_context()
        enc_layer_obs["hidden_n"] = hidden.shape[0]
        enc_layer_obs["pos_n"] = positions.shape[0]
        enc_layer_obs["ids_n"] = None if input_ids is None else input_ids.shape[0]
        enc_layer_obs["engram_hashes"] = _rest[5]
        enc_layer_obs["engram_mask"] = _rest[6]
        enc_layer_obs["cg_mode"] = active.cudagraph_runtime_mode
        enc_layer_obs["is_padding_n"] = (
            None if active.is_padding is None else active.is_padding.shape[0]
        )
        n = hidden.shape[0]
        return (
            torch.ones((n, hidden_size), dtype=torch.bfloat16),
            torch.full((n, hc_mult, hidden_size), 3.0, dtype=torch.bfloat16),
            torch.ones((n, hc_mult), dtype=torch.float32),
            torch.ones((n, hc_mult, hc_mult), dtype=torch.float32),
            torch.full((n, hc_mult), 2.0, dtype=torch.float32),
        )

    def _run_dec_spy(
        res_20: torch.Tensor,
        positions: torch.Tensor,
        input_ids: torch.Tensor | None,
        pm_19: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        active = get_forward_context()
        dec_sub_obs["res_n"] = res_20.shape[0]
        dec_sub_obs["pos_n"] = positions.shape[0]
        dec_sub_obs["ids_n"] = None if input_ids is None else input_ids.shape[0]
        dec_sub_obs["pm_n"] = pm_19.shape[0]
        dec_sub_obs["cg_mode"] = active.cudagraph_runtime_mode
        dec_sub_obs["is_padding_n"] = (
            None if active.is_padding is None else active.is_padding.shape[0]
        )
        # First 2 rows came from encoder slice; rows 2..3 from boundary cache.
        assert torch.allclose(
            res_20[:2], torch.full((2, hc_mult, hidden_size), 3.0, dtype=torch.bfloat16)
        )
        assert torch.allclose(
            res_20[2:4], torch.zeros((2, hc_mult, hidden_size), dtype=torch.bfloat16)
        )
        n = res_20.shape[0]
        return (
            torch.ones((n, hc_mult, hidden_size), dtype=torch.bfloat16),
            torch.ones((n, hc_mult), dtype=torch.float32),
            torch.ones((n, hidden_size), dtype=torch.bfloat16),
        )

    model_b._prepare_engram_embeddings = cast(Any, _prep_engram)  # type: ignore[method-assign]
    model_b._run_layers = cast(Any, _run_layers_spy)  # type: ignore[method-assign]
    model_b._run_boundary_decoder_subgraph = cast(Any, _run_dec_spy)  # type: ignore[method-assign]

    enc_fc_b = ForwardContext(
        no_compile_layers={},
        attn_metadata={},
        slot_mapping={},
        cudagraph_runtime_mode=CUDAGraphMode.FULL,
        batch_descriptor=BatchDescriptor(num_tokens=6, num_reqs=2, uniform=True),
        is_padding=torch.tensor([False, False, True, True, True, True]),
    )
    dec_fc_b = ForwardContext(
        no_compile_layers={},
        attn_metadata={},
        slot_mapping={},
        cudagraph_runtime_mode=CUDAGraphMode.PIECEWISE,
        batch_descriptor=BatchDescriptor(num_tokens=16),
        is_padding=torch.cat(
            [torch.zeros(4, dtype=torch.bool), torch.ones(12, dtype=torch.bool)]
        ),
    )
    bs_b = BoundarySkipBatch(
        boundary_rows=torch.tensor([2, 3], dtype=torch.int64),
        boundary_slots=torch.tensor([10, 11], dtype=torch.int64),
        full_rows=torch.tensor([0, 1], dtype=torch.int64),
        full_forward_context=enc_fc_b,
        full_is_dummy=False,
        encoder_run_graph=Mock(
            side_effect=AssertionError("inputs_embeds forces eager")
        ),
        decoder_forward_context=dec_fc_b,
        decoder_run_graph=None,
    )
    out_b = model_b._forward_with_boundary_skip(
        bs_b,
        input_ids=torch.tensor([11, 12, 13, 14], dtype=torch.int32),
        positions=torch.tensor([0, 1, 2, 3], dtype=torch.int64),
        inputs_embeds=torch.ones((4, hidden_size), dtype=torch.bfloat16),
        lookback_token_ids=None,
    )
    assert isinstance(out_b, tuple)
    hidden_b, aux_b = out_b
    assert hidden_b.shape == (4, hidden_size)
    assert len(aux_b) == 1 and aux_b[0].shape == (4, hidden_size)
    assert engram_prep_shapes == [(6, 2, 4)]
    assert enc_layer_obs["hidden_n"] == 6
    assert enc_layer_obs["pos_n"] == 6
    assert enc_layer_obs["ids_n"] == 6
    assert enc_layer_obs["cg_mode"] == CUDAGraphMode.NONE
    assert enc_layer_obs["is_padding_n"] == 6
    assert enc_layer_obs["engram_hashes"].shape == (6, 2, 4)
    assert bool((enc_layer_obs["engram_hashes"][2:] == DEAD_ID).all())
    assert enc_layer_obs["engram_mask"].shape == (6,)
    assert not bool(enc_layer_obs["engram_mask"][2:].any())
    assert dec_sub_obs == {
        "res_n": 16,
        "pos_n": 16,
        "ids_n": 16,
        "pm_n": 16,
        "cg_mode": CUDAGraphMode.NONE,
        "is_padding_n": 16,
    }
