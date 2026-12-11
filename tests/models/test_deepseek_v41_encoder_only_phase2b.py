# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for DeepSeek-V4.1 encoder-only prefill Phase 2B:

1. HMA KV cache planning with exact DeepSeek-V4.1 TP8 geometry (split L0..19
   vs L20..39 SWA, L20 `DeepseekV4BoundaryCache`, zero `bytes_per_block`
   inflation, zero Mooncake L2 pollution, VRAM capacity invariants).
2. `DeepseekV4BoundaryCache` TP8 sharding, null-block/PAD safety, and
   token-parallel tail-row export.
3. End-to-end numerical `mHC` parity across:
   - Case 1 pure boundary replay (skip L0..19 + embed + engram completely),
   - Case 2 mixed decode + boundary replay (interleaved order, L0..19 on
     decode rows only, spliced at L20, DSpark aux hidden states),
   - Multi-step chunked replay (`4 x 32` vs single-shot `128`),
   - Short prompts (`H <= 128`) and PIECEWISE subgraph CUDA graph hooks.
4. NIXL handshake, compat hash, backoff=0, tail-aligned block transfer, and
   `AttnMetadataCudaGraphs` compatibility.
5. Scheduler exact `<= 128` rewind (no `+63` waste), short-prompt `H <= 128`
   handling, `load_failed`/preemption/Mooncake fallback, `requires_eager` fix,
   and co-running burst-arrival chunking (`dsv41_max_replay_tokens_per_step`).
"""

from __future__ import annotations

from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import torch

from vllm.config import (
    CacheConfig,
    KVTransferConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.config.cache import KVCacheLayout
from vllm.distributed.kv_transfer.kv_connector.v1.base import SupportsHMA
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_scheduler import (
    NixlBaseConnectorScheduler,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
    NixlBaseConnectorWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    compute_nixl_compatibility_hash,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.pull_worker import (
    NixlPullConnectorWorker,
)
from vllm.forward_context import ForwardContext
from vllm.models.deepseek_v41.boundary_cache import (
    BoundaryCacheLayout,
    BoundarySkipBatch,
    DeepseekV4BoundaryCache,
    DeepseekV4BoundaryCacheMetadataBuilder,
    boundary_cache_block_size,
    boundary_cache_layout,
    token_parallel_tail_rows,
)
from vllm.models.deepseek_v41.nvidia import model as dsv41_model
from vllm.models.deepseek_v41.nvidia.boundary_skip_cudagraph import (
    boundary_subgraph_capture_sizes,
)
from vllm.models.deepseek_v41.nvidia.model_state import DeepseekV41ModelState
from vllm.models.deepseek_v41.nvidia.specialized_decode.runtime.metadata_graphs import (
    _recordable_builders,
)
from vllm.sampling_params import SamplingParams
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.core.kv_cache_planning import (
    get_global_kv_cache_groups,
    get_kv_cache_configs,
)
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    DFlashSlidingWindowManager,
    FullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    HiddenStateCacheSpec,
    KVCacheConfig,
    KVCacheGroup,
    KVCacheLayerConfig,
    MLAAttentionSpec,
)
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]


# ---------------------------------------------------------------------------
# 1. Exact DeepSeek-V4.1 TP8 HMA KV Cache Planning & VRAM Math
# ---------------------------------------------------------------------------


def _build_dsv41_tp8_layer_configs(
    *,
    is_producer: bool,
    encoder_only_handoff: bool,
    kv_format: str = "nvfp4_fp8idx",
    with_dspark: bool = True,
    tp_size: int = 8,
) -> dict[str, KVCacheLayerConfig]:
    """Build exact DeepSeek-V4.1 TP8 KV cache layer configs matching production
    PRO 6000 / B300 deployments (`H=5120, hc_mult=4, 40L, block_size=64`)."""
    layers: dict[str, KVCacheLayerConfig] = {}

    if kv_format == "nvfp4_fp8idx":
        # Exact DeepSeek-V4.1 SM120/SM100 production records:
        # NVFP4 Main-KV (288 B/tok) + FP8 Indexer-K (132 B/tok) + MXFP8 SWA (528 B/tok)
        cache_dtype = "nvfp4_ds_mla"
        main_content_bytes = 288
        idx_head_size = 132
        swa_content_bytes = 528
    elif kv_format == "nvfp4_mxfp4idx":
        cache_dtype = "nvfp4_ds_mla"
        main_content_bytes = 288
        idx_head_size = 68
        swa_content_bytes = 528
    elif kv_format == "fp8_fp8idx":
        cache_dtype = "fp8_ds_mla"
        main_content_bytes = 528
        idx_head_size = 132
        swa_content_bytes = 528
    else:
        raise ValueError(kv_format)

    import math

    swa_stride_align = math.lcm(swa_content_bytes, main_content_bytes)

    # 4 Global Main-KV + 4 Indexer-K layers: L2/L8/L14 compress_ratio=2, L20=1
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

    # SWA layers: L0..19 on P, L0..39 on D (+ L40..42 DSpark SWA on D)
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

    # L20 Boundary activation cache (present on BOTH P and D under handoff!)
    if encoder_only_handoff:
        bc = DeepseekV4BoundaryCache(
            hidden_size=5120,
            hc_mult=4,
            window_size=128,
            model_dtype=torch.bfloat16,
            prefix="language_model.model.layers.20.boundary_cache",
            tp_size=tp_size,
            tp_rank=0,
            register_context=False,
        )
        layers[bc.prefix] = bc.get_kv_cache_config(cast(VllmConfig, SimpleNamespace()))

    # Also validate separate draft_model.layers.{0,1,2}.attn naming never
    # falsely collides with global `.layers.2.attn` suffix!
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


def _make_hma_vllm_config(
    *, is_producer: bool, encoder_only_handoff: bool, tp_size: int = 8
) -> Any:
    hf_config = SimpleNamespace(
        num_hidden_layers=40,
        kv_source_layer_ids=[2, 8, 14, 20],
        index_source_layer_ids=[2, 8, 14, 20, 24, 28, 32, 36],
        compress_ratios=[0, 0] + [2] * 18 + [1] * 20,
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
    cache_cfg.get_resolved_kv_cache_layout = lambda: KVCacheLayout.BLHNC  # type: ignore[method-assign]
    return SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=hf_config,
            hf_text_config=hf_config,
            max_model_len=131072,
            original_max_model_len=131072,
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
            max_num_seqs=128,
            max_num_batched_tokens=8192,
            disable_hybrid_kv_cache_manager=False,
            enable_chunked_prefill=True,
            max_num_encoder_input_tokens=8192,
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp_size,
            pipeline_parallel_size=1,
            data_parallel_size=1,
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
            enable_expert_parallel=False,
        ),
        speculative_config=None,
        kv_transfer_config=kv_transfer_config,
        attention_config=SimpleNamespace(hisparse_config=None),
        uses_dsv41_encoder_only_handoff=encoder_only_handoff,
        is_dsv41_encoder_only_prefill=is_producer and encoder_only_handoff,
        num_lookahead_tokens=0,
        num_scheduled_spec_tokens=0,
        num_reprefillable_tokens=0,
        max_in_flight_tokens=8192,
    )


@pytest.mark.parametrize("p_tp_size", [4, 8])
@pytest.mark.parametrize("kv_format", ["nvfp4_fp8idx", "nvfp4_mxfp4idx", "fp8_fp8idx"])
def test_hma_tp8_p_and_d_exact_transfer_parity_and_zero_vram_inflation(
    kv_format, p_tp_size
):
    """Exact DeepSeek-V4.1 TP4/TP8 P -> TP8 D HMA planning gate:
    - P (TP4 or TP8) and D (TP8) produce identical `bytes_per_block` and
      1-to-1 `transfer_groups` (Global + L0..19 SWA + L20 Boundary), even when
      D adds L20..39 SWA + DSpark.
    - ZERO `bytes_per_block` inflation vs baseline without boundary cache.
    - ZERO Mooncake L2 pollution (`prefix_cacheable_group_ids` == Global only).
    - P KV capacity >= 36M tokens at 55 GiB KV memory; D total pool block count
      is identical (0.00% block loss, < 2% effective capacity overhead).
    """
    kv_memory_55gib = 55 * 1024**3

    p_cfg = _make_hma_vllm_config(
        is_producer=True, encoder_only_handoff=True, tp_size=p_tp_size
    )
    d_cfg = _make_hma_vllm_config(
        is_producer=False, encoder_only_handoff=True, tp_size=8
    )
    d_base_cfg = _make_hma_vllm_config(
        is_producer=False, encoder_only_handoff=False, tp_size=8
    )

    p_layers = _build_dsv41_tp8_layer_configs(
        is_producer=True,
        encoder_only_handoff=True,
        kv_format=kv_format,
        tp_size=p_tp_size,
    )
    d_layers = _build_dsv41_tp8_layer_configs(
        is_producer=False,
        encoder_only_handoff=True,
        kv_format=kv_format,
        with_dspark=True,
        tp_size=8,
    )
    d_base_layers = _build_dsv41_tp8_layer_configs(
        is_producer=False,
        encoder_only_handoff=False,
        kv_format=kv_format,
        with_dspark=True,
        tp_size=8,
    )

    p_groups = get_global_kv_cache_groups(p_cfg, [p_layers])
    d_groups = get_global_kv_cache_groups(d_cfg, [d_layers])
    d_base_groups = get_global_kv_cache_groups(d_base_cfg, [d_base_layers])
    p_kv = get_kv_cache_configs(p_cfg, [p_layers], [kv_memory_55gib], p_groups)[0]
    d_kv = get_kv_cache_configs(d_cfg, [d_layers], [kv_memory_55gib], d_groups)[0]
    d_base_kv = get_kv_cache_configs(
        d_base_cfg, [d_base_layers], [kv_memory_55gib], d_base_groups
    )[0]

    # 1. ZERO bytes_per_block inflation!
    p_bpb = p_kv.kv_cache_tensors[0].size // p_kv.num_blocks
    d_bpb = d_kv.kv_cache_tensors[0].size // d_kv.num_blocks
    d_base_bpb = d_base_kv.kv_cache_tensors[0].size // d_base_kv.num_blocks
    assert p_bpb == d_bpb == d_base_bpb
    assert p_kv.num_blocks == d_kv.num_blocks == d_base_kv.num_blocks

    # 2. Exact 1-to-1 transfer_groups parity between P and D
    p_xfr = p_kv.transfer_groups
    d_xfr = d_kv.transfer_groups
    assert len(p_xfr) == len(d_xfr)
    # Global (1) + L0..19 SWA (multiple packed groups) + L2/L8/L14 compressor
    # continuation rings + Boundary (1)
    assert len(p_xfr) >= 4
    transferred_layers = {n for g in d_xfr for n in g.layer_names}
    for lid in (2, 8, 14):
        assert f"language_model.model.layers.{lid}.attn.compressor.state_cache" in (
            transferred_layers
        )
    for pg, dg in zip(p_xfr, d_xfr):
        assert pg.layer_names == dg.layer_names
        assert pg.block_size == dg.block_size
        assert pg.prefix_cacheable == dg.prefix_cacheable
        assert pg.manager_config == dg.manager_config

    # 3. ZERO Mooncake L2 pollution: ONLY Global group is prefix_cacheable!
    assert len(p_kv.prefix_cacheable_group_ids) == 1
    assert len(d_kv.prefix_cacheable_group_ids) == 1
    global_layers = set(
        d_kv.kv_cache_groups[d_kv.prefix_cacheable_group_ids[0]].layer_names
    )
    assert len(global_layers) == 8
    assert all(name.endswith((".attn", ".indexer.k_cache")) for name in global_layers)
    # L20..39 SWA, L40..42 DSpark SWA, and draft_model.* stay D-local.
    for g in d_kv.kv_cache_groups:
        if any(
            ".layers.20.attn.swa_cache" in n
            or ".layers.40.attn.swa_cache" in n
            or "draft_model" in n
            for n in g.layer_names
        ):
            assert g.enable_kv_transfer is False
            assert g.prefix_cacheable is False

    # 4. Capacity invariants (at 55 GiB per GPU on PRO 6000 TP8):
    # Global group consumes 1 block per 64 tokens; P capacity >= 36M tokens.
    p_global_tokens = p_kv.num_blocks * 64
    if kv_format.startswith("nvfp4"):
        assert p_global_tokens >= 36_000_000
    # Per-request boundary steady-state overhead = 128 // block_size + 1 blocks.
    # At 128 concurrent requests, overhead stays < 2% of total pool.
    boundary_group = next(
        g
        for g in d_xfr
        if "language_model.model.layers.20.boundary_cache" in g.layer_names
    )
    assert boundary_group.block_size == 4
    boundary_blocks_128_reqs = 128 * (128 // boundary_group.block_size + 1)
    overhead_pct = 100.0 * boundary_blocks_128_reqs / d_kv.num_blocks
    assert overhead_pct < 2.0
    print(
        f"[HMA {kv_format} P_TP={p_tp_size}->D_TP=8] bytes_per_block={p_bpb} B "
        f"(baseline={d_base_bpb} B), num_blocks={p_kv.num_blocks:,}, "
        f"P_global_cap={p_global_tokens / 1e6:.2f}M tok @ 55 GiB, "
        f"transfer_groups={len(p_xfr)} (P_total={len(p_kv.kv_cache_groups)}, "
        f"D_total={len(d_kv.kv_cache_groups)}), "
        f"boundary_128req_overhead={overhead_pct:.3f}%"
    )


# ---------------------------------------------------------------------------
# 2. DeepseekV4BoundaryCache: TP-Canonical Sharding, Null Safety & Token-Parallel
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tp_size", [1, 2, 4, 8, 16])
def test_boundary_cache_page_size_and_zero_weights(tp_size):
    cache = DeepseekV4BoundaryCache(
        hidden_size=5120,
        hc_mult=4,
        window_size=128,
        model_dtype=torch.bfloat16,
        prefix="model.layers.20.boundary_cache",
        tp_size=tp_size,
        tp_rank=0,
        register_context=False,
    )
    assert list(cache.parameters()) == []
    spec = cache.get_kv_cache_config(cast(VllmConfig, SimpleNamespace())).spec
    assert isinstance(spec, HiddenStateCacheSpec)
    layout = boundary_cache_layout(5120, 4, torch.bfloat16, tp_size)
    assert isinstance(layout, BoundaryCacheLayout)
    assert cache.layout == layout
    assert spec.page_size_padded is None
    assert spec.real_page_size_bytes == spec.page_size_bytes
    assert spec.page_size_bytes % 512 == 0
    assert (
        spec.page_size_bytes <= 57_344
    )  # Strictly below NVFP4+MXFP4 anchor (58,368 B)
    assert spec.num_kv_heads == layout.local_shards
    assert spec.max_tp_shards == layout.canonical_shards
    assert spec.head_size == layout.shard_row_bytes
    assert cache.block_size == layout.block_size
    assert boundary_cache_block_size(
        cache.row_bytes, num_shards=layout.local_shards
    ) >= (cache.block_size)

    if tp_size == 4:
        tp8_spec = (
            DeepseekV4BoundaryCache(
                hidden_size=5120,
                hc_mult=4,
                window_size=128,
                model_dtype=torch.bfloat16,
                prefix="model.layers.20.boundary_cache",
                tp_size=8,
                tp_rank=0,
                register_context=False,
            )
            .get_kv_cache_config(cast(VllmConfig, SimpleNamespace()))
            .spec
        )
        assert isinstance(tp8_spec, HiddenStateCacheSpec)
        assert spec.block_size == tp8_spec.block_size == 4
        assert spec.head_size == tp8_spec.head_size == 5248
        assert spec.page_size_bytes == 41_984
        assert tp8_spec.page_size_bytes == 20_992
        assert spec.page_size_bytes == 2 * tp8_spec.page_size_bytes


def test_boundary_cache_tp8_roundtrip_and_null_slot_safety():
    torch.manual_seed(7)
    tp_size = 8
    hidden_size, hc_mult, num_tokens = 5120, 4, 19
    caches = [
        DeepseekV4BoundaryCache(
            hidden_size=hidden_size,
            hc_mult=hc_mult,
            window_size=128,
            model_dtype=torch.bfloat16,
            prefix="model.layers.20.boundary_cache",
            tp_size=tp_size,
            tp_rank=r,
            register_context=False,
        )
        for r in range(tp_size)
    ]
    bs = caches[0].block_size
    assert bs == 4
    num_blocks = 16
    for c in caches:
        # Bind 4D [B, H, N, row_bytes] matching allocate_kv_cache()
        c.bind_kv_cache(
            torch.zeros(
                (num_blocks, c.local_shards, bs, c.row_bytes), dtype=torch.uint8
            )
        )

    residual = torch.randn(num_tokens, hc_mult, hidden_size, dtype=torch.bfloat16)
    pre_mix = torch.randn(num_tokens, hc_mult, dtype=torch.float32)

    # Include block-0 null slots (< bs) and PAD_SLOT_ID (-1) plus real slots >= bs
    slots = torch.tensor(
        [PAD_SLOT_ID, 0, bs - 1] + [bs + i for i in range(num_tokens - 3)],
        dtype=torch.int64,
    )
    for c in caches:
        c.store(residual, pre_mix, slots)
        # Null block 0 MUST remain all-zero
        assert torch.count_nonzero(c.kv_cache[0]) == 0

    real_slots = slots[3:]

    def fake_all_gather(shard: torch.Tensor, dim: int) -> torch.Tensor:
        # Re-read every rank's stored shard to simulate TP8 all-gather
        shards = []
        for c in caches:
            b = real_slots // c.block_size
            o = real_slots % c.block_size
            r_shard, _ = c._unpack_rows(c.kv_cache.transpose(1, 2)[b, o].contiguous())
            shards.append(r_shard)
        return torch.cat(shards, dim=dim)

    loaded_res, loaded_pm = caches[0].load_full(
        real_slots, all_gather_fn=fake_all_gather
    )
    assert torch.equal(loaded_res, residual[3:])
    assert torch.equal(loaded_pm, pre_mix[3:])

    # Empty load returns empty tensors without invoking collectives
    empty_res, empty_pm = caches[0].load_full(torch.empty(0, dtype=torch.int64))
    assert empty_res.shape == (0, hc_mult, hidden_size)
    assert empty_pm.shape == (0, hc_mult)

    # Reading from null block 0 or PAD_SLOT_ID must fail closed
    with pytest.raises(AssertionError, match="null or padded slot"):
        caches[0].load_full(torch.tensor([bs, 0], dtype=torch.int64))
    with pytest.raises(AssertionError, match="null or padded slot"):
        caches[0].load_full(torch.tensor([PAD_SLOT_ID], dtype=torch.int64))


def test_boundary_cache_tp4_to_tp8_head_slice_roundtrip():
    """Write `(residual_20, pre_mix_19)` on TP4 P (`[B, 2, 4, 5248]` inside a
    strided BLHNC backing allocation), simulate exact NIXL RDMA head-slice
    reads (`offset = (d_rank % 2) * 20992, len = 20992, stride = block_stride`)
    from `P_rank = d_rank // 2` into 8 TP8 D caches (`[B, 1, 4, 5248]`), and
    assert bitwise-exact reconstruction of BOTH `residual_20` and `pre_mix_19`."""
    torch.manual_seed(293)
    hidden_size, hc_mult, num_tokens = 5120, 4, 25
    block_stride = 273_408
    num_blocks = 16

    p_caches = [
        DeepseekV4BoundaryCache(
            hidden_size=hidden_size,
            hc_mult=hc_mult,
            window_size=128,
            model_dtype=torch.bfloat16,
            prefix="language_model.model.layers.20.boundary_cache",
            tp_size=4,
            tp_rank=r,
            register_context=False,
        )
        for r in range(4)
    ]
    d_caches = [
        DeepseekV4BoundaryCache(
            hidden_size=hidden_size,
            hc_mult=hc_mult,
            window_size=128,
            model_dtype=torch.bfloat16,
            prefix="language_model.model.layers.20.boundary_cache",
            tp_size=8,
            tp_rank=r,
            register_context=False,
        )
        for r in range(8)
    ]

    bs = p_caches[0].block_size
    assert bs == d_caches[0].block_size == 4
    row_bytes = p_caches[0].row_bytes
    assert row_bytes == d_caches[0].row_bytes == 5248
    shard_page_bytes = bs * row_bytes
    assert shard_page_bytes == 20_992

    # Back each P and D cache with a real BLHNC-strided pool allocation
    p_pools = [
        torch.zeros(num_blocks * block_stride, dtype=torch.uint8) for _ in range(4)
    ]
    d_pools = [
        torch.zeros(num_blocks * block_stride, dtype=torch.uint8) for _ in range(8)
    ]
    for r, c in enumerate(p_caches):
        view = torch.as_strided(
            p_pools[r],
            size=(num_blocks, c.local_shards, bs, row_bytes),
            stride=(block_stride, shard_page_bytes, row_bytes, 1),
        )
        assert view[0].is_contiguous() and view[0].nbytes == 2 * shard_page_bytes
        c.bind_kv_cache(view)
    for r, c in enumerate(d_caches):
        view = torch.as_strided(
            d_pools[r],
            size=(num_blocks, c.local_shards, bs, row_bytes),
            stride=(block_stride, shard_page_bytes, row_bytes, 1),
        )
        assert view[0].is_contiguous() and view[0].nbytes == shard_page_bytes
        c.bind_kv_cache(view)

    residual = torch.randn(num_tokens, hc_mult, hidden_size, dtype=torch.bfloat16)
    pre_mix = torch.randn(num_tokens, hc_mult, dtype=torch.float32)
    slots = torch.tensor(
        [PAD_SLOT_ID, 0, bs - 1] + [bs + i for i in range(num_tokens - 3)],
        dtype=torch.int64,
    )
    for c in p_caches:
        c.store(residual, pre_mix, slots)
        assert torch.count_nonzero(c.kv_cache[0]) == 0

    # Exact NIXL RDMA byte-slice READ: D_rank reads 20,992 B/block from
    # P_rank = d_rank // 2 at head offset (d_rank % 2) * 20,992 with block_stride.
    for d_rank in range(8):
        p_rank = d_rank // 2
        head_offset = (d_rank % 2) * shard_page_bytes
        for b in range(num_blocks):
            src_start = b * block_stride + head_offset
            dst_start = b * block_stride
            d_pools[d_rank][dst_start : dst_start + shard_page_bytes].copy_(
                p_pools[p_rank][src_start : src_start + shard_page_bytes]
            )
        assert torch.count_nonzero(d_caches[d_rank].kv_cache[0]) == 0

    real_slots = slots[3:]
    # Verify every D rank independently unpacks the exact pre_mix_19 and its
    # own 640-dim residual shard, and full TP8 all-gather matches bit-exactly!
    d_unpacked = [
        c._unpack_rows(
            c.kv_cache.transpose(1, 2)[
                real_slots // c.block_size, real_slots % c.block_size
            ].contiguous()
        )
        for c in d_caches
    ]
    for d_rank, (shard_res, shard_pm) in enumerate(d_unpacked):
        assert torch.equal(shard_pm, pre_mix[3:])
        assert torch.equal(
            shard_res, residual[3:, :, d_rank * 640 : (d_rank + 1) * 640]
        )

    def fake_tp8_all_gather(_shard: torch.Tensor, dim: int) -> torch.Tensor:
        return torch.cat([s for s, _ in d_unpacked], dim=dim)

    for c in d_caches:
        got_res, got_pm = c.load_full(real_slots, all_gather_fn=fake_tp8_all_gather)
        assert torch.equal(got_res, residual[3:])
        assert torch.equal(got_pm, pre_mix[3:])


def test_token_parallel_tail_rows_and_store_token_parallel_tp8():
    torch.manual_seed(11)
    tp_size = 8
    window = 128
    # 3 requests with lengths 50, 200, 512 -> total 762 tokens, padded to 768 (shard=96)
    q_start = np.array([0, 50, 250, 762], dtype=np.int32)
    num_tokens = 762
    shard = 96

    per_rank = token_parallel_tail_rows(q_start, num_tokens, shard, tp_size, window)
    # Reconstruct selected global row indices
    selected_global = sorted(
        int(r * shard + row) for r, rows in enumerate(per_rank) for row in rows
    )
    expected_global = sorted(
        list(range(0, 50))  # H=50 <= 128: all 50 rows
        + list(range(250 - 128, 250))  # H=200: last 128 rows
        + list(range(762 - 128, 762))  # H=512: last 128 rows
    )
    assert selected_global == expected_global

    # Simulate TP8 `store_token_parallel` across all 8 ranks
    hidden_size, hc_mult = 64, 4
    full_res = torch.randn(tp_size * shard, hc_mult, hidden_size, dtype=torch.bfloat16)
    full_pm = torch.randn(tp_size * shard, hc_mult, dtype=torch.float32)

    caches = [
        DeepseekV4BoundaryCache(
            hidden_size=hidden_size,
            hc_mult=hc_mult,
            window_size=window,
            model_dtype=torch.bfloat16,
            prefix="model.layers.20.boundary_cache",
            tp_size=tp_size,
            tp_rank=r,
            register_context=False,
        )
        for r in range(tp_size)
    ]
    bs = caches[0].block_size
    num_blocks = (num_tokens // bs) + 4
    for c in caches:
        c.bind_kv_cache(
            torch.zeros(
                (num_blocks, c.local_shards, bs, c.row_bytes), dtype=torch.uint8
            )
        )

    # Map each token i -> physical slot (bs + i)
    all_slots = torch.full((tp_size * shard,), PAD_SLOT_ID, dtype=torch.int64)
    all_slots[:num_tokens] = torch.arange(bs, bs + num_tokens, dtype=torch.int64)

    width = max(rows.size for rows in per_rank)
    per_rank_export = []
    import_rows = np.zeros(tp_size * width, dtype=np.int64)
    valid = np.zeros(tp_size * width, dtype=bool)
    for r, rows in enumerate(per_rank):
        exp = np.zeros(width, dtype=np.int64)
        exp[: rows.size] = rows
        per_rank_export.append(torch.from_numpy(exp))
        import_rows[r * width : r * width + rows.size] = r * shard + rows
        valid[r * width : r * width + rows.size] = True
    import_slots = torch.where(
        torch.from_numpy(valid),
        all_slots.index_select(0, torch.from_numpy(import_rows)),
        PAD_SLOT_ID,
    )

    # Precompute each rank's local exported (res, pm)
    rank_local_res = [
        full_res[r * shard : (r + 1) * shard].index_select(0, per_rank_export[r])
        for r in range(tp_size)
    ]
    rank_local_pm = [
        full_pm[r * shard : (r + 1) * shard].index_select(0, per_rank_export[r])
        for r in range(tp_size)
    ]

    # Collect each rank's packed local buffer in a first pass, then deliver the
    # exact rank-major gathered buffer to every rank and assert a single gather
    # per rank (coalesced `local_res` + `local_pm`).
    captured_packed: list[torch.Tensor] = []

    class _CaptureGroup:
        world_size = tp_size

        def all_gather(self, t: torch.Tensor, dim: int = 0) -> torch.Tensor:
            assert dim == 0
            captured_packed.append(t.clone())
            return t.repeat(tp_size, *[1] * (t.dim() - 1))

    for r in range(tp_size):
        tmp = DeepseekV4BoundaryCache(
            hidden_size=hidden_size,
            hc_mult=hc_mult,
            window_size=window,
            model_dtype=torch.bfloat16,
            prefix="model.layers.20.boundary_cache",
            tp_size=tp_size,
            tp_rank=r,
            register_context=False,
        )
        tmp.bind_kv_cache(
            torch.zeros(
                (num_blocks, tmp.local_shards, bs, tmp.row_bytes), dtype=torch.uint8
            )
        )
        tmp.store_token_parallel(
            full_res[r * shard : (r + 1) * shard],
            full_pm[r * shard : (r + 1) * shard],
            per_rank_export[r],
            import_slots,
            _CaptureGroup(),
        )
    assert len(captured_packed) == tp_size
    gathered_packed = torch.cat(captured_packed, dim=0)

    class _SimGroup:
        world_size = tp_size

        def __init__(self) -> None:
            self.calls = 0

        def all_gather(self, t: torch.Tensor, dim: int = 0) -> torch.Tensor:
            assert dim == 0
            self.calls += 1
            return gathered_packed

    sim_group = _SimGroup()
    for r, c in enumerate(caches):
        assert torch.equal(
            rank_local_res[r],
            full_res[r * shard : (r + 1) * shard].index_select(0, per_rank_export[r]),
        )
        assert torch.equal(
            rank_local_pm[r],
            full_pm[r * shard : (r + 1) * shard].index_select(0, per_rank_export[r]),
        )
        c.store_token_parallel(
            full_res[r * shard : (r + 1) * shard],
            full_pm[r * shard : (r + 1) * shard],
            per_rank_export[r],
            import_slots,
            sim_group,
        )
    assert sim_group.calls == tp_size

    # Verify EVERY tail row of all 3 requests reconstructs bit-exactly!
    check_rows = torch.tensor(expected_global, dtype=torch.int64)
    check_slots = all_slots.index_select(0, check_rows)

    def gather_all(_s: torch.Tensor, dim: int) -> torch.Tensor:
        return torch.cat(
            [
                c._unpack_rows(
                    c.kv_cache.transpose(1, 2)[
                        check_slots // c.block_size, check_slots % c.block_size
                    ].contiguous()
                )[0]
                for c in caches
            ],
            dim=dim,
        )

    got_res, got_pm = caches[0].load_full(check_slots, all_gather_fn=gather_all)
    assert torch.equal(got_res, full_res.index_select(0, check_rows))
    assert torch.equal(got_pm, full_pm.index_select(0, check_rows))


# ---------------------------------------------------------------------------
# 3. End-to-End Numerical mHC Parity (Pure Replay, Mixed Batch, Chunked Replay)
# ---------------------------------------------------------------------------


class _ToyMHCLayer(torch.nn.Module):
    """Deterministic toy DeepSeek-V4.1 mHC layer with real causal SWA KV cache
    and linear global attention to verify bit-exact boundary-skip parity."""

    def __init__(self, layer_id: int, hidden: int, hc_mult: int, window: int) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.hidden = hidden
        self.hc_mult = hc_mult
        self.window = window
        g = torch.Generator().manual_seed(100 + layer_id)
        self.w_q = torch.randn(hidden, hidden, generator=g) * 0.1
        self.w_k = torch.randn(hidden, hidden, generator=g) * 0.1
        self.w_v = torch.randn(hidden, hidden, generator=g) * 0.1
        self.w_o = torch.randn(hidden, hidden, generator=g) * 0.1
        self.mix_post = torch.randn(hc_mult, 1, generator=g) * 0.2
        self.mix_res = (
            torch.eye(hc_mult) + torch.randn(hc_mult, hc_mult, generator=g) * 0.05
        )
        self.mix_pre = torch.softmax(torch.randn(hc_mult, generator=g), dim=0)
        self.call_count = 0
        self.total_rows_seen = 0
        # Per-request KV cache: req_id -> (k [max_len, H], v [max_len, H])
        self.swa_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def _mhc_post(
        self, x: torch.Tensor, res: torch.Tensor, pm: torch.Tensor, rm: torch.Tensor
    ) -> torch.Tensor:
        return torch.einsum("nij,njh->nih", rm, res) + pm * x.unsqueeze(1)

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        input_ids: torch.Tensor | None,
        pre_mix: torch.Tensor | None = None,
        post_mix: torch.Tensor | None = None,
        res_mix: torch.Tensor | None = None,
        residual: torch.Tensor | None = None,
        engram_hashes: torch.Tensor | None = None,
        engram_mask: torch.Tensor | None = None,
        *,
        capture_previous_aux: bool = False,
        mega_gate_metadata: Any = None,
    ):
        del input_ids, engram_hashes, engram_mask, mega_gate_metadata
        self.call_count += 1
        self.total_rows_seen += x.shape[0]
        previous_aux = None
        if residual is None:
            if x.ndim == 2:
                residual = x.unsqueeze(1).expand(-1, self.hc_mult, -1).clone()
                collapsed = x
            else:
                residual = x
                assert pre_mix is not None
                collapsed = torch.einsum("ni,nih->nh", pre_mix, residual.float()).to(
                    x.dtype
                )
        else:
            assert post_mix is not None and res_mix is not None and pre_mix is not None
            residual = self._mhc_post(
                x.float(), residual.float(), post_mix, res_mix
            ).to(x.dtype)
            if capture_previous_aux:
                previous_aux = residual.mean(dim=1)
            collapsed = torch.einsum("ni,nih->nh", pre_mix, residual.float()).to(
                x.dtype
            )

        # Causal windowed self-attention per request via forward context metadata
        fc = dsv41_model.get_forward_context()
        attn_meta = cast(dict[str, Any], fc.attn_metadata)
        req_ids_per_row: torch.Tensor = attn_meta["req_ids_per_row"]
        q = collapsed.float() @ self.w_q
        k = collapsed.float() @ self.w_k
        v = collapsed.float() @ self.w_v
        out = torch.zeros_like(q)
        for row_idx in range(collapsed.shape[0]):
            rid = int(req_ids_per_row[row_idx].item())
            pos = int(positions[row_idx].item())
            if rid not in self.swa_kv:
                self.swa_kv[rid] = (
                    torch.zeros(512, self.hidden),
                    torch.zeros(512, self.hidden),
                )
            k_buf, v_buf = self.swa_kv[rid]
            k_buf[pos] = k[row_idx]
            v_buf[pos] = v[row_idx]
            lo = max(0, pos - self.window + 1)
            scores = (q[row_idx] @ k_buf[lo : pos + 1].T) / (self.hidden**0.5)
            attn = torch.softmax(scores, dim=-1)
            out[row_idx] = attn @ v_buf[lo : pos + 1]
        y = (out @ self.w_o).to(x.dtype)
        n = x.shape[0]
        next_post = self.mix_post.unsqueeze(0).expand(n, -1, -1).clone()
        next_res = self.mix_res.unsqueeze(0).expand(n, -1, -1).clone()
        next_pre = self.mix_pre.unsqueeze(0).expand(n, -1).clone()
        return y, residual, next_post, next_res, next_pre, previous_aux


def _make_toy_v4_model(
    *,
    num_layers: int = 4,
    boundary_layer: int = 2,
    hidden: int = 16,
    hc_mult: int = 4,
    window: int = 8,
) -> dsv41_model.DeepseekV4Model:
    model = dsv41_model.DeepseekV4Model.__new__(dsv41_model.DeepseekV4Model)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(hidden_size=hidden, hc_mult=hc_mult)
    model.parallel_config = SimpleNamespace(
        prefill_context_parallel_size=1, enable_expert_parallel=False
    )
    model.start_layer = 0
    model.end_layer = num_layers
    model.boundary_layer_idx = boundary_layer
    model.encoder_only_prefill = False
    model.encoder_only_boundary_layer = None
    model.decoder_replay_layers = None
    model.decoder_replay_start = num_layers
    model.token_parallel_end = 0
    model.token_parallel_step = False
    model.use_sequence_parallel = False
    model.use_native_mega_moe = False
    model.use_mega_gate = False
    model.fuse_mhc_all_reduce = False
    model.engram_hash = None
    model.engram_batch = None
    model.pipeline_relay = None
    model.aux_hidden_state_layers = [num_layers - 1, num_layers]
    model._mtp_hidden_buffer = None
    model._boundary_skip_batches = {}
    model.hc_mult = hc_mult
    model.hc_dim = hc_mult * hidden

    g = torch.Generator().manual_seed(42)
    emb_w = torch.randn(256, hidden, generator=g, dtype=torch.bfloat16)

    class _CountingEmbed(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.reduce_results = True
            self.calls = 0
            self.rows_seen = 0

        def forward(self, ids: torch.Tensor) -> torch.Tensor:
            self.calls += 1
            self.rows_seen += ids.shape[0]
            return emb_w[ids.long()]

    model.embed_tokens = _CountingEmbed()
    model.layers = torch.nn.ModuleList(
        [_ToyMHCLayer(i, hidden, hc_mult, window) for i in range(num_layers)]
    )
    model.norm = torch.nn.Identity()
    bc = DeepseekV4BoundaryCache(
        hidden_size=hidden,
        hc_mult=hc_mult,
        window_size=window,
        model_dtype=torch.bfloat16,
        prefix=f"model.layers.{boundary_layer}.boundary_cache",
        tp_size=1,
        tp_rank=0,
        register_context=False,
    )
    bc.bind_kv_cache(
        torch.zeros(
            (64, bc.local_shards, bc.block_size, bc.row_bytes), dtype=torch.uint8
        )
    )
    model.boundary_cache = bc
    return model


def _patch_cpu_mhc_helpers(monkeypatch):
    def cpu_mhc_post(x, residual, post_mix, res_mix):
        return (
            torch.einsum("nij,njh->nih", res_mix, residual.float())
            + post_mix * x.float().unsqueeze(1)
        ).to(residual.dtype)

    def cpu_hc_collapse(hidden_states, pre_mix):
        return torch.einsum("ni,nih->nh", pre_mix, hidden_states.float()).to(
            hidden_states.dtype
        )

    monkeypatch.setattr(dsv41_model, "mhc_post_tilelang", cpu_mhc_post)
    monkeypatch.setattr(dsv41_model, "hc_collapse_triton", cpu_hc_collapse)
    monkeypatch.setattr(
        dsv41_model,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )


def _make_fc(req_ids_per_row: torch.Tensor) -> ForwardContext:
    return ForwardContext(
        no_compile_layers={},
        attn_metadata=cast(Any, {"req_ids_per_row": req_ids_per_row}),
        dp_metadata=None,
        slot_mapping={},
    )


def test_boundary_skip_pure_mixed_chunked_and_graph_hooks_parity(monkeypatch):
    """Verifies bit-exact parity of:
    - Case 1 (pure boundary replay skipping embed + L0..1 completely),
    - Case 2 (interleaved decode + boundary replay, L0..1 on decode rows only),
    - Multi-step chunked replay (2 x 4 vs 1 x 8) + subsequent decode token,
    - `encoder_run_graph` / `decoder_run_graph` PIECEWISE graph runner hooks.
    """
    _patch_cpu_mhc_helpers(monkeypatch)
    window = 8

    # Baseline full 4-layer model (runs L0..3 for every token)
    base = _make_toy_v4_model(num_layers=4, boundary_layer=2, window=window)
    # Candidate model with identical weights/layers
    cand = _make_toy_v4_model(num_layers=4, boundary_layer=2, window=window)

    # Prompt of length 14 (> window=8): P runs L0..1 on all 14 tokens and stores
    # (residual_2, pre_mix_1) + L0..1 SWA KV for tokens 0..13.
    prompt = torch.arange(10, 24, dtype=torch.int64)
    pos_p = torch.arange(14, dtype=torch.int64)
    rid_p = torch.full((14,), 1, dtype=torch.int64)

    with dsv41_model.override_forward_context(_make_fc(rid_p)):
        base_out, base_aux = base(prompt, pos_p, None)

        # Simulate P running L0..1 on cand + writing boundary cache at L2
        h = cand.embed_input_ids(prompt)
        x, res, pm_post, rm, pm_pre = cand._run_layers(
            range(0, 2), h, pos_p, prompt, None, None, None, None, {}
        )
        res_2 = dsv41_model.mhc_post_tilelang(x, res, pm_post, rm)
        assert cand.boundary_cache is not None
        bs = cand.boundary_cache.block_size
        p_slots = torch.arange(bs, bs + 14, dtype=torch.int64)
        cand.boundary_cache.store(res_2, pm_pre, p_slots)

    # --- Case 1: Pure Boundary Replay (tail window positions 6..13) ---
    cand.embed_tokens.calls = 0
    cand.embed_tokens.rows_seen = 0
    for layer in cand.layers:
        layer.call_count = 0
        layer.total_rows_seen = 0

    tail_ids = prompt[6:14]
    tail_pos = pos_p[6:14]
    tail_rid = torch.full((8,), 1, dtype=torch.int64)
    cand.set_boundary_skip_batch(
        BoundarySkipBatch(
            boundary_rows=torch.arange(8, dtype=torch.int64),
            boundary_slots=p_slots[6:14],
        )
    )
    with dsv41_model.override_forward_context(_make_fc(tail_rid)):
        cand_out, cand_aux = cand(tail_ids, tail_pos, None)

    # embed_tokens and L0..1 MUST NOT BE CALLED AT ALL!
    assert cand.embed_tokens.calls == 0
    assert cand.layers[0].call_count == 0
    assert cand.layers[1].call_count == 0
    assert cand.layers[2].call_count == 1
    assert cand.layers[3].call_count == 1
    # Final token output and aux hidden states match 4-layer baseline!
    assert torch.allclose(cand_out[-1], base_out[-1], atol=1e-3, rtol=1e-3)
    for ca, ba in zip(cand_aux, base_aux):
        assert torch.allclose(ca[-1], ba[-1], atol=1e-3, rtol=1e-3)

    # Verify next Decode token (pos=14) runs FULL L0..3 cleanly using transferred
    # L0..1 SWA + rebuilt L2..3 SWA and matches baseline!
    next_tok = torch.tensor([99], dtype=torch.int64)
    next_pos = torch.tensor([14], dtype=torch.int64)
    next_rid = torch.tensor([1], dtype=torch.int64)
    cand.set_boundary_skip_batch(None)
    with dsv41_model.override_forward_context(_make_fc(next_rid)):
        base_dec, base_dec_aux = base(next_tok, next_pos, None)
        cand_dec, cand_dec_aux = cand(next_tok, next_pos, None)
    assert torch.allclose(cand_dec, base_dec, atol=1e-3, rtol=1e-3)
    for ca, ba in zip(cand_dec_aux, base_dec_aux):
        assert torch.allclose(ca, ba, atol=1e-3, rtol=1e-3)

    # --- Case 2: Mixed Interleaved Decode + Chunked Boundary Replay ---
    # Two requests: req 2 (already decoded through pos 3, now decoding pos 4)
    # and req 3 (P->D handoff of length 14, replaying in two 4-token chunks:
    # [6..9] and [10..13], interleaved with req 2 decode steps!).
    base2 = _make_toy_v4_model(num_layers=4, boundary_layer=2, window=window)
    cand2 = _make_toy_v4_model(num_layers=4, boundary_layer=2, window=window)

    # Warm req 2 (4 tokens) on both base2 and cand2
    r2_ids = torch.tensor([31, 32, 33, 34], dtype=torch.int64)
    r2_pos = torch.arange(4, dtype=torch.int64)
    r2_rid = torch.full((4,), 2, dtype=torch.int64)
    with dsv41_model.override_forward_context(_make_fc(r2_rid)):
        base2(r2_ids, r2_pos, None)
        cand2(r2_ids, r2_pos, None)

    # Run req 3 prompt (14 tokens) fully on base2, and P-only L0..1 on cand2
    r3_ids = torch.arange(40, 54, dtype=torch.int64)
    r3_pos = torch.arange(14, dtype=torch.int64)
    r3_rid = torch.full((14,), 3, dtype=torch.int64)
    with dsv41_model.override_forward_context(_make_fc(r3_rid)):
        base2_r3_out, _ = base2(r3_ids, r3_pos, None)
        h3 = cand2.embed_input_ids(r3_ids)
        x3, res3, pm_p3, rm3, pm_pre3 = cand2._run_layers(
            range(0, 2), h3, r3_pos, r3_ids, None, None, None, None, {}
        )
        res3_2 = dsv41_model.mhc_post_tilelang(x3, res3, pm_p3, rm3)
        assert cand2.boundary_cache is not None
        r3_slots = torch.arange(bs + 32, bs + 32 + 14, dtype=torch.int64)
        cand2.boundary_cache.store(res3_2, pm_pre3, r3_slots)

    # Mixed Step A (Chunk 1 of req 3 [6..9] interleaved with req 2 decode pos 4):
    # Batch order: [req3 pos 6,7, req2 pos 4, req3 pos 8,9] (non-contiguous!)
    step_a_ids = torch.tensor([r3_ids[6], r3_ids[7], 77, r3_ids[8], r3_ids[9]])
    step_a_pos = torch.tensor([6, 7, 4, 8, 9])
    step_a_rid = torch.tensor([3, 3, 2, 3, 3])
    full_rows = torch.tensor([2], dtype=torch.int64)
    boundary_rows = torch.tensor([0, 1, 3, 4], dtype=torch.int64)
    boundary_slots_a = r3_slots[[6, 7, 8, 9]]

    enc_graph_calls: list[int] = []
    dec_graph_calls: list[int] = []

    def fake_enc_graph(inputs: Sequence[torch.Tensor]) -> tuple[torch.Tensor, ...]:
        enc_graph_calls.append(inputs[0].shape[0])
        return cand2._run_boundary_encoder_subgraph(*inputs)

    def fake_dec_graph(inputs: Sequence[torch.Tensor]) -> tuple[torch.Tensor, ...]:
        dec_graph_calls.append(inputs[0].shape[0])
        return cand2._run_boundary_decoder_subgraph(*inputs)

    cand2.embed_tokens.rows_seen = 0
    cand2.layers[0].total_rows_seen = 0
    cand2.layers[1].total_rows_seen = 0
    cand2.set_boundary_skip_batch(
        BoundarySkipBatch(
            boundary_rows=boundary_rows,
            boundary_slots=boundary_slots_a,
            full_rows=full_rows,
            full_req_indices=torch.tensor([0], dtype=torch.int64),
            full_forward_context=_make_fc(torch.tensor([2], dtype=torch.int64)),
            encoder_run_graph=fake_enc_graph,
            decoder_forward_context=_make_fc(step_a_rid),
            decoder_run_graph=fake_dec_graph,
        )
    )
    with dsv41_model.override_forward_context(_make_fc(step_a_rid)):
        cand2_a_out, _ = cand2(step_a_ids, step_a_pos, None)

    # L0..1 ran on ONLY 1 decode row (req 2), NOT the 4 boundary-replay rows!
    assert cand2.embed_tokens.rows_seen == 1
    assert cand2.layers[0].total_rows_seen == 1
    assert cand2.layers[1].total_rows_seen == 1
    assert enc_graph_calls == [1]
    assert dec_graph_calls == [5]

    # Compare req 2 decode output against baseline
    with dsv41_model.override_forward_context(_make_fc(torch.tensor([2]))):
        base2_r2_dec, _ = base2(torch.tensor([77]), torch.tensor([4]), None)
    assert torch.allclose(cand2_a_out[2], base2_r2_dec[0], atol=1e-3, rtol=1e-3)

    # Mixed Step B (Chunk 2 of req 3 [10..13] + req 2 decode pos 5):
    step_b_ids = torch.tensor([88, r3_ids[10], r3_ids[11], r3_ids[12], r3_ids[13]])
    step_b_pos = torch.tensor([5, 10, 11, 12, 13])
    step_b_rid = torch.tensor([2, 3, 3, 3, 3])
    cand2.set_boundary_skip_batch(
        BoundarySkipBatch(
            boundary_rows=torch.tensor([1, 2, 3, 4], dtype=torch.int64),
            boundary_slots=r3_slots[[10, 11, 12, 13]],
            full_rows=torch.tensor([0], dtype=torch.int64),
            full_req_indices=torch.tensor([0], dtype=torch.int64),
            full_forward_context=_make_fc(torch.tensor([2], dtype=torch.int64)),
            encoder_run_graph=fake_enc_graph,
            decoder_forward_context=_make_fc(step_b_rid),
            decoder_run_graph=fake_dec_graph,
        )
    )
    with dsv41_model.override_forward_context(_make_fc(step_b_rid)):
        cand2_b_out, _ = cand2(step_b_ids, step_b_pos, None)
    with dsv41_model.override_forward_context(_make_fc(torch.tensor([2]))):
        base2_r2_dec2, _ = base2(torch.tensor([88]), torch.tensor([5]), None)

    assert torch.allclose(cand2_b_out[0], base2_r2_dec2[0], atol=1e-3, rtol=1e-3)
    # Chunked 2x4 replay of req 3 matches single-shot baseline at final token!
    assert torch.allclose(cand2_b_out[-1], base2_r3_out[-1], atol=1e-3, rtol=1e-3)
    assert enc_graph_calls == [1, 1]
    assert dec_graph_calls == [5, 5]


# ---------------------------------------------------------------------------
# 4. NIXL Compat Hash, Handshake Guard, Backoff=0, Tail Alignment, MetadataGraphs
# ---------------------------------------------------------------------------


def test_nixl_compat_hash_tp_guard_and_recordable_metadata_graphs(monkeypatch):
    def _cfg(
        *, tp: int, encoder_only: bool, with_dspark: bool, num_spec: int = 0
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
                cache_dtype="auto",
                block_size=64,
                get_resolved_kv_cache_layout=lambda: "BLHNC",
            ),
            scheduler_config=SimpleNamespace(
                disable_hybrid_kv_cache_manager=False,
            ),
            parallel_config=SimpleNamespace(
                tensor_parallel_size=tp,
                decode_context_parallel_size=1,
                pipeline_parallel_size=1,
            ),
            kv_transfer_config=KVTransferConfig(
                kv_connector="NixlConnector",
                kv_role="kv_consumer" if with_dspark else "kv_producer",
                dsv41_encoder_only_prefill=encoder_only,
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
            uses_dsv41_encoder_only_handoff=encoder_only,
        )

    h_p_tp8 = compute_nixl_compatibility_hash(
        _cfg(tp=8, encoder_only=True, with_dspark=False, num_spec=0), "FLASHINFER_MLA"
    )
    h_d_tp8 = compute_nixl_compatibility_hash(
        _cfg(tp=8, encoder_only=True, with_dspark=True, num_spec=5), "FLASHINFER_MLA"
    )
    h_d_ring16 = compute_nixl_compatibility_hash(
        _cfg(tp=8, encoder_only=True, with_dspark=True, num_spec=8), "FLASHINFER_MLA"
    )
    h_p_tp4 = compute_nixl_compatibility_hash(
        _cfg(tp=4, encoder_only=True, with_dspark=False, num_spec=0), "FLASHINFER_MLA"
    )
    h_p_tp2 = compute_nixl_compatibility_hash(
        _cfg(tp=2, encoder_only=True, with_dspark=False, num_spec=0), "FLASHINFER_MLA"
    )
    h_p_tp16 = compute_nixl_compatibility_hash(
        _cfg(tp=16, encoder_only=True, with_dspark=False, num_spec=0), "FLASHINFER_MLA"
    )
    h_d_std = compute_nixl_compatibility_hash(
        _cfg(tp=8, encoder_only=False, with_dspark=True, num_spec=5), "FLASHINFER_MLA"
    )
    assert h_p_tp8 == h_d_tp8
    assert h_p_tp4 == h_p_tp8
    assert h_p_tp8 != h_d_ring16
    assert h_p_tp8 != h_p_tp2
    assert h_p_tp8 != h_p_tp16
    assert h_p_tp8 != h_d_std

    # Worker handshake fails closed on P_TP > D_TP, non-divisible TP, or DCP > 1
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
        NixlAgentMetadata,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.validation import (
        validate_remote_agent_handshake,
    )

    worker = NixlBaseConnectorWorker.__new__(NixlBaseConnectorWorker)
    worker.vllm_config = SimpleNamespace(uses_dsv41_encoder_only_handoff=True)
    worker.dcp_size = 1
    worker.block_size = 64
    worker._physical_blocks_per_logical_kv_block = 1
    worker._has_mamba = False
    worker._dcp_replicated_groups = set()
    worker._TRANSFER_MODE = "pull"

    # Divisible P_TP > D_TP (e.g. P(TP=8)->D(TP=4), P(TP=4)->D(TP=1)) passes
    # handshake; non-divisible TP and DCP > 1 fail closed.
    worker._groups_match = lambda _eid: True
    worker._decoupled_ssm_num_blocks = None
    worker.use_host_buffer = False
    worker.kv_cache_layout = "HND"
    worker._layer_specs = {}
    worker.backend_name = "FLASHINFER_MLA_SPARSE_DSV41"
    worker.dst_num_blocks = {}
    worker.num_regions = 1
    worker.vllm_config = SimpleNamespace(
        uses_dsv41_encoder_only_handoff=True,
        cache_config=SimpleNamespace(enable_prefix_caching=False),
    )

    def _make_agent_meta(
        engine_id: str, local_tp: int, remote_tp: int, dcp: int
    ) -> Any:
        worker.dst_num_blocks[engine_id] = 16
        worker.transfer_topo = SimpleNamespace(
            tp_size=local_tp,
            tp_ratio=lambda r_tp: (
                local_tp // r_tp if local_tp >= r_tp else -(r_tp // local_tp)
            ),
            block_size_ratio=lambda _bs: 1,
            get_engine_info=lambda _eid: SimpleNamespace(
                remote_tp_size=remote_tp, remote_dcp_size=dcp
            ),
        )
        return SimpleNamespace(
            engine_id=engine_id,
            block_size=64,
            physical_blocks_per_group=[1],
            ssm_num_blocks=None,
            kv_cache_layout="HND",
            attn_backend_name="FLASHINFER_MLA_SPARSE_DSV41",
            num_blocks=16,
            kv_caches_base_addr=[0],
            region_num_blocks=None,
            block_strides=[64],
            region_group_ids=None,
            region_mem_types=None,
        )

    validate_remote_agent_handshake(
        worker,
        _make_agent_meta("p_tp8_to_d_tp4", 4, 8, 1),
        remote_tp_size=8,
        remote_dcp_size=1,
    )
    validate_remote_agent_handshake(
        worker,
        _make_agent_meta("p_tp4_to_d_tp1", 1, 4, 1),
        remote_tp_size=4,
        remote_dcp_size=1,
    )
    with pytest.raises(NotImplementedError, match="divisible local and remote TP"):
        validate_remote_agent_handshake(
            worker,
            _make_agent_meta("p_tp4_to_d_tp6", 6, 4, 1),
            remote_tp_size=4,
            remote_dcp_size=1,
        )
    with pytest.raises(NotImplementedError, match="requires DCP=1"):
        validate_remote_agent_handshake(
            worker,
            _make_agent_meta("p_dcp2", 8, 8, 2),
            remote_tp_size=8,
            remote_dcp_size=2,
        )
    assert NixlAgentMetadata is not None

    # Pure-decode metadata CUDA graphs must accept boundary cache builder
    import sys

    _recordable_builders.cache_clear()
    base_pkg = "vllm.models.deepseek_v41.nvidia.specialized_decode"
    monkeypatch.setitem(
        sys.modules,
        f"{base_pkg}.ampere.attention",
        SimpleNamespace(
            AmpereSWAMetadataBuilder=type("AmpereSWAMetadataBuilder", (), {})
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        f"{base_pkg}.ampere.indexer_metadata",
        SimpleNamespace(
            AmpereIndexerMetadataBuilder=type("AmpereIndexerMetadataBuilder", (), {})
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        f"{base_pkg}.hopper.attention",
        SimpleNamespace(
            HopperSWAMetadataBuilder=type("HopperSWAMetadataBuilder", (), {})
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        f"{base_pkg}.hopper.indexer_metadata",
        SimpleNamespace(
            HopperIndexerMetadataBuilder=type("HopperIndexerMetadataBuilder", (), {})
        ),
    )
    try:
        assert DeepseekV4BoundaryCacheMetadataBuilder in _recordable_builders()
    finally:
        _recordable_builders.cache_clear()


def test_nixl_encoder_only_backoff_zero_and_swa_tail_alignment():
    # _prefill_backoff() == 0 when uses_dsv41_encoder_only_handoff is True
    sched = NixlBaseConnectorScheduler.__new__(NixlBaseConnectorScheduler)
    sched.vllm_config = SimpleNamespace(
        uses_dsv41_encoder_only_handoff=True,
        num_reprefillable_tokens=0,
    )
    sched._has_mamba = False
    sched._bounded_replay = True
    assert sched._prefill_backoff() == 0

    # Tail-alignment on pull_worker for SlidingWindowManager groups (L0..19 SWA
    # + Boundary) vs front-offset for FullAttentionManager (Global KV).
    global_spec = MLAAttentionSpec(
        block_size=64, num_kv_heads=1, head_size=336, dtype=torch.uint8
    )
    swa_spec = AttentionSpec(
        block_size=32, num_kv_heads=2, head_size=132, dtype=torch.uint8
    )
    bc_spec = HiddenStateCacheSpec(
        block_size=8, num_kv_heads=1, head_size=5136, dtype=torch.uint8
    )
    global_grp = KVCacheGroup(
        kv_cache_specs={"l2": global_spec},
        manager_config=FullAttentionManager.layer_config(global_spec).manager_config,
        block_size=64,
        enable_kv_transfer=True,
    )
    swa_grp = KVCacheGroup(
        kv_cache_specs={"l0": swa_spec},
        manager_config=SlidingWindowManager.layer_config(
            swa_spec,
            sliding_window=128,
            extra_retained_tokens=1,
            bounded_replay=True,
            transfer_partition="encoder_swa",
        ).manager_config,
        block_size=32,
        enable_kv_transfer=True,
    )
    boundary_grp = KVCacheGroup(
        kv_cache_specs={"l20.bc": bc_spec},
        manager_config=SlidingWindowManager.layer_config(
            bc_spec,
            sliding_window=128,
            extra_retained_tokens=1,
            rebuilt_by_replay=True,
            transfer_partition="encoder_boundary",
        ).manager_config,
        block_size=8,
        enable_kv_transfer=True,
    )
    kv_cfg = KVCacheConfig(
        num_blocks=64,
        kv_cache_tensors=[],
        kv_cache_groups=[global_grp, swa_grp, boundary_grp],
    )

    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
        RemoteMeta,
        ReqMeta,
    )

    worker = NixlPullConnectorWorker.__new__(NixlPullConnectorWorker)
    worker.vllm_config = SimpleNamespace(uses_dsv41_encoder_only_handoff=True)
    worker.kv_cache_config = kv_cfg
    worker.block_size = 64
    worker._physical_blocks_per_logical_kv_block = 1
    worker.dcp_size = 1
    worker.dcp_rank = 0
    worker._invalid_remote_engines = set()
    worker._remote_registration_generations = {}
    worker._remote_agents = {"p": {(0, 0): "p_agent"}}
    worker._engine_last_active = {}
    worker._engine_clock_offset = {}
    worker._recving_transfers = {}
    worker._mixed_mem_types = False
    worker._remote_stages = cast(Any, {"p": {0: SimpleNamespace(pp_rank=0)}})
    worker.source_ranks = {"p": [(0,), (0,), (0,)]}
    worker.remote_group_ids = {"p": [0, 1, 2]}
    worker._remote_physical_blocks_per_group = {"p": [1, 1, 1]}
    worker.transfer_topo = SimpleNamespace(
        dcp_size=1,
        tp_ratio=lambda _remote_tp: 1,
        block_size_ratio=lambda _remote_bs: 1,
        dcp_consumer_count=lambda _remote_tp, _remote_dcp: 1,
        get_engine_info=lambda _eid: SimpleNamespace(
            remote_tp_size=1,
            remote_dcp_size=1,
            remote_block_size=64,
            remote_physical_blocks_per_logical=1,
        ),
    )
    worker.engine_id = "d"
    worker.tp_rank = 0
    worker.use_mla = True
    worker._has_mamba = False
    worker._dcp_replicated_groups = set()
    worker._logical_to_kernel_block_ids = lambda b, _p: b  # type: ignore[method-assign]

    captured_pairs: list[tuple[list[int], list[int]]] = []

    def fake_compute_desc_ids(stage, rank, local_block_ids, remote_block_ids):
        for lb, rb in zip(local_block_ids, remote_block_ids):
            captured_pairs.append((list(lb), list(rb)))
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)

    worker._compute_desc_ids = fake_compute_desc_ids  # type: ignore[method-assign]
    worker._read_blocks = lambda **_kwargs: True  # type: ignore[method-assign]

    # H=512 (aligned to 64/32/8), D had 2 local cached global blocks (0..128):
    # - Global: P sent 8 blocks [10..17]; D needs suffix [2..7] (6 blocks)
    #   -> front offset remote[2:8]
    # - SWA: P sent 5 clipped blocks [20, 21, 22, 23, 24] (block 20 is extra);
    #   D allocated 4 real blocks [200..203] -> tail-aligned remote[-4:]
    # - Boundary: P sent 17 clipped blocks [30..46]; D allocated 16 real blocks
    #   [300..315] -> tail-aligned remote[-16:] = [31..46]!
    meta = ReqMeta(
        local_block_ids=(
            [100, 101, 102, 103, 104, 105],
            [200, 201, 202, 203],
            list(range(300, 316)),
        ),
        local_physical_block_ids=(
            [100, 101, 102, 103, 104, 105],
            [200, 201, 202, 203],
            list(range(300, 316)),
        ),
        tp_size=1,
        local_num_computed_blocks=(2, 0, 0),
        remote=RemoteMeta(
            engine_id="p",
            request_id="r1",
            block_ids=(
                [10, 11, 12, 13, 14, 15, 16, 17],
                [20, 21, 22, 23, 24],
                list(range(30, 47)),
            ),
            host="127.0.0.1",
            port=1234,
            num_tokens=512,
        ),
    )
    worker._read_blocks_for_req("r1", meta)

    assert captured_pairs[0] == (
        [100, 101, 102, 103, 104, 105],
        [12, 13, 14, 15, 16, 17],
    )
    assert captured_pairs[1] == (
        [200, 201, 202, 203],
        [21, 22, 23, 24],
    )
    assert captured_pairs[2] == (
        list(range(300, 316)),
        list(range(31, 47)),
    )


def test_nixl_encoder_only_hetero_tp4_to_tp8_packed_blhnc_descriptors(monkeypatch):
    """End-to-end NIXL worker registration, handshake, and remote descriptor
    geometry for DeepSeek-V4.1 encoder-only handoff under `BLHNC` packed shared
    storage:
    - Packed MLA/Indexer/SWA pages and the compressor continuation ring stay
      replicated: every D rank reads them whole from offset 0.
    - `boundary_cache` registers as its own head-sharded region
      (`block_len=41,984` on P_TP=4 vs `20,992` on D_TP=8, `block_stride=273,408`).
    - All 8 D ranks (`0..7`) pull from `P_rank = d_rank // 2`, two D ranks per
      P rank, with exact `(addr = base + (d_rank % 2) * 20992, len = 20992,
      stride = 273408)` for `boundary_cache`.
    - Homogeneous `P_TP=8 -> D_TP=8` still works identically.
    - `P_TP=8 -> D_TP=4` fails closed.
    """
    from collections import defaultdict
    from copy import deepcopy
    from threading import RLock

    import msgspec

    from vllm.distributed.kv_transfer.kv_connector.v1.nixl import base_worker as bw
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
        NixlAgentMetadata,
    )
    from vllm.v1.kv_cache_interface import KVCacheTensor

    block_stride = 273_408
    num_blocks = 4

    class _RecordingNixl:
        def __init__(self) -> None:
            self.raw_dlists: dict[int, tuple[str, np.ndarray]] = {}
            self._next = 1

        def get_reg_descs(self, caches_data, mem_type):
            return caches_data

        def register_memory(self, descs, backends=None):
            pass

        def deregister_memory(self, descs):
            pass

        def get_agent_metadata(self) -> bytes:
            return b"meta"

        def get_xfer_descs(self, blocks_data, mem_type):
            return blocks_data

        def prep_xfer_dlist(self, agent, descs, mem_type=None) -> int:
            handle = self._next
            self._next += 1
            self.raw_dlists[handle] = (agent, np.asarray(descs, dtype=np.uint64))
            return handle

        def add_remote_agent(self, metadata: bytes) -> str:
            return "remote-agent"

        def remove_remote_agent(self, agent_name: str) -> None:
            pass

        def release_dlist_handle(self, handle: int) -> None:
            pass

    main_name = "language_model.model.layers.20.attn"
    idx_name = "language_model.model.layers.20.attn.indexer.k_cache"
    swa_name = "language_model.model.layers.0.attn.swa_cache"
    comp_name = "language_model.model.layers.2.attn.compressor.state_cache"
    bc_name = "language_model.model.layers.20.boundary_cache"

    def _build_worker(*, engine_id: str, tp_size: int, tp_rank: int):
        main_spec = MLAAttentionSpec(
            block_size=64,
            num_kv_heads=1,
            max_tp_shards=1,
            head_size=512,
            dtype=torch.uint8,
            state_content_bytes=288,
            alignment=512,
            model_version="deepseek_v4",
        )
        idx_spec = MLAAttentionSpec(
            block_size=64,
            num_kv_heads=1,
            max_tp_shards=1,
            head_size=132,
            dtype=torch.uint8,
            alignment=512,
        )
        swa_spec = MLAAttentionSpec(
            block_size=32,
            num_kv_heads=1,
            max_tp_shards=1,
            head_size=512,
            dtype=torch.uint8,
            state_content_bytes=528,
            alignment=512,
            model_version="deepseek_v4",
        )
        comp_spec = AttentionSpec(
            block_size=8,
            num_kv_heads=1,
            max_tp_shards=1,
            head_size=513,
            head_size_v=0,
            dtype=torch.float32,
        )
        bc = DeepseekV4BoundaryCache(
            hidden_size=5120,
            hc_mult=4,
            window_size=128,
            model_dtype=torch.bfloat16,
            prefix=bc_name,
            tp_size=tp_size,
            tp_rank=tp_rank,
            register_context=False,
        )
        bc_cfg = bc.get_kv_cache_config(cast(VllmConfig, SimpleNamespace()))
        bc_spec = bc_cfg.spec
        assert isinstance(bc_spec, HiddenStateCacheSpec)

        global_grp = KVCacheGroup(
            kv_cache_specs={main_name: main_spec, idx_name: idx_spec},
            manager_config=FullAttentionManager.layer_config(main_spec).manager_config,
            block_size=64,
            enable_kv_transfer=True,
        )
        swa_grp = KVCacheGroup(
            kv_cache_specs={swa_name: swa_spec},
            manager_config=SlidingWindowManager.layer_config(
                swa_spec,
                sliding_window=128,
                extra_retained_tokens=1,
                bounded_replay=True,
                transfer_partition="encoder_swa",
            ).manager_config,
            block_size=32,
            enable_kv_transfer=True,
        )
        comp_grp = KVCacheGroup(
            kv_cache_specs={comp_name: comp_spec},
            manager_config=CircularBufferManager.layer_config(comp_spec).manager_config,
            block_size=8,
            enable_kv_transfer=True,
        )
        bc_grp = KVCacheGroup(
            kv_cache_specs={bc_name: bc_spec},
            manager_config=bc_cfg.manager_config,
            block_size=bc.block_size,
            enable_kv_transfer=True,
        )
        groups = [global_grp, swa_grp, comp_grp, bc_grp]

        backing = torch.zeros(num_blocks * block_stride, dtype=torch.uint8)
        main_view = torch.as_strided(
            backing,
            size=(num_blocks, 1, 64, 288),
            stride=(block_stride, 64 * 288, 288, 1),
            storage_offset=0,
        )
        idx_offset = main_spec.page_size_bytes
        idx_view = torch.as_strided(
            backing,
            size=(num_blocks, 1, 64, 132),
            stride=(block_stride, 64 * 132, 132, 1),
            storage_offset=idx_offset,
        )
        swa_view = torch.as_strided(
            backing,
            size=(num_blocks, 1, 32, 528),
            stride=(block_stride, 32 * 528, 528, 1),
            storage_offset=0,
        )
        comp_view = torch.as_strided(
            backing.view(torch.float32),
            size=(num_blocks, 1, 8, 513),
            stride=(block_stride // 4, 8 * 513, 513, 1),
            storage_offset=0,
        )
        shard_page = bc.block_size * bc.row_bytes
        bc_view = torch.as_strided(
            backing,
            size=(num_blocks, bc.local_shards, bc.block_size, bc.row_bytes),
            stride=(block_stride, shard_page, bc.row_bytes, 1),
            storage_offset=0,
        )
        caches = {
            main_name: main_view,
            idx_name: idx_view,
            swa_name: swa_view,
            comp_name: comp_view,
            bc_name: bc_view,
        }

        worker: Any = object.__new__(NixlPullConnectorWorker)
        worker.tp_rank = tp_rank
        worker.world_size = tp_size
        worker.transfer_tp_rank = tp_rank
        worker.transfer_tp_size = tp_size
        worker.block_size = 64
        worker.engine_id = engine_id
        worker.use_mla = True
        worker.model_config = SimpleNamespace(
            get_total_num_kv_heads=lambda: 1,
            get_total_num_hidden_layers=lambda: 40,
            dtype=torch.bfloat16,
        )
        worker.attn_backends = []
        worker._has_mamba = False
        worker._is_csa_linear = False
        worker._dcp_replicated_groups = set()
        worker.vllm_config = SimpleNamespace(
            uses_dsv41_encoder_only_handoff=True,
            speculative_config=None,
            cache_config=SimpleNamespace(enable_prefix_caching=True),
        )
        worker.backend_name = "FLASHINFER_MLA_SPARSE_DSV41"
        worker.num_blocks = num_blocks
        worker.nixl_memory_type = "VRAM"
        worker.nixl_backends = None
        worker.nixl_wrapper = _RecordingNixl()
        worker._has_agent = True
        worker._registered_descs = []
        worker._local_desc_lists = {}
        worker.dst_num_blocks = {}
        worker._remote_stages = {}
        worker._remote_physical_blocks_per_group = {}
        worker._remote_block_splits = {}
        worker._push_senders = defaultdict(dict)
        worker._remote_agents = defaultdict(dict)
        worker._engine_by_address = {}
        worker._handshake_lock = RLock()
        worker._failed_remote_engines = set()
        worker._disconnected_remote_engines = set()
        worker._invalid_remote_engines = set()
        worker._engine_clock_offset = {}
        worker._engine_last_active = {}
        worker.kv_caches_base_addr = defaultdict(dict)
        worker.source_ranks = {}
        worker.remote_group_ids = {}
        worker._layer_views = {}
        worker.kv_cache_layout = "BLHNC"
        worker.host_buffer_kv_cache_layout = "BLHNC"
        worker._physical_blocks_per_logical_kv_block = 1
        worker._logical_num_blocks = num_blocks
        worker.region_mem_types = []
        worker.region_group_ids = []
        worker._mixed_mem_types = False
        worker.region_num_blocks = []
        worker.block_len_per_layer = []
        worker.block_stride_per_layer = []
        worker.device_id = 0
        worker.use_host_buffer = False
        worker.host_xfer_buffers = {}
        worker.device_kv_caches = {}
        worker.pp_size = 1
        worker.pcp_size = 1
        worker.dcp_size = 1
        worker._is_hma_required = True
        worker._has_packed_cache = True
        worker.kv_buffer_device = "cuda"
        worker._layer_specs = {
            main_name: main_spec,
            idx_name: idx_spec,
            swa_name: swa_spec,
            comp_name: comp_spec,
            bc_name: bc_spec,
        }
        worker._group_spec_types = tuple(
            type(next(iter(g.kv_cache_specs.values()))) for g in groups
        )
        worker.kv_cache_config = KVCacheConfig(
            num_blocks=num_blocks,
            kv_cache_tensors=[
                KVCacheTensor(
                    size=backing.nbytes,
                    layers=[name],
                    layer_stride=block_stride,
                    block_stride=block_stride,
                )
                for name in caches
            ],
            kv_cache_groups=groups,
        )
        worker._compat_backend_name = lambda: worker.backend_name
        monkeypatch.setattr(bw, "compute_nixl_compatibility_hash", lambda *a, **k: "ok")
        worker.register_kv_caches(caches)

        meta = msgspec.msgpack.decode(
            worker.xfer_handshake_metadata.agent_metadata_bytes,
            type=NixlAgentMetadata,
        )
        return worker, meta, backing

    def _remote_descs(worker: Any) -> list[list[int]]:
        """The strided descs of the remote's blocks the last handshake prepared."""
        agent, descs = list(worker.nixl_wrapper.raw_dlists.values())[-1]
        assert agent == "remote-agent"
        return sorted(descs.reshape(-1, 5).tolist())

    def _region_bytes(worker: Any, name: str) -> tuple[int, int]:
        region = worker._region_by_layer[name]
        return worker.block_len_per_layer[region], worker.block_stride_per_layer[region]

    p4_worker, p4_meta, p4_backing = _build_worker(
        engine_id="p-tp4", tp_size=4, tp_rank=0
    )
    p8_worker, p8_meta, p8_backing = _build_worker(
        engine_id="p-tp8", tp_size=8, tp_rank=0
    )

    # Registration keeps the packed MLA, the compressor ring and the
    # boundary_cache apart, the latter with a page per local shard.
    regions = {p4_worker._region_by_layer[name] for name in (main_name, comp_name)}
    assert len(regions | {p4_worker._region_by_layer[bc_name]}) == 3
    assert _region_bytes(p4_worker, main_name) == (18_432, block_stride)
    assert _region_bytes(p4_worker, comp_name) == (16_416, block_stride)
    assert _region_bytes(p4_worker, bc_name) == (41_984, block_stride)
    assert _region_bytes(p8_worker, bc_name) == (20_992, block_stride)

    # Replicated pages move whole: the MLA and indexer pages of a block abut
    # and move as one desc.
    def _replicated_descs(base: int) -> list[list[int]]:
        return [
            [base, 18_432 + 8_704, 0, block_stride, num_blocks],
            [base, 32 * 528, 0, block_stride, num_blocks],
            [base, 16_416, 0, block_stride, num_blocks],
        ]

    # 1. All 8 D_TP=8 ranks handshake with P_TP=4 and get exact head-sliced descs
    p4_base = p4_backing.data_ptr()
    for d_rank in range(8):
        d_worker, _, _d_backing = _build_worker(
            engine_id=f"d-tp8-{d_rank}", tp_size=8, tp_rank=d_rank
        )
        assert _region_bytes(d_worker, bc_name) == (20_992, block_stride)

        p_rank = d_rank // 2
        agent_name = d_worker.add_remote_agent(
            deepcopy(p4_meta),
            remote_tp_rank=p_rank,
            remote_tp_size=4,
            remote_dcp_size=1,
        )
        d_worker._remote_agents["p-tp4"][(0, p_rank)] = agent_name
        assert set().union(*d_worker.source_ranks["p-tp4"]) == {p_rank}
        assert d_worker.transfer_topo.dcp_consumer_count(4, 1) == 2
        assert _remote_descs(d_worker) == sorted(
            [
                *_replicated_descs(p4_base),
                [p4_base + (d_rank % 2) * 20_992, 20_992, 0, block_stride, num_blocks],
            ]
        )

        # Cleanup releases the remote's stages and source ranks cleanly
        d_worker._cleanup_remote_engine("p-tp4", log_eviction=False)
        assert "p-tp4" not in d_worker._remote_stages
        assert "p-tp4" not in d_worker.source_ranks

    # 2. Homogeneous P_TP=8 -> D_TP=8 still works identically (offset 0)
    d8_worker, _, _ = _build_worker(engine_id="d-tp8-hom", tp_size=8, tp_rank=3)
    d8_worker.add_remote_agent(
        deepcopy(p8_meta), remote_tp_rank=3, remote_tp_size=8, remote_dcp_size=1
    )
    assert set().union(*d8_worker.source_ranks["p-tp8"]) == {3}
    assert d8_worker.transfer_topo.dcp_consumer_count(8, 1) == 1
    p8_base = p8_backing.data_ptr()
    assert _remote_descs(d8_worker) == sorted(
        [
            *_replicated_descs(p8_base),
            [p8_base, 20_992, 0, block_stride, num_blocks],
        ]
    )

    # 3. Divisible P_TP=8 -> D_TP=4 succeeds (D rank 0 pulls replicated MLA/comp
    # from P rank 0 and boundary_cache shards from P ranks 0 & 1).
    d4_worker, _, _ = _build_worker(engine_id="d-tp4", tp_size=4, tp_rank=0)
    d4_worker.add_remote_agent(
        deepcopy(p8_meta), remote_tp_rank=0, remote_tp_size=8, remote_dcp_size=1
    )
    d4_worker.add_remote_agent(
        deepcopy(p8_meta), remote_tp_rank=1, remote_tp_size=8, remote_dcp_size=1
    )
    assert d4_worker.source_ranks["p-tp8"][0] == (0,)
    assert d4_worker.source_ranks["p-tp8"][-1] == (0, 1)


# ---------------------------------------------------------------------------
# 5. Scheduler Rewind, Short Prompt H<=128, Fallback, requires_eager & Burst Chunking
# ---------------------------------------------------------------------------


class _FakeBoundaryConnector(SupportsHMA):
    """Controllable KV connector stub for Scheduler Phase 2B unit tests."""

    requires_kv_delivery = False
    supports_divergent_local_hybrid_hits = False

    def __init__(
        self,
        *,
        loaded_groups: tuple[int, ...],
        async_load: bool = True,
        delay_free_blocks: bool = False,
    ) -> None:
        self.loaded_groups = loaded_groups
        self.async_load = async_load
        self.delay_free_blocks = delay_free_blocks
        self.per_req_groups: dict[str, tuple[int, ...]] = {}
        self.per_req_matched: dict[str, int] = {}
        self.updated_alloc: list[tuple[str, int]] = []

    def get_num_new_matched_tokens(self, request: Request, num_computed_tokens: int):
        if request.request_id in self.per_req_matched:
            matched = self.per_req_matched[request.request_id]
        else:
            matched = request.num_prompt_tokens - num_computed_tokens
        return matched, self.async_load and matched > 0

    def get_loaded_kv_cache_group_ids(self, request: Request) -> tuple[int, ...]:
        return self.per_req_groups.get(request.request_id, self.loaded_groups)

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        self.updated_alloc.append((request.request_id, num_external_tokens))

    def build_connector_meta(self, scheduler_output):
        return None

    def update_connector_output(self, connector_output):
        pass

    def request_finished(self, request, block_ids):
        return self.delay_free_blocks, None

    def request_finished_all_groups(self, request, block_ids):
        return self.delay_free_blocks, None

    def register_finished_partial_tail(self, request, block_ids):
        return False

    def may_load_async(self, request: Request) -> bool:
        return self.async_load and request.request_id not in self.per_req_matched

    def is_lookup_pending(self, request: Request) -> bool:
        return False

    def has_pending_block_frees(self) -> bool:
        return False

    def has_pending_push_work(self) -> bool:
        return False

    def get_kv_connector_stats(self):
        return None

    def take_events(self):
        return []

    def get_external_cache_hit_sources(self, request, num_hits):
        return None

    def bind_kv_cache_manager(self, kv_cache_manager) -> None:
        self._kv_cache_manager = kv_cache_manager

    def on_new_request(self, request: Request) -> None:
        pass


def _make_dsv41_scheduler(
    *,
    connector: _FakeBoundaryConnector,
    long_prefill_token_threshold: int = 0,
    max_replay_tokens_per_step: int | None = None,
    replay_target_total_tokens: int | None = None,
    min_replay_tokens_per_step: int | None = None,
    max_num_inflight_kv_loads: int | None = None,
    max_num_seqs: int = 32,
    is_producer: bool = False,
    enable_chunked_prefill: bool = True,
    disable_chunked_mm_input: bool = False,
    encoder_cache_size: int = 0,
    max_num_batched_tokens: int | None = None,
) -> Scheduler:
    global_spec = MLAAttentionSpec(
        block_size=64, num_kv_heads=1, head_size=336, dtype=torch.uint8
    )
    swa_spec = AttentionSpec(
        block_size=32, num_kv_heads=2, head_size=132, dtype=torch.uint8
    )
    bc_spec = HiddenStateCacheSpec(
        block_size=8, num_kv_heads=1, head_size=5136, dtype=torch.uint8
    )
    kv_cfg = KVCacheConfig(
        num_blocks=2000,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroup(
                kv_cache_specs={"l20": global_spec},
                manager_config=FullAttentionManager.layer_config(
                    global_spec
                ).manager_config,
                block_size=64,
                enable_kv_transfer=True,
            ),
            KVCacheGroup(
                kv_cache_specs={"l0.swa": swa_spec},
                manager_config=SlidingWindowManager.layer_config(
                    swa_spec,
                    sliding_window=128,
                    extra_retained_tokens=1,
                    bounded_replay=True,
                    transfer_partition="encoder_swa",
                ).manager_config,
                block_size=32,
                enable_kv_transfer=True,
            ),
            KVCacheGroup(
                kv_cache_specs={"l20.swa": swa_spec},
                manager_config=SlidingWindowManager.layer_config(
                    swa_spec,
                    sliding_window=128,
                    extra_retained_tokens=1,
                    bounded_replay=True,
                    transfer_partition="decoder_swa",
                ).manager_config,
                block_size=32,
                enable_kv_transfer=False,
            ),
            KVCacheGroup(
                kv_cache_specs={"l20.bc": bc_spec},
                manager_config=SlidingWindowManager.layer_config(
                    bc_spec,
                    sliding_window=128,
                    extra_retained_tokens=1,
                    rebuilt_by_replay=True,
                    transfer_partition="encoder_boundary",
                ).manager_config,
                block_size=8,
                enable_kv_transfer=True,
            ),
        ],
    )
    resolved_batched_tokens = (
        max_num_batched_tokens
        if max_num_batched_tokens is not None
        else (8192 if not enable_chunked_prefill else 4096)
    )
    sched_cfg = SchedulerConfig(
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=resolved_batched_tokens,
        max_model_len=8192,
        is_encoder_decoder=False,
        enable_chunked_prefill=enable_chunked_prefill,
        disable_chunked_mm_input=disable_chunked_mm_input,
        long_prefill_token_threshold=long_prefill_token_threshold,
        max_num_inflight_kv_loads=max_num_inflight_kv_loads,
    )
    cache_cfg = CacheConfig(block_size=64, enable_prefix_caching=True)
    cache_cfg.num_gpu_blocks = 2000
    extra: dict[str, Any] = {}
    if max_replay_tokens_per_step is not None:
        extra["dsv41_max_replay_tokens_per_step"] = max_replay_tokens_per_step
    if replay_target_total_tokens is not None:
        extra["dsv41_replay_target_total_tokens"] = replay_target_total_tokens
    if min_replay_tokens_per_step is not None:
        extra["dsv41_min_replay_tokens_per_step"] = min_replay_tokens_per_step
    kv_transfer_cfg = KVTransferConfig(
        kv_connector="NixlConnector",
        kv_role="kv_producer" if is_producer else "kv_consumer",
        dsv41_encoder_only_prefill=True,
        kv_connector_extra_config=extra,
    )
    vllm_config = SimpleNamespace(
        scheduler_config=sched_cfg,
        cache_config=cache_cfg,
        lora_config=None,
        speculative_config=None,
        runner_speculative_config=None,
        kv_transfer_config=kv_transfer_cfg,
        ec_transfer_config=None,
        ec_manager_config=SimpleNamespace(
            get_encoder_cache_manager_obj=lambda *_a, **_kw: None
        ),
        aux_output_config=SimpleNamespace(
            enabled=False,
            aux_output_connector=None,
            enable_return_routed_experts=False,
        ),
        kv_events_config=None,
        ec_events_config=None,
        profiler_config=SimpleNamespace(profiler=None),
        watermark_config=None,
        is_mm_encoder_only=False,
        max_concurrent_batches=1,
        max_in_flight_tokens=resolved_batched_tokens,
        parallel_config=ParallelConfig(),
        observability_config=SimpleNamespace(
            collect_detailed_traces=None,
            enable_mfu_metrics=False,
            per_request_spec_decode_metrics="none",
            kv_cache_metrics=False,
            kv_cache_metrics_sample=0.01,
        ),
        structured_outputs_config=SimpleNamespace(enable_in_reasoning=False),
        model_config=SimpleNamespace(
            max_model_len=8192,
            skip_tokenizer_init=True,
            is_multimodal_model=False,
            supports_multimodal_inputs=False,
            is_encoder_decoder=False,
            is_mm_encoder_only=False,
            runner_type="generate",
            is_diffusion=False,
            uses_mrope=False,
            uses_xdrope_dim=0,
            is_diffusion_model=False,
            hf_config=SimpleNamespace(num_hidden_layers=40),
            hf_text_config=SimpleNamespace(num_hidden_layers=40),
            generation_config="vllm",
            max_logprobs=0,
            return_sampling_mask=False,
            multimodal_config=None,
        ),
        num_scheduled_spec_tokens=0,
        num_lookahead_tokens=0,
        num_prefill_lookahead_tokens=0,
        num_hash_lookahead_tokens=0,
        uses_dsv41_encoder_only_handoff=True,
        is_dsv41_encoder_only_prefill=is_producer,
    )
    # Bypass KVConnectorFactory by injecting our stub connector cleanly
    from vllm.distributed.kv_transfer.kv_connector import factory as kv_factory

    orig_create = kv_factory.KVConnectorFactory.create_connector
    kv_factory.KVConnectorFactory.create_connector = staticmethod(  # type: ignore[method-assign]
        lambda config, role, kv_cache_config=None: connector
    )
    try:
        scheduler = Scheduler(
            vllm_config=cast(VllmConfig, vllm_config),
            kv_cache_config=kv_cfg,
            structured_output_manager=StructuredOutputManager(
                cast(VllmConfig, vllm_config)
            ),
            block_size=64,
        )
    finally:
        kv_factory.KVConnectorFactory.create_connector = orig_create  # type: ignore[method-assign]
    if encoder_cache_size > 0:
        from vllm.v1.core.encoder_cache_manager import EncoderCacheManager

        scheduler.encoder_cache_manager = EncoderCacheManager(
            cache_size=encoder_cache_size
        )
        scheduler.max_num_encoder_input_tokens = encoder_cache_size
    return scheduler


def _make_req(req_id: str, prompt_len: int) -> Request:
    return Request(
        request_id=req_id,
        prompt_token_ids=[(i + hash(req_id)) % 1000 + 1 for i in range(prompt_len)],
        sampling_params=SamplingParams(max_tokens=16),
        pooling_params=None,
        block_hasher=None,
    )


@pytest.mark.parametrize("prompt_len", [50, 191, 512, 513])
def test_scheduler_exact_128_rewind_zero_rounding_waste_and_short_prompt(prompt_len):
    """Verifies exact `min(H, 128)` rewind (ZERO +63 block-rounding waste!),
    real block backing for L0..19 SWA, L20..39 SWA, and Boundary across all
    chunks, and safe `H <= 128` scheduling without infinite prefix-lookup loop."""
    conn = _FakeBoundaryConnector(loaded_groups=(0, 1, 3), async_load=True)
    sched = _make_dsv41_scheduler(connector=conn, long_prefill_token_threshold=32)
    assert sched.encoder_boundary_group_ids == (1, 3)

    req = _make_req(f"r_{prompt_len}", prompt_len)
    sched.add_request(req)

    # Step 1: kicks off async load for ALL `prompt_len` tokens (NO block rounding!)
    out1 = sched.schedule()
    assert out1.total_num_scheduled_tokens == 0
    assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert req.num_computed_tokens == prompt_len

    # Verify every allocated SWA & boundary block covering the rewind window is REAL
    expected_replay = min(prompt_len, 128)
    expected_start = prompt_len - expected_replay
    blocks = sched.kv_cache_manager.get_blocks(req.request_id).blocks
    for gid, bs in ((1, 32), (2, 32), (3, 8)):
        first_blk = expected_start // bs
        last_blk = (prompt_len - 1) // bs
        for bidx in range(first_blk, last_blk + 1):
            assert not blocks[gid][bidx].is_null, (
                f"H={prompt_len}, group={gid}, block={bidx} was prematurely null!"
            )

    # Async load finishes!
    sched.finished_recving_kv_req_ids.add(req.request_id)

    # Step 2: lone request schedules exact `expected_replay` tokens in 1 shot!
    out2 = sched.schedule()
    assert req.boundary_replay_end == prompt_len
    assert req.replay_start == expected_start
    assert out2.num_scheduled_tokens[req.request_id] == expected_replay
    assert len(out2.scheduled_new_reqs) == 1
    assert out2.scheduled_new_reqs[0].boundary_replay_end == prompt_len
    assert out2.scheduled_new_reqs[0].num_computed_tokens == expected_start
    # For H <= 128, `_holds_kv_blocks` MUST remain True even when rewound to 0
    assert sched._holds_kv_blocks(req) is True
    # Must NOT have re-triggered a duplicate external connector load:
    # step 1 allocated with `prompt_len` external tokens, step 2 with 0.
    assert conn.updated_alloc == [(req.request_id, prompt_len), (req.request_id, 0)]


def test_scheduler_load_failed_preemption_and_mooncake_only_clear_boundary_end():
    """`load_failed`, preemption, and pure Mooncake L2 hits (Global only) must
    set `boundary_replay_end = 0` so D cleanly falls back to full L0..39."""
    conn = _FakeBoundaryConnector(loaded_groups=(0, 1, 3), async_load=True)
    sched = _make_dsv41_scheduler(connector=conn)

    # Case A: load_failed -> boundary_replay_end == 0
    r_fail = _make_req("r_fail", 256)
    sched.add_request(r_fail)
    sched.schedule()
    sched.failed_recving_kv_req_ids.add(r_fail.request_id)
    sched.finished_recving_kv_req_ids.add(r_fail.request_id)
    r_fail.num_computed_tokens = 128
    sched._update_waiting_for_remote_kv(r_fail)
    assert r_fail.boundary_replay_end == 0

    # Case B: Pure Mooncake L2 hit (Global only) -> boundary_replay_end == 0
    r_mc = _make_req("r_mc", 256)
    conn.per_req_groups[r_mc.request_id] = (0,)
    sched.add_request(r_mc)
    sched.schedule()
    sched.finished_recving_kv_req_ids.add(r_mc.request_id)
    sched._update_waiting_for_remote_kv(r_mc)
    assert r_mc.boundary_replay_end == 0
    assert r_mc.replay_start == 128

    # Case C: Preemption resets boundary_replay_end and replay_start to 0
    r_pre = _make_req("r_pre", 256)
    sched.add_request(r_pre)
    sched.schedule()
    sched.finished_recving_kv_req_ids.add(r_pre.request_id)
    sched.schedule()
    assert r_pre.boundary_replay_end == 256
    sched.running.remove(r_pre)
    sched._preempt_request(r_pre, timestamp=0.0)
    assert r_pre.boundary_replay_end == 0
    assert r_pre.replay_start == 0


def test_scheduler_burst_chunked_replay_isolates_corunning_decodes():
    """Under co-running decodes + 4 simultaneous arriving P->D replay requests,
    `dsv41_max_replay_tokens_per_step=32` prevents multi-arrival pileups
    (<= 32 replay tokens/step) while keeping ALL decodes scheduled and
    continuing async KV loads without stalling."""
    conn = _FakeBoundaryConnector(loaded_groups=(0, 1, 3), async_load=True)
    sched = _make_dsv41_scheduler(
        connector=conn,
        max_replay_tokens_per_step=32,
        max_num_inflight_kv_loads=8,
    )

    # Seed 4 active decoding requests in RUNNING (bypass async load for them)
    decode_ids = []
    for i in range(4):
        d_req = _make_req(f"dec_{i}", 16)
        conn.per_req_matched[d_req.request_id] = 0
        sched.add_request(d_req)
        decode_ids.append(d_req.request_id)
    for _ in range(len(decode_ids)):
        sched.schedule()
        for r in sched.running:
            r.append_output_token_ids(1)
            r.num_in_flight_tokens = 0
        if len(sched.running) == len(decode_ids):
            break
    assert {r.request_id for r in sched.running} == set(decode_ids)
    assert all(not r.is_prefill_chunk for r in sched.running)

    # Arrive 4 P->D replay requests simultaneously (H=512 -> 128 replay tokens each)
    replay_reqs = [_make_req(f"rep_{i}", 512) for i in range(4)]
    for r in replay_reqs:
        sched.add_request(r)

    # Step starts all 4 async loads alongside the 4 running decodes
    out_load = sched.schedule()
    assert all(out_load.num_scheduled_tokens[rid] == 1 for rid in decode_ids)
    assert all(r.status == RequestStatus.WAITING_FOR_REMOTE_KVS for r in replay_reqs)
    for r in sched.running:
        r.append_output_token_ids(1)
        r.num_in_flight_tokens = 0

    # All 4 async loads finish simultaneously (burst arrival!)
    for r in replay_reqs:
        sched.finished_recving_kv_req_ids.add(r.request_id)

    # Enqueue a 5th request needing async KV load to verify loads aren't stalled!
    r5 = _make_req("rep_async_5", 512)
    sched.add_request(r5)

    # Run 8 decode + chunked-replay steps:
    # Every step MUST run all 4 decodes AND at most 32 total replay tokens,
    # while still making full forward progress (8 * 32 = 256 replay tokens).
    total_replay_toks = 0
    for step in range(8):
        out = sched.schedule()
        for rid in decode_ids:
            assert out.num_scheduled_tokens[rid] == 1
        active_replay_toks = sum(
            toks
            for rid, toks in out.num_scheduled_tokens.items()
            if rid.startswith("rep_") and toks > 1
        )
        assert active_replay_toks <= 32, (
            f"Step {step} piled up {active_replay_toks} replay tokens!"
        )
        total_replay_toks += active_replay_toks
        if step == 0:
            # 5th request MUST have started its async load despite replay cap!
            assert r5.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        for r in sched.running:
            if not r.is_prefill_chunk:
                r.append_output_token_ids(1)
            r.num_in_flight_tokens = 0
    assert total_replay_toks == 8 * 32


def test_requires_eager_fix_and_boundary_subgraph_capture_sizes():
    """Verifies Finding 1A (`requires_eager` never fires spuriously for
    `replay_start > 0` when `long_prefill_token_threshold == 0`) and Finding 3
    (tight PIECEWISE capture sizes <= 128 for PCIe IPC knee)."""
    ms = DeepseekV41ModelState.__new__(DeepseekV41ModelState)
    ms.vllm_config = SimpleNamespace(is_dsv41_encoder_only_prefill=False)
    ms._boundary_cache = SimpleNamespace(window_size=128)
    ms._boundary_replay_end_np = np.zeros(16, dtype=np.int32)
    ms._replay_start_np = np.zeros(16, dtype=np.int32)
    ms._skip_tail_min_remaining = 256
    ms._piecewise_prefill = True
    ms.decoder_replay_layers = SimpleNamespace(
        window=128, graph_uses_replay_batch=lambda n: n >= 768
    )

    idx = np.array([0], dtype=np.int32)
    # 1. Pure decode -> False (stays on FULL CUDA graph!)
    assert (
        ms.requires_eager(
            np.array([2048]), np.array([2048]), np.array([False]), 1, idx_mapping=idx
        )
        is False
    )
    # 2. P->D non-boundary replay (`replay_start > 0`, `boundary_end == 0`):
    #    Phase 1 bug returned True here when num_tokens=183 < 768; now False!
    ms._replay_start_np[0] = 1865
    assert (
        ms.requires_eager(
            np.array([2048]), np.array([1865]), np.array([True]), 183, idx_mapping=idx
        )
        is False
    )
    # 3. Genuine local chunked prefill (`replay_start == 0`, `num_computed > 0`):
    #    still returns True when chunk reads before skipped tail!
    ms._replay_start_np[0] = 0
    assert (
        ms.requires_eager(
            np.array([2048]), np.array([512]), np.array([True]), 256, idx_mapping=idx
        )
        is True
    )
    # 4. Boundary-cached P->D replay (`boundary_end == 2048`):
    #    returns True for outer runner so `_forward_with_boundary_skip` dispatches
    #    inner `BoundarySubgraphCudaGraphManager` PIECEWISE graphs!
    ms._boundary_replay_end_np[0] = 2048
    assert (
        ms.requires_eager(
            np.array([2048]), np.array([1920]), np.array([True]), 128, idx_mapping=idx
        )
        is True
    )

    # Capture sizes include dense 64..384 buckets (eliminating 11.1% gaps) + max bound
    sizes = boundary_subgraph_capture_sizes(640, window=128)
    for required in (
        1,
        16,
        32,
        64,
        96,
        128,
        144,
        160,
        176,
        192,
        208,
        240,
        256,
        288,
        320,
        352,
        384,
        512,
        640,
    ):
        assert required in sizes
    assert sizes == sorted(set(sizes))


def test_boundary_subgraph_cudagraph_manager_padding_fills_and_dispatch():
    """Verifies `BoundarySubgraphCudaGraphManager.run()` pads trailing rows with
    per-input fill values (`DEAD_ID` for Engram hashes, `False` for mask, `0`
    for tensors) and slices outputs back to exact `num_rows`."""
    from vllm.forward_context import BatchDescriptor, override_forward_context
    from vllm.models.deepseek_v41.common.engram import DEAD_ID
    from vllm.models.deepseek_v41.nvidia.boundary_skip_cudagraph import (
        BoundarySubgraphCudaGraphManager,
    )

    seen: list[tuple[torch.Tensor, ...]] = []

    def fake_runner(*args: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        seen.append(tuple(a.clone() for a in args))
        n = args[0].shape[0]
        return (
            torch.arange(n, dtype=torch.bfloat16).unsqueeze(1).expand(n, 4).clone(),
            torch.arange(n, dtype=torch.float32).unsqueeze(1).expand(n, 2).clone(),
        )

    mgr = BoundarySubgraphCudaGraphManager.__new__(BoundarySubgraphCudaGraphManager)
    mgr.label = "test-encoder"
    mgr.max_num_tokens = 16
    mgr._fill_values = (0, 0, DEAD_ID, False)
    mgr.input_buffers = [
        torch.full((16,), 0, dtype=torch.int32),
        torch.full((16,), 0, dtype=torch.int64),
        torch.full((16, 2, 4), DEAD_ID, dtype=torch.int32),
        torch.full((16,), False, dtype=torch.bool),
    ]
    mgr.breakable_cg_runner = fake_runner  # type: ignore[assignment]

    # Seed buffers with non-fill values first to verify run() actively refills tail!
    for buf in mgr.input_buffers:
        buf.fill_(1 if buf.dtype != torch.bool else True)

    ids = torch.tensor([11, 22, 33], dtype=torch.int32)
    pos = torch.tensor([5, 6, 7], dtype=torch.int64)
    eh = torch.full((3, 2, 4), 99, dtype=torch.int32)
    em = torch.tensor([True, True, False], dtype=torch.bool)

    fc = ForwardContext(
        no_compile_layers={},
        attn_metadata=None,
        slot_mapping={},
        batch_descriptor=BatchDescriptor(num_tokens=8),
    )
    with override_forward_context(fc):
        out0, out1 = mgr.run((ids, pos, eh, em))

    assert out0.shape == (3, 4)
    assert out1.shape == (3, 2)
    assert len(seen) == 1
    p_ids, p_pos, p_eh, p_em = seen[0]
    assert p_ids.shape == (8,)
    assert torch.equal(p_ids[:3], ids)
    assert torch.all(p_ids[3:] == 0)
    assert torch.equal(p_pos[:3], pos)
    assert torch.all(p_pos[3:] == 0)
    assert torch.equal(p_eh[:3], eh)
    assert torch.all(p_eh[3:] == DEAD_ID)
    assert torch.equal(p_em[:3], em)
    assert torch.all(~p_em[3:])


def test_boundary_subgraph_persistent_is_padding_and_wrapper_forwarding():
    """Regression test for real-silicon fixes:
    1. `BoundarySubgraphCudaGraphManager.set_padding_mask` reuses one static
       buffer (`data_ptr` invariant across capture and runtime replay).
    2. `DeepseekV4BoundaryCacheMetadataBuilder` is concrete (`__init__` wired).
    3. `DeepseekV4BoundaryCache.store` keeps null block 0 zeroed when all or
       some slots are padded/null.
    4. Both `DeepseekV41LLMForCausalLM` and `DeepseekV41ForCausalLM` expose all
       Phase 2B boundary-skip properties and subgraph hooks.
    """
    from vllm.models.deepseek_v41.boundary_cache import (
        DeepseekV4BoundaryCacheMetadataBuilder,
    )
    from vllm.models.deepseek_v41.nvidia.boundary_skip_cudagraph import (
        BoundarySubgraphCudaGraphManager,
    )
    from vllm.models.deepseek_v41.nvidia.model import DeepseekV41LLMForCausalLM
    from vllm.models.deepseek_v41.nvidia.vl_model import DeepseekV41ForCausalLM

    # 1. Persistent `is_padding` buffer pointer stability
    mgr = BoundarySubgraphCudaGraphManager.__new__(BoundarySubgraphCudaGraphManager)
    mgr.max_num_tokens = 32
    mgr.is_padding = torch.ones(32, dtype=torch.bool)
    cap_mask = mgr.set_padding_mask(0, 16)
    assert cap_mask.shape == (16,)
    assert cap_mask.data_ptr() == mgr.is_padding.data_ptr()
    assert bool(cap_mask.all())

    run_mask = mgr.set_padding_mask(11, 16)
    assert run_mask.data_ptr() == cap_mask.data_ptr()
    assert bool((~run_mask[:11]).all())
    assert bool(run_mask[11:].all())

    # 2. Concrete metadata builder instantiation
    bc = DeepseekV4BoundaryCache(
        hidden_size=32,
        hc_mult=4,
        window_size=128,
        model_dtype=torch.bfloat16,
        prefix="model.layers.20.boundary_cache",
        tp_size=1,
        tp_rank=0,
        register_context=False,
    )
    layer_cfg = bc.get_kv_cache_config(cast(Any, SimpleNamespace()))
    builder = DeepseekV4BoundaryCacheMetadataBuilder(
        kv_cache_spec=layer_cfg.spec,
        layer_names=[bc.prefix],
        vllm_config=cast(Any, SimpleNamespace()),
        device=torch.device("cpu"),
    )
    meta = builder.build(
        0,
        cast(
            Any, SimpleNamespace(slot_mapping=torch.tensor([8, 9], dtype=torch.int64))
        ),
    )
    assert torch.equal(meta.slot_mapping, torch.tensor([8, 9], dtype=torch.int64))

    # 3. Branch-free store keeps null block 0 all-zeros on pad/null slots
    bc.bind_kv_cache(
        torch.zeros(
            (8, bc.local_shards, bc.block_size, bc.row_bytes), dtype=torch.uint8
        )
    )
    res = torch.ones((3, 4, 32), dtype=torch.bfloat16)
    pm = torch.ones((3, 4), dtype=torch.float32)
    bc.store(res, pm, torch.tensor([-1, 0, bc.block_size - 1], dtype=torch.int64))
    assert int(bc.kv_cache[0].sum().item()) == 0

    # 4. Top-level wrappers forward every Phase 2B attribute/hook
    required_attrs = (
        "boundary_cache",
        "encoder_prefix_metadata_prefixes",
        "decoder_boundary_metadata_prefixes",
        "use_sequence_parallel",
        "engram_hash",
        "set_boundary_skip_batch",
        "_run_boundary_encoder_subgraph",
        "_run_boundary_decoder_subgraph",
    )
    for wrapper_cls in (DeepseekV41LLMForCausalLM, DeepseekV41ForCausalLM):
        for attr in required_attrs:
            assert hasattr(wrapper_cls, attr), f"{wrapper_cls.__name__} missing {attr}"


def test_boundary_skip_adaptive_verification_device_qsl_and_pad_spec_exclusion(
    monkeypatch,
):
    """Regression test for mixed boundary-skip + `enable_adaptive_verification`:
    1. `full_q_start_gpu` (`full_swa_query_start_loc` & `full_attn_metadata`
       `query_start_loc_gpu`) must come from device `input_batch.query_start_loc`
       (uneven reallocated lengths), NOT host `query_start_loc_np` (even split).
    2. `max_query_len` for both `L0..19` and `L20..39` subgraphs must reflect
       the uncompacted upper bound (`num_scheduled_tokens` / `max_query_len`).
    3. A `pad_spec_decode` 1-token boundary-tail prefill (`num_draft_tokens > 0`)
       must NEVER be classified as `is_boundary_req`, even if host draft
       compaction shrinks its CPU length to 1.
    """
    import vllm.models.deepseek_v41.nvidia.model_state as ms_mod
    from vllm.config.compilation import CUDAGraphMode
    from vllm.models.deepseek_v41.nvidia.model_state import DeepseekV41ModelState

    captured_calls: list[dict[str, Any]] = []
    recorded_batch: list[Any] = []

    def fake_build_attn_metadata(**kwargs):
        captured_calls.append(kwargs)
        return {"stub": kwargs}

    def fake_create_forward_context(attn_metadata, *args, **kwargs):
        return SimpleNamespace(attn_metadata=attn_metadata, kwargs=kwargs)

    monkeypatch.setattr(ms_mod, "build_attn_metadata", fake_build_attn_metadata)
    monkeypatch.setattr(ms_mod, "create_forward_context", fake_create_forward_context)
    monkeypatch.setattr(ms_mod, "build_slot_mappings_by_layer", lambda sm, cfg: {})

    state = DeepseekV41ModelState.__new__(DeepseekV41ModelState)
    state.device = torch.device("cpu")
    state._boundary_cache = object()
    state._boundary_group_id = 0
    state._boundary_replay_end_np = np.array([0, 0, 128, 128], dtype=np.int32)
    state.vllm_config = cast(
        Any, SimpleNamespace(parallel_config=SimpleNamespace(data_parallel_size=1))
    )
    state.boundary_encoder_cudagraphs = []
    state.boundary_decoder_cudagraphs = []
    state._encoder_prefix_attn_groups = [[]]
    state._boundary_decoder_attn_groups = [[]]
    state._encoder_prefix_metadata_prefixes = set()
    state._decoder_boundary_metadata_prefixes = set()
    state.mm_prefix_ranges = None
    state.model = cast(
        Any,
        SimpleNamespace(
            set_boundary_skip_batch=lambda batch, ubatch_idx=0: recorded_batch.append(
                batch
            )
        ),
    )

    # 4 requests:
    #   req 0, 1: real verification decodes (upper bound 6 each, host compacted [3, 2])
    #   req 2: pad_spec_decode 1-token boundary-tail prefill (start_pos=127, b_end=128,
    #          num_drafts=5, host compacted to 1 token so start_pos+q_len == 128)
    #   req 3: true boundary-replay chunk (32 tokens, 0 drafts, start_pos=64, b_end=128)
    # Host even split over reqs 0..2: [3, 2, 1] (sum=6);
    # device reallocation over reqs 0..2: [1, 4, 1] (sum=6); req 3 = 32 -> total 38.
    q_start_np = np.array([0, 3, 5, 6, 38], dtype=np.int32)
    q_start_gpu = torch.tensor([0, 1, 5, 6, 38], dtype=torch.int32)
    input_batch = cast(
        Any,
        SimpleNamespace(
            num_reqs=4,
            num_tokens=38,
            req_ids=["r0", "r1", "r2", "r3"],
            is_prefilling_np=np.array([False, False, True, True], dtype=bool),
            idx_mapping_np=np.array([0, 1, 2, 3], dtype=np.intp),
            query_start_loc_np=q_start_np,
            query_start_loc=q_start_gpu,
            num_computed_prefill_tokens_np=np.array(
                [100, 100, 127, 64], dtype=np.int32
            ),
            num_draft_tokens_per_req=np.array([5, 5, 5, 0], dtype=np.int32),
            num_scheduled_tokens=np.array([6, 6, 6, 32], dtype=np.int32),
            max_query_len=32,
            positions=torch.arange(38, dtype=torch.int64),
            seq_lens=torch.tensor([101, 104, 128, 96], dtype=torch.int32),
            seq_lens_cpu_upper_bound=torch.tensor(
                [106, 106, 133, 96], dtype=torch.int32
            ),
            prompt_lens=None,
        ),
    )
    block_tables = (torch.zeros((4, 8), dtype=torch.int32),)
    slot_mappings = torch.arange(38, dtype=torch.int64).unsqueeze(0)
    kv_cache_config = cast(Any, SimpleNamespace(kv_cache_groups=[]))

    handled = state._prepare_boundary_skip_batch(
        input_batch,
        CUDAGraphMode.NONE,
        block_tables,
        slot_mappings,
        attn_groups=[],
        kv_cache_config=kv_cache_config,
        replay_start=None,
    )
    assert handled is not None
    assert len(recorded_batch) == 1
    skip_batch = recorded_batch[0]
    assert handled is skip_batch

    # req 2 (pad_spec_decode, 5 drafts) MUST remain in full_req_indices, NOT boundary!
    assert skip_batch.full_req_indices is not None
    assert skip_batch.full_req_indices.tolist() == [0, 1, 2]
    assert skip_batch.boundary_rows.tolist() == list(range(6, 38))
    # full_q_start_gpu must reflect device reallocation [0,1,5,6], not CPU [0,3,5,6].
    assert skip_batch.full_swa_query_start_loc is not None
    assert skip_batch.full_swa_query_start_loc.tolist() == [0, 1, 5, 6]
    assert len(captured_calls) == 1
    full_call = captured_calls[0]
    assert full_call["query_start_loc_gpu"].tolist() == [0, 1, 5, 6]
    assert full_call["query_start_loc_cpu"].tolist() == [0, 3, 5, 6]
    assert full_call["max_query_len"] == 6

    # Interleaved [decode, boundary, decode] under adaptive verification:
    # CPU even split = [4, 32, 4] (qsl [0, 4, 36, 40]);
    # GPU reallocation = [6, 32, 2] (qsl [0, 6, 38, 40]).
    # Both `full_rows` and `boundary_rows` must follow GPU boundaries!
    captured_calls.clear()
    recorded_batch.clear()
    state._boundary_replay_end_np = np.array([0, 128, 0], dtype=np.int32)
    interleaved_batch = cast(
        Any,
        SimpleNamespace(
            num_reqs=3,
            num_tokens=40,
            req_ids=["d0", "b1", "d2"],
            is_prefilling_np=np.array([False, True, False], dtype=bool),
            idx_mapping_np=np.array([0, 1, 2], dtype=np.intp),
            query_start_loc_np=np.array([0, 4, 36, 40], dtype=np.int32),
            query_start_loc=torch.tensor([0, 6, 38, 40], dtype=torch.int32),
            num_computed_prefill_tokens_np=np.array([200, 64, 200], dtype=np.int32),
            num_draft_tokens_per_req=np.array([5, 0, 5], dtype=np.int32),
            num_scheduled_tokens=np.array([6, 32, 6], dtype=np.int32),
            max_query_len=32,
            positions=torch.arange(40, dtype=torch.int64),
            seq_lens=torch.tensor([206, 96, 202], dtype=torch.int32),
            seq_lens_cpu_upper_bound=torch.tensor([206, 96, 206], dtype=torch.int32),
            prompt_lens=None,
        ),
    )
    handled2 = state._prepare_boundary_skip_batch(
        interleaved_batch,
        CUDAGraphMode.NONE,
        (torch.zeros((3, 8), dtype=torch.int32),),
        torch.arange(40, dtype=torch.int64).unsqueeze(0),
        attn_groups=[],
        kv_cache_config=kv_cache_config,
        replay_start=None,
    )
    assert handled2 is not None
    sb2 = recorded_batch[0]
    assert handled2 is sb2
    assert sb2.full_req_indices is not None
    assert sb2.full_rows is not None
    assert sb2.full_swa_query_start_loc is not None
    assert sb2.full_req_indices.tolist() == [0, 2]
    assert sb2.full_rows.tolist() == [0, 1, 2, 3, 4, 5, 38, 39]
    assert sb2.boundary_rows.tolist() == list(range(6, 38))
    assert sb2.boundary_slots.tolist() == list(range(6, 38))
    assert sb2.full_swa_query_start_loc.tolist() == [0, 6, 8]
    assert captured_calls[0]["query_start_loc_gpu"].tolist() == [0, 6, 8]


def test_boundary_subgraph_cudagraph_static_buffer_address_stability(monkeypatch):
    """Regression test for PIECEWISE CUDA graph static metadata pointers:
    `_prepare_boundary_subgraph_capture`, `_prepare_boundary_skip_batch`
    (`encoder_cg`), and `_prepare_boundary_decoder_graph` (`decoder_cg`) must
    share identical `data_ptr()` for `slot_mappings` (each KV group row),
    `query_start_loc`, `positions`, and `is_padding`, with `PAD_SLOT_ID` in
    padded slots and terminal offset repeated across trailing `query_start_loc`
    capture slots so extra request programs in `_fused_save_compress_norm_kernel`
    exit cleanly with `start >= end`.
    """
    import vllm.models.deepseek_v41.nvidia.model_state as ms_mod
    from vllm.config.compilation import CUDAGraphMode
    from vllm.models.deepseek_v41.nvidia.boundary_skip_cudagraph import (
        BoundarySubgraphCudaGraphManager,
    )
    from vllm.models.deepseek_v41.nvidia.model_state import DeepseekV41ModelState
    from vllm.v1.attention.backends.utils import PAD_SLOT_ID
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

    def _make_stub_cg(max_reqs: int, max_tokens: int, pad_to: int):
        cg = BoundarySubgraphCudaGraphManager.__new__(BoundarySubgraphCudaGraphManager)
        cg.device = torch.device("cpu")
        cg.max_num_reqs = max_reqs
        cg.max_num_tokens = max_tokens
        cg.is_padding = torch.ones(max_tokens, dtype=torch.bool)
        cg.query_start_loc = torch.zeros(max_reqs + 1, dtype=torch.int32)
        cg.positions = torch.zeros(max_tokens, dtype=torch.int64)
        cg.slot_mappings = None
        cg.dispatch = lambda nr, nt, *a, **k: BatchExecutionDescriptor(  # type: ignore[method-assign]
            cg_mode=CUDAGraphMode.PIECEWISE,
            num_tokens=pad_to,
            num_reqs=nr,
        )
        cg.run = lambda inputs, desc=None: tuple(inputs)  # type: ignore[method-assign]
        return cg

    enc_cg = _make_stub_cg(max_reqs=16, max_tokens=64, pad_to=12)
    dec_cg = _make_stub_cg(max_reqs=16, max_tokens=64, pad_to=48)

    # Simulate capture at padded sizes (12 encoder, 48 decoder) with 3 KV groups.
    cap_enc_sm = enc_cg.set_slot_mappings(
        torch.full((3, 12), PAD_SLOT_ID, dtype=torch.int64), 12
    )
    cap_enc_qsl = enc_cg.set_query_start_loc(torch.arange(13, dtype=torch.int32), 12)
    cap_enc_pos = enc_cg.set_positions(torch.zeros(12, dtype=torch.int64), 12)
    cap_enc_pad = enc_cg.set_padding_mask(0, 12)

    cap_dec_sm = dec_cg.set_slot_mappings(
        torch.full((3, 48), PAD_SLOT_ID, dtype=torch.int64), 48
    )
    cap_dec_qsl = dec_cg.set_query_start_loc(torch.arange(17, dtype=torch.int32), 48)
    cap_dec_pos = dec_cg.set_positions(torch.zeros(48, dtype=torch.int64), 48)
    cap_dec_pad = dec_cg.set_padding_mask(0, 48)

    captured_calls: list[dict[str, Any]] = []
    recorded_fcs: list[dict[str, Any]] = []

    def fake_build_attn_metadata(**kwargs):
        captured_calls.append(kwargs)
        return {"stub": kwargs}

    def fake_create_forward_context(attn_metadata, *args, **kwargs):
        recorded_fcs.append(kwargs)
        return SimpleNamespace(attn_metadata=attn_metadata, kwargs=kwargs)

    monkeypatch.setattr(ms_mod, "build_attn_metadata", fake_build_attn_metadata)
    monkeypatch.setattr(ms_mod, "create_forward_context", fake_create_forward_context)
    monkeypatch.setattr(ms_mod, "build_slot_mappings_by_layer", lambda sm, cfg: {})

    state = DeepseekV41ModelState.__new__(DeepseekV41ModelState)
    state.device = torch.device("cpu")
    state.max_num_reqs = 16
    state._boundary_cache = object()
    state._boundary_group_id = 2
    state._boundary_replay_end_np = np.array([0, 128, 0], dtype=np.int32)
    state.vllm_config = cast(
        Any, SimpleNamespace(parallel_config=SimpleNamespace(data_parallel_size=1))
    )
    state.boundary_encoder_cudagraphs = [enc_cg]
    state.boundary_decoder_cudagraphs = [dec_cg]
    state._encoder_prefix_attn_groups = [[]]
    state._boundary_decoder_attn_groups = [[]]
    state._encoder_prefix_metadata_prefixes = set()
    state._decoder_boundary_metadata_prefixes = set()
    state.mm_prefix_ranges = None
    state.model = cast(
        Any, SimpleNamespace(set_boundary_skip_batch=lambda batch, ubatch_idx=0: None)
    )

    # Interleaved [decode(6), boundary(32), decode(2)] = 40 total tokens;
    # encoder runs 8 real tokens padded to 12; decoder runs 40 real tokens padded to 48.
    batch = cast(
        Any,
        SimpleNamespace(
            num_reqs=3,
            num_tokens=40,
            req_ids=["d0", "b1", "d2"],
            is_prefilling_np=np.array([False, True, False], dtype=bool),
            idx_mapping_np=np.array([0, 1, 2], dtype=np.intp),
            query_start_loc_np=np.array([0, 4, 36, 40], dtype=np.int32),
            query_start_loc=torch.tensor([0, 6, 38, 40], dtype=torch.int32),
            num_computed_prefill_tokens_np=np.array([200, 64, 200], dtype=np.int32),
            num_draft_tokens_per_req=np.array([5, 0, 5], dtype=np.int32),
            num_scheduled_tokens=np.array([6, 32, 6], dtype=np.int32),
            max_query_len=32,
            positions=torch.arange(100, 140, dtype=torch.int64),
            seq_lens=torch.tensor([206, 96, 202], dtype=torch.int32),
            seq_lens_cpu_upper_bound=torch.tensor([206, 96, 206], dtype=torch.int32),
            prompt_lens=None,
        ),
    )
    slot_mappings = torch.stack(
        [
            torch.arange(1000, 1040, dtype=torch.int64),
            torch.arange(2000, 2040, dtype=torch.int64),
            torch.arange(3000, 3040, dtype=torch.int64),
        ]
    )
    kv_cache_config = cast(Any, SimpleNamespace(kv_cache_groups=[]))

    handled = state._prepare_boundary_skip_batch(
        batch,
        CUDAGraphMode.NONE,
        (torch.zeros((3, 8), dtype=torch.int32),),
        slot_mappings,
        attn_groups=[],
        kv_cache_config=kv_cache_config,
        replay_start=None,
    )
    assert handled is not None
    assert len(captured_calls) == 2  # [decoder_cg, encoder_cg]
    dec_call, enc_call = captured_calls

    # 1. Exact capture-time pointer preservation for BOTH subgraphs (every KV group!)
    for g in range(3):
        assert dec_call["slot_mappings"][g].data_ptr() == cap_dec_sm[g].data_ptr()
        assert enc_call["slot_mappings"][g].data_ptr() == cap_enc_sm[g].data_ptr()
    assert dec_call["query_start_loc_gpu"].data_ptr() == cap_dec_qsl.data_ptr()
    assert enc_call["query_start_loc_gpu"].data_ptr() == cap_enc_qsl.data_ptr()
    assert dec_call["positions"].data_ptr() == cap_dec_pos.data_ptr()
    assert enc_call["positions"].data_ptr() == cap_enc_pos.data_ptr()
    assert recorded_fcs[0]["is_padding"].data_ptr() == cap_dec_pad.data_ptr()
    assert recorded_fcs[1]["is_padding"].data_ptr() == cap_enc_pad.data_ptr()

    # 2. Exact padding contents: PAD_SLOT_ID on tail slots, 0 on tail positions,
    #    terminal offset repeated across trailing capture query_start_loc slots.
    assert (enc_call["slot_mappings"][:, 8:12] == PAD_SLOT_ID).all()
    assert enc_call["slot_mappings"][0, :8].tolist() == [
        1000,
        1001,
        1002,
        1003,
        1004,
        1005,
        1038,
        1039,
    ]
    assert (enc_call["positions"][8:12] == 0).all()
    assert enc_cg.query_start_loc[:13].tolist() == [0, 6, 8] + [8] * 10
    assert (dec_call["slot_mappings"][:, 40:48] == PAD_SLOT_ID).all()
    assert (dec_call["positions"][40:48] == 0).all()
    assert dec_cg.query_start_loc[:17].tolist() == [0, 6, 38, 40] + [40] * 13


def test_prepare_attn_skips_outer_40l_build_on_boundary_skip_and_falls_back(
    monkeypatch,
):
    """Verifies `DeepseekV41ModelState.prepare_attn` reordering (#279):
    1. When `_prepare_boundary_skip_batch` returns a batch with
       `decoder_forward_context is not None`, outer 40-layer `_build_attn_metadata`
       is SKIPPED completely (0 calls) and `decoder_forward_context.attn_metadata`
       is returned.
    2. When `decoder_forward_context is None` (e.g. eager fallback), outer
       `_build_attn_metadata` runs once and token-parallel/replay paths are still
       skipped.
    3. On non-boundary steps, outer `_build_attn_metadata` runs normally.
    4. Draft-only `attn_groups` (`_is_target_attn_groups == False`) bypass
       boundary-skip without clobbering target's boundary-skip batch, and
       `DraftModelSpeculator._build_drafter_attn_metadata` rebuilds draft
       metadata when target metadata omits draft layers.
    """
    from vllm.config.compilation import CUDAGraphMode
    from vllm.models.deepseek_v41.boundary_cache import BoundarySkipBatch
    from vllm.models.deepseek_v41.nvidia.model_state import DeepseekV41ModelState
    from vllm.v1.worker.gpu.spec_decode.mtp.speculator import MTPSpeculator

    outer_calls: list[Any] = []
    set_skip_calls: list[Any] = []
    tp_calls: list[bool] = []
    replay_batch_calls: list[Any] = []

    state = DeepseekV41ModelState.__new__(DeepseekV41ModelState)
    state.device = torch.device("cpu")
    state.pcp_size = 1
    state._replay = (0, torch.empty(0, dtype=torch.int64))
    state._boundary_cache = cast(Any, SimpleNamespace(prefix="l20.bc", window_size=128))
    state._boundary_group_id = 0
    state._encoder_prefix_metadata_prefixes = {"l0.swa"}
    state._decoder_boundary_metadata_prefixes = {"l20.swa"}
    state.decoder_replay_layers = cast(
        Any,
        SimpleNamespace(
            set_replay_batch=lambda batch, ubatch_idx=0: replay_batch_calls.append(
                batch
            ),
            get_replay_batch=lambda ubatch_idx=0: None,
        ),
    )
    state._replay_attn_groups = ([], [])
    state.token_parallel_prefixes = {"l0.swa"}
    state._token_parallel_step = True
    state.vllm_config = cast(Any, SimpleNamespace(is_dsv41_encoder_only_prefill=False))
    state.model = cast(
        Any,
        SimpleNamespace(
            set_boundary_skip_batch=lambda batch, ubatch_idx=0: set_skip_calls.append(
                batch
            ),
            set_token_parallel_step=lambda flag: tp_calls.append(flag),
        ),
    )
    state._replay_start_np = np.zeros(8, dtype=np.int32)
    state._boundary_replay_end_np = np.zeros(8, dtype=np.int32)
    state._upload_replay_start = lambda vals, n, u=0: torch.zeros(  # type: ignore[method-assign]
        n, dtype=torch.int32
    )
    state._upload_boundary_replay_end = lambda vals, n, u=0: torch.zeros(  # type: ignore[method-assign]
        n, dtype=torch.int32
    )
    state._shards_rows = lambda *a, **k: False  # type: ignore[method-assign]
    state._prepare_replay_batch = lambda *a, **k: None  # type: ignore[method-assign]

    def fake_outer_build(*args, **kwargs):
        outer_calls.append((args, kwargs))
        return {"l0.swa": "outer_l0", "l20.swa": "outer_l20"}

    state._build_attn_metadata = fake_outer_build  # type: ignore[method-assign]

    dummy_batch = cast(
        Any,
        SimpleNamespace(
            num_reqs=2,
            num_tokens=40,
            num_tokens_after_padding=40,
            is_prefilling_np=np.array([False, True], dtype=bool),
            idx_mapping_np=np.array([0, 1], dtype=np.intp),
        ),
    )
    target_groups: list[list[Any]] = [
        [
            SimpleNamespace(layer_names=["l0.swa"]),
            SimpleNamespace(layer_names=["l20.swa"]),
        ]
    ]
    kv_cfg = cast(Any, SimpleNamespace(kv_cache_groups=[]))
    bt = (torch.zeros((2, 4), dtype=torch.int32),)
    sm = torch.zeros((1, 40), dtype=torch.int64)

    # 1. Fast path: decoder_forward_context is not None -> 0 outer 40L builds!
    dec_meta = {"l20.swa": "dec_cg_meta"}
    fast_batch = BoundarySkipBatch(
        boundary_rows=torch.arange(8, 40),
        boundary_slots=torch.arange(8, 40),
        decoder_forward_context=cast(Any, SimpleNamespace(attn_metadata=dec_meta)),
    )
    state._prepare_boundary_skip_batch = lambda *a, **k: fast_batch  # type: ignore[method-assign]
    out = state.prepare_attn(
        dummy_batch, CUDAGraphMode.NONE, bt, sm, target_groups, kv_cfg
    )
    assert out is dec_meta
    assert len(outer_calls) == 0
    assert tp_calls == [False]
    assert replay_batch_calls == [None]

    # 2. Fallback: decoder_forward_context is None -> outer 40L build runs once.
    outer_calls.clear()
    fallback_batch = BoundarySkipBatch(
        boundary_rows=torch.arange(8, 40),
        boundary_slots=torch.arange(8, 40),
        decoder_forward_context=None,
    )
    state._prepare_boundary_skip_batch = lambda *a, **k: fallback_batch  # type: ignore[method-assign]
    out_fb = state.prepare_attn(
        dummy_batch, CUDAGraphMode.NONE, bt, sm, target_groups, kv_cfg
    )
    assert out_fb == {"l0.swa": "outer_l0", "l20.swa": "outer_l20"}
    assert len(outer_calls) == 1

    # 3. Non-boundary step: _prepare_boundary_skip_batch returns None -> outer runs.
    outer_calls.clear()
    state._prepare_boundary_skip_batch = lambda *a, **k: None  # type: ignore[method-assign]
    out_normal = state.prepare_attn(
        dummy_batch, CUDAGraphMode.NONE, bt, sm, target_groups, kv_cfg
    )
    assert out_normal == {"l0.swa": "outer_l0", "l20.swa": "outer_l20"}
    assert len(outer_calls) == 1

    # 4. Draft-only attn_groups bypasses boundary-skip & preserves target skip state.
    outer_calls.clear()
    set_skip_calls.clear()
    called_boundary: list[bool] = []

    def _unexpected_boundary(*_a, **_k):
        called_boundary.append(True)
        return fast_batch

    state._prepare_boundary_skip_batch = _unexpected_boundary  # type: ignore[method-assign]
    draft_groups: list[list[Any]] = [
        [SimpleNamespace(layer_names=["mtp.layers.0.attn"])]
    ]
    out_draft = state.prepare_attn(
        dummy_batch, CUDAGraphMode.NONE, bt, sm, draft_groups, kv_cfg
    )
    assert out_draft == {"l0.swa": "outer_l0", "l20.swa": "outer_l20"}
    assert len(outer_calls) == 1
    assert called_boundary == []
    assert set_skip_calls == []

    # 5. DraftModelSpeculator._build_drafter_attn_metadata rebuilds when draft
    #    layer key is absent from target attn_metadata (boundary-skip fast path).
    spec = MTPSpeculator.__new__(MTPSpeculator)
    spec.can_reuse_target_attn_metadata = True
    spec.draft_attn_layer_names = {"mtp.layers.0.attn"}
    spec.attn_groups = draft_groups
    spec.kv_cache_config = kv_cfg
    spec.block_tables = cast(
        Any,
        SimpleNamespace(
            input_block_tables=(torch.zeros((4, 4), dtype=torch.int32),),
            slot_mappings=torch.zeros((1, 40), dtype=torch.int64),
        ),
    )
    spec_rebuild_calls: list[Any] = []

    def _fake_draft_prepare_attn(*args, **_kwargs):
        spec_rebuild_calls.append(args)
        return {"mtp.layers.0.attn": "rebuilt_draft"}

    spec.model_state = cast(Any, SimpleNamespace(prepare_attn=_fake_draft_prepare_attn))
    draft_batch = cast(
        Any, SimpleNamespace(num_reqs_after_padding=2, num_tokens_after_padding=40)
    )
    # Reuses directly when draft key is present.
    reused, _ = spec._build_drafter_attn_metadata(
        draft_batch, {"mtp.layers.0.attn": "target_draft"}, {}
    )
    assert reused == {"mtp.layers.0.attn": "target_draft"}
    assert len(spec_rebuild_calls) == 0
    # Rebuilds when target returned L20..39-only boundary-skip metadata.
    rebuilt, _ = spec._build_drafter_attn_metadata(draft_batch, dec_meta, {})
    assert rebuilt == {"mtp.layers.0.attn": "rebuilt_draft"}
    assert len(spec_rebuild_calls) == 1


def test_inner_cudagraph_capture_sizes_single_source_of_truth():
    """`DeepseekV41ModelState.inner_cudagraph_capture_sizes()` aggregates exact
    capture sizes from inner graph managers without duplicating magic tables."""
    state = DeepseekV41ModelState.__new__(DeepseekV41ModelState)
    state.replay_cudagraphs = []
    state.boundary_encoder_cudagraphs = [
        cast(
            Any,
            SimpleNamespace(
                capture_sizes=(16, 64, 128),
                compilation_config=SimpleNamespace(
                    cudagraph_capture_sizes=[16, 64, 128]
                ),
            ),
        )
    ]
    state.boundary_decoder_cudagraphs = [
        cast(
            Any,
            SimpleNamespace(
                capture_sizes=(64, 128, 160, 192, 256, 384),
                compilation_config=SimpleNamespace(
                    cudagraph_capture_sizes=[64, 128, 160, 192, 256, 384]
                ),
            ),
        )
    ]
    assert state.inner_cudagraph_capture_sizes() == (16, 64, 128, 160, 192, 256, 384)


def test_scheduler_adaptive_replay_budget_sweet_spot_and_floor():
    """Verifies adaptive replay token budget (#279):
    - Idle (`N_dec == 0`): replay is uncapped (full 128-token boundary replay).
    - Mid-C (`N_dec == 48` with `target=160, max=128, min=64`): caps replay at
      `160 - 48 = 112` so mixed step stays at `48 + 112 == 160` rows.
    - High-C (`N_dec == 128` with `target=160, max=128, min=64`): enforces
      `min_floor=64` so replay never starves (`128 + 64 == 192`).
    """

    def _run_scenario(num_decodes: int) -> tuple[int, int, list[dict[str, int]]]:
        conn = _FakeBoundaryConnector(loaded_groups=(0, 1, 3), async_load=True)
        sched = _make_dsv41_scheduler(
            connector=conn,
            max_replay_tokens_per_step=128,
            replay_target_total_tokens=160,
            min_replay_tokens_per_step=64,
            max_num_inflight_kv_loads=8,
            max_num_seqs=256,
        )
        # Seed `num_decodes` running decode requests (1 token each per step).
        for i in range(num_decodes):
            d_req = _make_req(f"dec_{i}", 16)
            conn.per_req_matched[d_req.request_id] = 0
            sched.add_request(d_req)
        if num_decodes > 0:
            sched.schedule()
            for r in sched.running:
                r.append_output_token_ids(1)
                r.num_in_flight_tokens = 0
            assert len(sched.running) == num_decodes
            assert all(not r.is_prefill_chunk for r in sched.running)

        # Two arriving 128-token boundary-replay requests (total demand 256).
        r0 = _make_req("rep_0", 512)
        r1 = _make_req("rep_1", 512)
        sched.add_request(r0)
        sched.add_request(r1)
        sched.schedule()
        for r in sched.running:
            if not r.is_prefill_chunk:
                r.append_output_token_ids(1)
            r.num_in_flight_tokens = 0
        sched.finished_recving_kv_req_ids.update({r0.request_id, r1.request_id})

        step_rep_toks: list[int] = []
        step_by_req: list[dict[str, int]] = []
        for _ in range(2):
            out = sched.schedule()
            dec_toks = sum(
                toks
                for rid, toks in out.num_scheduled_tokens.items()
                if rid.startswith("dec_")
            )
            rep_toks = sum(
                toks
                for rid, toks in out.num_scheduled_tokens.items()
                if rid.startswith("rep_") and toks > 1
            )
            assert dec_toks == num_decodes
            step_rep_toks.append(rep_toks)
            step_by_req.append(dict(out.num_scheduled_tokens))
            for r in sched.running:
                if not r.is_prefill_chunk:
                    r.append_output_token_ids(1)
                r.num_in_flight_tokens = 0
        return step_rep_toks[0], step_rep_toks[1], step_by_req

    # Idle: uncapped (both 128-token replay requests run in full on step 1 = 256).
    assert _run_scenario(0)[0] == 256
    # Low C (N_dec=16): min(128, max(64, 160 - 16)) = 128 (step 1: rep_0=128;
    # step 2: rep_0 is now decoding so N_dec=17 -> budget still 128 -> rep_1=128).
    assert _run_scenario(16)[:2] == (128, 128)
    # Mid C (N_dec=48): min(128, max(64, 160 - 48)) = 112 per step -> step 1 runs
    # 112 of rep_0; step 2 runs remaining 16 of running rep_0 + 96 of waiting rep_1.
    s1, s2, by_req = _run_scenario(48)
    assert (s1, s2) == (112, 112)
    assert by_req[1]["rep_0"] == 16
    assert by_req[1]["rep_1"] == 96
    # High C (N_dec=128): min(128, max(64, 160 - 128)) = 64 (min_floor, no starvation).
    assert _run_scenario(128)[:2] == (64, 64)


def _make_full_boundary_cg_vllm_config(
    *,
    max_num_seqs: int = 16,
    max_num_batched_tokens: int = 128,
    decode_req_sizes: list[int] | None = None,
    varlen_token_sizes: list[int] | None = None,
    rswa_window: int | None = None,
) -> Any:
    """Minimal `VllmConfig` stub sufficient to construct a real
    `BoundarySubgraphCudaGraphManager` in `FULL_AND_PIECEWISE` mode on CPU."""
    from vllm.config.compilation import CompilationConfig, CUDAGraphMode

    comp = CompilationConfig(cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE)
    comp.decode_cudagraph_capture_request_sizes = decode_req_sizes
    comp.use_breakable_cudagraph = True
    cfg = SimpleNamespace(
        compilation_config=comp,
        scheduler_config=SimpleNamespace(
            max_num_seqs=max_num_seqs,
            max_num_batched_tokens=max_num_batched_tokens,
        ),
        model_config=SimpleNamespace(
            max_model_len=4096,
            rswa_window=rswa_window,
            use_mla=True,
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            data_parallel_size=1,
            data_parallel_rank=0,
        ),
        lora_config=None,
    )
    if varlen_token_sizes is not None:
        cfg.get_varlen_decode_cudagraph_token_sizes = lambda _q: list(
            varlen_token_sizes
        )
    return cfg


def test_boundary_encoder_full_cudagraph_mode_buckets_replay_and_isolation(monkeypatch):
    """Verifies unified `BoundarySubgraphCudaGraphManager` in
    `FULL_AND_PIECEWISE` mode:
    1. Compact `boundary_decode_request_sizes` caps request buckets cleanly and
       honors explicit empty `decode_cudagraph_capture_request_sizes=[]`.
    2. Dispatches uniform FULL, varlen FULL (adaptive/mixed draft), PIECEWISE
       (prefill), and NONE (out of range) descriptors cleanly.
    3. `run(inputs, desc=full_desc)` pads static `input_buffers`, replays the
       captured FULL graph, slices static `full_output_buffers`, and preserves
       all static buffer `data_ptr()` invariants across repeated replays.
    4. `release_graphs()` clears only this manager's graphs without touching a
       sibling `BreakableCUDAGraphWrapper`.
    """
    from vllm.config.compilation import CUDAGraphMode
    from vllm.models.deepseek_v41.common.engram import DEAD_ID
    from vllm.models.deepseek_v41.nvidia.boundary_skip_cudagraph import (
        BoundarySubgraphCudaGraphManager,
        boundary_decode_request_sizes,
    )
    from vllm.platforms import current_platform
    from vllm.v1.worker.gpu import cudagraph_utils as cg_utils

    monkeypatch.setattr(current_platform, "get_global_graph_pool", lambda: "stub-pool")
    monkeypatch.setattr(
        cg_utils,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )

    # 1. `boundary_decode_request_sizes` preserves configured D-side request
    #    buckets (capped by max_num_seqs / max(capture_sizes)), honors explicit
    #    empty list, and falls back to capture_sizes only when unset.
    tuned_22 = [
        1,
        2,
        4,
        8,
        12,
        15,
        19,
        22,
        25,
        28,
        31,
        35,
        39,
        44,
        49,
        54,
        59,
        64,
        70,
        78,
        86,
        96,
    ]
    cfg_tuned = _make_full_boundary_cg_vllm_config(
        max_num_seqs=96,
        max_num_batched_tokens=768,
        decode_req_sizes=[*tuned_22, 128],
    )
    enc_sizes = boundary_subgraph_capture_sizes(768, window=128)
    assert boundary_decode_request_sizes(cfg_tuned, enc_sizes) == tuned_22

    cfg_none = _make_full_boundary_cg_vllm_config(
        max_num_seqs=64,
        max_num_batched_tokens=768,
        decode_req_sizes=None,
    )
    assert boundary_decode_request_sizes(cfg_none, enc_sizes) == [
        1,
        2,
        4,
        8,
        12,
        16,
        24,
        32,
        48,
        64,
    ]

    cfg_empty = _make_full_boundary_cg_vllm_config(
        max_num_seqs=16, max_num_batched_tokens=64, decode_req_sizes=[]
    )
    assert boundary_decode_request_sizes(cfg_empty, [1, 2, 4, 8]) == []

    class _WeakOwner:
        pass

    owner = _WeakOwner()
    mgr_downgraded = BoundarySubgraphCudaGraphManager(
        cfg_empty,
        torch.device("cpu"),
        owner,
        lambda ids, pos: (ids.float(), pos.float()),
        [1, 2, 4, 8],
        [((), torch.int32, 0), ((), torch.int64, 0)],
        cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
        label="test-downgrade",
    )
    assert mgr_downgraded.cudagraph_mode == CUDAGraphMode.PIECEWISE
    assert CUDAGraphMode.FULL not in mgr_downgraded._capture_descs

    # 2. FULL_AND_PIECEWISE dispatch across uniform, varlen, prefill, OOR
    cfg = _make_full_boundary_cg_vllm_config(
        max_num_seqs=16,
        max_num_batched_tokens=96,
        decode_req_sizes=[1, 2, 4, 8],
        varlen_token_sizes=[1, 2, 4, 8, 16, 32, 48],
    )
    replayed_descs: list[Any] = []

    def toy_run(
        ids: torch.Tensor,
        pos: torch.Tensor,
        eh: torch.Tensor,
        em: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out0 = (
            (ids.to(torch.float32) + pos.to(torch.float32)).unsqueeze(1).expand(-1, 4)
        )
        out1 = em.to(torch.float32).unsqueeze(1).expand(-1, 2) + (
            eh[:, 0, 0] == DEAD_ID
        ).to(torch.float32).unsqueeze(1)
        return out0.contiguous(), out1.contiguous()

    mgr = BoundarySubgraphCudaGraphManager(
        cfg,
        torch.device("cpu"),
        owner,
        toy_run,
        [1, 2, 4, 8, 16, 32, 48],
        [
            ((), torch.int32, 0),
            ((), torch.int64, 0),
            ((2, 4), torch.int32, DEAD_ID),
            ((), torch.bool, False),
        ],
        cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
        decode_query_lens={6: 8},
        varlen_decode=True,
        label="test-full-enc",
    )
    mgr._graphs_captured = True

    # Uniform pure-decode (3 reqs x 6 = 18 toks) -> FULL uniform (4 reqs, 24 toks)
    d_uniform = mgr.dispatch(3, 18, 6, 0, max_query_len=6)
    assert d_uniform.cg_mode == CUDAGraphMode.FULL
    assert d_uniform.num_reqs == 4
    assert d_uniform.num_tokens == 24
    assert d_uniform.uniform_token_count == 6

    # Non-uniform / adaptive pure-decode (4 reqs, 15 toks, max_q=6) -> FULL varlen (16)
    d_varlen = mgr.dispatch(4, 15, None, 0, max_query_len=6)
    assert d_varlen.cg_mode == CUDAGraphMode.FULL
    assert d_varlen.num_tokens == 16
    assert d_varlen.num_reqs == 16
    assert d_varlen.uniform_token_count is None
    assert d_varlen.max_query_len == 6

    # Prefill mixed batch (uniform=None, max_query_len=None) -> PIECEWISE (16)
    d_pw = mgr.dispatch(4, 15, None, 0, max_query_len=None)
    assert d_pw.cg_mode == CUDAGraphMode.PIECEWISE
    assert d_pw.num_tokens == 16
    assert d_pw.num_reqs is None

    # Out-of-range size (> 48) -> NONE (eager fallback)
    d_oor = mgr.dispatch(10, 60, 6, 0, max_query_len=6)
    assert d_oor.cg_mode == CUDAGraphMode.NONE
    # `capture_sizes` reports union of PIECEWISE + FULL uniform/varlen token counts
    for expected_tok in (6, 12, 24, 48):
        assert expected_tok in mgr.capture_sizes

    # 3. FULL replay path: static input/output buffers, fill padding, pointer stability
    def fake_run_fullgraph(desc: Any) -> None:
        replayed_descs.append(desc)
        inputs = [buf[: desc.num_tokens] for buf in mgr.input_buffers]
        mgr._store_full_outputs(desc.num_tokens, toy_run(*inputs))

    mgr.run_fullgraph = fake_run_fullgraph  # type: ignore[method-assign]
    # Pre-warm static output buffers (as first warmup pass does outside capture)
    mgr._store_full_outputs(
        d_varlen.num_tokens,
        toy_run(*(buf[: d_varlen.num_tokens] for buf in mgr.input_buffers)),
    )
    assert mgr.full_output_buffers is not None
    out_ptrs_before = [b.data_ptr() for b in mgr.full_output_buffers]
    in_ptrs_before = [b.data_ptr() for b in mgr.input_buffers]

    for step in range(2):
        # Dirty buffers first to ensure padding rows are actively refilled
        for buf in mgr.input_buffers:
            buf.fill_(7 if buf.dtype != torch.bool else True)
        ids = torch.tensor([10 + step, 20 + step, 30 + step], dtype=torch.int32)
        pos = torch.tensor([1, 2, 3], dtype=torch.int64)
        eh = torch.full((3, 2, 4), 5, dtype=torch.int32)
        em = torch.tensor([True, False, True], dtype=torch.bool)
        o0, o1 = mgr.run((ids, pos, eh, em), desc=d_varlen)
        assert o0.shape == (3, 4)
        assert o1.shape == (3, 2)
        assert o0.data_ptr() == out_ptrs_before[0]
        assert o1.data_ptr() == out_ptrs_before[1]
        assert [b.data_ptr() for b in mgr.input_buffers] == in_ptrs_before
        assert torch.equal(o0[:, 0], (ids + pos).float())
        assert torch.all(mgr.input_buffers[0][3:16] == 0)
        assert torch.all(mgr.input_buffers[2][3:16] == DEAD_ID)
        assert torch.all(~mgr.input_buffers[3][3:16])
    assert replayed_descs == [d_varlen, d_varlen]

    # 4. release_graphs() is isolated to this manager (does not clear siblings)
    sibling = BoundarySubgraphCudaGraphManager(
        cfg,
        torch.device("cpu"),
        owner,
        toy_run,
        [1, 2, 4],
        [((), torch.int32, 0)],
        cudagraph_mode=CUDAGraphMode.PIECEWISE,
        label="test-sibling",
    )
    assert sibling.breakable_cg_runner is not None
    assert mgr.breakable_cg_runner is not None
    sibling.breakable_cg_runner.entries["keep"] = cast(Any, object())
    mgr.breakable_cg_runner.entries["drop"] = cast(Any, object())
    mgr.graphs[d_varlen] = cast(Any, object())

    mgr.release_graphs()
    assert mgr.graphs == {}
    assert mgr.full_output_buffers is None
    assert mgr.breakable_cg_runner.entries == {}
    assert "keep" in sibling.breakable_cg_runner.entries

    # 5. `_teardown_profiling_state` calls `release_inner_cudagraphs()` on
    #    DeepseekV41ModelState and tolerates stub model states without it.
    monkeypatch.setattr(cg_utils.torch.accelerator, "synchronize", lambda: None)
    monkeypatch.setattr(cg_utils.torch.accelerator, "empty_cache", lambda: None)
    ms_state = DeepseekV41ModelState.__new__(DeepseekV41ModelState)
    ms_state.boundary_encoder_cudagraphs = [mgr]
    ms_state.boundary_decoder_cudagraphs = [sibling]
    ms_state._encoder_prefix_attn_groups = [[]]
    ms_state._boundary_decoder_attn_groups = [[]]
    mgr.graphs[d_varlen] = cast(Any, object())
    fake_runner: Any = SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context={}),
        model_state=ms_state,
        cache_config=SimpleNamespace(num_gpu_blocks=1),
        kv_caches=[],
        attn_groups=[],
        kv_cache_config=SimpleNamespace(),
        cudagraph_manager=object(),
        lora_config=None,
        maybe_remove_all_loras=lambda _: None,
    )
    ms_state.supports_mm_inputs = False
    cg_utils._teardown_profiling_state(fake_runner)
    assert mgr.graphs == {}
    assert sibling.breakable_cg_runner.entries == {}
    assert ms_state._encoder_prefix_attn_groups is None
    assert ms_state._boundary_decoder_attn_groups is None
    # Stub without release_inner_cudagraphs must still succeed cleanly
    fake_runner.model_state = SimpleNamespace(supports_mm_inputs=False)
    cg_utils._teardown_profiling_state(fake_runner)


def test_boundary_encoder_full_cudagraph_dispatch_static_buffers_and_fallbacks(
    monkeypatch,
):
    """End-to-end CPU regression test for `0rz/vllm#281`:
    1. `_prepare_boundary_subgraph_capture` with `CUDAGraphMode.FULL` calls
       `build_attn_metadata(..., for_cudagraph_capture=True)` and binds every
       attention metadata tensor (`block_tables`, `slot_mappings`,
       `query_start_loc_gpu`, `seq_lens`, `positions`, `replay_start`,
       `rswa_prefix_lens`, `is_padding`) to `encoder_cg`'s static buffers.
    2. Pure-decode mixed step dispatches FULL `encoder_cg` and copies ALL
       metadata into those exact static buffers (`data_ptr()` invariant across
       capture and repeated replays), while keeping `full_swa_query_start_loc`
       sliced to exact `full_num_reqs + 1` for Engram.
    3. Mixed step with a prefilling `full_row` cleanly falls back to PIECEWISE.
    4. Adaptive-verification pure-decode uneven GPU lengths dispatch varlen
       FULL `encoder_cg` with device `query_start_loc_gpu`.
    5. Out-of-range pure-decode batch falls back safely (`PIECEWISE` when
       exceeding decode req cap, `NONE` when exceeding max capture size).
    6. Toy numerical parity: Case 2 mixed step running through FULL
       `encoder_run_graph` matches eager 4-layer baseline.
    """
    import vllm.models.deepseek_v41.nvidia.model_state as ms_mod
    import vllm.v1.worker.gpu.model_states.default as default_ms_mod
    from vllm.config.compilation import CUDAGraphMode
    from vllm.models.deepseek_v41.nvidia.boundary_skip_cudagraph import (
        BoundarySubgraphCudaGraphManager,
    )
    from vllm.models.deepseek_v41.nvidia.model_state import DeepseekV41ModelState
    from vllm.platforms import current_platform
    from vllm.v1.worker.gpu import cudagraph_utils as cg_utils
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
    from vllm.v1.worker.gpu.input_batch import InputBuffers

    monkeypatch.setattr(current_platform, "get_global_graph_pool", lambda: "stub-pool")
    monkeypatch.setattr(
        cg_utils,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )

    captured_calls: list[dict[str, Any]] = []
    recorded_fcs: list[dict[str, Any]] = []
    recorded_batches: list[Any] = []

    def fake_build_attn_metadata(**kwargs):
        captured_calls.append(kwargs)
        return {"stub": kwargs}

    def fake_create_forward_context(attn_metadata, *args, **kwargs):
        recorded_fcs.append(kwargs)
        return SimpleNamespace(attn_metadata=attn_metadata, **kwargs)

    monkeypatch.setattr(ms_mod, "build_attn_metadata", fake_build_attn_metadata)
    monkeypatch.setattr(default_ms_mod, "build_attn_metadata", fake_build_attn_metadata)
    monkeypatch.setattr(ms_mod, "create_forward_context", fake_create_forward_context)
    monkeypatch.setattr(ms_mod, "build_slot_mappings_by_layer", lambda sm, cfg: {})

    # Real `BoundarySubgraphCudaGraphManager` in FULL_AND_PIECEWISE mode:
    # decode req sizes [1, 2, 4, 8] (q=1), PIECEWISE sizes [1, 2, 4, 8, 12, 16].
    vllm_cfg = _make_full_boundary_cg_vllm_config(
        max_num_seqs=16,
        max_num_batched_tokens=64,
        decode_req_sizes=[1, 2, 4, 8],
        rswa_window=128,
    )
    vllm_cfg.is_dsv41_encoder_only_prefill = False
    enc_cg = BoundarySubgraphCudaGraphManager(
        vllm_cfg,
        torch.device("cpu"),
        SimpleNamespace(),
        lambda *args: tuple(args),
        [1, 2, 4, 8, 12, 16],
        [((), torch.int32, 0), ((), torch.int64, 0)],
        cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
        decode_query_lens={1: 8},
        label="test-full-encoder",
    )
    enc_cg._graphs_captured = True

    state = DeepseekV41ModelState.__new__(DeepseekV41ModelState)
    state.device = torch.device("cpu")
    state.max_num_reqs = 16
    state.vllm_config = vllm_cfg
    state.model_config = vllm_cfg.model_config
    state._boundary_cache = object()
    state._boundary_group_id = 1
    state._boundary_replay_end_np = np.zeros(16, dtype=np.int32)
    state._replay_start = [torch.zeros(16, dtype=torch.int32)]
    state.boundary_encoder_cudagraphs = [enc_cg]
    state.boundary_decoder_cudagraphs = []
    state._encoder_prefix_attn_groups = [[]]
    state._boundary_decoder_attn_groups = [[]]
    state._encoder_prefix_metadata_prefixes = set()
    state._decoder_boundary_metadata_prefixes = set()
    state.mm_prefix_ranges = None
    state.model = cast(
        Any,
        SimpleNamespace(
            set_boundary_skip_batch=lambda batch, ubatch_idx=0: recorded_batches.append(
                batch
            )
        ),
    )

    kv_cache_config = cast(Any, SimpleNamespace(kv_cache_groups=[]))
    input_buffers = InputBuffers(
        max_num_reqs=16, max_num_tokens=64, device=torch.device("cpu")
    )
    dummy_bt_backing = (
        torch.zeros((16, 8), dtype=torch.int32),
        torch.zeros((16, 16), dtype=torch.int32),
    )
    dummy_sm_backing = torch.full((2, 64), PAD_SLOT_ID, dtype=torch.int64)
    fake_block_tables = cast(
        Any,
        SimpleNamespace(
            get_dummy_block_tables=lambda nr: tuple(t[:nr] for t in dummy_bt_backing),
            get_dummy_slot_mappings=lambda nt: dummy_sm_backing[:, :nt],
        ),
    )

    # --- 1. Capture preparation with `for_capture=True` on FULL descriptor ---
    full_cap_desc = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.FULL,
        num_tokens=4,
        num_reqs=4,
        uniform_token_count=1,
    )
    cap_fc = state._prepare_boundary_subgraph_capture(
        full_cap_desc,
        0,
        enc_cg,
        input_buffers,
        fake_block_tables,
        state._encoder_prefix_attn_groups,
        kv_cache_config,
    )
    assert cap_fc.cudagraph_runtime_mode == CUDAGraphMode.FULL
    assert len(captured_calls) == 1
    cap_call = captured_calls[0]
    assert cap_call["for_cudagraph_capture"] is True
    assert cap_call["num_reqs"] == 4
    assert cap_call["num_tokens"] == 4
    assert cap_call["max_query_len"] == 1
    assert cap_call["max_seq_len"] == 4096
    cap_bt_ptrs = [t.data_ptr() for t in cap_call["block_tables"]]
    cap_sm_ptrs = [cap_call["slot_mappings"][g].data_ptr() for g in range(2)]
    cap_qsl_ptr = cap_call["query_start_loc_gpu"].data_ptr()
    cap_seq_ptr = cap_call["seq_lens"].data_ptr()
    cap_pos_ptr = cap_call["positions"].data_ptr()
    cap_rep_ptr = cap_call["model_specific_attn_metadata"].replay_start.data_ptr()
    cap_prompt_ptr = cap_call["rswa_prefix_lens"].data_ptr()
    cap_pad_ptr = recorded_fcs[0]["is_padding"].data_ptr()

    # --- 2. Pure-decode mixed steps (2 repeated replays) -> FULL + pointer parity ---
    state._boundary_replay_end_np[:4] = np.array([0, 128, 0, 0], dtype=np.int32)
    for replay_idx in range(2):
        captured_calls.clear()
        recorded_fcs.clear()
        recorded_batches.clear()
        # Interleaved: [dec0(1), boundary1(16), dec2(1), dec3(1)] -> 3 pure decodes!
        qsl_np = np.array([0, 1, 17, 18, 19], dtype=np.int32)
        batch = cast(
            Any,
            SimpleNamespace(
                num_reqs=4,
                num_tokens=19,
                req_ids=["d0", "b1", "d2", "d3"],
                is_prefilling_np=np.array([False, True, False, False], dtype=bool),
                idx_mapping_np=np.array([0, 1, 2, 3], dtype=np.intp),
                query_start_loc_np=qsl_np,
                query_start_loc=torch.from_numpy(qsl_np.copy()),
                num_computed_prefill_tokens_np=np.array(
                    [200, 112, 300, 400], dtype=np.int32
                ),
                num_draft_tokens_per_req=None,
                num_scheduled_tokens=np.array([1, 16, 1, 1], dtype=np.int32),
                max_query_len=None,
                positions=torch.arange(
                    50 + replay_idx * 10, 69 + replay_idx * 10, dtype=torch.int64
                ),
                seq_lens=torch.tensor(
                    [201 + replay_idx, 128, 301 + replay_idx, 401 + replay_idx],
                    dtype=torch.int32,
                ),
                seq_lens_cpu_upper_bound=torch.tensor(
                    [201 + replay_idx, 128, 301 + replay_idx, 401 + replay_idx],
                    dtype=torch.int32,
                ),
                prompt_lens=torch.tensor([100, 128, 150, 200], dtype=torch.int32),
            ),
        )
        bt = (
            torch.arange(1, 33, dtype=torch.int32).view(4, 8) + replay_idx * 100,
            torch.arange(1, 65, dtype=torch.int32).view(4, 16) + replay_idx * 100,
        )
        sm = torch.stack(
            [
                torch.arange(1000, 1019, dtype=torch.int64) + replay_idx * 50,
                torch.arange(2000, 2019, dtype=torch.int64) + replay_idx * 50,
            ]
        )
        replay_start = torch.tensor([0, 112, 0, 0], dtype=torch.int32)

        handled = state._prepare_boundary_skip_batch(
            batch,
            CUDAGraphMode.NONE,
            bt,
            sm,
            attn_groups=[],
            kv_cache_config=kv_cache_config,
            replay_start=replay_start,
        )
        assert handled is not None
        assert len(captured_calls) == 1
        call = captured_calls[0]
        sb = recorded_batches[0]

        # Dispatched FULL mode padded to bucket (num_reqs=4, num_tokens=4)
        assert sb.full_forward_context.cudagraph_runtime_mode == CUDAGraphMode.FULL
        assert sb.encoder_run_graph is not None
        assert call["num_reqs"] == 4
        assert call["num_tokens"] == 4
        assert call["max_query_len"] == 1

        # Exact capture-time `data_ptr()` stability for EVERY tensor!
        assert [t.data_ptr() for t in call["block_tables"]] == cap_bt_ptrs
        assert [call["slot_mappings"][g].data_ptr() for g in range(2)] == cap_sm_ptrs
        assert call["query_start_loc_gpu"].data_ptr() == cap_qsl_ptr
        assert call["seq_lens"].data_ptr() == cap_seq_ptr
        assert call["positions"].data_ptr() == cap_pos_ptr
        assert (
            call["model_specific_attn_metadata"].replay_start.data_ptr() == cap_rep_ptr
        )
        assert call["rswa_prefix_lens"].data_ptr() == cap_prompt_ptr
        assert recorded_fcs[0]["is_padding"].data_ptr() == cap_pad_ptr

        # Exact gathered contents + zero/PAD tail padding
        assert torch.equal(call["block_tables"][0][:3], bt[0][[0, 2, 3]])
        assert torch.all(call["block_tables"][0][3:] == 0)
        assert torch.equal(call["block_tables"][1][:3], bt[1][[0, 2, 3]])
        assert torch.all(call["block_tables"][1][3:] == 0)
        assert call["seq_lens"].tolist() == [
            201 + replay_idx,
            301 + replay_idx,
            401 + replay_idx,
            0,
        ]
        assert call["seq_lens_cpu_upper_bound"].tolist() == [
            201 + replay_idx,
            301 + replay_idx,
            401 + replay_idx,
            0,
        ]
        assert call["query_start_loc_gpu"].tolist() == [0, 1, 2, 3, 3]
        assert call["query_start_loc_cpu"].tolist() == [0, 1, 2, 3, 3]
        # Engram gets exact unpadded `[full_num_reqs + 1]` slice!
        assert sb.full_swa_query_start_loc.tolist() == [0, 1, 2, 3]
        assert (call["slot_mappings"][:, 3:] == PAD_SLOT_ID).all()
        assert (call["positions"][3:] == 0).all()
        assert call["rswa_prefix_lens"].tolist() == [100, 150, 200, 0]
        assert call["model_specific_attn_metadata"].replay_start.tolist() == [
            0,
            0,
            0,
            0,
        ]
        assert recorded_fcs[0]["is_padding"].tolist() == [False, False, False, True]
        assert not bool(call["is_prefilling"].any())

    # --- 3. Mixed step with a prefilling `full_row` -> PIECEWISE fallback ---
    captured_calls.clear()
    recorded_fcs.clear()
    recorded_batches.clear()
    state._boundary_replay_end_np[:3] = np.array([0, 0, 128], dtype=np.int32)
    prefill_batch = cast(
        Any,
        SimpleNamespace(
            num_reqs=3,
            num_tokens=21,
            req_ids=["d0", "p1", "b2"],
            is_prefilling_np=np.array([False, True, True], dtype=bool),
            idx_mapping_np=np.array([0, 1, 2], dtype=np.intp),
            query_start_loc_np=np.array([0, 1, 5, 21], dtype=np.int32),
            query_start_loc=torch.tensor([0, 1, 5, 21], dtype=torch.int32),
            num_computed_prefill_tokens_np=np.array([200, 0, 112], dtype=np.int32),
            num_draft_tokens_per_req=None,
            num_scheduled_tokens=np.array([1, 4, 16], dtype=np.int32),
            max_query_len=None,
            positions=torch.arange(21, dtype=torch.int64),
            seq_lens=torch.tensor([201, 4, 128], dtype=torch.int32),
            seq_lens_cpu_upper_bound=torch.tensor([201, 4, 128], dtype=torch.int32),
            prompt_lens=None,
        ),
    )
    handled_pw = state._prepare_boundary_skip_batch(
        prefill_batch,
        CUDAGraphMode.NONE,
        (
            torch.zeros((3, 8), dtype=torch.int32),
            torch.zeros((3, 16), dtype=torch.int32),
        ),
        torch.arange(21, dtype=torch.int64).unsqueeze(0).expand(2, -1).contiguous(),
        attn_groups=[],
        kv_cache_config=kv_cache_config,
        replay_start=torch.zeros(3, dtype=torch.int32),
    )
    assert handled_pw is not None
    assert recorded_batches[0].full_forward_context.cudagraph_runtime_mode == (
        CUDAGraphMode.PIECEWISE
    )
    assert captured_calls[0]["num_reqs"] == 2
    assert captured_calls[0]["num_tokens"] == 5

    # --- 4. Out-of-range pure-decode batch: > decode cap (9..12) -> PIECEWISE;
    #        > max capture size (17) -> NONE (eager) ---
    for n_dec, expected_mode in (
        (10, CUDAGraphMode.PIECEWISE),
        (17, CUDAGraphMode.NONE),
    ):
        captured_calls.clear()
        recorded_batches.clear()
        state._boundary_replay_end_np = np.zeros(n_dec + 1, dtype=np.int32)
        state._boundary_replay_end_np[n_dec] = 128
        qsl_np = np.concatenate(
            [
                np.arange(n_dec + 1, dtype=np.int32),
                np.array([n_dec + 8], dtype=np.int32),
            ]
        )
        oor_batch = cast(
            Any,
            SimpleNamespace(
                num_reqs=n_dec + 1,
                num_tokens=n_dec + 8,
                req_ids=[f"d{i}" for i in range(n_dec)] + ["b"],
                is_prefilling_np=np.array([False] * n_dec + [True], dtype=bool),
                idx_mapping_np=np.arange(n_dec + 1, dtype=np.intp),
                query_start_loc_np=qsl_np,
                query_start_loc=torch.from_numpy(qsl_np.copy()),
                num_computed_prefill_tokens_np=np.array(
                    [200] * n_dec + [120], dtype=np.int32
                ),
                num_draft_tokens_per_req=None,
                num_scheduled_tokens=np.array([1] * n_dec + [8], dtype=np.int32),
                max_query_len=None,
                positions=torch.arange(n_dec + 8, dtype=torch.int64),
                seq_lens=torch.full((n_dec + 1,), 201, dtype=torch.int32),
                seq_lens_cpu_upper_bound=torch.full(
                    (n_dec + 1,), 201, dtype=torch.int32
                ),
                prompt_lens=None,
            ),
        )
        handled_oor = state._prepare_boundary_skip_batch(
            oor_batch,
            CUDAGraphMode.NONE,
            (
                torch.zeros((n_dec + 1, 8), dtype=torch.int32),
                torch.zeros((n_dec + 1, 16), dtype=torch.int32),
            ),
            torch.arange(n_dec + 8, dtype=torch.int64)
            .unsqueeze(0)
            .expand(2, -1)
            .contiguous(),
            attn_groups=[],
            kv_cache_config=kv_cache_config,
            replay_start=None,
        )
        assert handled_oor is not None
        sb_oor = recorded_batches[0]
        assert sb_oor.full_forward_context.cudagraph_runtime_mode == expected_mode
        if expected_mode == CUDAGraphMode.NONE:
            assert sb_oor.encoder_run_graph is None
        else:
            assert sb_oor.encoder_run_graph is not None

    # --- 5. Adaptive verification uneven GPU lengths -> varlen FULL encoder_cg ---
    captured_calls.clear()
    recorded_batches.clear()
    varlen_cfg = _make_full_boundary_cg_vllm_config(
        max_num_seqs=16,
        max_num_batched_tokens=64,
        decode_req_sizes=[1, 2, 4, 8],
        varlen_token_sizes=[1, 2, 4, 8, 12, 16],
    )
    enc_varlen_cg = BoundarySubgraphCudaGraphManager(
        varlen_cfg,
        torch.device("cpu"),
        object(),
        lambda *args: tuple(args),
        [1, 2, 4, 8, 12, 16],
        [((), torch.int32, 0), ((), torch.int64, 0)],
        cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
        decode_query_lens={6: 8},
        varlen_decode=True,
        label="test-varlen-enc",
    )
    enc_varlen_cg._graphs_captured = True
    state.boundary_encoder_cudagraphs = [enc_varlen_cg]
    state._boundary_replay_end_np = np.array([0, 128, 0], dtype=np.int32)
    adaptive_batch = cast(
        Any,
        SimpleNamespace(
            num_reqs=3,
            num_tokens=40,
            req_ids=["d0", "b1", "d2"],
            is_prefilling_np=np.array([False, True, False], dtype=bool),
            idx_mapping_np=np.array([0, 1, 2], dtype=np.intp),
            query_start_loc_np=np.array([0, 4, 36, 40], dtype=np.int32),
            query_start_loc=torch.tensor([0, 6, 38, 40], dtype=torch.int32),
            num_computed_prefill_tokens_np=np.array([200, 96, 200], dtype=np.int32),
            num_draft_tokens_per_req=np.array([5, 0, 5], dtype=np.int32),
            num_scheduled_tokens=np.array([6, 32, 6], dtype=np.int32),
            max_query_len=32,
            positions=torch.arange(40, dtype=torch.int64),
            seq_lens=torch.tensor([206, 128, 202], dtype=torch.int32),
            seq_lens_cpu_upper_bound=torch.tensor([206, 128, 206], dtype=torch.int32),
            prompt_lens=None,
        ),
    )
    handled_varlen = state._prepare_boundary_skip_batch(
        adaptive_batch,
        CUDAGraphMode.NONE,
        (
            torch.zeros((3, 8), dtype=torch.int32),
            torch.zeros((3, 16), dtype=torch.int32),
        ),
        torch.arange(40, dtype=torch.int64).unsqueeze(0).expand(2, -1).contiguous(),
        attn_groups=[],
        kv_cache_config=kv_cache_config,
        replay_start=None,
    )
    assert handled_varlen is not None
    sb_v = recorded_batches[0]
    assert sb_v.full_forward_context.cudagraph_runtime_mode == CUDAGraphMode.FULL
    assert sb_v.full_swa_query_start_loc.tolist() == [0, 6, 8]
    assert captured_calls[0]["num_tokens"] == 8
    assert captured_calls[0]["num_reqs"] == 8
    assert captured_calls[0]["max_query_len"] == 6
    assert captured_calls[0]["query_start_loc_gpu"].tolist() == [0, 6, 8] + [8] * 6

    # --- 6. Toy model numerical parity with FULL `encoder_run_graph` replay ---
    _patch_cpu_mhc_helpers(monkeypatch)
    base_m = _make_toy_v4_model(num_layers=4, boundary_layer=2, window=8)
    cand_m = _make_toy_v4_model(num_layers=4, boundary_layer=2, window=8)

    # Warm decode req 2 (4 tokens) and boundary req 3 (14 tokens)
    with dsv41_model.override_forward_context(_make_fc(torch.full((4,), 2))):
        base_m(torch.tensor([31, 32, 33, 34]), torch.arange(4), None)
        cand_m(torch.tensor([31, 32, 33, 34]), torch.arange(4), None)
    r3_ids = torch.arange(40, 54, dtype=torch.int64)
    r3_pos = torch.arange(14, dtype=torch.int64)
    with dsv41_model.override_forward_context(_make_fc(torch.full((14,), 3))):
        base_m(r3_ids, r3_pos, None)
        h3 = cand_m.embed_input_ids(r3_ids)
        x3, res3, pm_p3, rm3, pm_pre3 = cand_m._run_layers(
            range(0, 2), h3, r3_pos, r3_ids, None, None, None, None, {}
        )
        res3_2 = dsv41_model.mhc_post_tilelang(x3, res3, pm_p3, rm3)
        assert cand_m.boundary_cache is not None
        bs = cand_m.boundary_cache.block_size
        r3_slots = torch.arange(bs + 16, bs + 16 + 14, dtype=torch.int64)
        cand_m.boundary_cache.store(res3_2, pm_pre3, r3_slots)

    full_desc = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.FULL, num_tokens=4, num_reqs=4, uniform_token_count=1
    )
    toy_enc_cg = BoundarySubgraphCudaGraphManager(
        vllm_cfg,
        torch.device("cpu"),
        cand_m,
        cand_m._run_boundary_encoder_subgraph,
        [1, 2, 4],
        [((), torch.int64, 0), ((), torch.int64, 0)],
        cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
        decode_query_lens={1: 4},
        label="toy-full-enc",
    )
    toy_enc_cg._graphs_captured = True

    # Simulate FULL graph replay on CPU (padded to 4 tokens; rows 1..3 padded)
    def replay_toy_full(desc: BatchExecutionDescriptor) -> None:
        inputs = [buf[: desc.num_tokens] for buf in toy_enc_cg.input_buffers]
        toy_enc_cg._store_full_outputs(
            desc.num_tokens, cand_m._run_boundary_encoder_subgraph(*inputs)
        )

    toy_enc_cg.run_fullgraph = replay_toy_full  # type: ignore[method-assign]
    from functools import partial

    # Padded req_ids_per_row: row 0 is req 2, padded rows 1..3 use dummy req 99
    enc_fc = _make_fc(torch.tensor([2, 99, 99, 99], dtype=torch.int64))
    step_ids = torch.tensor([77, r3_ids[6], r3_ids[7], r3_ids[8], r3_ids[9]])
    step_pos = torch.tensor([4, 6, 7, 8, 9])
    step_rid = torch.tensor([2, 3, 3, 3, 3])
    cand_m.set_boundary_skip_batch(
        BoundarySkipBatch(
            boundary_rows=torch.tensor([1, 2, 3, 4], dtype=torch.int64),
            boundary_slots=r3_slots[[6, 7, 8, 9]],
            full_rows=torch.tensor([0], dtype=torch.int64),
            full_req_indices=torch.tensor([0], dtype=torch.int64),
            full_forward_context=enc_fc,
            encoder_run_graph=partial(toy_enc_cg.run, desc=full_desc),
        )
    )
    with dsv41_model.override_forward_context(_make_fc(step_rid)):
        cand_out, _ = cand_m(step_ids, step_pos, None)
    with dsv41_model.override_forward_context(_make_fc(torch.tensor([2]))):
        base_dec, _ = base_m(torch.tensor([77]), torch.tensor([4]), None)
    assert torch.allclose(cand_out[0], base_dec[0], atol=1e-3, rtol=1e-3)


# ---------------------------------------------------------------------------
# 6. Multimodal (Image) Support for Encoder-Only Prefill Phase 2B
# ---------------------------------------------------------------------------


def _make_mm_req(
    req_id: str,
    prompt_len: int,
    images: Sequence[tuple[int, int, str]],
    *,
    kv_transfer_params: dict[str, Any] | None = None,
) -> Request:
    from vllm.multimodal.inputs import MultiModalFeatureSpec, PlaceholderRange

    extra_args = (
        {"kv_transfer_params": kv_transfer_params}
        if kv_transfer_params is not None
        else None
    )
    mm_features = [
        MultiModalFeatureSpec(
            data=None,
            modality="image",
            identifier=img_hash,
            mm_position=PlaceholderRange(offset=offset, length=length),
        )
        for offset, length, img_hash in images
    ]
    return Request(
        request_id=req_id,
        prompt_token_ids=[(i + hash(req_id)) % 1000 + 1 for i in range(prompt_len)],
        sampling_params=SamplingParams(max_tokens=16, extra_args=extra_args),
        pooling_params=None,
        mm_features=mm_features,
        block_hasher=None,
    )


def _make_mm_model_state(
    *,
    is_producer: bool = False,
    hidden_size: int = 8,
    max_num_tokens: int = 512,
    max_num_reqs: int = 16,
) -> DeepseekV41ModelState:
    from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
    from vllm.v1.worker.gpu.mm.encoder_runner import EncoderRunner

    class _ToyEmbedModel:
        def embed_input_ids(
            self,
            input_ids: torch.Tensor,
            multimodal_embeddings: list[torch.Tensor] | None = None,
            is_multimodal: torch.Tensor | None = None,
        ) -> torch.Tensor:
            out = (
                input_ids.to(torch.float32).unsqueeze(1).expand(-1, hidden_size).clone()
            )
            if multimodal_embeddings and is_multimodal is not None:
                merged = torch.cat(multimodal_embeddings, dim=0)
                out[is_multimodal] = merged
            return out

    encoder_cache = EncoderCache()
    encoder_runner = EncoderRunner(
        model=cast(Any, _ToyEmbedModel()),
        max_num_tokens=max_num_tokens,
        hidden_size=hidden_size,
        encoder_cache=encoder_cache,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    state = DeepseekV41ModelState.__new__(DeepseekV41ModelState)
    state.device = torch.device("cpu")
    state.max_num_reqs = max_num_reqs
    state.vllm_config = cast(
        Any,
        SimpleNamespace(
            is_dsv41_encoder_only_prefill=is_producer,
            uses_dsv41_encoder_only_handoff=True,
        ),
    )
    state.model = cast(Any, _ToyEmbedModel())
    state.encoder_cache = encoder_cache
    state.encoder_runner = encoder_runner
    state.supports_mm_inputs = True
    state.mm_pruner = None
    state.prompt_embeds_state = None
    state._boundary_cache = object()
    state._boundary_replay_end_np = np.zeros(max_num_reqs, dtype=np.int32)
    return state


def test_producer_encoder_only_prefill_mm_scheduler_cache_cleanup_and_swa_replay():
    """Producer (`is_dsv41_encoder_only_prefill=True`) with multimodal images:
    1. Schedules encoder inputs, allocates `encoder_cache_manager` slots, and
       finishes with `FINISHED_LENGTH_CAPPED` while freeing encoder cache
       immediately even when NIXL holds KV blocks (`delay_free_blocks=True`).
    2. SWA bounded replay rollback into an image STILL schedules ViT on P
       (unlike Consumer, Producer must recompute L0..19 for replayed tokens).
    """
    from vllm.v1.outputs import ModelRunnerOutput

    conn = _FakeBoundaryConnector(
        loaded_groups=(0,), async_load=False, delay_free_blocks=True
    )
    sched = _make_dsv41_scheduler(
        connector=conn,
        is_producer=True,
        encoder_cache_size=128,
    )
    assert sched.is_dsv41_encoder_only_prefill is True

    # 1. Full producer prefill + immediate encoder cache release under NIXL hold.
    r1 = _make_mm_req(
        "p_mm_1",
        256,
        [(64, 48, "img-p1")],
        kv_transfer_params={"do_remote_decode": True, "cache_only": True},
    )
    conn.per_req_matched[r1.request_id] = 0
    sched.add_request(r1)
    out1 = sched.schedule()
    assert out1.num_scheduled_tokens[r1.request_id] == 256
    assert out1.scheduled_encoder_inputs == {r1.request_id: [0]}
    assert sched.encoder_cache_manager.num_free_slots == 128 - 48
    # Single-step full prompt already passed [64, 112), so `_free_encoder_inputs`
    # immediately marks `img-p1` freeable while keeping it resident for cache hits.
    assert "img-p1" in sched.encoder_cache_manager.cached
    assert sched.encoder_cache_manager.num_freeable_slots == 128

    sched.update_from_output(
        out1, ModelRunnerOutput(req_ids=[r1.request_id], sampled_token_ids=[[]])
    )
    assert r1.status == RequestStatus.FINISHED_LENGTH_CAPPED
    # KV blocks are delayed for NIXL remote pull, but encoder cache + worker
    # finished_req_ids are released immediately (zero encoder cache leak).
    assert r1.request_id in sched._kv_transfer_req_ids
    assert r1.request_id in sched.finished_req_ids
    assert r1.request_id not in sched.encoder_cache_manager.request_cached_ids
    assert sched.encoder_cache_manager.num_freeable_slots == 128

    # Also verify multi-chunk Producer prefill holds the encoder entry across
    # chunk 1 (straddling the image) and releases it immediately on completion.
    sched_chunked = _make_dsv41_scheduler(
        connector=_FakeBoundaryConnector(
            loaded_groups=(0,), async_load=False, delay_free_blocks=True
        ),
        is_producer=True,
        max_num_batched_tokens=96,
        encoder_cache_size=128,
    )
    r_chunk = _make_mm_req(
        "p_mm_chunk",
        256,
        [(64, 48, "img-chunk")],
        kv_transfer_params={"do_remote_decode": True, "cache_only": True},
    )
    sched_chunked.connector.per_req_matched[r_chunk.request_id] = 0  # type: ignore
    sched_chunked.add_request(r_chunk)
    out_c1 = sched_chunked.schedule()
    assert out_c1.num_scheduled_tokens[r_chunk.request_id] == 96
    assert out_c1.scheduled_encoder_inputs == {r_chunk.request_id: [0]}
    assert r_chunk.request_id in sched_chunked.encoder_cache_manager.request_cached_ids
    assert sched_chunked.encoder_cache_manager.num_freeable_slots == 128 - 48
    out_c2 = sched_chunked.schedule()
    assert out_c2.scheduled_encoder_inputs == {}
    assert (
        r_chunk.request_id not in sched_chunked.encoder_cache_manager.request_cached_ids
    )
    assert sched_chunked.encoder_cache_manager.num_freeable_slots == 128

    # A second request filling the full encoder cache evicts `img-p1` cleanly.
    r2 = _make_mm_req(
        "p_mm_2",
        256,
        [(16, 128, "img-p2")],
        kv_transfer_params={"do_remote_decode": True, "cache_only": True},
    )
    conn.per_req_matched[r2.request_id] = 0
    sched.add_request(r2)
    out2 = sched.schedule()
    assert out2.scheduled_encoder_inputs == {r2.request_id: [0]}
    assert "img-p1" in out2.free_encoder_mm_hashes
    assert sched.encoder_cache_manager.num_free_slots == 0
    sched.update_from_output(
        out2, ModelRunnerOutput(req_ids=[r2.request_id], sampled_token_ids=[[]])
    )
    assert sched.encoder_cache_manager.num_freeable_slots == 128

    # 2. Producer SWA bounded replay rollback into an image MUST still run ViT.
    r3 = _make_mm_req(
        "p_mm_replay",
        256,
        [(100, 60, "img-p3")],
        kv_transfer_params={"do_remote_decode": True, "cache_only": True},
    )
    # Simulate an external prefix hit of 192 tokens -> SWA bounded replay
    # rewinds 128 tokens to pos 64, overlapping image [100, 160).
    conn.per_req_matched[r3.request_id] = 192
    sched.add_request(r3)
    out3 = sched.schedule()
    assert out3.scheduled_new_reqs[0].num_computed_tokens == 64
    assert out3.num_scheduled_tokens[r3.request_id] == 192
    assert out3.scheduled_encoder_inputs == {r3.request_id: [0]}


def test_producer_mm_inputs_embeds_token_parallel_and_write_global_cache(
    monkeypatch,
):
    """Producer forward with `inputs_embeds`, `token_parallel_step=True`,
    `IMAGE_SENTINEL_BASE_ID` in `input_ids`, and `write_global_cache`:
    - skips `embed_tokens`,
    - shards `inputs_embeds` via `sp_shard` (`embedded_rows=False`),
    - preserves whole `input_ids` (for MoE `bias_vl` / `image_sentinel_mask`),
    - calls `DeepseekV4EncoderBoundaryLayer.write_global_cache` with sharded
      hidden states + sharded positions + `full_positions`.
    """
    from vllm.models.deepseek_v41.common.mm_preprocess import IMAGE_SENTINEL_BASE_ID

    _patch_cpu_mhc_helpers(monkeypatch)
    model = _make_toy_v4_model(num_layers=4, boundary_layer=2, hidden=16, window=8)
    model.encoder_only_prefill = True
    model.encoder_only_boundary_layer = 2
    model.token_parallel_end = 2
    model.token_parallel_min_tokens = 1
    model.token_parallel_step = True

    recorded: dict[str, Any] = {}

    class _RecordingBoundaryLayer(dsv41_model.DeepseekV4EncoderBoundaryLayer):
        def __init__(self) -> None:
            torch.nn.Module.__init__(self)

        def write_global_cache(
            self,
            x: Any,
            positions: torch.Tensor,
            pre_mix: torch.Tensor | None,
            post_mix: torch.Tensor | None,
            res_mix: torch.Tensor | None,
            residual: torch.Tensor | None,
            group: Any = None,
            full_positions: torch.Tensor | None = None,
        ) -> torch.Tensor:
            assert isinstance(x, torch.Tensor)
            recorded["hidden_states"] = x.detach().clone()
            recorded["positions"] = positions.detach().clone()
            recorded["full_positions"] = (
                None if full_positions is None else full_positions.detach().clone()
            )
            recorded["residual"] = (
                None if residual is None else residual.detach().clone()
            )
            return x

    # Record inputs seen by layer 0 to confirm sharded hidden + whole input_ids.
    orig_layer0 = model.layers[0]
    layer0_seen: dict[str, Any] = {}

    class _InspectLayer(torch.nn.Module):
        def forward(
            self,
            x,
            positions,
            input_ids=None,
            *args,
            **kwargs,
        ):
            layer0_seen["hidden_shape"] = tuple(x.shape)
            layer0_seen["hidden"] = x.detach().clone()
            layer0_seen["input_ids"] = (
                None if input_ids is None else input_ids.detach().clone()
            )
            return orig_layer0(
                x,
                positions[: x.shape[0]],
                input_ids,
                *args,
                **kwargs,
            )

    model.layers[0] = _InspectLayer()
    model.layers[1] = _ToyMHCLayer(1, hidden=16, hc_mult=4, window=8)
    model.layers[2] = _RecordingBoundaryLayer()

    # Simulate TP2 rank 1 token-parallel sharding (second half of 8 tokens).
    monkeypatch.setattr(dsv41_model, "shards_token_parallel_rows", lambda *_a: True)
    monkeypatch.setattr(dsv41_model, "sp_shard", lambda t: t[t.shape[0] // 2 :])
    monkeypatch.setattr(dsv41_model, "get_token_parallel_group", lambda: "tp-group")

    input_ids = torch.tensor(
        [10, 11, IMAGE_SENTINEL_BASE_ID, IMAGE_SENTINEL_BASE_ID, 12, 13, 14, 15],
        dtype=torch.int64,
    )
    positions = torch.arange(8, dtype=torch.int64)
    mm_inputs_embeds = torch.arange(8 * 16, dtype=torch.bfloat16).view(8, 16) / 16.0

    # Layer 1 also receives sharded hidden (4 rows) while positions stays whole (8),
    # so patch `_ToyMHCLayer.forward` to slice positions cleanly for this CPU stub.
    orig_l1_forward = model.layers[1].forward
    model.layers[1].forward = (  # type: ignore[method-assign]
        lambda hs, pos, *args, **kwargs: orig_l1_forward(
            hs, pos[: hs.shape[0]], *args, **kwargs
        )
    )

    with dsv41_model.override_forward_context(
        _make_fc(torch.zeros(4, dtype=torch.int64))
    ):
        out = model(input_ids, positions, None, inputs_embeds=mm_inputs_embeds)

    assert isinstance(out, torch.Tensor)
    assert out.shape == (4, 16)
    assert model.embed_tokens.calls == 0
    assert layer0_seen["hidden_shape"] == (4, 16)
    assert torch.equal(layer0_seen["hidden"], mm_inputs_embeds[4:])
    assert torch.equal(layer0_seen["input_ids"], input_ids)
    assert recorded["hidden_states"].shape == (4, 16)
    assert recorded["positions"].tolist() == [4, 5, 6, 7]
    assert recorded["full_positions"].tolist() == [0, 1, 2, 3, 4, 5, 6, 7]


@pytest.mark.parametrize("async_load", [True, False])
@pytest.mark.parametrize(
    ("case_name", "image_offset", "image_length"),
    [
        # Tail image fully inside [N-128, N) = [128, 256)
        ("tail_inside_replay", 200, 48),
        # Image straddling N-128 = 128 while ending <= boundary_replay_end = 256
        ("straddling_n_minus_128", 100, 60),
    ],
)
def test_consumer_boundary_replay_mm_tail_and_straddling_n_minus_128_zero_vit(
    async_load: bool,
    case_name: str,
    image_offset: int,
    image_length: int,
):
    """Consumer (`D`) with `boundary_replay_end == N == 256`:
    - Image fully inside `[N-128, N)` OR straddling `N-128`:
      - Scheduler schedules 0 encoder inputs across all replay steps (both async
        NIXL load and sync boundary load), with ZERO `disable_chunked_mm_input`
        stall even when `dsv41_max_replay_tokens_per_step=32 < image_length`!
      - Worker `DeepseekV41ModelState.gather_mm_embeddings` returns
        `([], all-False)` and `prepare_inputs_embeds` returns `None` with an
        EMPTY `encoder_outputs` cache (zero `Encoder cache miss`).
    """
    conn = _FakeBoundaryConnector(loaded_groups=(0, 1, 3), async_load=async_load)
    sched = _make_dsv41_scheduler(
        connector=conn,
        is_producer=False,
        max_replay_tokens_per_step=32,  # Strictly smaller than image_length (48/60)
        disable_chunked_mm_input=True,
        encoder_cache_size=256,
    )
    req = _make_mm_req(
        f"d_{case_name}_{async_load}",
        256,
        [(image_offset, image_length, f"img-{case_name}")],
    )
    sched.add_request(req)

    if async_load:
        out_wait = sched.schedule()
        assert out_wait.total_num_scheduled_tokens == 0
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        sched.finished_recving_kv_req_ids.add(req.request_id)

    # First replay step schedules from pos 128 without running ViT or stalling.
    out_step1 = sched.schedule()
    assert req.boundary_replay_end == 256
    assert out_step1.num_scheduled_tokens[req.request_id] == 128
    assert out_step1.scheduled_encoder_inputs == {}
    assert sched.encoder_cache_manager.num_free_slots == 256

    # Also exercise chunked multi-step replay (32 tokens/step < image_length)
    # alongside a co-running decode so `dsv41_max_replay_tokens_per_step=32`
    # actively chunks inside the image without stalling `disable_chunked_mm_input`.
    conn2 = _FakeBoundaryConnector(loaded_groups=(0, 1, 3), async_load=async_load)
    sched2 = _make_dsv41_scheduler(
        connector=conn2,
        is_producer=False,
        max_replay_tokens_per_step=32,
        disable_chunked_mm_input=True,
        encoder_cache_size=256,
    )
    dec = _make_req("dec_active", 64)
    conn2.per_req_matched[dec.request_id] = 0
    sched2.add_request(dec)
    sched2.schedule()
    dec.num_computed_tokens = 64

    req2 = _make_mm_req(
        f"d_chunked_{case_name}_{async_load}",
        256,
        [(image_offset, image_length, f"img-chunked-{case_name}")],
    )
    sched2.add_request(req2)
    if async_load:
        sched2.schedule()
        sched2.finished_recving_kv_req_ids.add(req2.request_id)

    total_replayed = 0
    for _ in range(4):
        out = sched2.schedule()
        assert out.scheduled_encoder_inputs == {}
        assert out.num_scheduled_tokens[req2.request_id] == 32
        total_replayed += 32
    assert total_replayed == 128
    assert sched2.encoder_cache_manager.num_free_slots == 256

    # Worker gather + prepare_inputs_embeds with EMPTY encoder_outputs cache:
    # must NOT raise `RuntimeError: Encoder cache miss` and MUST return None!
    from vllm.config.compilation import CUDAGraphMode

    state = _make_mm_model_state(is_producer=False, hidden_size=8)
    state.encoder_cache.mm_features[req.request_id] = list(req.mm_features)
    state._boundary_replay_end_np[0] = 256

    for start_pos, n_tok in ((128, 128), (128, 32), (192, 32)):
        ib = cast(
            Any,
            SimpleNamespace(
                req_ids=[req.request_id],
                num_reqs=1,
                num_tokens=n_tok,
                num_tokens_after_padding=n_tok,
                idx_mapping_np=np.array([0], dtype=np.intp),
                num_scheduled_tokens=np.array([n_tok], dtype=np.int32),
                query_start_loc_np=np.array([0, n_tok], dtype=np.int32),
                prefill_len_np=np.array([256], dtype=np.int32),
                num_computed_tokens_np=np.array([start_pos], dtype=np.int32),
                num_draft_tokens_per_req=None,
                input_ids=torch.arange(n_tok, dtype=torch.int32),
            ),
        )
        mm_embeds, is_mm_embed = state.gather_mm_embeddings(ib)
        assert mm_embeds == []
        assert not bool(is_mm_embed.any())
        assert (
            state.prepare_inputs_embeds({}, ib, cast(Any, None), CUDAGraphMode.NONE)
            is None
        )


def test_consumer_partial_boundary_handoff_image_straddling_boundary_end():
    """Partial prefix/boundary handoff where an image straddles
    `boundary_replay_end` (`offset < boundary_replay_end < offset + length`):
    1. With `enable_chunked_prefill=True`, scheduler splits Step 1 at
       `boundary_replay_end` (`[72, 200)`) with 0 ViT scheduled, then Step 2
       schedules `[200, 300)` WITH ViT for the straddling + suffix images
       (skipping earlier image `< boundary_replay_end`).
    2. Worker skips Step 1 (`prepare_inputs_embeds is None`) and on Step 2
       gathers ONLY embeddings for tokens `>= boundary_replay_end`.
    3. Direct `_try_schedule_encoder_inputs(..., boundary_replay_end=200)` and
       `EncoderRunner.gather_mm_embeddings(..., min_positions=[200])` on a
       straddling `[72, 300)` window skip `< 200` and preserve exact un-shifted
       batch row positions (`is_mm_embed[128:178]` and `[188:218]`).
    4. With `enable_chunked_prefill=False` (unchunked straddling step where
       worker runs L0..19 on all `[72, 300)`), scheduler schedules ALL images
       in `[72, 300)` and `_get_mm_gather_min_positions` returns `None`, so
       L0..19 receives complete embeddings with zero corruption.
    """
    conn = _FakeBoundaryConnector(loaded_groups=(0, 1, 3), async_load=True)
    sched = _make_dsv41_scheduler(
        connector=conn,
        is_producer=False,
        enable_chunked_prefill=True,
        encoder_cache_size=256,
    )
    # Prompt length 300; NIXL transfers partial boundary [0, 200) -> rewind to 72.
    # img0 [80, 110): strictly < boundary_replay_end (200)
    # img1 [150, 250): straddles boundary_replay_end (200)
    # img2 [260, 290): strictly >= boundary_replay_end (200)
    req = _make_mm_req(
        "d_partial_mm",
        300,
        [(80, 30, "img0"), (150, 100, "img1"), (260, 30, "img2")],
    )
    conn.per_req_matched[req.request_id] = 200
    sched.add_request(req)

    # Kick off async load for 200 external tokens.
    out0 = sched.schedule()
    assert out0.total_num_scheduled_tokens == 0
    sched.finished_recving_kv_req_ids.add(req.request_id)

    # Step 1: capped at boundary_replay_end=200 -> [72, 200), 0 encoder inputs!
    out1 = sched.schedule()
    assert req.boundary_replay_end == 200
    assert out1.scheduled_new_reqs[0].num_computed_tokens == 72
    assert out1.num_scheduled_tokens[req.request_id] == 128
    assert out1.scheduled_encoder_inputs == {}
    assert sched.encoder_cache_manager.num_free_slots == 256

    # Step 2: [200, 300) -> schedules img1 (straddling) & img2, NOT img0!
    out2 = sched.schedule()
    assert out2.num_scheduled_tokens[req.request_id] == 100
    assert out2.scheduled_encoder_inputs == {req.request_id: [1, 2]}

    # Worker gather on Step 1 ([72, 200)) vs Step 2 ([200, 300)):
    from vllm.config.compilation import CUDAGraphMode

    state = _make_mm_model_state(is_producer=False, hidden_size=4)
    state.encoder_cache.mm_features[req.request_id] = list(req.mm_features)
    state._boundary_replay_end_np[0] = 200
    # Populate ONLY img1 and img2 in encoder_outputs (img0 intentionally absent!)
    img1_emb = torch.arange(100, dtype=torch.float32).unsqueeze(1).expand(-1, 4).clone()
    img2_emb = (
        (torch.arange(30, dtype=torch.float32) + 1000.0)
        .unsqueeze(1)
        .expand(-1, 4)
        .clone()
    )
    state.encoder_cache.encoder_outputs["img1"] = img1_emb
    state.encoder_cache.encoder_outputs["img2"] = img2_emb

    ib_step1 = cast(
        Any,
        SimpleNamespace(
            req_ids=[req.request_id],
            num_reqs=1,
            num_tokens=128,
            num_tokens_after_padding=128,
            idx_mapping_np=np.array([0], dtype=np.intp),
            num_scheduled_tokens=np.array([128], dtype=np.int32),
            query_start_loc_np=np.array([0, 128], dtype=np.int32),
            prefill_len_np=np.array([300], dtype=np.int32),
            num_computed_tokens_np=np.array([72], dtype=np.int32),
            num_draft_tokens_per_req=None,
            input_ids=torch.arange(128, dtype=torch.int32),
        ),
    )
    assert (
        state.prepare_inputs_embeds({}, ib_step1, cast(Any, None), CUDAGraphMode.NONE)
        is None
    )

    ib_step2 = cast(
        Any,
        SimpleNamespace(
            req_ids=[req.request_id],
            num_reqs=1,
            num_tokens=100,
            num_tokens_after_padding=100,
            idx_mapping_np=np.array([0], dtype=np.intp),
            num_scheduled_tokens=np.array([100], dtype=np.int32),
            query_start_loc_np=np.array([0, 100], dtype=np.int32),
            prefill_len_np=np.array([300], dtype=np.int32),
            num_computed_tokens_np=np.array([200], dtype=np.int32),
            num_draft_tokens_per_req=None,
            input_ids=torch.arange(100, dtype=torch.int32),
        ),
    )
    embeds2, is_mm2 = state.gather_mm_embeddings(ib_step2)
    assert len(embeds2) == 2
    assert torch.equal(embeds2[0], img1_emb[50:100])  # ONLY >= 200
    assert torch.equal(embeds2[1], img2_emb)
    expected_mask2 = torch.zeros(100, dtype=torch.bool)
    expected_mask2[0:50] = True
    expected_mask2[60:90] = True
    assert torch.equal(is_mm2, expected_mask2)
    merged2 = state.prepare_inputs_embeds(
        {}, ib_step2, cast(Any, None), CUDAGraphMode.NONE
    )
    assert merged2 is not None
    assert torch.equal(merged2[0:50], img1_emb[50:100])
    assert torch.equal(merged2[60:90], img2_emb)

    # Direct straddling-window checks on `_try_schedule_encoder_inputs` and
    # `EncoderRunner.gather_mm_embeddings(..., min_positions=[200])`:
    direct_req = _make_mm_req(
        "d_direct_straddle",
        300,
        [(80, 30, "img0"), (150, 100, "img1"), (260, 30, "img2")],
    )
    direct_req.boundary_replay_end = 200
    sched_direct = _make_dsv41_scheduler(
        connector=_FakeBoundaryConnector(loaded_groups=(0, 1, 3), async_load=False),
        is_producer=False,
        encoder_cache_size=256,
    )
    enc_ids, n_tok, _, _, _ = sched_direct._try_schedule_encoder_inputs(
        direct_req,
        num_computed_tokens=72,
        num_new_tokens=228,
        encoder_compute_budget=256,
    )
    assert enc_ids == [1, 2]
    assert n_tok == 228

    embeds_straddle, is_mm_straddle = state.encoder_runner.gather_mm_embeddings(
        [req.request_id],
        228,
        np.array([228], dtype=np.int32),
        np.array([0, 228], dtype=np.int32),
        np.array([300], dtype=np.int32),
        np.array([72], dtype=np.int32),
        min_positions=np.array([200], dtype=np.int32),
    )
    assert len(embeds_straddle) == 2
    assert torch.equal(embeds_straddle[0], img1_emb[50:100])
    assert torch.equal(embeds_straddle[1], img2_emb)
    expected_straddle_mask = torch.zeros(228, dtype=torch.bool)
    expected_straddle_mask[128:178] = True  # [200-72, 250-72)
    expected_straddle_mask[188:218] = True  # [260-72, 290-72)
    assert torch.equal(is_mm_straddle, expected_straddle_mask)

    # Unchunked (`enable_chunked_prefill=False`) straddling step: worker sets
    # `is_boundary_req = False` and runs L0..19 on all `[72, 300)`, so BOTH
    # scheduler and `_get_mm_gather_min_positions` must include img0 as well.
    conn_nc = _FakeBoundaryConnector(loaded_groups=(0, 1, 3), async_load=False)
    sched_nc = _make_dsv41_scheduler(
        connector=conn_nc,
        is_producer=False,
        enable_chunked_prefill=False,
        encoder_cache_size=256,
    )
    req_nc = _make_mm_req(
        "d_unchunked_mm",
        300,
        [(80, 30, "img0"), (150, 100, "img1"), (260, 30, "img2")],
    )
    conn_nc.per_req_matched[req_nc.request_id] = 200
    sched_nc.add_request(req_nc)
    out_nc = sched_nc.schedule()
    assert out_nc.num_scheduled_tokens[req_nc.request_id] == 228
    assert out_nc.scheduled_encoder_inputs == {req_nc.request_id: [0, 1, 2]}
    ib_nc = cast(
        Any,
        SimpleNamespace(
            req_ids=[req.request_id],
            num_reqs=1,
            num_tokens=228,
            idx_mapping_np=np.array([0], dtype=np.intp),
            num_scheduled_tokens=np.array([228], dtype=np.int32),
            query_start_loc_np=np.array([0, 228], dtype=np.int32),
            prefill_len_np=np.array([300], dtype=np.int32),
            num_computed_tokens_np=np.array([72], dtype=np.int32),
            num_draft_tokens_per_req=None,
        ),
    )
    assert state._get_mm_gather_min_positions(ib_nc) is None


def test_consumer_boundary_skip_cg_preservation_and_mixed_mm_eager_fallback(
    monkeypatch,
):
    """Verify CUDA graph preservation & mixed MM prefill safety on Decode:
    1. Pure decode + boundary-skip req (with tail image): `prepare_inputs_embeds`
       returns `None`, and `_prepare_boundary_skip_batch` preserves BOTH
       `encoder_run_graph` (FULL) and `decoder_run_graph` (PIECEWISE).
    2. Mixed batch with a fallback full prefill req (`b_end=0`) overlapping an
       image: `_prepare_boundary_skip_batch` disables `encoder_run_graph`
       (`CUDAGraphMode.NONE`, unpadded) while keeping `decoder_run_graph` active.
    3. Defense-in-depth: `_forward_with_boundary_skip` eager branch overrides a
       non-`NONE` `full_forward_context` to `CUDAGraphMode.NONE` with sliced
       `is_padding[:dec_num_tokens]` when `inputs_embeds is not None`.
    """
    import vllm.models.deepseek_v41.nvidia.model_state as ms_mod
    import vllm.v1.worker.gpu.model_states.default as default_ms_mod
    from vllm.config.compilation import CUDAGraphMode
    from vllm.models.deepseek_v41.nvidia.boundary_skip_cudagraph import (
        BoundarySubgraphCudaGraphManager,
    )
    from vllm.multimodal.inputs import MultiModalFeatureSpec, PlaceholderRange
    from vllm.platforms import current_platform
    from vllm.v1.worker.gpu import cudagraph_utils as cg_utils

    monkeypatch.setattr(current_platform, "get_global_graph_pool", lambda: "stub-pool")
    monkeypatch.setattr(
        cg_utils,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    monkeypatch.setattr(
        ms_mod, "build_attn_metadata", lambda **kwargs: {"stub": kwargs}
    )
    monkeypatch.setattr(
        default_ms_mod, "build_attn_metadata", lambda **kwargs: {"stub": kwargs}
    )
    monkeypatch.setattr(
        ms_mod,
        "create_forward_context",
        lambda attn_metadata, *args, **kwargs: SimpleNamespace(
            attn_metadata=attn_metadata, **kwargs
        ),
    )
    monkeypatch.setattr(ms_mod, "build_slot_mappings_by_layer", lambda sm, cfg: {})

    vllm_cfg = _make_full_boundary_cg_vllm_config(
        max_num_seqs=16,
        max_num_batched_tokens=64,
        decode_req_sizes=[1, 2, 4, 8],
        rswa_window=128,
    )
    vllm_cfg.is_dsv41_encoder_only_prefill = False
    enc_cg = BoundarySubgraphCudaGraphManager(
        vllm_cfg,
        torch.device("cpu"),
        SimpleNamespace(),
        lambda *args: tuple(args),
        [1, 2, 4, 8, 12, 16],
        [((), torch.int32, 0), ((), torch.int64, 0)],
        cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
        decode_query_lens={1: 8},
        label="test-mm-enc",
    )
    enc_cg._graphs_captured = True
    dec_cg = BoundarySubgraphCudaGraphManager(
        vllm_cfg,
        torch.device("cpu"),
        SimpleNamespace(),
        lambda *args: tuple(args),
        [1, 2, 4, 8, 16, 24, 32],
        [((), torch.int32, 0), ((), torch.int64, 0)],
        cudagraph_mode=CUDAGraphMode.PIECEWISE,
        label="test-mm-dec",
    )
    dec_cg._graphs_captured = True

    state = _make_mm_model_state(is_producer=False, hidden_size=8, max_num_reqs=16)
    state.vllm_config = vllm_cfg
    state.model_config = vllm_cfg.model_config
    state._boundary_group_id = 1
    state._replay_start = [torch.zeros(16, dtype=torch.int32)]
    state.boundary_encoder_cudagraphs = [enc_cg]
    state.boundary_decoder_cudagraphs = [dec_cg]
    state._encoder_prefix_attn_groups = [[]]
    state._boundary_decoder_attn_groups = [[]]
    state._encoder_prefix_metadata_prefixes = set()
    state._decoder_boundary_metadata_prefixes = set()
    state.mm_prefix_ranges = None
    recorded_batches: list[Any] = []
    state.model = cast(
        Any,
        SimpleNamespace(
            set_boundary_skip_batch=lambda batch, ubatch_idx=0: recorded_batches.append(
                batch
            ),
            embed_input_ids=state.model.embed_input_ids,
        ),
    )
    kv_cache_config = cast(Any, SimpleNamespace(kv_cache_groups=[]))

    tail_img = [
        MultiModalFeatureSpec(
            data=None,
            modality="image",
            identifier="tail-img",
            mm_position=PlaceholderRange(offset=200, length=48),
        )
    ]
    fallback_img = [
        MultiModalFeatureSpec(
            data=None,
            modality="image",
            identifier="fallback-img",
            mm_position=PlaceholderRange(offset=0, length=4),
        )
    ]
    state.encoder_cache.mm_features["d0"] = [
        MultiModalFeatureSpec(
            data=None,
            modality="image",
            identifier="old-dec-img",
            mm_position=PlaceholderRange(offset=0, length=16),
        )
    ]
    state.encoder_cache.mm_features["b1"] = tail_img
    state.encoder_cache.mm_features["p_fallback"] = fallback_img

    # 1. Pure decode + boundary-skip req (with tail image): BOTH graphs preserved!
    state._boundary_replay_end_np[:2] = np.array([0, 256], dtype=np.int32)
    batch_pure_dec = cast(
        Any,
        SimpleNamespace(
            num_reqs=2,
            num_tokens=17,
            num_tokens_after_padding=17,
            req_ids=["d0", "b1"],
            is_prefilling_np=np.array([False, True], dtype=bool),
            idx_mapping_np=np.array([0, 1], dtype=np.intp),
            query_start_loc_np=np.array([0, 1, 17], dtype=np.int32),
            query_start_loc=torch.tensor([0, 1, 17], dtype=torch.int32),
            prefill_len_np=np.array([200, 256], dtype=np.int32),
            num_computed_tokens_np=np.array([250, 240], dtype=np.int32),
            num_computed_prefill_tokens_np=np.array([200, 240], dtype=np.int32),
            num_draft_tokens_per_req=None,
            num_scheduled_tokens=np.array([1, 16], dtype=np.int32),
            max_query_len=None,
            positions=torch.arange(17, dtype=torch.int64),
            seq_lens=torch.tensor([251, 256], dtype=torch.int32),
            seq_lens_cpu_upper_bound=torch.tensor([251, 256], dtype=torch.int32),
            prompt_lens=None,
            input_ids=torch.arange(17, dtype=torch.int32),
        ),
    )
    assert (
        state.prepare_inputs_embeds(
            {}, batch_pure_dec, cast(Any, None), CUDAGraphMode.NONE
        )
        is None
    )
    handled1 = state._prepare_boundary_skip_batch(
        batch_pure_dec,
        CUDAGraphMode.NONE,
        (
            torch.zeros((2, 8), dtype=torch.int32),
            torch.zeros((2, 16), dtype=torch.int32),
        ),
        torch.arange(17, dtype=torch.int64).unsqueeze(0).expand(2, -1).contiguous(),
        attn_groups=[],
        kv_cache_config=kv_cache_config,
        replay_start=torch.tensor([0, 128], dtype=torch.int32),
    )
    assert handled1 is not None
    sb1 = recorded_batches[-1]
    assert sb1.encoder_run_graph is not None
    assert sb1.full_forward_context.cudagraph_runtime_mode == CUDAGraphMode.FULL
    assert sb1.decoder_run_graph is not None

    # 2. Mixed batch: decode + fallback full MM prefill + boundary-skip req:
    #    `encoder_run_graph` is disabled (`NONE`, unpadded), while
    #    `decoder_run_graph` stays active!
    recorded_batches.clear()
    state._boundary_replay_end_np[:3] = np.array([0, 0, 256], dtype=np.int32)
    batch_mixed_mm = cast(
        Any,
        SimpleNamespace(
            num_reqs=3,
            num_tokens=21,
            req_ids=["d0", "p_fallback", "b1"],
            is_prefilling_np=np.array([False, True, True], dtype=bool),
            idx_mapping_np=np.array([0, 1, 2], dtype=np.intp),
            query_start_loc_np=np.array([0, 1, 5, 21], dtype=np.int32),
            query_start_loc=torch.tensor([0, 1, 5, 21], dtype=torch.int32),
            prefill_len_np=np.array([200, 4, 256], dtype=np.int32),
            num_computed_tokens_np=np.array([250, 0, 240], dtype=np.int32),
            num_computed_prefill_tokens_np=np.array([200, 0, 240], dtype=np.int32),
            num_draft_tokens_per_req=None,
            num_scheduled_tokens=np.array([1, 4, 16], dtype=np.int32),
            max_query_len=None,
            positions=torch.arange(21, dtype=torch.int64),
            seq_lens=torch.tensor([251, 4, 256], dtype=torch.int32),
            seq_lens_cpu_upper_bound=torch.tensor([251, 4, 256], dtype=torch.int32),
            prompt_lens=None,
            input_ids=torch.arange(21, dtype=torch.int32),
        ),
    )
    handled2 = state._prepare_boundary_skip_batch(
        batch_mixed_mm,
        CUDAGraphMode.NONE,
        (
            torch.zeros((3, 8), dtype=torch.int32),
            torch.zeros((3, 16), dtype=torch.int32),
        ),
        torch.arange(21, dtype=torch.int64).unsqueeze(0).expand(2, -1).contiguous(),
        attn_groups=[],
        kv_cache_config=kv_cache_config,
        replay_start=torch.tensor([0, 0, 128], dtype=torch.int32),
    )
    assert handled2 is not None
    sb2 = recorded_batches[-1]
    assert sb2.encoder_run_graph is None
    assert sb2.full_forward_context.cudagraph_runtime_mode == CUDAGraphMode.NONE
    assert sb2.decoder_run_graph is not None

    # Fallback full prefill (`boundary_replay_end == 0`) gathers fallback image
    # embeddings normally while skipping `b1`'s tail image (no cache miss!).
    state.encoder_cache.encoder_outputs["fallback-img"] = torch.full(
        (4, 8), 99.0, dtype=torch.float32
    )
    mm_embeds_mix, is_mm_mix = state.gather_mm_embeddings(batch_mixed_mm)
    assert len(mm_embeds_mix) == 1
    assert torch.equal(mm_embeds_mix[0], torch.full((4, 8), 99.0))
    expected_mix_mask = torch.zeros(21, dtype=torch.bool)
    expected_mix_mask[1:5] = True
    assert torch.equal(is_mm_mix, expected_mix_mask)

    # 3. Defense-in-depth in `_forward_with_boundary_skip`: when `inputs_embeds`
    #    forces the eager branch even under a PIECEWISE padded `full_forward_context`,
    #    L0..19 executes under `CUDAGraphMode.NONE` with sliced `is_padding`.
    _patch_cpu_mhc_helpers(monkeypatch)
    toy_m = _make_toy_v4_model(num_layers=4, boundary_layer=2, hidden=16, window=8)
    assert toy_m.boundary_cache is not None
    bs = toy_m.boundary_cache.block_size
    b_slots = torch.arange(bs, bs + 2, dtype=torch.int64)
    toy_m.boundary_cache.store(
        torch.zeros((2, 4, 16), dtype=torch.bfloat16),
        torch.full((2, 4), 0.25, dtype=torch.bfloat16),
        b_slots,
    )
    seen_fc: dict[str, Any] = {}
    orig_l0 = toy_m.layers[0]

    class _RecordFCLayer(torch.nn.Module):
        def forward(self, *args, **kwargs):
            fc = dsv41_model.get_forward_context()
            seen_fc["mode"] = fc.cudagraph_runtime_mode
            seen_fc["is_padding"] = (
                None if fc.is_padding is None else fc.is_padding.clone()
            )
            return orig_l0(*args, **kwargs)

    toy_m.layers[0] = _RecordFCLayer()
    padded_fc = ForwardContext(
        no_compile_layers={},
        attn_metadata=cast(
            Any, {"req_ids_per_row": torch.tensor([1, 1], dtype=torch.int64)}
        ),
        dp_metadata=None,
        slot_mapping={},
        cudagraph_runtime_mode=CUDAGraphMode.PIECEWISE,
        is_padding=torch.tensor([False, False, True, True], dtype=torch.bool),
    )
    toy_m.set_boundary_skip_batch(
        BoundarySkipBatch(
            boundary_rows=torch.tensor([2, 3], dtype=torch.int64),
            boundary_slots=b_slots,
            full_rows=torch.tensor([0, 1], dtype=torch.int64),
            full_req_indices=torch.tensor([0], dtype=torch.int64),
            full_forward_context=padded_fc,
            encoder_run_graph=lambda _x: (_ for _ in ()).throw(
                AssertionError(
                    "encoder_run_graph must not run when inputs_embeds != None"
                )
            ),
        )
    )
    step_embeds = torch.ones((4, 16), dtype=torch.bfloat16)
    with dsv41_model.override_forward_context(
        _make_fc(torch.tensor([1, 1, 2, 2], dtype=torch.int64))
    ):
        toy_m(
            torch.tensor([10, 11, 20, 21], dtype=torch.int64),
            torch.tensor([0, 1, 4, 5], dtype=torch.int64),
            None,
            inputs_embeds=step_embeds,
        )
    assert seen_fc["mode"] == CUDAGraphMode.NONE
    assert seen_fc["is_padding"].tolist() == [False, False]


def test_scheduler_metadata_only_feature_fails_closed_with_retryable_error():
    """A metadata-only feature that reaches local ViT scheduling (e.g. after KV
    load recompute or partial boundary coverage) must always fail closed with a
    structured retryable `RequestError`, even if `allow_missing_mm_embeddings`
    is False."""
    from vllm.multimodal.inputs import MultiModalFeatureSpec, PlaceholderRange
    from vllm.v1.core.sched.scheduler import Scheduler

    scheduler = object.__new__(Scheduler)
    scheduler.vllm_config = cast(
        Any,
        SimpleNamespace(
            model_config=SimpleNamespace(
                multimodal_config=SimpleNamespace(allow_missing_mm_embeddings=False),
            )
        ),
    )
    scheduler.is_encoder_decoder = False
    scheduler._ec_metadata_resolver = None
    scheduler.encoder_cache_mismatch_reqs = set()
    scheduler._encoder_input_error_reqs = {}

    feature = MultiModalFeatureSpec(
        data=None,
        modality="image",
        identifier="uuid:img-decode-1",
        mm_position=PlaceholderRange(offset=4, length=16),
        mm_hash="uuid:img-decode-1",
        is_metadata_only=True,
    )
    req = cast(
        Any,
        SimpleNamespace(
            request_id="req-meta-fail",
            mm_features=[feature],
        ),
    )

    assert scheduler._fail_on_missing_encoder_input(req, 0) is True
    assert "req-meta-fail" in scheduler.encoder_cache_mismatch_reqs
    err = scheduler._encoder_input_error_reqs["req-meta-fail"]
    assert err.code == "missing_encoder_input"
    assert err.retryable is True
    assert "uuid:img-decode-1" in err.message


def test_boundary_cache_store_sparse_slots_and_tp1_padding():
    """Verify `DeepseekV4BoundaryCache.store` handles TP=1 (`block_size=1`,
    `pad_bytes=496 > 256`), sparse valid tail slots, null-block slots (< block_size),
    and `PAD_SLOT_ID` (-1) cleanly on both CPU and CUDA (Triton fast path)."""
    from vllm.models.deepseek_v41.boundary_cache import DeepseekV4BoundaryCache

    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))

    for dev in devices:
        for tp_size, tp_rank in ((1, 0), (4, 2)):
            bc = DeepseekV4BoundaryCache(
                hidden_size=5120,
                hc_mult=4,
                window_size=128,
                model_dtype=torch.bfloat16,
                prefix=f"test_store_{dev.type}_{tp_size}_{tp_rank}",
                tp_size=tp_size,
                tp_rank=tp_rank,
                max_block_size=32,
                register_context=False,
            )
            num_blocks = 64
            kv = torch.full(
                (num_blocks, bc.local_shards, bc.block_size, bc.row_bytes),
                0xAB,
                dtype=torch.uint8,
                device=dev,
            )
            kv[0].zero_()
            bc.bind_kv_cache(kv)

            num_tokens = 32
            res = torch.randn(num_tokens, 4, 5120, dtype=torch.bfloat16, device=dev)
            pm = torch.randn(num_tokens, 4, dtype=torch.float32, device=dev)
            slots = torch.full((num_tokens,), -1, dtype=torch.int64, device=dev)
            slots[2] = 0
            valid_slots = torch.arange(
                bc.block_size, bc.block_size + 6, dtype=torch.int64, device=dev
            )
            slots[-6:] = valid_slots

            bc.store(res, pm, slots)
            assert int(kv[0].sum().item()) == 0
            loaded_res, loaded_pm = bc.load_full(
                valid_slots,
                all_gather_fn=(
                    (lambda t, dim: t) if tp_size > 1 else None
                ),
            )
            expected_res = res[-6:, :, bc.hidden_start : bc.hidden_end]
            assert torch.equal(loaded_res, expected_res)
            assert torch.equal(loaded_pm, pm[-6:])

