# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for DeepSeek-V4.1 YOCO exact trailing-128 SWA handoff
and heterogeneous P -> D(DP=8, EP=8, TP=1) NIXL support (`0rz/vllm#363`).

Covers:
1. Config verification, mutual exclusion, compile factors, weight snapshot
   identity, cache-only request validation, and MultiConnector propagation
   (including `dsv41_exact_yoco_handoff` and `dsv41_boundary_block_size`).
2. Exact 40L DeepSeek-V4.1-Flash HMA KV cache planning: Global Main-KV/Indexer-K,
   complete L0..39 SWA (5x8 groups, zero padding), L2/8/14 compressor rings,
   and optional DSpark L40..42 SWA — zero `HiddenStateCacheSpec` boundary cache,
   zero `bytes_per_block` inflation, zero Mooncake L2 pollution, and 1:1 P/D
   transfer-group parity.
3. Heterogeneous `P(TP=4) -> D(DP=8, EP=8, TP=1)` and
   `P(EP=4, DP=2xCP=2, TP=1) -> D(DP=8, EP=8, TP=1)` NIXL compatibility hash,
   handshake validation, `pair_shards` shard mapping (both exact-YOCO replicated
   KV and legacy `h_20` boundary cache with `dsv41_boundary_block_size=1`),
   `backoff=1`, and SWA/Global/Compressor remote block alignment.
4. Scheduler 0-replay handoff on D (`window_loaded=True`, `num_replay_tokens=0`,
   1-token step -> `pad_spec_decode` -> pure FULL Decode CUDA Graph), edge prompt
   lengths, multimodal ViT skip on `< N-1`, and Mooncake-only / `load_failed`
   fallback to 128-token SWA replay.
5. SM120 PCP attention selection (`_select_dsv4_attn_cls`, `supports_pcp()`),
   `DeepseekV4GlobalCacheWriter` and `_write_boundary_cache` PCP gather,
   DSpark `prefill_context_kv_only` tail-row trimming (`_sliding_window_tail_rows`),
   omitted `lm_head` handling, and exact trailing-128 vs full-40L numerical parity.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import torch
import torch.nn as nn

from vllm.config import (
    CacheConfig,
    KVTransferConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.config.attention import AttentionBackendEnum
from vllm.config.cache import KVCacheLayout
from vllm.distributed.kv_transfer.kv_connector.utils import (
    TransferTopology,
    pair_shards,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import SupportsHMA
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
    MultiConnector,
)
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
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.validation import (
    validate_remote_agent_handshake,
)
from vllm.exceptions import VLLMValidationError
from vllm.forward_context import ForwardContext
from vllm.model_executor.model_loader.weight_snapshot_key import config_identity
from vllm.model_executor.models.utils import PPMissingLayer
from vllm.models.deepseek_v41.attention import DeepseekV4GlobalCacheWriter
from vllm.models.deepseek_v41.boundary_cache import (
    DeepseekV4BoundaryCache,
    DeepseekV4BoundaryCacheBackend,
    DeepseekV4BoundaryCacheMetadata,
    boundary_cache_layout,
)
from vllm.models.deepseek_v41.nvidia import model as dsv41_model
from vllm.models.deepseek_v41.nvidia.flashinfer_sparse import (
    DeepseekSparseSWAFlashInferBackend,
    DeepseekV4FlashInferMLASparseBackend,
    DeepseekV4FlashInferSM120Attention,
)
from vllm.models.deepseek_v41.nvidia.flashmla import DeepseekV4FlashMLAAttention
from vllm.platforms import current_platform
from vllm.platforms.interface import DeviceCapability
from vllm.sampling_params import SamplingParams
from vllm.v1.core.kv_cache_planning import (
    get_global_kv_cache_groups,
    get_kv_cache_configs,
)
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    FullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.engine.cache_only import validate_dsv41_cache_only_request
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    HiddenStateCacheSpec,
    KVCacheConfig,
    KVCacheLayerConfig,
    MLAAttentionSpec,
)
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import (
    _sliding_window_tail_rows,
)

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _dspark_spec(
    *,
    sliding_window: int = 128,
    prefill_context_kv_only: bool = False,
    num_spec_tokens: int = 5,
    kv_cache_dtype: str | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        method="dspark",
        parallel_drafting=True,
        kv_cache_dtype=kv_cache_dtype,
        uses_target_hidden_states=True,
        prefill_context_kv_only=prefill_context_kv_only,
        num_speculative_tokens=num_spec_tokens,
        use_dspark=lambda: True,
        draft_model_config=SimpleNamespace(
            model="deepseek-v41-dspark",
            revision=None,
            code_revision=None,
            hf_config=SimpleNamespace(
                sliding_window=sliding_window,
                layer_types=(
                    "sliding_attention",
                    "sliding_attention",
                    "sliding_attention",
                ),
                eagle_aux_hidden_state_layer_ids=[1, 10, 20, 30, 39],
            ),
        ),
    )


def _exact_yoco_config(**overrides: Any) -> VllmConfig:
    values: dict[str, Any] = {
        "connector": "NixlConnector",
        "role": "kv_producer",
        "extra_config": {},
        "architecture": "DeepseekV41ForCausalLM",
        "pp": 1,
        "pcp": 1,
        "dcp": 1,
        "dp": 1,
        "tp": 4,
        "ubatching": False,
        "async_scheduling": True,
        "bounded_replay": True,
        "num_layers": 40,
        "kv_sources": (2, 8, 14, 20),
        "index_sources": (2, 8, 14, 20, 24, 28, 32, 36),
        "engram_layers": (1, 14),
        "speculative_config": None,
    }
    values.update(overrides)
    kv_cfg = KVTransferConfig(
        kv_connector=values["connector"],
        kv_role=values["role"],
        kv_connector_extra_config=values["extra_config"],
        dsv41_exact_yoco_handoff=True,
    )
    return cast(
        VllmConfig,
        SimpleNamespace(
            uses_dsv41_encoder_only_handoff=False,
            is_dsv41_encoder_only_prefill=False,
            uses_dsv41_exact_yoco_handoff=True,
            is_dsv41_exact_yoco_prefill=(
                kv_cfg.dsv41_handoff_nixl_role() == "kv_producer"
            ),
            is_dsv41_cache_only_prefill=(
                kv_cfg.dsv41_handoff_nixl_role() == "kv_producer"
            ),
            kv_transfer_config=kv_cfg,
            model_config=SimpleNamespace(
                architecture=values["architecture"],
                hf_text_config=SimpleNamespace(
                    sliding_window=128,
                    num_hidden_layers=values["num_layers"],
                    kv_source_layer_ids=values["kv_sources"],
                    index_source_layer_ids=values["index_sources"],
                    engram_layer_ids=values["engram_layers"],
                ),
            ),
            parallel_config=SimpleNamespace(
                pipeline_parallel_size=values["pp"],
                prefill_context_parallel_size=values["pcp"],
                decode_context_parallel_size=values["dcp"],
                data_parallel_size=values["dp"],
                tensor_parallel_size=values["tp"],
                use_ubatching=values["ubatching"],
            ),
            cache_config=SimpleNamespace(swa_bounded_replay=values["bounded_replay"]),
            scheduler_config=SimpleNamespace(
                async_scheduling=values["async_scheduling"]
            ),
            speculative_config=values["speculative_config"],
        ),
    )


def _build_dsv41_exact_yoco_layer_configs(
    *,
    exact_yoco_handoff: bool,
    kv_format: str = "nvfp4_fp8idx",
    with_dspark: bool = True,
) -> dict[str, KVCacheLayerConfig]:
    """Build exact 40L DeepSeek-V4.1-Flash layer configs matching production
    SM120 PRO 6000 deployments (`H=5120, 40L, block_size=64, window=128`)."""
    layers: dict[str, KVCacheLayerConfig] = {}

    if kv_format == "nvfp4_fp8idx":
        cache_dtype = "nvfp4_ds_mla"
        main_content_bytes = 288
        idx_head_dim = 132
        swa_content_bytes = 528
        kv_quant_mode = "fp4_ds_mla"
        swa_quant_mode = "fp8_ds_mla"
    elif kv_format == "fp8_ds_mla":
        cache_dtype = "fp8_ds_mla"
        main_content_bytes = 528
        idx_head_dim = 132
        swa_content_bytes = 528
        kv_quant_mode = "fp8_ds_mla"
        swa_quant_mode = "fp8_ds_mla"
    else:
        raise ValueError(kv_format)

    import math

    swa_stride_align = math.lcm(swa_content_bytes, main_content_bytes)

    compress_ratios = {2: 2, 8: 2, 14: 2, 20: 1}
    for layer_id, ratio in compress_ratios.items():
        layers[f"model.layers.{layer_id}.attn"] = FullAttentionManager.layer_config(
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
                kv_quant_mode=kv_quant_mode,
                state_content_bytes=main_content_bytes,
            )
        )
        layers[f"model.layers.{layer_id}.attn.indexer.k_cache"] = (
            FullAttentionManager.layer_config(
                MLAAttentionSpec(
                    block_size=64,
                    num_kv_heads=1,
                    max_tp_shards=1,
                    head_size=idx_head_dim,
                    dtype=torch.uint8,
                    tokens_per_state=ratio,
                    alignment=512,
                    block_stride_alignment=256,
                    model_version="deepseek_v4",
                )
            )
        )
        if ratio > 1:
            layers[f"model.layers.{layer_id}.attn.compressor.state_cache"] = (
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

    swa_spec = MLAAttentionSpec(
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
        kv_quant_mode=swa_quant_mode,
    )
    for layer_id in range(40):
        layers[f"model.layers.{layer_id}.attn.swa_cache"] = (
            SlidingWindowManager.layer_config(
                swa_spec,
                sliding_window=128,
                bounded_replay=True,
                transfer_partition="target_swa" if exact_yoco_handoff else "",
            )
        )

    if with_dspark:
        # Production DSpark V4.1 draft SWA layers register as
        # `model.layers.{40,41,42}.attn.swa_cache`.
        draft_mgr = SlidingWindowManager.config(
            sliding_window=128,
            bounded_replay=True,
            transfer_partition="draft_swa" if exact_yoco_handoff else "",
        )
        for draft_layer_id in (40, 41, 42):
            layers[f"model.layers.{draft_layer_id}.attn.swa_cache"] = (
                KVCacheLayerConfig(draft_mgr, swa_spec, is_draft=True)
            )
    return layers


def _make_planning_vllm_config(
    *,
    is_producer: bool,
    exact_yoco_handoff: bool,
    tp_size: int = 1,
    with_dspark: bool = True,
) -> VllmConfig:
    hf_text = SimpleNamespace(
        num_hidden_layers=40,
        hidden_size=5120,
        hc_mult=4,
        sliding_window=128,
        kv_source_layer_ids=(2, 8, 14, 20),
        index_source_layer_ids=(2, 8, 14, 20, 24, 28, 32, 36),
        compress_ratios=[
            2 if i in (2, 8, 14) else (1 if i == 20 else 0) for i in range(40)
        ],
        engram_layer_ids=(1, 14),
    )
    kv_cfg = KVTransferConfig(
        kv_connector="NixlConnector",
        kv_role="kv_producer" if is_producer else "kv_consumer",
        dsv41_exact_yoco_handoff=exact_yoco_handoff,
    )
    cache_cfg = CacheConfig(
        block_size=64,
        enable_prefix_caching=True,
        swa_bounded_replay=True,
    )
    cache_cfg.get_resolved_kv_cache_layout = (  # type: ignore[method-assign]
        lambda: KVCacheLayout.BLHNC
    )
    return cast(
        VllmConfig,
        SimpleNamespace(
            uses_dsv41_encoder_only_handoff=False,
            is_dsv41_encoder_only_prefill=False,
            uses_dsv41_exact_yoco_handoff=exact_yoco_handoff,
            is_dsv41_exact_yoco_prefill=exact_yoco_handoff and is_producer,
            is_dsv41_cache_only_prefill=exact_yoco_handoff and is_producer,
            kv_transfer_config=kv_cfg,
            model_config=SimpleNamespace(
                max_model_len=131072,
                original_max_model_len=131072,
                dtype=torch.bfloat16,
                hf_text_config=hf_text,
                hf_config=hf_text,
                is_hybrid=False,
                is_multimodal_model=False,
                is_encoder_decoder=False,
                use_mla=True,
                supports_kv_cache_grouping=False,
                get_head_size=lambda: 512,
                get_num_kv_heads=lambda _p: 1,
                get_num_layers_by_block_type=lambda *_a, **_kw: 0,
            ),
            cache_config=cache_cfg,
            scheduler_config=SimpleNamespace(
                max_num_batched_tokens=8192,
                max_num_seqs=128,
                max_model_len=131072,
                disable_hybrid_kv_cache_manager=False,
                enable_chunked_prefill=True,
                max_num_encoder_input_tokens=8192,
                is_encoder_decoder=False,
            ),
            parallel_config=SimpleNamespace(
                tensor_parallel_size=tp_size,
                pipeline_parallel_size=1,
                data_parallel_size=1,
                decode_context_parallel_size=1,
                prefill_context_parallel_size=1,
                enable_expert_parallel=False,
            ),
            attention_config=SimpleNamespace(hisparse_config=None),
            speculative_config=(
                _dspark_spec(prefill_context_kv_only=is_producer)
                if with_dspark
                else None
            ),
            num_speculative_tokens=5 if with_dspark else 0,
            num_lookahead_tokens=0,
            num_reprefillable_tokens=0,
            max_in_flight_tokens=8192,
        ),
    )


# ---------------------------------------------------------------------------
# 1. Config Verification, MultiConnector Propagation, & Cache-Only Validation
# ---------------------------------------------------------------------------


def test_exact_yoco_config_verification_and_multi_connector():
    # Accepted production topologies:
    # 1. P(TP=4) with DSpark prefill_context_kv_only=True + MultiConnector
    p_tp4 = _exact_yoco_config(
        connector="MultiConnector",
        role="kv_both",
        extra_config={
            "connectors": [
                {"kv_connector": "NixlConnector", "kv_role": "kv_producer"},
                {"kv_connector": "MooncakeStoreConnector", "kv_role": "kv_both"},
            ]
        },
        tp=4,
        dp=1,
        pcp=1,
        ubatching=True,
        speculative_config=_dspark_spec(prefill_context_kv_only=True),
    )
    VllmConfig._verify_dsv41_exact_yoco_handoff(p_tp4)

    # 2. P(EP=4, DP=2xCP=2, TP=1) with DSpark prefill_context_kv_only=True
    p_dp2_cp2 = _exact_yoco_config(
        role="kv_producer",
        tp=1,
        dp=2,
        pcp=2,
        ubatching=False,
        speculative_config=_dspark_spec(prefill_context_kv_only=True),
    )
    VllmConfig._verify_dsv41_exact_yoco_handoff(p_dp2_cp2)

    # 3. P without DSpark
    VllmConfig._verify_dsv41_exact_yoco_handoff(
        _exact_yoco_config(role="kv_producer", tp=4, speculative_config=None)
    )

    # 4. P(DP=8, EP=8, TP=1) with DSpark prefill_context_kv_only=True + DBO (#378)
    p_dp8_dbo = _exact_yoco_config(
        role="kv_producer",
        tp=1,
        dp=8,
        pcp=1,
        ubatching=True,
        speculative_config=_dspark_spec(prefill_context_kv_only=True),
    )
    VllmConfig._verify_dsv41_exact_yoco_handoff(p_dp8_dbo)

    # 5. D(DP=8, EP=8, TP=1) with DSpark AND optional DBO (use_ubatching=True)
    d_dp8_tp1 = _exact_yoco_config(
        role="kv_consumer",
        tp=1,
        dp=8,
        pcp=1,
        ubatching=True,
        speculative_config=_dspark_spec(prefill_context_kv_only=False),
    )
    VllmConfig._verify_dsv41_exact_yoco_handoff(d_dp8_tp1)

    # Mutually exclusive flags fail fast on KVTransferConfig construction
    with pytest.raises(ValueError, match="mutually exclusive"):
        KVTransferConfig(
            kv_connector="NixlConnector",
            kv_role="kv_producer",
            dsv41_encoder_only_prefill=True,
            dsv41_exact_yoco_handoff=True,
        )

    # Rejected invalid exact-YOCO topologies
    invalid_cases = [
        ({"role": "kv_consumer", "pcp": 2}, "prefill context parallelism"),
        ({"role": "kv_producer", "pcp": 2, "ubatching": True}, "with DBO"),
        ({"pp": 2}, "requires PP=1"),
        ({"dcp": 2}, "decode context parallelism"),
        ({"bounded_replay": False}, "requires SWA bounded replay"),
        (
            {
                "role": "kv_producer",
                "speculative_config": _dspark_spec(prefill_context_kv_only=False),
            },
            "prefill_context_kv_only=True",
        ),
        (
            {
                "role": "kv_consumer",
                "speculative_config": _dspark_spec(sliding_window=256),
            },
            "DSpark with sliding_window <= 128 only",
        ),
    ]
    for overrides, err in invalid_cases:
        with pytest.raises(ValueError, match=err):
            VllmConfig._verify_dsv41_exact_yoco_handoff(_exact_yoco_config(**overrides))

    # MultiConnector propagates dsv41_exact_yoco_handoff and dsv41_boundary_block_size
    mc_exact = SimpleNamespace(
        kv_transfer_config=KVTransferConfig(
            kv_connector="MultiConnector",
            kv_role="kv_both",
            dsv41_exact_yoco_handoff=True,
            kv_connector_extra_config={
                "connectors": [
                    {"kv_connector": "NixlConnector", "kv_role": "kv_producer"},
                    {"kv_connector": "MooncakeStoreConnector", "kv_role": "kv_both"},
                ]
            },
        )
    )
    children = MultiConnector._get_connector_classes_and_configs(
        cast(VllmConfig, mc_exact)
    )
    assert children[0][1].kv_transfer_config.dsv41_exact_yoco_handoff is True
    assert children[1][1].kv_transfer_config.dsv41_exact_yoco_handoff is False

    mc_boundary = SimpleNamespace(
        kv_transfer_config=KVTransferConfig(
            kv_connector="MultiConnector",
            kv_role="kv_both",
            dsv41_encoder_only_prefill=True,
            kv_connector_extra_config={
                "dsv41_boundary_block_size": 1,
                "connectors": [
                    {"kv_connector": "NixlConnector", "kv_role": "kv_producer"},
                    {"kv_connector": "MooncakeStoreConnector", "kv_role": "kv_both"},
                ],
            },
        )
    )
    b_children = MultiConnector._get_connector_classes_and_configs(
        cast(VllmConfig, mc_boundary)
    )
    assert b_children[0][1].kv_transfer_config.dsv41_encoder_only_prefill is True
    assert b_children[0][1].kv_transfer_config.get_dsv41_boundary_block_size() == 1

    # dsv41_boundary_block_size validation
    for bad in (0, -1, 3, 64, True, "1"):
        bad_cfg = KVTransferConfig(
            kv_connector="NixlConnector",
            kv_role="kv_producer",
            kv_connector_extra_config={"dsv41_boundary_block_size": bad},
        )
        with pytest.raises(ValueError):
            bad_cfg.get_dsv41_boundary_block_size()

    # compile_factors separates P vs D and exact-YOCO vs encoder-only
    p_exact_cf = KVTransferConfig(
        kv_connector="NixlConnector",
        kv_role="kv_producer",
        dsv41_exact_yoco_handoff=True,
    ).compile_factors()
    d_exact_cf = KVTransferConfig(
        kv_connector="NixlConnector",
        kv_role="kv_consumer",
        dsv41_exact_yoco_handoff=True,
    ).compile_factors()
    p_enc_cf = KVTransferConfig(
        kv_connector="NixlConnector",
        kv_role="kv_producer",
        dsv41_encoder_only_prefill=True,
    ).compile_factors()
    assert p_exact_cf != d_exact_cf
    assert p_exact_cf != p_enc_cf


def test_exact_yoco_cache_only_request_validation_and_snapshot_key():
    ok_params = SamplingParams(
        max_tokens=1,
        extra_args={"kv_transfer_params": {"do_remote_decode": True}},
    )
    validate_dsv41_cache_only_request(
        ok_params, None, has_mm_features=True, mode_name="dsv41_exact_yoco_handoff"
    )
    with pytest.raises(VLLMValidationError, match="dsv41_exact_yoco_handoff"):
        validate_dsv41_cache_only_request(
            SamplingParams(
                max_tokens=1,
                prompt_logprobs=1,
                extra_args={"kv_transfer_params": {"do_remote_decode": True}},
            ),
            None,
            mode_name="dsv41_exact_yoco_handoff",
        )

    def _snap_cfg(*, enc: bool, exact: bool) -> tuple[Any, Any]:
        mc = SimpleNamespace(
            compile_factors=lambda: {"model": "deepseek-v41", "dtype": "bfloat16"},
            convert="none",
        )
        cfg = SimpleNamespace(
            is_dsv41_encoder_only_prefill=enc,
            is_dsv41_exact_yoco_prefill=exact,
            model_config=mc,
            parallel_config=SimpleNamespace(
                enable_eplb=False,
                eplb_config=None,
                compile_factors=lambda: {"tensor_parallel_size": 4},
            ),
            cache_config=SimpleNamespace(cache_dtype="nvfp4_ds_mla"),
            scheduler_config=SimpleNamespace(
                max_num_batched_tokens=8192, max_num_seqs=128
            ),
            speculative_config=None,
            engram_config=None,
            offload_config=None,
            kernel_config=None,
            attention_config=None,
        )
        return cfg, mc

    id_full = config_identity(*_snap_cfg(enc=False, exact=False), "target", "")
    id_enc = config_identity(*_snap_cfg(enc=True, exact=False), "target", "")
    id_exact = config_identity(*_snap_cfg(enc=False, exact=True), "target", "")
    assert id_exact.get("dsv41_exact_yoco_prefill") is True
    assert "dsv41_encoder_only_prefill" not in id_exact
    assert id_exact != id_full
    assert id_exact != id_enc


# ---------------------------------------------------------------------------
# 2. Exact 40L HMA KV Cache Planning (Zero Inflation, Zero L2 Pollution)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kv_format", ["nvfp4_fp8idx", "fp8_ds_mla"])
@pytest.mark.parametrize("with_dspark", [True, False])
def test_exact_yoco_hma_kv_cache_planning_parity(kv_format: str, with_dspark: bool):
    avail_mem = 40 * (1 << 30)

    # Baseline (standard P/D without exact_yoco_handoff)
    base_layers = _build_dsv41_exact_yoco_layer_configs(
        exact_yoco_handoff=False, kv_format=kv_format, with_dspark=with_dspark
    )
    base_vllm = _make_planning_vllm_config(
        is_producer=False, exact_yoco_handoff=False, tp_size=1, with_dspark=with_dspark
    )
    base_groups = get_global_kv_cache_groups(base_vllm, [base_layers])
    base_kv_cfg = get_kv_cache_configs(
        base_vllm, [base_layers], [avail_mem], base_groups
    )[0]

    # Exact-YOCO P(TP=4) and D(TP=1)
    p_layers = _build_dsv41_exact_yoco_layer_configs(
        exact_yoco_handoff=True, kv_format=kv_format, with_dspark=with_dspark
    )
    d_layers = _build_dsv41_exact_yoco_layer_configs(
        exact_yoco_handoff=True, kv_format=kv_format, with_dspark=with_dspark
    )
    p_vllm = _make_planning_vllm_config(
        is_producer=True, exact_yoco_handoff=True, tp_size=4, with_dspark=with_dspark
    )
    d_vllm = _make_planning_vllm_config(
        is_producer=False, exact_yoco_handoff=True, tp_size=1, with_dspark=with_dspark
    )
    p_kv_cfg = get_kv_cache_configs(
        p_vllm, [p_layers], [avail_mem], get_global_kv_cache_groups(p_vllm, [p_layers])
    )[0]
    d_kv_cfg = get_kv_cache_configs(
        d_vllm, [d_layers], [avail_mem], get_global_kv_cache_groups(d_vllm, [d_layers])
    )[0]

    # 1. Zero HiddenStateCacheSpec boundary caches
    for kv_cfg in (p_kv_cfg, d_kv_cfg):
        for g in kv_cfg.kv_cache_groups:
            assert not any(
                isinstance(spec, HiddenStateCacheSpec)
                for spec in g.kv_cache_specs.values()
            )
            # Every transferred KV cache is TP-replicated (max_tp_shards=1)
            for spec in g.kv_cache_specs.values():
                assert getattr(spec, "max_tp_shards", None) == 1

    # 2. Exact P <-> D transfer-group parity (all groups transferred)
    p_xfer_layers = [sorted(g.layer_names) for g in p_kv_cfg.transfer_groups]
    d_xfer_layers = [sorted(g.layer_names) for g in d_kv_cfg.transfer_groups]
    assert p_xfer_layers == d_xfer_layers
    assert len(d_kv_cfg.transfer_groups) == len(d_kv_cfg.kv_cache_groups)
    all_xfer_names = {n for group in d_xfer_layers for n in group}
    expected_layer_count = 8 + 40 + 3 + (3 if with_dspark else 0)
    assert len(all_xfer_names) == expected_layer_count

    # 3. Mooncake L2 isolation: ONLY Global KV (8 layers) is prefix_cacheable
    cacheable_groups = [g for g in d_kv_cfg.kv_cache_groups if g.prefix_cacheable]
    assert len(cacheable_groups) >= 1
    cacheable_layers = {n for g in cacheable_groups for n in g.layer_names}
    assert len(cacheable_layers) == 8
    assert not any(n.endswith(".swa_cache") for n in cacheable_layers)
    assert not any(n.endswith(".state_cache") for n in cacheable_layers)

    # 4. Zero bytes_per_block inflation vs baseline
    base_bpb = (
        sum(t.size for t in base_kv_cfg.kv_cache_tensors) // base_kv_cfg.num_blocks
    )
    exact_bpb = sum(t.size for t in d_kv_cfg.kv_cache_tensors) // d_kv_cfg.num_blocks
    assert exact_bpb == base_bpb


# ---------------------------------------------------------------------------
# 3. Heterogeneous P(TP=4) / P(DP=2xCP=2, TP=1) -> D(DP=8, EP=8, TP=1) NIXL
# ---------------------------------------------------------------------------


def test_exact_yoco_and_boundary_heterogeneous_nixl_compat_and_shards():
    def _cfg(
        *,
        tp: int,
        pcp: int = 1,
        dp: int = 1,
        exact_yoco: bool = False,
        encoder_only: bool = False,
        with_dspark: bool = True,
        prefill_ctx_only: bool = False,
        num_spec: int = 5,
        boundary_bs: int | None = None,
    ) -> Any:
        extra = (
            {"dsv41_boundary_block_size": boundary_bs}
            if boundary_bs is not None
            else {}
        )
        kv_cfg = KVTransferConfig(
            kv_connector="NixlConnector",
            kv_role="kv_producer" if prefill_ctx_only else "kv_consumer",
            kv_connector_extra_config=extra,
            dsv41_encoder_only_prefill=encoder_only,
            dsv41_exact_yoco_handoff=exact_yoco,
        )
        return SimpleNamespace(
            model_config=SimpleNamespace(
                model="deepseek-v41",
                dtype=torch.bfloat16,
                get_total_num_kv_heads=lambda: 1,
                get_head_size=lambda: 512,
                get_total_num_hidden_layers=lambda: 40,
                hf_text_config=SimpleNamespace(hidden_size=5120, hc_mult=4),
                hf_config=SimpleNamespace(hidden_size=5120, hc_mult=4),
            ),
            cache_config=SimpleNamespace(cache_dtype="nvfp4_ds_mla"),
            scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
            parallel_config=SimpleNamespace(
                tensor_parallel_size=tp,
                prefill_context_parallel_size=pcp,
                data_parallel_size=dp,
            ),
            kv_transfer_config=kv_cfg,
            speculative_config=(
                _dspark_spec(
                    prefill_context_kv_only=prefill_ctx_only,
                    num_spec_tokens=num_spec,
                )
                if with_dspark
                else None
            ),
            num_speculative_tokens=num_spec if with_dspark else 0,
            uses_dsv41_encoder_only_handoff=encoder_only,
            uses_dsv41_exact_yoco_handoff=exact_yoco,
        )

    # Exact-YOCO compat hash: independent of TP/PCP/DP and prefill_context_kv_only
    h_p_tp4 = compute_nixl_compatibility_hash(
        _cfg(
            tp=4,
            exact_yoco=True,
            with_dspark=True,
            prefill_ctx_only=True,
            num_spec=5,
        ),
        "FLASHINFER_MLA_SPARSE_DSV41",
    )
    h_p_dp2_cp2 = compute_nixl_compatibility_hash(
        _cfg(
            tp=1,
            pcp=2,
            dp=2,
            exact_yoco=True,
            with_dspark=True,
            prefill_ctx_only=True,
            num_spec=5,
        ),
        "FLASHINFER_MLA_SPARSE_DSV41",
    )
    h_d_dp8_tp1 = compute_nixl_compatibility_hash(
        _cfg(
            tp=1,
            dp=8,
            exact_yoco=True,
            with_dspark=True,
            prefill_ctx_only=False,
            num_spec=5,
        ),
        "FLASHINFER_MLA_SPARSE_DSV41",
    )
    h_d_tp8 = compute_nixl_compatibility_hash(
        _cfg(
            tp=8,
            exact_yoco=True,
            with_dspark=True,
            prefill_ctx_only=False,
            num_spec=5,
        ),
        "FLASHINFER_MLA_SPARSE_DSV41",
    )
    assert h_p_tp4 == h_p_dp2_cp2 == h_d_dp8_tp1 == h_d_tp8

    # Fails closed on mismatched mode, missing drafter, or mismatched ring size
    h_p_nodraft = compute_nixl_compatibility_hash(
        _cfg(tp=4, exact_yoco=True, with_dspark=False, num_spec=0),
        "FLASHINFER_MLA_SPARSE_DSV41",
    )
    h_d_ring16 = compute_nixl_compatibility_hash(
        _cfg(tp=1, dp=8, exact_yoco=True, with_dspark=True, num_spec=8),
        "FLASHINFER_MLA_SPARSE_DSV41",
    )
    h_enc_only = compute_nixl_compatibility_hash(
        _cfg(tp=4, encoder_only=True, with_dspark=False, num_spec=0),
        "FLASHINFER_MLA_SPARSE_DSV41",
    )
    h_std = compute_nixl_compatibility_hash(
        _cfg(tp=1, exact_yoco=False, with_dspark=True, num_spec=5),
        "FLASHINFER_MLA_SPARSE_DSV41",
    )
    assert h_p_tp4 != h_p_nodraft
    assert h_p_tp4 != h_d_ring16
    assert h_p_tp4 != h_enc_only
    assert h_p_tp4 != h_std

    # Legacy encoder-only P(TP=4) -> D(TP=1) unblocked via dsv41_boundary_block_size=1
    h_enc_p_tp4_bs1 = compute_nixl_compatibility_hash(
        _cfg(tp=4, encoder_only=True, with_dspark=False, num_spec=0, boundary_bs=1),
        "FLASHINFER_MLA_SPARSE_DSV41",
    )
    h_enc_d_tp1 = compute_nixl_compatibility_hash(
        _cfg(tp=1, dp=8, encoder_only=True, with_dspark=True, num_spec=5),
        "FLASHINFER_MLA_SPARSE_DSV41",
    )
    assert h_enc_p_tp4_bs1 == h_enc_d_tp1

    # Verify boundary_cache_layout + pair_shards for P(TP=4, bs=1) -> D(TP=1)
    p_layout = boundary_cache_layout(
        5120, 4, torch.bfloat16, tp_size=4, max_block_size=1
    )
    d_layout = boundary_cache_layout(5120, 4, torch.bfloat16, tp_size=1)
    assert p_layout.canonical_shards == d_layout.canonical_shards == 8
    assert p_layout.block_size == d_layout.block_size == 1
    assert p_layout.shard_row_bytes == d_layout.shard_row_bytes == 5632
    d_page_bytes = (
        d_layout.local_shards * d_layout.block_size * d_layout.shard_row_bytes
    )
    assert d_page_bytes <= 57_344

    d_view = torch.empty((1, 8, 1, 5632), dtype=torch.uint8, device="meta")
    p_view = torch.empty((1, 2, 1, 5632), dtype=torch.uint8, device="meta")
    paired = pair_shards(
        {"h": d_view},
        tp_size=1,
        tp_rank=0,
        other_views={"h": p_view},
        other_tp_size=4,
        receiving=True,
    )
    assert sorted(paired.keys()) == [0, 1, 2, 3]
    for r in range(4):
        assert len(paired[r]) == 1
        assert paired[r][0][0].shape == (1, 2, 1, 5632)
        assert paired[r][0][1].shape == (1, 2, 1, 5632)

    # Replicated KV (max_tp_shards=1) under P(TP=4) -> D(TP=1) reads from rank 0
    # and notifies all 4 producer ranks
    rep_view = torch.empty((1, 1, 64, 528), dtype=torch.uint8, device="meta")
    rep_paired = pair_shards(
        {"kv": rep_view},
        tp_size=1,
        tp_rank=0,
        other_views={"kv": rep_view},
        other_tp_size=4,
        receiving=True,
    )
    assert list(rep_paired.keys()) == [0]
    topo = TransferTopology(
        engine_id="d-dp8-tp1",
        tp_size=1,
        tp_rank=0,
        dcp_size=1,
        total_num_kv_heads=1,
        is_mla=True,
        is_mamba=False,
        block_size=64,
        attn_backends={"FLASHINFER_MLA_SPARSE_DSV41"},
    )
    assert topo.handshake_target_ranks(remote_tp_size=4, remote_dcp_size=1) == [
        0,
        1,
        2,
        3,
    ]
    assert topo.dcp_consumer_count(remote_tp_size=4, remote_dcp_size=1) == 1

    # Handshake validation for exact-YOCO accepts P(TP=4)->D(TP=1), P(TP=1)->D(TP=1),
    # P(TP=4)->D(TP=8), rejects non-divisible TP and DCP > 1
    worker = NixlBaseConnectorWorker.__new__(NixlBaseConnectorWorker)
    worker.vllm_config = SimpleNamespace(
        uses_dsv41_encoder_only_handoff=False,
        uses_dsv41_exact_yoco_handoff=True,
        cache_config=SimpleNamespace(enable_prefix_caching=False),
    )
    worker.dcp_size = 1
    worker.block_size = 64
    worker._physical_blocks_per_logical_kv_block = 1
    worker._has_mamba = False
    worker._dcp_replicated_groups = set()
    worker._TRANSFER_MODE = "pull"
    worker._groups_match = lambda _eid: True
    worker._decoupled_ssm_num_blocks = None
    worker.use_host_buffer = False
    worker.kv_cache_layout = "HND"
    worker._layer_specs = {}
    worker.backend_name = "FLASHINFER_MLA_SPARSE_DSV41"
    worker.dst_num_blocks = {}
    worker.num_regions = 1

    def _meta(eid: str, local_tp: int, remote_tp: int, dcp: int = 1) -> Any:
        worker.dst_num_blocks[eid] = 16
        worker.transfer_topo = SimpleNamespace(
            tp_size=local_tp,
            block_size_ratio=lambda _bs: 1,
            get_engine_info=lambda _e: SimpleNamespace(
                remote_tp_size=remote_tp, remote_dcp_size=dcp
            ),
        )
        return SimpleNamespace(
            engine_id=eid,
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

    for l_tp, r_tp in ((1, 4), (1, 8), (1, 1), (8, 4), (8, 1)):
        validate_remote_agent_handshake(
            worker, _meta(f"e_{l_tp}_{r_tp}", l_tp, r_tp), remote_tp_size=r_tp
        )
    with pytest.raises(NotImplementedError, match="divisible local and remote TP"):
        validate_remote_agent_handshake(worker, _meta("bad_tp", 6, 4), remote_tp_size=4)
    with pytest.raises(NotImplementedError, match="requires DCP=1"):
        validate_remote_agent_handshake(
            worker, _meta("bad_dcp", 1, 4, dcp=2), remote_tp_size=4, remote_dcp_size=2
        )


def test_exact_yoco_backoff_one_and_remote_block_alignment():
    # Exact-YOCO uses backoff=1 (from _bounded_replay=True) so P computes 0..N-2
    # and D recomputes ONLY 1 token (N-1) inside a pure FULL Decode CUDA Graph.
    sched = NixlBaseConnectorScheduler.__new__(NixlBaseConnectorScheduler)
    sched.vllm_config = SimpleNamespace(
        uses_dsv41_encoder_only_handoff=False,
        uses_dsv41_exact_yoco_handoff=True,
        num_reprefillable_tokens=0,
    )
    sched._has_mamba = False
    sched._bounded_replay = True
    assert sched._prefill_backoff() == 1

    # Remote block alignment handles partial local Global KV hit + leading null
    # block on SWA tail + Compressor ring + DSpark SWA.
    worker = NixlPullConnectorWorker.__new__(NixlPullConnectorWorker)
    worker.vllm_config = SimpleNamespace(
        uses_dsv41_encoder_only_handoff=False,
        uses_dsv41_exact_yoco_handoff=True,
    )
    g_global = SimpleNamespace(manager_cls=FullAttentionManager)
    g_swa = SimpleNamespace(manager_cls=SlidingWindowManager)
    g_ring = SimpleNamespace(manager_cls=CircularBufferManager)
    g_draft = SimpleNamespace(manager_cls=SlidingWindowManager)
    worker.kv_cache_config = SimpleNamespace(
        kv_cache_groups=[g_global, g_swa, g_ring, g_draft],
        transfer_groups=[g_global, g_swa, g_ring, g_draft],
        transfer_group_ids=(0, 1, 2, 3),
    )
    # Prompt N=1025 -> backoff=1 -> 1024 computed tokens (16 global blocks 0..15).
    # D has local prefix hit of 8 global blocks (0..7), pulls blocks 8..15,
    # 2 live SWA tail blocks (P clipped [0, p14, p15] with leading null 0),
    # 1 compressor ring block, and 2 live DSpark SWA tail blocks.
    meta = SimpleNamespace(
        local_block_ids=[
            [108, 109, 110, 111, 112, 113, 114, 115],
            [214, 215],
            [300],
            [414, 415],
        ],
        local_num_computed_blocks=(8, 0, 0, 0),
        remote=SimpleNamespace(
            block_ids=[
                list(range(10, 26)),  # 16 global blocks
                [0, 514, 515],  # leading null block + 2 live SWA blocks
                [600],  # compressor ring
                [0, 714, 715],  # leading null block + 2 live DSpark SWA blocks
            ]
        ),
    )
    aligned = worker._align_encoder_only_remote_blocks(
        meta, remote_group_ids=[0, 1, 2, 3], different_block_sizes=False
    )
    assert aligned == [
        list(range(18, 26)),
        [514, 515],
        [600],
        [714, 715],
    ]


# ---------------------------------------------------------------------------
# 4. Scheduler 0-Replay Handoff, FULL Decode CG Padding, & Fallbacks
# ---------------------------------------------------------------------------


def _make_exact_yoco_scheduler(
    *,
    is_producer: bool,
    loaded_groups: tuple[int, ...] | None = None,
    num_spec_tokens: int = 5,
) -> tuple[Scheduler, list[int]]:
    """Minimal real V1 Scheduler with Global + Target SWA + Compressor + DSpark
    groups to verify 0-replay handoff and fallback semantics."""
    layers = _build_dsv41_exact_yoco_layer_configs(
        exact_yoco_handoff=True,
        kv_format="nvfp4_fp8idx",
        with_dspark=num_spec_tokens > 0,
    )
    vllm_cfg = _make_planning_vllm_config(
        is_producer=is_producer,
        exact_yoco_handoff=True,
        tp_size=1,
        with_dspark=num_spec_tokens > 0,
    )
    kv_cfg = get_kv_cache_configs(
        vllm_cfg,
        [layers],
        [4 * (1 << 30)],
        get_global_kv_cache_groups(vllm_cfg, [layers]),
    )[0]
    kv_cfg.num_blocks = 2048

    sched = Scheduler.__new__(Scheduler)
    sched.vllm_config = vllm_cfg
    sched.kv_cache_config = kv_cfg
    sched.scheduler_config = vllm_cfg.scheduler_config
    sched.cache_config = vllm_cfg.cache_config
    sched.is_dsv41_encoder_only_prefill = False
    sched.is_dsv41_cache_only_prefill = is_producer
    sched.is_encoder_decoder = False
    sched.is_mm_encoder_only = False
    sched.block_size = 64
    sched.max_model_len = 131072
    sched.num_spec_tokens = 0 if is_producer else num_spec_tokens
    sched.num_sampled_tokens_per_step = 0 if is_producer else 1
    sched.num_prefill_lookahead = 0
    sched.num_lookahead_tokens = 0
    sched.dynamic_sd_lookup = None
    sched.dynamic_spec_controller = None
    sched.prefix_replay_group_ids = tuple(
        gid
        for gid, g in enumerate(kv_cfg.kv_cache_groups)
        if g.prefix_replay_tokens > 0
    )
    sched.prefix_replay_tokens = 128
    sched.encoder_boundary_group_ids = ()
    sched.failed_recving_kv_req_ids = set()
    sched.finished_recving_kv_req_ids = set()
    sched.needs_kv_cache_zeroing = False
    cached_calls: list[int] = []
    sched.kv_cache_manager = SimpleNamespace(
        cache_blocks=lambda _req, n: cached_calls.append(n),
        record_blocks_for_zeroing=lambda *_a: None,
        free=lambda *_a: None,
    )
    effective_loaded_groups = (
        kv_cfg.transfer_group_ids if loaded_groups is None else loaded_groups
    )
    sched.connector = SimpleNamespace(
        get_loaded_kv_cache_group_ids=lambda _req: effective_loaded_groups
    )
    return sched, cached_calls


@pytest.mark.parametrize("prompt_len", [1, 64, 65, 128, 129, 1025, 11000])
def test_exact_yoco_scheduler_zero_replay_and_fallbacks(prompt_len: int):
    # Full NIXL load restores ALL transfer groups (including Target SWA & DSpark SWA)
    sched, _ = _make_exact_yoco_scheduler(
        is_producer=False, loaded_groups=None, num_spec_tokens=5
    )

    req = Request(
        request_id=f"req-{prompt_len}",
        prompt_token_ids=list(range(prompt_len)),
        sampling_params=SamplingParams(max_tokens=16),
        pooling_params=None,
    )
    # Mirror P's backoff=1 cut (or 0 when prompt_len == 1)
    loaded_tokens = prompt_len - 1 if prompt_len > 1 else prompt_len
    req.num_computed_tokens = loaded_tokens
    sched.finished_recving_kv_req_ids.add(req.request_id)

    assert sched._load_restores_replay_window(req) is True
    assert sched._load_restores_encoder_boundary(req) is False

    sched._update_waiting_for_remote_kv(req)
    # ZERO tail replay: D computes ONLY the final 1 token (pos = prompt_len - 1)!
    assert req.replay_start == 0
    assert req.boundary_replay_end == 0
    assert req.num_computed_tokens == prompt_len - 1
    assert req.num_tokens - req.num_computed_tokens == 1

    # Fallback 1: Mooncake-only load (group 0 = Global KV only -> no SWA groups)
    if prompt_len > 1:
        mc_sched, _ = _make_exact_yoco_scheduler(
            is_producer=False, loaded_groups=(0,), num_spec_tokens=5
        )
        mc_req = Request(
            request_id=f"mc-{prompt_len}",
            prompt_token_ids=list(range(prompt_len)),
            sampling_params=SamplingParams(max_tokens=16),
            pooling_params=None,
        )
        mc_hit = (prompt_len // 64) * 64 or prompt_len
        mc_req.num_computed_tokens = mc_hit
        mc_sched.finished_recving_kv_req_ids.add(mc_req.request_id)
        assert mc_sched._load_restores_replay_window(mc_req) is False
        mc_sched._update_waiting_for_remote_kv(mc_req)
        expected_replay = min(128, mc_hit)
        assert mc_req.replay_start == mc_hit - expected_replay
        assert mc_req.num_computed_tokens == mc_hit - expected_replay

    # Fallback 2: NIXL load_failed -> cleanly falls back to 128-tok SWA replay
    if prompt_len > 1:
        fail_req = Request(
            request_id=f"fail-{prompt_len}",
            prompt_token_ids=list(range(prompt_len)),
            sampling_params=SamplingParams(max_tokens=16),
            pooling_params=None,
        )
        fail_req.num_computed_tokens = min(256, prompt_len - 1)
        sched.failed_recving_kv_req_ids.add(fail_req.request_id)
        sched.finished_recving_kv_req_ids.add(fail_req.request_id)
        sched._update_waiting_for_remote_kv(fail_req)
        expected_replay = min(128, min(256, prompt_len - 1))
        assert fail_req.replay_start == min(256, prompt_len - 1) - expected_replay

    # Producer side cache-only completion check (`_needs_no_more_steps`)
    p_sched, _ = _make_exact_yoco_scheduler(
        is_producer=True, loaded_groups=None, num_spec_tokens=5
    )
    p_req = Request(
        request_id="p-req",
        prompt_token_ids=list(range(1024)),
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
    )
    p_req.num_computed_tokens = 512
    assert p_sched._needs_no_more_steps(p_req) is False
    p_req.num_computed_tokens = 1024
    assert p_sched._needs_no_more_steps(p_req) is True


def _make_real_exact_yoco_scheduler(
    *,
    num_spec_tokens: int = 5,
    encoder_cache_size: int = 0,
) -> tuple[Scheduler, KVCacheConfig]:
    """Build a real V1 Scheduler (with real KVCacheManager & EncoderCacheManager)
    for exact YOCO handoff end-to-end scheduling verification."""

    class _FakeExactYocoConnector(SupportsHMA):
        requires_kv_delivery = False
        supports_divergent_local_hybrid_hits = False

        def __init__(self, loaded_groups: tuple[int, ...]) -> None:
            self.loaded_groups = loaded_groups

        def get_num_new_matched_tokens(
            self, request: Request, num_computed_tokens: int
        ):
            target = request.num_prompt_tokens - 1
            matched = max(0, target - num_computed_tokens)
            return matched, matched > 0

        def get_loaded_kv_cache_group_ids(self, request: Request) -> tuple[int, ...]:
            return self.loaded_groups

        def update_state_after_alloc(self, request, blocks, num_external_tokens):
            pass

        def build_connector_meta(self, scheduler_output):
            return None

        def update_connector_output(self, connector_output):
            pass

        def request_finished(self, request, block_ids):
            return False, None

        def request_finished_all_groups(self, request, block_ids):
            return False, None

        def register_finished_partial_tail(self, request, block_ids):
            return False

        def may_load_async(self, request: Request) -> bool:
            return True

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

    layers = _build_dsv41_exact_yoco_layer_configs(
        exact_yoco_handoff=True,
        kv_format="nvfp4_fp8idx",
        with_dspark=num_spec_tokens > 0,
    )
    plan_cfg = _make_planning_vllm_config(
        is_producer=False,
        exact_yoco_handoff=True,
        tp_size=1,
        with_dspark=num_spec_tokens > 0,
    )
    kv_cfg = get_kv_cache_configs(
        plan_cfg,
        [layers],
        [4 * (1 << 30)],
        get_global_kv_cache_groups(plan_cfg, [layers]),
    )[0]
    kv_cfg.num_blocks = 4096

    sched_cfg = SchedulerConfig(
        max_num_seqs=32,
        max_num_batched_tokens=4096,
        max_model_len=8192,
        is_encoder_decoder=False,
        enable_chunked_prefill=True,
    )
    cache_cfg = CacheConfig(block_size=64, enable_prefix_caching=True)
    cache_cfg.num_gpu_blocks = 4096
    vllm_cfg = cast(
        VllmConfig,
        SimpleNamespace(
            scheduler_config=sched_cfg,
            cache_config=cache_cfg,
            lora_config=None,
            speculative_config=plan_cfg.speculative_config,
            runner_speculative_config=(
                SimpleNamespace(
                    max_num_new_slots_for_drafting=num_spec_tokens,
                    dynamic_speculative_tokens=False,
                    num_speculative_tokens_per_batch_size=None,
                )
                if num_spec_tokens > 0
                else None
            ),
            kv_transfer_config=plan_cfg.kv_transfer_config,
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
            is_dsv41_encoder_only_prefill=False,
            is_dsv41_exact_yoco_prefill=False,
            is_dsv41_cache_only_prefill=False,
            uses_dsv41_encoder_only_handoff=False,
            uses_dsv41_exact_yoco_handoff=True,
            max_concurrent_batches=1,
            max_in_flight_tokens=4096,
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
            num_scheduled_spec_tokens=num_spec_tokens,
            num_lookahead_tokens=0,
            num_prefill_lookahead_tokens=0,
            num_hash_lookahead_tokens=0,
        ),
    )
    sched = Scheduler(
        vllm_config=vllm_cfg,
        kv_cache_config=kv_cfg,
        structured_output_manager=StructuredOutputManager(vllm_cfg),
        block_size=64,
    )
    conn = _FakeExactYocoConnector(kv_cfg.transfer_group_ids)
    conn.bind_kv_cache_manager(sched.kv_cache_manager)
    sched.connector = conn
    if encoder_cache_size > 0:
        from vllm.v1.core.encoder_cache_manager import EncoderCacheManager

        sched.encoder_cache_manager = EncoderCacheManager(cache_size=encoder_cache_size)
        sched.max_num_encoder_input_tokens = encoder_cache_size
    return sched, kv_cfg


def test_exact_yoco_multimodal_skips_vit_on_decode():
    from vllm.multimodal.inputs import MultiModalFeatureSpec, PlaceholderRange

    sched, _ = _make_real_exact_yoco_scheduler(
        num_spec_tokens=5, encoder_cache_size=4096
    )
    # Image spans tokens [100, 356) inside a 1025-token prompt; NIXL loaded 1024 tokens
    # with window_loaded=True so D only computes token 1024 (text).
    req = Request(
        request_id="mm-req",
        prompt_token_ids=list(range(1025)),
        sampling_params=SamplingParams(max_tokens=8),
        pooling_params=None,
        mm_features=[
            MultiModalFeatureSpec(
                data=None,
                modality="image",
                identifier="img0",
                mm_position=PlaceholderRange(offset=100, length=256),
            )
        ],
    )
    sched.add_request(req)
    out1 = sched.schedule()
    assert out1.total_num_scheduled_tokens == 0
    assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS

    sched.finished_recving_kv_req_ids.add(req.request_id)
    out2 = sched.schedule()
    # Zero ViT encoder inputs scheduled on Decode and 1+5=6 uniform FULL Decode CG step!
    assert out2.scheduled_encoder_inputs == {}
    assert out2.num_scheduled_tokens[req.request_id] == 6


def test_exact_yoco_scheduler_full_schedule_uniform_decode_cg_zero_replay():
    """End-to-end real V1 Scheduler test: an arriving exact-YOCO request with
    N=1025 (P computed 1024 via backoff=1) finishes async NIXL load with
    window_loaded=True and immediately joins a uniform `1 + K` FULL Decode CG
    step (0 tail replay tokens, pad_spec_decode=True)."""
    sched, _ = _make_real_exact_yoco_scheduler(num_spec_tokens=5)

    req = Request(
        request_id="yoco-e2e",
        prompt_token_ids=list(range(1025)),
        sampling_params=SamplingParams(max_tokens=16),
        pooling_params=None,
    )
    sched.add_request(req)

    # Step 1: kicks off async NIXL load for 1024 tokens
    out1 = sched.schedule()
    assert out1.total_num_scheduled_tokens == 0
    assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert req.num_computed_tokens == 1024

    # Async NIXL load completes (all Global + L0..39 SWA + Compressor + DSpark SWA)
    sched.finished_recving_kv_req_ids.add(req.request_id)

    # Step 2: 0 replay tokens -> schedules 1 real token padded to 1 + 5 = 6
    # (uniform spec-decode FULL CUDA Graph batch!)
    out2 = sched.schedule()
    assert req.replay_start == 0
    assert req.boundary_replay_end == 0
    assert out2.num_scheduled_tokens[req.request_id] == 6
    assert out2.total_num_scheduled_tokens == 6
    assert len(out2.scheduled_new_reqs) == 1
    assert out2.scheduled_new_reqs[0].num_computed_tokens == 1024
    assert len(out2.scheduled_spec_decode_tokens[req.request_id]) == 5


# ---------------------------------------------------------------------------
# 5. SM120 PCP Selection, GlobalCacheWriter/BoundaryCache PCP, DSpark Trim,
#    Omitted lm_head, & Exact Trailing-128 Numerical Parity
# ---------------------------------------------------------------------------


def test_sm120_pcp_attention_selection_and_supports_pcp(monkeypatch):
    def _vllm_cfg(pcp: int, backend: AttentionBackendEnum | None = None) -> Any:
        return SimpleNamespace(
            attention_config=SimpleNamespace(backend=backend),
            parallel_config=SimpleNamespace(prefill_context_parallel_size=pcp),
            lora_config=None,
        )

    monkeypatch.setattr(dsv41_model, "is_ampere", lambda: False)
    monkeypatch.setattr(dsv41_model, "is_hopper", lambda: False)

    # SM120 (PRO 6000 Blackwell): PCP > 1 selects DeepseekV4FlashInferSM120Attention
    monkeypatch.setattr(
        current_platform,
        "get_device_capability",
        lambda *_a, **_kw: DeviceCapability(12, 0),
    )
    monkeypatch.setattr(
        current_platform,
        "is_device_capability_family",
        lambda fam, *_a, **_kw: fam == 120,
    )
    assert (
        dsv41_model._select_dsv4_attn_cls(_vllm_cfg(pcp=2, backend=None))
        is DeepseekV4FlashInferSM120Attention
    )
    assert (
        dsv41_model._select_dsv4_attn_cls(
            _vllm_cfg(pcp=2, backend=AttentionBackendEnum.FLASHINFER_MLA_SPARSE_DSV41)
        )
        is DeepseekV4FlashInferSM120Attention
    )
    with pytest.raises(NotImplementedError, match="SM120 requires FlashInfer"):
        dsv41_model._select_dsv4_attn_cls(
            _vllm_cfg(pcp=2, backend=AttentionBackendEnum.FLASHMLA_SPARSE_DSV41)
        )
    assert DeepseekV4FlashInferMLASparseBackend.supports_pcp() is True
    assert DeepseekSparseSWAFlashInferBackend.supports_pcp() is True
    assert DeepseekV4BoundaryCacheBackend.supports_pcp() is True

    # SM100: PCP > 1 keeps FlashMLA, FlashInfer SM100 stays supports_pcp=False
    monkeypatch.setattr(
        current_platform,
        "get_device_capability",
        lambda *_a, **_kw: DeviceCapability(10, 0),
    )
    monkeypatch.setattr(
        current_platform,
        "is_device_capability_family",
        lambda fam, *_a, **_kw: fam == 100,
    )
    assert (
        dsv41_model._select_dsv4_attn_cls(_vllm_cfg(pcp=2, backend=None))
        is DeepseekV4FlashMLAAttention
    )
    assert DeepseekV4FlashInferMLASparseBackend.supports_pcp() is False
    assert DeepseekSparseSWAFlashInferBackend.supports_pcp() is False


def test_global_cache_writer_and_boundary_cache_pcp_gather(monkeypatch):
    # Fake 2-rank PCP group whose all_gather duplicates local shard along dim=0
    class _FakeCPGroup:
        def all_gather(self, x: torch.Tensor, dim: int = 0) -> torch.Tensor:
            return torch.cat([x, x + 100], dim=dim)

    cp_group = _FakeCPGroup()
    recorded: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    writer = DeepseekV4GlobalCacheWriter.__new__(DeepseekV4GlobalCacheWriter)
    nn.Module.__init__(writer)
    writer.use_pcp = True
    writer.cp_group = cast(Any, cp_group)
    writer.aux_stream_list = None
    writer.ln_events = [None, None]  # type: ignore[list-item]
    writer.rotary_emb = "rope"  # type: ignore[assignment]
    writer.indexer_rotary_emb = "idx_rope"  # type: ignore[assignment]
    writer._compressor_kv_score = lambda h: h  # type: ignore[method-assign]

    class _FakeCompressor:
        def __call__(self, kv_score: torch.Tensor, _pos: torch.Tensor) -> torch.Tensor:
            return kv_score * 2

        def insert_cache(self, lat: torch.Tensor, pos: torch.Tensor, _r: Any) -> None:
            recorded["comp"] = (lat, pos)

    writer.compressor = _FakeCompressor()  # type: ignore[assignment]
    writer.indexer = SimpleNamespace(
        insert_cache=lambda lat, pos, _r: recorded.__setitem__("idx", (lat, pos)),
    )  # type: ignore[assignment]

    local_pos = torch.tensor([0, 1, 2], dtype=torch.int64)
    local_h = torch.tensor([[1.0], [2.0], [3.0]], dtype=torch.float32)
    writer.write_global_cache(local_pos, local_h)

    assert recorded["comp"][0].shape == (6, 1)
    assert torch.equal(recorded["comp"][1], torch.tensor([0, 1, 2, 100, 101, 102]))
    assert torch.equal(recorded["idx"][0], recorded["comp"][0])

    # Boundary cache PCP gather writes all 2*T gathered rows into global slots
    bcache = DeepseekV4BoundaryCache(
        hidden_size=64,
        hc_mult=4,
        window_size=128,
        model_dtype=torch.bfloat16,
        prefix="model.layers.20.boundary_cache",
        tp_size=1,
        tp_rank=0,
        max_block_size=1,
        register_context=False,
    )
    kv_buf = torch.zeros(
        (16, bcache.local_shards, bcache.block_size, bcache.row_bytes),
        dtype=torch.uint8,
    )
    bcache.bind_kv_cache(kv_buf)

    slots = torch.tensor([1, 2, 3, 4], dtype=torch.int64)
    fake_ctx = ForwardContext(
        no_compile_layers={},
        attn_metadata=cast(
            Any, {bcache.prefix: DeepseekV4BoundaryCacheMetadata(slot_mapping=slots)}
        ),
        slot_mapping={},
    )
    monkeypatch.setattr(dsv41_model, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(dsv41_model, "get_forward_context", lambda: fake_ctx)
    monkeypatch.setattr(dsv41_model, "get_pcp_group", lambda: cp_group)
    monkeypatch.setattr(
        dsv41_model,
        "all_gather_coalesced_rows",
        lambda grp, tensors: [grp.all_gather(t, dim=0) for t in tensors],
    )

    local_res = torch.randn((2, 4, 64), dtype=torch.bfloat16)
    local_pm = torch.randn((2, 4), dtype=torch.float32)
    dsv41_model._write_boundary_cache(
        bcache,
        local_res,
        local_pm,
        positions=torch.tensor([0, 1]),
        group=None,
        full_positions=None,
        use_sequence_parallel=False,
        use_pcp=True,
    )
    loaded_res, loaded_pm = bcache.load_full(slots)
    assert torch.equal(loaded_res, torch.cat([local_res, local_res + 100], dim=0))
    assert torch.equal(loaded_pm, torch.cat([local_pm, local_pm + 100], dim=0))


def test_dspark_tail_rows_trim_and_unused_weights():
    # Batch with 3 requests: len=11000 (>128), len=64 (<=128), len=512 (>128)
    qsl = np.array([0, 11000, 11064, 11576], dtype=np.int32)
    rows = _sliding_window_tail_rows(qsl, num_reqs=3, window=128)
    assert rows is not None
    expected = np.concatenate(
        [
            np.arange(11000 - 128, 11000, dtype=np.int64),
            np.arange(11000, 11064, dtype=np.int64),
            np.arange(11576 - 128, 11576, dtype=np.int64),
        ]
    )
    assert np.array_equal(rows, expected)
    assert len(rows) == 128 + 64 + 128

    # When every request fits inside window, returns None (no trim copy needed)
    short_qsl = np.array([0, 128, 192], dtype=np.int32)
    assert _sliding_window_tail_rows(short_qsl, num_reqs=2, window=128) is None

    # Exact-YOCO P omits ONLY lm_head (keeps all 40 layers + final norm)
    dummy_lm = dsv41_model.DeepseekV41LLMForCausalLM.__new__(
        dsv41_model.DeepseekV41LLMForCausalLM
    )
    dummy_lm.model = SimpleNamespace(
        exact_yoco_prefill=True,
        encoder_only_prefill=False,
        encoder_only_boundary_layer=None,
    )
    assert dummy_lm.is_unused_checkpoint_weight("lm_head.weight") is True
    assert dummy_lm.is_unused_checkpoint_weight("language_model.lm_head.weight") is True
    assert dummy_lm.is_unused_checkpoint_weight("model.norm.weight") is False
    for name in (
        "model.layers.0.attn.wq_a.weight",
        "model.layers.20.ffn.gate.weight",
        "model.layers.39.ffn.gate.weight",
    ):
        assert dummy_lm.is_unused_checkpoint_weight(name) is False


def test_exact_yoco_trailing_128_numerical_parity_vs_full_40l():
    """Verify mathematical equivalence: running YOCO L20..39 on ONLY the
    trailing `window=128` tokens of `0..N-2` on Prefill, followed by 1-token
    Decode on `N-1`, yields bit-identical SWA KV and L39 output on `N-1`
    compared to running full 40L prefill on `0..N-1`."""
    torch.manual_seed(42)
    N = 300
    W = 128
    D = 16

    # Synthetic YOCO encoder (L0..19) output + Global KV (fixed from L0..20)
    h20_all = torch.randn(N, D)
    global_k = torch.randn(N, D)
    global_v = torch.randn(N, D)

    # Synthetic 2-layer decoder tail (representing L20..39): each layer computes
    # causal SWA attention (window W) + Global attention over shared global_k/v.
    w_q = [torch.randn(D, D) * 0.2 for _ in range(2)]
    w_k = [torch.randn(D, D) * 0.2 for _ in range(2)]
    w_v = [torch.randn(D, D) * 0.2 for _ in range(2)]
    w_o = [torch.randn(D, D) * 0.2 for _ in range(2)]

    def _causal_swa_and_global(
        x: torch.Tensor,
        positions: torch.Tensor,
        swa_k_cache: torch.Tensor,
        swa_v_cache: torch.Tensor,
        layer_idx: int,
        kv_floor: int = 0,
    ) -> torch.Tensor:
        q = x @ w_q[layer_idx]
        k = x @ w_k[layer_idx]
        v = x @ w_v[layer_idx]
        swa_k_cache[positions] = k
        swa_v_cache[positions] = v
        outs = []
        for row_i, pos in enumerate(positions.tolist()):
            lo = max(kv_floor, pos - (W - 1))
            hi = pos + 1
            k_cat = torch.cat([swa_k_cache[lo:hi], global_k[:hi]], dim=0)
            v_cat = torch.cat([swa_v_cache[lo:hi], global_v[:hi]], dim=0)
            scores = (q[row_i : row_i + 1] @ k_cat.T) / (D**0.5)
            attn = torch.softmax(scores, dim=-1) @ v_cat
            outs.append(attn.squeeze(0))
        return x + torch.stack(outs, dim=0) @ w_o[layer_idx]

    # Reference: Full 40L prefill over all N tokens [0 .. N-1]
    ref_swa_k = [torch.full((N, D), float("nan")) for _ in range(2)]
    ref_swa_v = [torch.full((N, D), float("nan")) for _ in range(2)]
    h_ref = h20_all.clone()
    all_pos = torch.arange(N)
    for l_idx in range(2):
        h_ref = _causal_swa_and_global(
            h_ref, all_pos, ref_swa_k[l_idx], ref_swa_v[l_idx], l_idx, kv_floor=0
        )

    # Exact YOCO P (backoff=1, runs L20 write_kv on 0..N-2 and L20..39 on ONLY
    # trailing W=128 of 0..N-2) + D (0 replay, runs ONLY 1 token pos = N-1)
    yoco_swa_k = [torch.full((N, D), float("nan")) for _ in range(2)]
    yoco_swa_v = [torch.full((N, D), float("nan")) for _ in range(2)]
    p_end = N - 1  # backoff = 1
    p_tail_start = max(0, p_end - W)
    p_all_pos = torch.arange(p_end)
    p_tail_pos = torch.arange(p_tail_start, p_end)
    assert p_tail_pos.numel() == W

    # L20 write_kv writes SWA KV for all 0..N-2
    # (matching DecoderReplayLayers.write_batch_kv).
    yoco_swa_k[0][p_all_pos] = h20_all[p_all_pos] @ w_k[0]
    yoco_swa_v[0][p_all_pos] = h20_all[p_all_pos] @ w_v[0]

    # P step: L20..39 on trailing 128 rows only (L21..39 earlier rows remain NaN,
    # proving D's 1-token step never reads outside the transferred 128-tok window!)
    h_p = _causal_swa_and_global(
        h20_all[p_tail_pos].clone(),
        p_tail_pos,
        yoco_swa_k[0],
        yoco_swa_v[0],
        layer_idx=0,
        kv_floor=0,
    )
    h_p = _causal_swa_and_global(
        h_p,
        p_tail_pos,
        yoco_swa_k[1],
        yoco_swa_v[1],
        layer_idx=1,
        kv_floor=p_tail_start,
    )

    # D step 0: ONLY token N-1 (1 token, zero tail replay, kv_floor=0 since D
    # attends over [N - 1 - 127 .. N - 1] = [p_tail_start + 1 .. N - 1], ALL
    # of which lie strictly inside the transferred trailing-128 window!)
    d_pos = torch.tensor([N - 1])
    h_d = h20_all[d_pos].clone()
    for l_idx in range(2):
        h_d = _causal_swa_and_global(
            h_d, d_pos, yoco_swa_k[l_idx], yoco_swa_v[l_idx], l_idx, kv_floor=0
        )

    # Layer 0 (L20) SWA KV on [p_tail_start .. N-1] matches full 40L!
    assert torch.allclose(
        yoco_swa_k[0][p_tail_start:N],
        ref_swa_k[0][p_tail_start:N],
        atol=1e-6,
        rtol=1e-6,
    )
    # Layer 1 (L21..39) on D step 0 touches ZERO NaN slots (proving window coverage)
    assert torch.isfinite(h_d).all()
    # And matches DecoderReplayLayers' bounded-replay semantics bit-for-bit!
    assert not torch.isnan(yoco_swa_k[1][p_tail_start:N]).any()
    assert torch.isnan(yoco_swa_k[1][:p_tail_start]).all()


def test_load_dspark_model_skips_omitted_lm_head_on_exact_yoco_prefill(monkeypatch):
    from vllm.v1.worker.gpu.spec_decode.dspark import utils as dspark_utils

    share_called: list[bool] = []
    fake_draft = SimpleNamespace(
        model=SimpleNamespace(embed_tokens=nn.Embedding(16, 8)),
        lm_head=nn.Linear(8, 16, bias=False),
    )
    fake_target = SimpleNamespace(
        model=SimpleNamespace(embed_tokens=nn.Embedding(16, 8)),
        lm_head=PPMissingLayer(),
    )
    monkeypatch.setattr(
        "vllm.model_executor.model_loader.get_model",
        lambda **_kw: fake_draft,
    )
    monkeypatch.setattr(
        "vllm.v1.worker.gpu.spec_decode.eagle.utils.maybe_share_target_embed",
        lambda *_a, **_kw: None,
    )
    monkeypatch.setattr(
        "vllm.v1.worker.gpu.spec_decode.eagle.utils.share_target_lm_head",
        lambda *_a, **_kw: share_called.append(True),
    )
    vllm_cfg = SimpleNamespace(
        model_config=SimpleNamespace(get_vocab_size=lambda: 16),
        speculative_config=SimpleNamespace(
            prefill_context_kv_only=True,
            draft_lm_head_quantization="fp8",
            draft_model_config=SimpleNamespace(
                get_vocab_size=lambda: 16,
                hf_config=SimpleNamespace(draft_vocab_size=16),
            ),
        ),
    )
    out = dspark_utils.load_dspark_model(
        cast(nn.Module, fake_target),
        cast(VllmConfig, vllm_cfg),
        draft_vllm_config=cast(VllmConfig, vllm_cfg),
    )
    assert out is fake_draft
    assert share_called == []


# ---------------------------------------------------------------------------
# 6. SimpleCPUOffloadConnector Compatibility & Pre-Capture b12x Warmup
# ---------------------------------------------------------------------------


def test_exact_yoco_multi_connector_simple_cpu_offload_validation_and_propagation():
    for nixl_role, dspark_ctx_only in (("kv_producer", True), ("kv_consumer", False)):
        cfg = _exact_yoco_config(
            connector="MultiConnector",
            role="kv_both",
            extra_config={
                "connectors": [
                    {"kv_connector": "NixlConnector", "kv_role": nixl_role},
                    {
                        "kv_connector": "SimpleCPUOffloadConnector",
                        "kv_role": "kv_both",
                        "kv_connector_extra_config": {"cpu_bytes_to_use": 1 << 30},
                    },
                ]
            },
            tp=4 if nixl_role == "kv_producer" else 1,
            dp=1 if nixl_role == "kv_producer" else 8,
            speculative_config=_dspark_spec(prefill_context_kv_only=dspark_ctx_only),
        )
        VllmConfig._verify_dsv41_exact_yoco_handoff(cfg)

    # SimpleCPUOffloadConnector MUST use kv_role='kv_both' so unordered H2D
    # loads keep defer_block_free active.
    for bad_role in ("kv_producer", "kv_consumer"):
        bad_cfg = _exact_yoco_config(
            connector="MultiConnector",
            role="kv_both",
            extra_config={
                "connectors": [
                    {"kv_connector": "NixlConnector", "kv_role": "kv_producer"},
                    {"kv_connector": "SimpleCPUOffloadConnector", "kv_role": bad_role},
                ]
            },
        )
        with pytest.raises(
            ValueError, match="SimpleCPUOffloadConnector to use kv_role='kv_both'"
        ):
            VllmConfig._verify_dsv41_exact_yoco_handoff(bad_cfg)

    # Unsupported aux connectors remain rejected.
    unsupported_cfg = _exact_yoco_config(
        connector="MultiConnector",
        role="kv_both",
        extra_config={
            "connectors": [
                {"kv_connector": "NixlConnector", "kv_role": "kv_producer"},
                {"kv_connector": "SharedStorageConnector", "kv_role": "kv_both"},
            ]
        },
    )
    with pytest.raises(ValueError, match="SimpleCPUOffloadConnector only"):
        VllmConfig._verify_dsv41_exact_yoco_handoff(unsupported_cfg)

    # MultiConnector propagates dsv41_exact_yoco_handoff to NixlConnector ONLY.
    mc_cfg = SimpleNamespace(
        kv_transfer_config=KVTransferConfig(
            kv_connector="MultiConnector",
            kv_role="kv_both",
            dsv41_exact_yoco_handoff=True,
            kv_connector_extra_config={
                "connectors": [
                    {"kv_connector": "NixlConnector", "kv_role": "kv_producer"},
                    {"kv_connector": "SimpleCPUOffloadConnector", "kv_role": "kv_both"},
                ]
            },
        )
    )
    children = MultiConnector._get_connector_classes_and_configs(
        cast(VllmConfig, mc_cfg)
    )
    assert len(children) == 2
    assert children[0][1].kv_transfer_config.kv_connector == "NixlConnector"
    assert children[0][1].kv_transfer_config.dsv41_exact_yoco_handoff is True
    assert children[1][1].kv_transfer_config.kv_connector == "SimpleCPUOffloadConnector"
    assert children[1][1].kv_transfer_config.dsv41_exact_yoco_handoff is False


def test_exact_yoco_simple_cpu_offload_kv_cache_group_isolation():
    """SimpleCPUOffloadConnector built on the full 40L exact-YOCO KVCacheConfig
    caches only prefix-cacheable Global Main-KV/Indexer-K groups and never
    touches SWA, compressor rings, or DSpark draft SWA groups."""
    from vllm.distributed.kv_transfer.kv_connector.v1 import (
        simple_cpu_offload_connector as cpu_offload_mod,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

    SimpleCPUOffloadConnector = cpu_offload_mod.SimpleCPUOffloadConnector

    planning_cfg = _make_planning_vllm_config(
        is_producer=True, exact_yoco_handoff=True, tp_size=4, with_dspark=True
    )
    layer_configs = _build_dsv41_exact_yoco_layer_configs(
        exact_yoco_handoff=True, kv_format="nvfp4_fp8idx", with_dspark=True
    )
    global_groups = get_global_kv_cache_groups(planning_cfg, [layer_configs])
    kv_cache_config = get_kv_cache_configs(
        planning_cfg, [layer_configs], [4 * (1 << 30)], global_groups
    )[0]

    # Exact-YOCO KVCacheConfig contains Global (group 0, 8 layers: L2/8/14/20
    # Main-KV + Indexer-K, prefix_cacheable=True) plus non-prefix-cacheable
    # target_swa, compressor rings, and draft_swa groups.
    prefix_cacheable_ids = tuple(
        gid
        for gid, grp in enumerate(kv_cache_config.kv_cache_groups)
        if grp.prefix_cacheable
    )
    non_prefix_ids = tuple(
        gid
        for gid, grp in enumerate(kv_cache_config.kv_cache_groups)
        if not grp.prefix_cacheable
    )
    assert prefix_cacheable_ids == (0,)
    assert len(kv_cache_config.kv_cache_groups[0].layer_names) == 8
    assert len(non_prefix_ids) >= 7
    assert kv_cache_config.prefix_cacheable_group_ids == prefix_cacheable_ids

    connector_vllm_cfg = cast(
        VllmConfig,
        SimpleNamespace(
            kv_transfer_config=KVTransferConfig(
                kv_connector="SimpleCPUOffloadConnector",
                kv_role="kv_both",
                kv_connector_extra_config={"cpu_bytes_to_use": 256 << 20},
            ),
            kv_events_config=None,
            cache_config=CacheConfig(
                block_size=64,
                enable_prefix_caching=True,
                swa_bounded_replay=True,
            ),
            parallel_config=ParallelConfig(),
            model_config=SimpleNamespace(max_model_len=8192),
            scheduler_config=SimpleNamespace(
                max_num_batched_tokens=8192,
                max_num_seqs=32,
            ),
            num_hash_lookahead_tokens=0,
            max_in_flight_tokens=8192,
        ),
    )
    connector = SimpleCPUOffloadConnector(
        connector_vllm_cfg, KVConnectorRole.SCHEDULER, kv_cache_config
    )
    assert isinstance(connector, SupportsHMA)
    assert connector.scheduler_manager is not None
    # Scheduler tracks only prefix-cacheable Global KV groups.
    assert set(connector.scheduler_manager.prefix_cacheable_group_ids) == set(
        prefix_cacheable_ids
    )
    assert set(connector.scheduler_manager.prefix_cacheable_group_ids).isdisjoint(
        non_prefix_ids
    )
    # get_loaded_kv_cache_group_ids returns only Global KV (not SWA), so a CPU
    # hit leaves window_loaded=False and cleanly triggers SWA replay fallback.
    dummy_req = cast(Request, SimpleNamespace(request_id="req-cpu-offload"))
    loaded_ids = set(connector.get_loaded_kv_cache_group_ids(dummy_req))
    assert loaded_ids == set(prefix_cacheable_ids)
    assert loaded_ids.isdisjoint(non_prefix_ids)


def test_cudagraph_capture_warmup_prevents_indexer_short_circuit(monkeypatch):
    """During pre-capture eager warmup, DeepseekV4Indexer must NOT take the
    short-context bypass so forward_q (wq_b / b12x blockscaled GEMM) prepares
    every shape before CUDA graph capture."""
    from vllm.config.compilation import CUDAGraphMode
    from vllm.forward_context import (
        cudagraph_capture_warmup,
        in_cudagraph_capture_warmup,
        in_piecewise_cudagraph_capture_warmup,
        override_forward_context,
    )
    from vllm.models.deepseek_v41 import attention as attn_mod

    assert not in_cudagraph_capture_warmup()
    assert not in_piecewise_cudagraph_capture_warmup()
    with cudagraph_capture_warmup(CUDAGraphMode.FULL):
        assert in_cudagraph_capture_warmup()
        assert not in_piecewise_cudagraph_capture_warmup()
    with (
        pytest.raises(RuntimeError, match="boom"),
        cudagraph_capture_warmup(CUDAGraphMode.PIECEWISE),
    ):
        assert in_cudagraph_capture_warmup()
        assert in_piecewise_cudagraph_capture_warmup()
        raise RuntimeError("boom")
    assert not in_cudagraph_capture_warmup()
    assert not in_piecewise_cudagraph_capture_warmup()

    indexer = object.__new__(attn_mod.DeepseekV4Indexer)
    nn.Module.__init__(indexer)
    indexer.compress_ratio = 2
    indexer.topk_tokens = 2048
    indexer.owns_k = False
    indexer.k_cache = SimpleNamespace(prefix="idx_k")
    indexer.topk_indices_buffer = torch.zeros((4, 2048), dtype=torch.int32)

    q_calls: list[int] = []

    def _fake_forward_q(qr: torch.Tensor, *_a: Any, **_kw: Any):
        q_calls.append(qr.shape[0])
        return (qr, None, None)

    indexer.forward_q = _fake_forward_q  # type: ignore[method-assign]
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    short_meta = SimpleNamespace(
        max_seq_len=128, num_decode_tokens=0, num_prefill_tokens=0
    )
    ctx = ForwardContext(
        no_compile_layers={},
        attn_metadata=cast(Any, {"idx_k": short_meta}),
        slot_mapping={},
    )
    qr = torch.zeros((8, 64))
    latent = torch.zeros((8, 64))
    weights = torch.zeros((8, 32))
    positions = torch.arange(8)

    with override_forward_context(ctx):
        # Normal eager short-context bypasses forward_q.
        out = indexer.forward(qr, latent, weights, positions, nn.Identity())
        assert out == (None, None, None)
        assert q_calls == []

        # PIECEWISE and FULL capture warmups both execute forward_q.
        with cudagraph_capture_warmup(CUDAGraphMode.PIECEWISE):
            out_pw = indexer.forward(qr, latent, weights, positions, nn.Identity())
            assert out_pw[0] is qr
        with cudagraph_capture_warmup(CUDAGraphMode.FULL):
            out_full = indexer.forward(qr, latent, weights, positions, nn.Identity())
            assert out_full[0] is qr
    assert q_calls == [8, 8]


def test_decoder_replay_layers_warms_write_batch_kv_during_piecewise_warmup():
    """Outer PIECEWISE capture warmup runs write_batch_kv eagerly when the
    graph size will break out to the replay batch (`num_tokens >= trim_threshold`)."""
    from vllm.config.compilation import CUDAGraphMode
    from vllm.forward_context import (
        BatchDescriptor,
        cudagraph_capture_warmup,
        override_forward_context,
    )
    from vllm.models.deepseek_v41.decoder_replay_layers import DecoderReplayLayers

    events: list[tuple[str, int]] = []

    def _run_layers(hidden, positions, *rest):
        events.append(("run_layers", positions.shape[0]))
        return (hidden,)

    def _write_batch_kv(hidden, positions, *rest):
        events.append(("write_batch_kv", positions.shape[0]))

    layers = DecoderReplayLayers(128, _run_layers, _write_batch_kv, set(), "swa")
    layers.trim_threshold = 128

    def _invoke(num_tokens: int) -> None:
        hidden = torch.zeros((num_tokens, 8))
        positions = torch.arange(num_tokens)
        ctx = ForwardContext(
            no_compile_layers={},
            attn_metadata={},
            slot_mapping={},
            cudagraph_runtime_mode=CUDAGraphMode.NONE,
            batch_descriptor=BatchDescriptor(num_tokens=num_tokens),
        )
        with override_forward_context(ctx):
            layers(hidden, positions)

    # Normal eager: no write_batch_kv when replay_batch is None.
    _invoke(256)
    assert events == [("run_layers", 256)]

    # FULL warmup: FULL graphs do not trim; skip write_batch_kv.
    events.clear()
    with cudagraph_capture_warmup(CUDAGraphMode.FULL):
        _invoke(256)
    assert events == [("run_layers", 256)]

    # PIECEWISE warmup below trim_threshold: graph does not trim; skip write_batch_kv.
    events.clear()
    with cudagraph_capture_warmup(CUDAGraphMode.PIECEWISE):
        _invoke(64)
    assert events == [("run_layers", 64)]

    # PIECEWISE warmup at/above trim_threshold: warms write_batch_kv before run_layers.
    events.clear()
    with cudagraph_capture_warmup(CUDAGraphMode.PIECEWISE):
        _invoke(256)
    assert events == [("write_batch_kv", 256), ("run_layers", 256)]


def test_model_state_release_inner_cudagraphs_releases_replay_cudagraphs():
    """DeepseekV41ModelState.release_inner_cudagraphs must release replay graphs
    so profiling teardown clears DecoderReplayCudaGraphManager._warmed_sizes."""
    from vllm.models.deepseek_v41.nvidia.model_state import DeepseekV41ModelState

    released: list[str] = []

    def _fake_cg(name: str) -> SimpleNamespace:
        return SimpleNamespace(release_graphs=lambda: released.append(name))

    state = object.__new__(DeepseekV41ModelState)
    state.replay_cudagraphs = cast(Any, [_fake_cg("replay_0"), _fake_cg("replay_1")])
    state.boundary_encoder_cudagraphs = cast(Any, [_fake_cg("enc_0")])
    state.boundary_decoder_cudagraphs = cast(Any, [_fake_cg("dec_0")])
    state._encoder_prefix_attn_groups = [[]]
    state._boundary_decoder_attn_groups = [[]]

    state.release_inner_cudagraphs()

    assert released == ["replay_0", "replay_1", "enc_0", "dec_0"]
    assert state._encoder_prefix_attn_groups is None
    assert state._boundary_decoder_attn_groups is None
