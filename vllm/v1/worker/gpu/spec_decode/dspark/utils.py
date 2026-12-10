# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import Any

import torch.nn as nn

from vllm.config import ModelConfig, ParallelConfig, VllmConfig, replace
from vllm.logger import init_logger
from vllm.model_executor.model_loader.utils import get_draft_load_config
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.worker.gpu.spec_decode.dspark.config import dspark_draft_supports_eplb

logger = init_logger(__name__)


def _resolve_dspark_attention_backend(
    draft_model_config: ModelConfig,
    draft_backend: AttentionBackendEnum | None,
    target_backend: AttentionBackendEnum | None,
) -> AttentionBackendEnum | None:
    if draft_backend is not None:
        return draft_backend
    # DeepSeek-V4(.1) draft layers share the target's KV-cache layout. Other
    # DSpark architectures may use a different attention kind.
    if draft_model_config.hf_config.model_type in ("deepseek_v4", "deepseek_v41"):
        if target_backend is not None:
            logger.info_once(
                "Using the target model's %s attention backend for the "
                "DeepSeek-V4 DSpark drafter.",
                target_backend.name,
            )
        return target_backend
    return None


def _get_dspark_n_routed_experts(draft_model_config: ModelConfig) -> int | None:
    for cfg in (
        getattr(draft_model_config, "hf_config", None),
        getattr(draft_model_config, "hf_text_config", None),
    ):
        if cfg is None:
            continue
        for attr in ("dspark_n_routed_experts", "n_routed_experts", "num_experts"):
            val = getattr(cfg, attr, None)
            if isinstance(val, int) and val > 0:
                return val
    return None


def _get_dspark_parallel_config(
    parallel_config: ParallelConfig,
    tensor_parallel_size: int,
    draft_model_config: ModelConfig,
    draft_enable_eplb: bool = True,
    resolved_draft_num_redundant_experts: int | None = None,
) -> ParallelConfig:
    supports_eplb = dspark_draft_supports_eplb(draft_model_config)
    enable_draft_eplb = (
        parallel_config.enable_eplb and draft_enable_eplb and supports_eplb
    )
    if parallel_config.enable_eplb and draft_enable_eplb and not supports_eplb:
        logger.warning_once(
            "EPLB is disabled for the DSpark draft model (%s). EPLB remains "
            "enabled for the target model.",
            draft_model_config.hf_config.model_type,
        )
    elif parallel_config.enable_eplb and not draft_enable_eplb:
        logger.info_once(
            "EPLB is disabled for the DSpark draft model by "
            "speculative_config.draft_enable_eplb."
        )

    ep_size = (
        tensor_parallel_size
        * getattr(parallel_config, "prefill_context_parallel_size", 1)
        * getattr(parallel_config, "data_parallel_size", 1)
    )
    draft_n_routed_experts = _get_dspark_n_routed_experts(draft_model_config)
    redundant_experts = (
        0
        if not enable_draft_eplb
        else (
            resolved_draft_num_redundant_experts
            if resolved_draft_num_redundant_experts is not None
            else (parallel_config.eplb_config.num_redundant_experts or 0)
        )
    )
    disable_draft_ep = bool(
        getattr(parallel_config, "enable_expert_parallel", False)
        and ep_size > 1
        and draft_n_routed_experts is not None
        and (draft_n_routed_experts + redundant_experts) % ep_size != 0
    )

    overrides: dict[str, Any] = {
        "pipeline_parallel_size": 1,
        "tensor_parallel_size": tensor_parallel_size,
        "enable_elastic_ep": False,
    }
    # DSpark drafting never microbatches; disable DBO on the draft config so it
    # does not allocate an unused second RDMA all-to-all handle slot.
    if hasattr(parallel_config, "enable_dbo"):
        overrides["enable_dbo"] = False
    if hasattr(parallel_config, "ubatch_size"):
        overrides["ubatch_size"] = 1
    if hasattr(parallel_config, "dbo_schedule"):
        overrides["dbo_schedule"] = None

    if disable_draft_ep:
        logger.warning_once(
            "Disabling expert parallelism for the DSpark draft model because "
            "its %d routed experts (plus %d redundant) are not divisible by "
            "EP=%d; replicating draft MoE weights locally per DP rank "
            "(TP=%d, DP=1, EP=off).",
            draft_n_routed_experts,
            redundant_experts,
            ep_size,
            tensor_parallel_size,
        )
        enable_draft_eplb = False
        overrides["enable_expert_parallel"] = False
        if hasattr(parallel_config, "data_parallel_size"):
            overrides["data_parallel_size"] = 1
        if hasattr(parallel_config, "data_parallel_size_local"):
            overrides["data_parallel_size_local"] = 1
        if hasattr(parallel_config, "data_parallel_rank"):
            overrides["data_parallel_rank"] = 0
        if hasattr(parallel_config, "data_parallel_rank_local"):
            overrides["data_parallel_rank_local"] = 0
        if hasattr(parallel_config, "data_parallel_external_lb"):
            overrides["data_parallel_external_lb"] = False
        if hasattr(parallel_config, "data_parallel_hybrid_lb"):
            overrides["data_parallel_hybrid_lb"] = False
        if hasattr(parallel_config, "prefill_context_parallel_size"):
            overrides["prefill_context_parallel_size"] = 1
        if (
            hasattr(parallel_config, "decode_context_parallel_size")
            and tensor_parallel_size % parallel_config.decode_context_parallel_size != 0
        ):
            overrides["decode_context_parallel_size"] = 1
        if hasattr(parallel_config, "all2all_backend"):
            overrides["all2all_backend"] = "allgather_reducescatter"

    if not enable_draft_eplb:
        overrides["enable_eplb"] = False
        overrides["eplb_config"] = replace(
            parallel_config.eplb_config,
            num_redundant_experts=0,
            initial_placement=None,
        )
    elif getattr(parallel_config.eplb_config, "initial_placement", None) is not None:
        # The target's EPLB initial placement never applies to the draft.
        overrides["eplb_config"] = replace(
            parallel_config.eplb_config,
            initial_placement=None,
        )

    return replace(parallel_config, **overrides)


def build_dspark_draft_vllm_config(vllm_config: VllmConfig) -> VllmConfig:
    from vllm.model_executor.models.qwen3_dflash import dflash_has_any_non_causal
    from vllm.model_executor.models.utils import get_draft_quant_config

    speculative_config = vllm_config.speculative_config
    assert speculative_config is not None
    draft_model_config = speculative_config.draft_model_config
    draft_attention_backend = _resolve_dspark_attention_backend(
        draft_model_config,
        speculative_config.attention_backend,
        vllm_config.attention_config.backend,
    )

    draft_parallel_config = _get_dspark_parallel_config(
        vllm_config.parallel_config,
        speculative_config.draft_parallel_config.tensor_parallel_size,
        draft_model_config,
        speculative_config.draft_enable_eplb,
        resolved_draft_num_redundant_experts=(
            speculative_config.resolved_draft_num_redundant_experts
        ),
    )
    replace_kwargs: dict[str, Any] = {
        "parallel_config": draft_parallel_config,
        "attention_config": replace(
            vllm_config.attention_config,
            use_non_causal=dflash_has_any_non_causal(draft_model_config.hf_config),
            backend=draft_attention_backend,
        ),
        "cache_config": (
            replace(
                vllm_config.cache_config,
                cache_dtype=speculative_config.kv_cache_dtype,
            )
            if speculative_config.kv_cache_dtype is not None
            else vllm_config.cache_config
        ),
        "load_config": get_draft_load_config(vllm_config),
    }
    # When draft EP falls back to DP=1 local replication, clear DP-only Engram
    # sharing so VllmConfig validation succeeds while preserving use_thp for
    # draft shard page-cache eviction in DSpark.process_weights_after_loading.
    draft_engram_config = getattr(vllm_config, "engram_config", None)
    if (
        draft_engram_config is not None
        and draft_parallel_config.data_parallel_size <= 1
        and draft_engram_config.dp_shared_memory is not False
    ):
        replace_kwargs["engram_config"] = replace(
            draft_engram_config, dp_shared_memory=False
        )
    draft_vllm_config = speculative_config.apply_draft_overrides(
        replace(vllm_config, **replace_kwargs)
    )
    # VllmConfig post-init restores the target's quant config because the target
    # config is retained for DSpark's target-layer metadata, so we must override it.
    draft_quant_config = get_draft_quant_config(vllm_config)
    draft_vllm_config.quant_config = draft_quant_config

    # When the draft inherits an explicit `--moe-backend` from a target model
    # using a different MoE quantization format (e.g. NVFP4 target with
    # `--moe-backend flashinfer_cutedsl` + MXFP4 DSpark draft), fall back to
    # `auto` on the draft unless `speculative_config.moe_backend` was set
    # explicitly.
    inherited_backend = draft_vllm_config.kernel_config.moe_backend
    if (
        speculative_config.moe_backend is None
        and not draft_vllm_config.parallel_config.enable_expert_parallel
        and inherited_backend in ("deepgemm_mega", "deepgemm_mega_mxfp4")
    ):
        logger.info_once(
            "DSpark draft disabled EP; falling back from inherited "
            "moe_backend=%r to auto MoE backend selection.",
            inherited_backend,
        )
        draft_vllm_config.kernel_config = replace(
            draft_vllm_config.kernel_config, moe_backend="auto"
        )
        inherited_backend = "auto"
    if (
        speculative_config.moe_backend is None
        and inherited_backend != "auto"
        and draft_quant_config is not None
    ):
        from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
            is_mxfp4_backend_supported,
        )
        from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4Config

        # Inspect draft_model_config.hf_config directly instead of reading lazy
        # properties on DeepseekV4FP8Config (which cache from the active
        # get_current_vllm_config(), still pointing to the target model here).
        draft_hf_cfg = draft_model_config.hf_config
        draft_hf_qcfg = getattr(draft_hf_cfg, "quantization_config", None) or {}
        draft_moe_algo = (draft_hf_qcfg.get("moe_quant_algo") or "").upper()
        is_mxfp4_draft = isinstance(draft_quant_config, Mxfp4Config) or (
            getattr(draft_hf_cfg, "model_type", None) in ("deepseek_v4", "deepseek_v41")
            and getattr(draft_hf_cfg, "expert_dtype", "fp4") == "fp4"
            and draft_moe_algo != "NVFP4"
        )
        if is_mxfp4_draft and not is_mxfp4_backend_supported(inherited_backend):
            logger.info_once(
                "DSpark MXFP4 draft model does not support inherited "
                "moe_backend=%r from target model; falling back to auto MXFP4 "
                "backend selection (set speculative_config.moe_backend to "
                "override).",
                inherited_backend,
            )
            draft_vllm_config.kernel_config = replace(
                draft_vllm_config.kernel_config, moe_backend="auto"
            )
    return draft_vllm_config


def load_dspark_model(
    target_model: nn.Module,
    vllm_config: VllmConfig,
    *,
    draft_vllm_config: VllmConfig | None = None,
) -> nn.Module:
    speculative_config = vllm_config.speculative_config
    assert speculative_config is not None
    draft_model_config = speculative_config.draft_model_config

    from vllm.compilation.backends import set_model_tag
    from vllm.model_executor.model_loader import get_model
    from vllm.v1.worker.gpu.spec_decode.eagle.utils import (
        get_target_lm_head,
        maybe_share_target_embed,
        share_target_lm_head,
    )

    if draft_vllm_config is None:
        draft_vllm_config = build_dspark_draft_vllm_config(vllm_config)

    with set_model_tag("dspark_head"):
        draft_model = get_model(
            vllm_config=draft_vllm_config, model_config=draft_model_config
        )

    target_language_model = (
        target_model.get_language_model()
        if hasattr(target_model, "get_language_model")
        else target_model
    )
    target_inner = target_language_model.model
    draft_inner = draft_model.model
    target_vocab_size = vllm_config.model_config.get_vocab_size()

    if draft_model_config.get_vocab_size() <= target_vocab_size:
        maybe_share_target_embed(draft_model, draft_inner, target_inner)

    from vllm.model_executor.models.utils import PPMissingLayer

    draft_output_vocab_size = (
        getattr(draft_model_config.hf_config, "draft_vocab_size", None)
        or draft_model_config.get_vocab_size()
    )
    target_lm_head = get_target_lm_head(target_model, target_language_model)
    if not (
        speculative_config.prefill_context_kv_only
        and (target_lm_head is None or isinstance(target_lm_head, PPMissingLayer))
    ):
        share_target_lm_head(
            draft_model,
            target_lm_head,
            speculative_config.draft_lm_head_quantization,
            can_share=draft_output_vocab_size == target_vocab_size,
        )

    return draft_model
