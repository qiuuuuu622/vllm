# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import typing
from collections.abc import Callable, Iterable, Sequence
from contextlib import nullcontext
from dataclasses import replace
from functools import partial
from itertools import islice

import regex as re
import torch
import torch.nn as nn

import vllm.envs as envs
from vllm.compilation.breakable_cudagraph import (
    BreakableCUDAGraphCapture,
    eager_break_during_capture,
)
from vllm.config import CUDAGraphMode, VllmConfig, get_current_vllm_config_or_none
from vllm.config.kernel import MEGA_MOE_BACKENDS, NATIVE_MEGA_MOE_BACKENDS
from vllm.config.kv_transfer import dsv41_encoder_only_boundary_layer
from vllm.distributed import (
    get_pcp_group,
    get_pp_group,
    get_tensor_model_parallel_world_size,
    get_tp_group,
    tensor_model_parallel_all_reduce,
)
from vllm.distributed.parallel_state import (
    GroupCoordinator,
    get_token_parallel_group,
)
from vllm.distributed.utils import get_pp_indices
from vllm.forward_context import (
    get_forward_context,
    in_piecewise_cudagraph,
    is_forward_context_available,
    override_forward_context,
)
from vllm.logger import init_logger
from vllm.model_executor.kernels.linear.decode_gemv import SM12X_DECODE_GEMV
from vllm.model_executor.kernels.mhc.tilelang import (
    mhc_post_tilelang,
    mhc_pre_delayed_tilelang,
)
from vllm.model_executor.kernels.mhc.triton import hc_collapse_triton
from vllm.model_executor.layers.fused_moe import (
    fused_moe_make_expert_params_mapping,
)
from vllm.model_executor.layers.fused_moe.experts.trtllm_mxfp4_moe import (
    TrtLlmMxfp4ExpertsModular,
    TrtLlmMxfp4Mxfp8ExpertsModular,
)
from vllm.model_executor.layers.fused_moe.moe_output import (
    MoEOutput,
    UnfinalizedMoEOutput,
    finalize_moe_output,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize.flashinfer_rdma import (
    flush_pending_chunk_combine,
    has_pending_chunk_combine,
    pop_pending_engram_moe_sms_reserve,
    pop_pending_mhc_coefficients,
    pop_pending_post_moe1_overlap,
    register_pending_engram_moe_sms_reserve,
    register_pending_mhc_coefficients,
    register_pending_post_moe1_overlap,
)
from vllm.model_executor.layers.fused_moe.runner.moe_runner import (
    MoERunner,
    _unpack,
)
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.quantization.utils.mxfp8_activation import (
    quantize_mxfp8_rows,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kMxfp8Dynamic,
    kNvfp4Dynamic,
    kNvfp4DynamicToken,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import (
    default_weight_loader,
    drop_checkpoint_cache,
    drop_checkpoint_cache_if_needed,
)
from vllm.model_executor.models.interfaces import (
    SupportsLayerSlicing,
    resolve_safe_layer_cuts,
    EagleModelMixin,
    SupportsEagle3,
    SupportsLoRA,
    SupportsPP,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    WeightsMapper,
    extract_layer_index,
    is_pp_missing_parameter,
    make_layers,
    maybe_prefix,
)
from vllm.model_executor.utils import is_weights_pre_processed
from vllm.models.common.ops.sequence_parallel import (
    sp_all_gather,
    sp_padding_mask,
    sp_reduce_scatter,
    sp_shard,
)
from vllm.models.deepseek_v4.common.spec_decode import needs_mtp_hidden_buffer
from vllm.models.deepseek_v4.nvidia.model import (
    DeepseekV4MixtureOfExperts,
    MegaGateRoutingMetadata,
    _use_mega_gate,
    build_deepseek_v4_expert_mapping_lookup,
    make_deepseek_v4_expert_params_mapping,
    prepare_mega_gate_routing_metadata,
)
from vllm.models.deepseek_v4.nvidia.model import (
    DeepseekV4MoE as DeepseekV4MoEBase,
)
from vllm.models.deepseek_v41.attention import (
    DeepseekV4Attention,
    DeepseekV4GlobalCacheWriter,
)
from vllm.models.deepseek_v41.boundary_cache import (
    BoundarySkipBatch,
    DeepseekV4BoundaryCache,
    DeepseekV4BoundaryCacheMetadata,
)
from vllm.models.deepseek_v41.common.ops.packed_all_gather import (
    all_gather_coalesced_rows,
)
from vllm.models.deepseek_v41.decoder_replay_layers import DecoderReplayLayers
from vllm.models.deepseek_v41.nvidia.flash_mla_mega_attn import (
    DeepseekV4MegaAttnAttention,
)
from vllm.models.deepseek_v41.nvidia.flashinfer_sparse import (
    DeepseekV4FlashInferMLAAttention,
    DeepseekV4FlashInferSM120Attention,
)
from vllm.models.deepseek_v41.nvidia.flashmla import DeepseekV4FlashMLAAttention
from vllm.models.deepseek_v41.nvidia.ops.mxfp8_row_gather import (
    gathers_on_ring,
    pack_rows,
    unpack_rows,
)
from vllm.models.deepseek_v41.nvidia.ops.nvfp4_row_gather import (
    pack_rows as pack_nvfp4_rows,
)
from vllm.models.deepseek_v41.nvidia.ops.nvfp4_row_gather import (
    pack_token_rows as pack_nvfp4_token_rows,
)
from vllm.models.deepseek_v41.nvidia.ops.nvfp4_row_gather import (
    unpack_rows as unpack_nvfp4_rows,
)
from vllm.models.deepseek_v41.nvidia.ops.nvfp4_row_gather import (
    unpack_token_rows as unpack_nvfp4_token_rows,
)
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors
from vllm.utils.math_utils import cdiv, round_up
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.worker.ubatching import (
    dbo_comm_handoff,
    dbo_current_ubatch_id,
    dbo_current_ubatch_token_offset,
    dbo_enabled,
    dbo_handoff_slot,
    dbo_in_handoff_slot,
    dbo_should_serialize_comm,
)

from ..common.engram import (
    DEAD_ID,
    Engram,
    EngramBatch,
    EngramLayout,
    NgramHashState,
    can_share_engram_tables,
    gather_engram_hashes,
)
from ..common.mm_preprocess import IMAGE_SENTINEL_BASE_ID, image_sentinel_mask
from .dspark_checkpoint import is_dspark_checkpoint_weight, shared_dspark_checkpoint
from .ops.mhc import (
    MHC_OVERLAP_MAX_TOKENS,
    ampere_mhc_max_tokens,
    ampere_projection_splits,
    boundary_all_reduce,
    can_use_engram_fused_mhc,
    claim_or_flush_pending_wave_combine_for_mhc,
    defers_every_moe_finalize,
    hc_expand,
    init_ampere_all_reduce,
    init_mhc_all_reduce,
    mhc_all_reduce_max_tokens,
    mhc_boundary_weight,
    mhc_engram_fused_post_pre,
    mhc_post_collapse_norm_final_cute,
    mhc_post_cute,
    mhc_pre_delayed_ampere,
    mhc_pre_delayed_overlap,
    mhc_shifted_post_pre,
    moe_all_reduce,
    prepare_ampere_mhc,
    supports_ampere_all_reduce,
    supports_ampere_mhc_overlap,
    supports_mhc_all_reduce,
    supports_mhc_overlap,
    supports_sm120_mhc_post_collapse_norm_final,
    supports_sm120_mhc_post_cute,
    try_pcie_ipc_fused_moe_post_collapse,
    use_ampere_mhc,
)
from .pipeline import PipelineBoundary, PipelineRelay, get_pipeline_boundaries
from .quantization import DeferringHummingExperts, DeferringMarlinExperts
from .specialized_decode import records_decode_metadata, specialized_decode_config
from .specialized_decode.ampere import is_ampere
from .specialized_decode.hopper import is_hopper

if typing.TYPE_CHECKING:
    from vllm.v1.attention.backends.mla.sparse_swa import DeepseekSparseSWAMetadata

    from .ops.routing_front import RoutingFront
    from .specialized_decode.runtime.decode import DecodeStep, SpecializedDecode

logger = init_logger(__name__)


class DeepseekV4MoE(DeepseekV4MoEBase):
    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str = "",
        use_sequence_parallel: bool = False,
        reduce_results: bool = True,
        gate_outside_runner: bool = False,
    ):
        config = vllm_config.model_config.hf_config
        n_routed_experts = config.n_routed_experts
        n_activated_experts = config.num_experts_per_tok
        if extract_layer_index(prefix) >= config.num_hidden_layers:
            n_routed_experts = (
                getattr(config, "dspark_n_routed_experts", 0) or n_routed_experts
            )
            n_activated_experts = (
                getattr(config, "dspark_num_experts_per_tok", 0) or n_activated_experts
            )
        super().__init__(
            vllm_config,
            prefix=prefix,
            use_sequence_parallel=use_sequence_parallel,
            n_routed_experts=n_routed_experts,
            n_activated_experts=n_activated_experts,
            num_hash_layers=0,
            reduce_results=reduce_results,
            image_sentinel_lo=IMAGE_SENTINEL_BASE_ID,
            gate_outside_runner=gate_outside_runner,
        )
        self.routing_front: RoutingFront | None = None
        if current_platform.is_cuda() and current_platform.is_device_capability_family(
            120
        ):
            from .ops import routing_front

            self.routing_front = routing_front.RoutingFront()
            self.experts.routing_front = self.routing_front
        self.max_num_batched_tokens = (
            vllm_config.scheduler_config.max_num_batched_tokens
        )
        # Whether the layer's own tail finalizes the open output (see
        # `defer_finalize`).
        self.finalize_in_layer = False
        # Whether the experts take the token-parallel gather's quantized rows
        # (see `take_mxfp8_rows`).
        self.takes_routed_mxfp8_rows = False
        self.takes_mxfp8_rows = False
        self.takes_nvfp4_rows = False
        self.takes_nvfp4_token_rows = False
        self._nvfp4_shared_mxfp8 = False
        self.token_parallel_row_codec = (
            vllm_config.kernel_config.token_parallel_row_codec
        )

    def _nvfp4_a1_gscale(self) -> torch.Tensor | None:
        routed = getattr(self.experts, "routed_experts", None)
        qcfg = getattr(getattr(routed, "quant_method", None), "moe_quant_config", None)
        a1_gscale = getattr(qcfg, "a1_gscale", None)
        if isinstance(a1_gscale, torch.Tensor) and a1_gscale.numel() > 0:
            return a1_gscale.reshape(-1)[:1]
        return None

    def _routed_accepts_strided_nvfp4(self, num_tokens: int) -> bool:
        routed = getattr(self.experts, "routed_experts", None)
        moe_kernel = getattr(getattr(routed, "quant_method", None), "moe_kernel", None)
        fused_experts = getattr(moe_kernel, "fused_experts", None)
        uses_scatter = getattr(fused_experts, "uses_scatter_input", None)
        return bool(uses_scatter(num_tokens)) if callable(uses_scatter) else False

    def take_mxfp8_rows(self) -> None:
        """Hand the token-parallel gather's packed quantized rows to the
        experts as they are, once loaded:
        - `kMxfp8Dynamic` routed experts (MXFP4/NVFP4 W4A8 Humming) + b12x
          MXFP8 shared expert take MXFP8 rows directly (`mxfp8_row_gather`).
        - Under the `nvfp4` `token_parallel_row_codec`, `kNvfp4Dynamic` routed
          experts (`FlashInferCuteDSLSm12xExperts`) with a shared `a1_gscale`,
          or `kNvfp4DynamicToken` routed experts (SM120 Humming NVFP4 W4A4
          `DeferringHummingExperts`/`HummingIndexedExperts`), take 4-bit NVFP4
          rows (`nvfp4_row_gather`) and reconstruct MXFP8 (for b12x shared
          expert) or BF16 in the unpack pass.
        Otherwise the gather keeps BF16 rows."""
        from vllm.model_executor.kernels.linear.mxfp8.b12x import (
            B12xMxfp8LinearKernel,
        )

        gate_up = getattr(self.shared_experts, "gate_up_proj", None)
        kernel = getattr(getattr(gate_up, "quant_method", None), "kernel", None)
        routed_key = getattr(self.experts, "routed_input_quant_key", None)
        shared_is_b12x_mxfp8 = type(kernel) is B12xMxfp8LinearKernel
        self.takes_routed_mxfp8_rows = routed_key == kMxfp8Dynamic
        self.takes_mxfp8_rows = self.takes_routed_mxfp8_rows and shared_is_b12x_mxfp8
        nvfp4_rows = (
            self.token_parallel_row_codec == "nvfp4" and not self.takes_mxfp8_rows
        )
        self.takes_nvfp4_rows = (
            nvfp4_rows
            and routed_key == kNvfp4Dynamic
            and self._nvfp4_a1_gscale() is not None
        )
        self.takes_nvfp4_token_rows = (
            nvfp4_rows
            and not self.takes_nvfp4_rows
            and routed_key == kNvfp4DynamicToken
        )
        self._nvfp4_shared_mxfp8 = (
            self.takes_nvfp4_rows or self.takes_nvfp4_token_rows
        ) and shared_is_b12x_mxfp8
        routed_experts = getattr(self.experts, "routed_experts", None)
        moe_kernel = getattr(
            getattr(routed_experts, "quant_method", None),
            "moe_kernel",
            None,
        )
        rdma_pf = (
            getattr(moe_kernel, "prepare_finalize", None)
            if moe_kernel is not None
            else None
        )
        rdma_pipe_mxfp8_shared = (
            shared_is_b12x_mxfp8
            and rdma_pf is not None
            and (
                getattr(rdma_pf, "supports_chunk_pipeline", lambda: False)()
                or getattr(rdma_pf, "supports_expert_pipeline", lambda: False)()
            )
            and getattr(
                getattr(moe_kernel, "fused_experts", None),
                "input_quant_key",
                lambda: None,
            )()
            == kMxfp8Dynamic
        )
        if self.takes_mxfp8_rows or self._nvfp4_shared_mxfp8 or rdma_pipe_mxfp8_shared:
            assert gate_up is not None
            gate_up.prequantized_input = True

    def defer_finalize(self, finalize_in_layer: bool = False) -> None:
        """Leave the routed top-k reduction and the shared-expert add open.

        The next layer's first mHC boundary finalizes them with its all-reduce;
        with `finalize_in_layer`, the layer's own tail does (`moe_all_reduce`,
        or `finalize_moe_output` before a reduce-scatter). Only experts that
        can stop after GEMM2 defer: the modular TRTLLM MXFP4 experts (SM100),
        the SM80 and SM90 Marlin experts and the SM12x Humming experts. On
        SM12x the consumers take any number of rows; elsewhere the fused
        kernel takes as many tokens as its boundaries do.
        """
        moe_config = self.experts.moe_config
        experts_cls = getattr(
            self.experts.routed_experts.quant_method, "experts_cls", None
        )
        if (
            experts_cls
            in (
                TrtLlmMxfp4ExpertsModular,
                TrtLlmMxfp4Mxfp8ExpertsModular,
                DeferringMarlinExperts,
                DeferringHummingExperts,
            )
            and self.experts.routed_scaling_factor == 1.0
        ):
            max_num_tokens = (
                self.max_num_batched_tokens
                if defers_every_moe_finalize()
                else mhc_all_reduce_max_tokens()
            )
            moe_config.defer_moe_finalize(max_num_tokens)
            self.finalize_in_layer = finalize_in_layer
            if moe_config.use_deferred_moe_finalize:
                logger.info_once(
                    "DSV4.1: MoE top-k finalize and shared add left to the "
                    "consumer for up to %d tokens.",
                    max_num_tokens,
                )

    def defers_finalize(self, num_tokens: int) -> bool:
        return (
            not self.use_native_mega_moe
            and self.experts.moe_config.should_defer_moe_finalize(num_tokens)
        )

    def _can_pad_token_parallel_output(self) -> bool:
        return (
            hasattr(self.experts, "supports_padded_output_rows")
            and self.experts.supports_padded_output_rows()
        )

    def forward_token_parallel(
        self,
        x: torch.Tensor,
        num_tokens: int,
        input_ids: torch.Tensor | None,
        *,
        output_row_multiple: int = 1,
    ) -> torch.Tensor | MoEOutput:
        """The TP-partial MoE output of all `num_tokens` rows of a token-parallel
        layer from this rank's rows `x`, open where the experts defer their
        finalize. Rows the experts take quantized are routed here and travel
        packed with their top-k, which the experts take directly: as NVFP4
        (`nvfp4_row_gather`) on every step, whatever transport carries them,
        and as MXFP8 (`mxfp8_row_gather`) when the gather runs on the DMA ring,
        the experts quantizing BF16 rows to the same MXFP8 otherwise.

        When `output_row_multiple > 1` and the backend supports row-aligned
        outputs, trailing rows `[num_tokens:round_up(num_tokens, output_row_multiple)]`
        are zero-padded in place so downstream `sp_reduce_scatter` skips `F.pad`."""
        top_k = self.experts.router.top_k
        front = self.routing_front
        can_route_locally = (
            self.gate_outside_runner
            and front is not None
            and front.takes_given(self.experts)
        )
        pad_output = (
            output_row_multiple > 1
            and num_tokens % output_row_multiple != 0
            and not torch.compiler.is_compiling()
            and not self.defers_finalize(num_tokens)
            and self._can_pad_token_parallel_output()
        )
        padded_m = (
            round_up(num_tokens, output_row_multiple) if pad_output else num_tokens
        )
        gather_mode: str | None = None
        if can_route_locally:
            if self.takes_mxfp8_rows and gathers_on_ring(x, top_k):
                gather_mode = "mxfp8"
            elif self.takes_nvfp4_rows:
                gather_mode = "nvfp4"
            elif self.takes_nvfp4_token_rows:
                gather_mode = "nvfp4_token"
        if gather_mode is None:
            gathered = sp_all_gather(x)
            hidden_states = gathered[:num_tokens]
            if self.defers_finalize(num_tokens):
                return self.forward_unfinalized(hidden_states, input_ids)
            if pad_output:
                if (
                    getattr(self.gate, "tid2eid", None) is not None
                    and input_ids is None
                ):
                    raise ValueError("DeepSeek V4 hash MoE routing requires input_ids.")
                if (
                    getattr(self.gate, "bias_vl", None) is not None
                    and input_ids is None
                ):
                    raise ValueError(
                        "DeepSeek V4 vision MoE routing requires input_ids."
                    )
                shared_in = (
                    gathered
                    if getattr(self, "shared_experts", None) is not None
                    and gathered.shape[0] == padded_m
                    else None
                )
                return self._forward_fused_moe(
                    hidden_states,
                    input_ids,
                    shared_experts_input=shared_in,
                    output_row_multiple=output_row_multiple,
                )
            return self(hidden_states, input_ids)
        assert front is not None
        logger.info_once(
            "DSV4.1 token-parallel MoE: rows routed locally and gathered as %s "
            "with their top-k.",
            gather_mode.upper(),
        )
        router_logits, _ = self.gate(x)
        # The router reads the padding mask from the forward context; hand it
        # this rank's rows of it.
        forward_context = (
            get_forward_context()
            if envs.VLLM_MOE_SKIP_PADDING and is_forward_context_available()
            else None
        )
        is_padding = None if forward_context is None else forward_context.is_padding
        if (
            forward_context is not None
            and is_padding is not None
            and is_padding.shape[0] >= num_tokens
        ):
            forward_context.is_padding = sp_shard(is_padding[:num_tokens])
        try:
            topk_weights, topk_ids = self.experts.router.select_experts(
                hidden_states=x,
                router_logits=router_logits,
                topk_indices_dtype=torch.int32,
                input_ids=None if input_ids is None else sp_shard(input_ids),
            )
        finally:
            if forward_context is not None:
                forward_context.is_padding = is_padding
        if gather_mode == "mxfp8":
            packed = pack_rows(x, topk_weights, topk_ids)
            gathered = sp_all_gather(packed)
            unpack_count = (
                padded_m
                if pad_output
                and getattr(self, "shared_experts", None) is not None
                and gathered.shape[0] == padded_m
                else num_tokens
            )
            codes, scales, topk_weights, topk_ids = unpack_rows(
                gathered[:unpack_count], x.shape[1], topk_ids.shape[1]
            )
            shared_rows: torch.Tensor | QuantizedActivation | None = None
            if unpack_count > num_tokens:
                shared_rows = QuantizedActivation(
                    codes, scales, x.dtype, codes.shape, kMxfp8Dynamic
                )
                codes = codes[:num_tokens]
                scales = scales[:num_tokens]
                topk_weights = topk_weights[:num_tokens]
                topk_ids = topk_ids[:num_tokens]
            rows = QuantizedActivation(
                codes, scales, x.dtype, codes.shape, kMxfp8Dynamic
            )
        else:
            shared_format: typing.Literal["none", "mxfp8", "bf16"] = (
                "none"
                if self.shared_experts is None
                else ("mxfp8" if self._nvfp4_shared_mxfp8 else "bf16")
            )
            if gather_mode == "nvfp4_token":
                packed = pack_nvfp4_token_rows(x, topk_weights, topk_ids)
                gathered = sp_all_gather(packed)
                unpack_count = (
                    padded_m
                    if pad_output
                    and self.shared_experts is not None
                    and gathered.shape[0] == padded_m
                    else num_tokens
                )
                codes, scales, token_scales, topk_weights, topk_ids, shared = (
                    unpack_nvfp4_token_rows(
                        gathered[:unpack_count],
                        x.shape[1],
                        topk_ids.shape[1],
                        shared_format=shared_format,
                    )
                )
                if unpack_count > num_tokens:
                    codes = codes[:num_tokens]
                    scales = scales[:num_tokens]
                    token_scales = token_scales[:num_tokens]
                    topk_weights = topk_weights[:num_tokens]
                    topk_ids = topk_ids[:num_tokens]
                rows = QuantizedActivation(
                    codes,
                    scales,
                    x.dtype,
                    torch.Size((codes.shape[0], x.shape[1])),
                    kNvfp4DynamicToken,
                    scale2=token_scales,
                )
            else:
                a1_gscale = self._nvfp4_a1_gscale()
                assert a1_gscale is not None
                packed = pack_nvfp4_rows(x, a1_gscale, topk_weights, topk_ids)
                gathered = sp_all_gather(packed)
                unpack_count = (
                    padded_m
                    if pad_output
                    and self.shared_experts is not None
                    and gathered.shape[0] == padded_m
                    else num_tokens
                )
                codes, scales, topk_weights, topk_ids, shared = unpack_nvfp4_rows(
                    gathered[:unpack_count],
                    x.shape[1],
                    topk_ids.shape[1],
                    a1_gscale,
                    shared_format=shared_format,
                    zero_copy_routed=self._routed_accepts_strided_nvfp4(num_tokens),
                )
                if unpack_count > num_tokens:
                    codes = codes[:num_tokens]
                    scales = scales[:num_tokens]
                    topk_weights = topk_weights[:num_tokens]
                    topk_ids = topk_ids[:num_tokens]
                rows = QuantizedActivation(
                    codes,
                    scales,
                    x.dtype,
                    torch.Size((codes.shape[0], x.shape[1])),
                    kNvfp4Dynamic,
                )
            if isinstance(shared, tuple):
                shared_codes, shared_scales = shared
                shared_rows = QuantizedActivation(
                    shared_codes,
                    shared_scales,
                    x.dtype,
                    shared_codes.shape,
                    kMxfp8Dynamic,
                )
            else:
                shared_rows = shared
        with front.given(topk_weights, topk_ids):
            if self.defers_finalize(num_tokens):
                return self.forward_unfinalized(
                    rows,
                    input_ids,
                    router_logits=topk_weights,
                    shared_experts_input=shared_rows,
                )
            extra_kwargs: dict[str, typing.Any] = {}
            if pad_output:
                extra_kwargs["output_row_multiple"] = output_row_multiple
            return self.experts(
                hidden_states=rows,
                router_logits=topk_weights,
                input_ids=input_ids,
                shared_experts_input=shared_rows,
                **extra_kwargs,
            )

    def can_take_prequantized_routed_mxfp8_rows(
        self, hidden_states: torch.Tensor
    ) -> bool:
        """Whether this MoE layer's routed experts consume pre-quantized MXFP8
        rows directly (including M <= SM12X_DECODE_GEMV.max_rows where shared
        experts stay on BF16 for decode GEMV)."""
        takes_routed = bool(
            getattr(self, "takes_routed_mxfp8_rows", False) or self.takes_mxfp8_rows
        )
        return not (
            not takes_routed
            or torch.compiler.is_compiling()
            or hidden_states.ndim != 2
            or hidden_states.dtype != torch.bfloat16
            or not hidden_states.is_contiguous()
            or hidden_states.shape[1] % 128 != 0
            or getattr(self.experts, "do_naive_dispatch_combine", False)
            or getattr(self.experts, "routed_input_transform", None) is not None
            or getattr(getattr(self.experts, "moe_config", None), "pcp_size", 1) != 1
        )

    def can_take_prequantized_mxfp8_rows(self, hidden_states: torch.Tensor) -> bool:
        """Whether this MoE layer consumes pre-quantized MXFP8 rows directly
        (both routed Humming experts and b12x shared experts)."""
        return (
            self.takes_mxfp8_rows
            and hidden_states.ndim == 2
            and hidden_states.shape[0] > SM12X_DECODE_GEMV.max_rows
            and self.can_take_prequantized_routed_mxfp8_rows(hidden_states)
        )

    def _ffn_uses_chunk_pipeline(self) -> bool:
        # VLLM_PREFILL_QUANT_FUSION
        routed = getattr(self.experts, "routed_experts", None)
        moe_kernel = getattr(getattr(routed, "quant_method", None), "moe_kernel", None)
        rdma_pf = getattr(moe_kernel, "prepare_finalize", None)
        return bool(
            rdma_pf is not None
            and getattr(rdma_pf, "supports_chunk_pipeline", lambda: False)()
        )

    def _maybe_prequantize_mxfp8_rows(
        self, hidden_states: torch.Tensor
    ) -> QuantizedActivation | None:
        """Quantize `[M, H]` BF16 rows once for both shared and routed experts
        when M exceeds the BF16 decode GEMV ceiling (`SM12X_DECODE_GEMV`)."""
        if not self.can_take_prequantized_mxfp8_rows(hidden_states):
            return None
        # For chunk_pipeline (or hybrid mode on multi-chunk prefill), leave
        # unfused BF16 fallback to `run_chunk_pipeline`'s chunk-0-first
        # quantizer; fused `PostCollapse` enters via `forward_prequantized`.
        if self._ffn_uses_chunk_pipeline():
            if not self._ffn_uses_expert_pipeline():
                return None
            max_chunk = envs.VLLM_FLASHINFER_RDMA_MAX_CHUNK_TOKENS
            if max_chunk > 0 and hidden_states.shape[0] > max_chunk:
                return None
        # VLLM_MXFP8_CUBLAS_M16_ZEROPAD: pad unaligned large-M prequantized codes to 16-row boundary
        # while keeping logical `[m, k]` view for routed experts & shared_gu.
        m_rows, k_cols = int(hidden_states.shape[0]), int(hidden_states.shape[1])
        if (
            (m_rows % 16) != 0
            and hidden_states.is_cuda
            and not torch.compiler.is_compiling()
            and not torch.cuda.is_current_stream_capturing()
        ):
            from vllm.model_executor.kernels.linear.mxfp8.b12x import (
                _attach_m16_padded_2d,
                _m16_zeropad_min_tokens,
                _m16_zeropad_enabled,
            )

            if m_rows >= _m16_zeropad_min_tokens() and _m16_zeropad_enabled():
                m_pad = (m_rows + 15) & ~15
                codes_buf = torch.empty(
                    (m_pad, k_cols),
                    dtype=torch.float8_e4m3fn,
                    device=hidden_states.device,
                )
                codes_buf[m_rows:].zero_()
                codes, scales = quantize_mxfp8_rows(
                    hidden_states, codes=codes_buf[:m_rows]
                )
                _attach_m16_padded_2d(codes, codes_buf)
                return QuantizedActivation(
                    codes, scales, hidden_states.dtype, codes.shape, kMxfp8Dynamic
                )
        codes, scales = quantize_mxfp8_rows(hidden_states)
        return QuantizedActivation(
            codes, scales, hidden_states.dtype, codes.shape, kMxfp8Dynamic
        )

    def _forward_fused_moe(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor | None = None,
        shared_experts_input: torch.Tensor | QuantizedActivation | None = None,
        output_row_multiple: int = 1,
        prequant_hidden_states: QuantizedActivation | None = None,
    ) -> torch.Tensor:
        org_shape = hidden_states.shape
        router_logits = hidden_states
        if self.gate_outside_runner:
            router_logits, _ = self.gate(hidden_states)
        experts_input: torch.Tensor | QuantizedActivation = hidden_states
        prequant = (
            prequant_hidden_states
            if prequant_hidden_states is not None
            else self._maybe_prequantize_mxfp8_rows(hidden_states)
        )
        if prequant is not None:
            experts_input = prequant
            if prequant_hidden_states is not None and shared_experts_input is None:
                shared_experts_input = hidden_states
        extra: dict[str, typing.Any] = {}
        if shared_experts_input is not None:
            extra["shared_experts_input"] = shared_experts_input
        if output_row_multiple > 1:
            extra["output_row_multiple"] = output_row_multiple
        final_hidden_states = self.experts(
            hidden_states=experts_input,
            router_logits=router_logits,
            input_ids=input_ids,
            **extra,
        )
        if output_row_multiple > 1 and final_hidden_states.shape[0] != org_shape[0]:
            return final_hidden_states
        return final_hidden_states.view(org_shape)

    def forward_prequantized(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor | None = None,
        mega_gate_metadata: MegaGateRoutingMetadata | None = None,
        *,
        prequant_hidden_states: QuantizedActivation,
        shared_experts_input: torch.Tensor | QuantizedActivation | None = None,
    ) -> torch.Tensor:
        """Run fused MoE using MXFP8 activations already quantized by
        `PostCollapse`, keeping BF16 `hidden_states` for `self.gate`."""
        del mega_gate_metadata
        if self.gate.tid2eid is not None and input_ids is None:
            raise ValueError("DeepSeek V4 hash MoE routing requires input_ids.")
        bias_vl = getattr(self.gate, "bias_vl", None)
        if bias_vl is not None and input_ids is None:
            raise ValueError("DeepSeek V4 vision MoE routing requires input_ids.")
        return self._forward_fused_moe(
            hidden_states,
            input_ids,
            shared_experts_input=(
                shared_experts_input
                if shared_experts_input is not None
                else hidden_states
            ),
            prequant_hidden_states=prequant_hidden_states,
        )

    def forward_unfinalized(
        self,
        hidden_states: torch.Tensor | QuantizedActivation,
        input_ids: torch.Tensor | None,
        router_logits: torch.Tensor | None = None,
        shared_experts_input: torch.Tensor | QuantizedActivation | None = None,
        *,
        prequant_hidden_states: QuantizedActivation | None = None,
    ) -> MoEOutput:
        """`forward` with the routed top-k reduction, the shared-expert add and
        the all-reduce left open."""
        if router_logits is None:
            assert isinstance(hidden_states, torch.Tensor)
            bf16_hidden_states = hidden_states
            router_logits = (
                self.gate(hidden_states)[0]
                if self.gate_outside_runner
                else hidden_states
            )
            prequant = (
                prequant_hidden_states
                if prequant_hidden_states is not None
                else self._maybe_prequantize_mxfp8_rows(hidden_states)
            )
            if prequant is not None:
                hidden_states = prequant
                if prequant_hidden_states is not None and shared_experts_input is None:
                    shared_experts_input = bf16_hidden_states
        if shared_experts_input is None:
            shared_experts_input = hidden_states
        # The runner's custom op returns tensors only, so run its body directly.
        shared_output, routed = _unpack(
            self.experts._forward_impl(
                hidden_states, router_logits, shared_experts_input, input_ids
            )
        )
        assert shared_output is not None
        assert isinstance(routed, UnfinalizedMoEOutput)
        return MoEOutput(routed=routed, shared_output=shared_output)


def _select_dsv4_attn_cls(vllm_config: VllmConfig) -> type[DeepseekV4Attention]:
    """Pick the CUDA sparse-MLA attention class for the configured backend.

    The generic CUDA backend selector does not instantiate DSv4 layers directly,
    so map generic sparse-MLA choices to the DSv4-specialized attention class.
    Without an explicit backend: SM12 takes FlashInfer, SM100 takes mega
    attention where the topology allows it, SM90 takes the FlashMLA layer
    with CuTe DSL decode attention, and everything else keeps the FlashMLA
    path.
    """
    backend = vllm_config.attention_config.backend
    if is_ampere():
        # No FlashMLA or DeepGEMM build runs on SM80; its own kernels do.
        if backend is not None or (
            vllm_config.parallel_config.prefill_context_parallel_size > 1
        ):
            raise NotImplementedError(
                "DeepSeek-V4.1 on SM80 runs its own sparse-MLA kernels: it takes "
                "no attention backend choice and no prefill context parallelism."
            )
        from .specialized_decode.ampere.attention import DeepseekV41AmpereAttention

        return DeepseekV41AmpereAttention
    device_capability = current_platform.get_device_capability()
    if vllm_config.parallel_config.prefill_context_parallel_size > 1:
        if device_capability is not None and device_capability.major == 12:
            if backend not in (
                None,
                AttentionBackendEnum.FLASHINFER_MLA_SPARSE_DSV4,
                AttentionBackendEnum.FLASHINFER_MLA_SPARSE_DSV41,
            ):
                raise NotImplementedError(
                    "DeepSeek-V4.1 PCP on SM120 requires FlashInfer sparse attention."
                )
            return DeepseekV4FlashInferSM120Attention
        if backend not in (
            None,
            AttentionBackendEnum.FLASHMLA_SPARSE,
            AttentionBackendEnum.FLASHMLA_SPARSE_DSV4,
            AttentionBackendEnum.FLASHMLA_SPARSE_DSV41,
        ):
            raise NotImplementedError(
                "DeepSeek-V4.1 PCP requires FlashMLA sparse attention."
            )
        return DeepseekV4FlashMLAAttention
    if backend is None and is_hopper():
        # Decode without FlashMLA's 64-head padding; an explicit FlashMLA
        # backend keeps the stock decode.
        from .specialized_decode.hopper.attention import DeepseekV41HopperAttention

        return DeepseekV41HopperAttention
    if backend in (
        AttentionBackendEnum.FLASHINFER_MLA_SPARSE,
        AttentionBackendEnum.FLASHINFER_MLA_SPARSE_SM120,
    ):
        raise ValueError(
            f"{backend.name} is not a DeepSeek V4.1 attention backend. "
            "Use FLASHINFER_MLA_SPARSE_DSV41 for DeepSeek V4.1 FlashInfer "
            "sparse MLA."
        )
    if backend in (
        AttentionBackendEnum.FLASHINFER_MLA_SPARSE_DSV4,
        AttentionBackendEnum.FLASHINFER_MLA_SPARSE_DSV41,
    ):
        if device_capability is not None and device_capability.major == 12:
            return DeepseekV4FlashInferSM120Attention
        return DeepseekV4FlashInferMLAAttention
    if backend is AttentionBackendEnum.FLASHMLA_MEGA_ATTN_DSV41:
        # FlashMLA mega attention reads the grouped ``wo_a`` weight directly
        # from its fused quantized output. LoRA wraps that layer after model
        # construction, so use the split-KV path whose grouped projection
        # explicitly applies the adapter delta.
        if vllm_config.lora_config is not None:
            return DeepseekV4FlashMLAAttention
        return DeepseekV4MegaAttnAttention
    if backend in (
        AttentionBackendEnum.FLASHMLA_SPARSE,
        AttentionBackendEnum.FLASHMLA_SPARSE_DSV4,
        AttentionBackendEnum.FLASHMLA_SPARSE_DSV41,
    ):
        return DeepseekV4FlashMLAAttention

    if device_capability is not None and device_capability.major == 12:
        return DeepseekV4FlashInferSM120Attention
    # Mega attention is the SM100 default: it fuses Q RoPE, sparse attention,
    # the output's inverse RoPE and its FP8 cast into one launch, and brings
    # the 288 B NVFP4 compressed record -- the format the reference
    # implementation itself stores. It declines topologies it cannot serve
    # (non-SM100, TP that leaves fewer than WV_GROUP_SIZE heads per wo_a
    # group, a build without the kernel), which then fall through to FlashMLA.
    if vllm_config.lora_config is None and DeepseekV4MegaAttnAttention.is_available_for(
        vllm_config
    ):
        return DeepseekV4MegaAttnAttention
    return DeepseekV4FlashMLAAttention


def _use_sequence_parallel(vllm_config: VllmConfig) -> bool:
    parallel_config = vllm_config.parallel_config
    moe_needs_token_sharded_input = (
        vllm_config.kernel_config.moe_backend in MEGA_MOE_BACKENDS
    )
    return (
        parallel_config.enable_expert_parallel
        and parallel_config.tensor_parallel_size > 1
        and (moe_needs_token_sharded_input or parallel_config.data_parallel_size > 1)
    )


def _token_parallel_end(vllm_config: VllmConfig) -> int:
    """The first layer past the token-parallel ones.

    With tensor-parallel experts, the layers before the last KV source shard
    their token rows across the TP ranks: mHC and the projections run once
    per token, attention runs every head on the local rows over the KV every
    rank gathers, and the MoE all-gathers its input and reduce-scatters its
    output. The SWA bounded replay from the last KV source on keeps every row
    on every rank. 0 turns this off.
    """
    parallel_config = vllm_config.parallel_config
    if (
        not envs.VLLM_DSV41_TOKEN_PARALLEL
        or parallel_config.tensor_parallel_size == 1
        or parallel_config.enable_expert_parallel
        or parallel_config.pipeline_parallel_size > 1
        or parallel_config.prefill_context_parallel_size > 1
        or parallel_config.decode_context_parallel_size > 1
        or vllm_config.lora_config is not None
    ):
        return 0
    return max(vllm_config.model_config.hf_config.kv_source_layer_ids)


def token_parallel_min_tokens(vllm_config: VllmConfig) -> int:
    """The fewest tokens a step shards across the token-parallel layers
    (`VLLM_DSV41_TOKEN_PARALLEL_MIN_TOKENS`, by default one past the largest
    CUDA graph).

    Smaller steps run those layers on every row on every rank instead: the
    layers hold whole attention weights, so a rank attends every head of every
    row, skips the token-parallel gathers, and all-reduces the MoE output. A
    PIECEWISE graph step from this size on shards its rows and runs each
    layer's attention, which reads the shard's metadata, in a graph break.
    """
    compilation = vllm_config.compilation_config
    if compilation.cudagraph_mode == CUDAGraphMode.NONE:
        return 0
    if envs.VLLM_DSV41_TOKEN_PARALLEL_MIN_TOKENS is not None:
        return envs.VLLM_DSV41_TOKEN_PARALLEL_MIN_TOKENS
    return (compilation.max_cudagraph_capture_size or 0) + 1


def shards_token_parallel_rows(
    num_tokens: int, min_tokens: int, cudagraph_mode: CUDAGraphMode
) -> bool:
    """Whether a step of `num_tokens` padded tokens shards the token-parallel
    layers' rows: from `min_tokens` on, outside FULL graphs, which would hold
    the shard's attention metadata in the graph."""
    return num_tokens >= min_tokens and cudagraph_mode != CUDAGraphMode.FULL


def _shard_fused_wqa_wkv(vllm_config: VllmConfig) -> bool:
    """Whether large batches shard fused_wqa_wkv by token and all-gather the output."""
    ca_comm = getattr(get_tp_group().device_communicator, "ca_comm", None)
    return (
        current_platform.is_device_capability(90)
        and not _use_sequence_parallel(vllm_config)
        and vllm_config.lora_config is None
        and not vllm_config.parallel_config.use_ubatching
        and not envs.VLLM_BATCH_INVARIANT
        and ca_comm is not None
        and not ca_comm.disabled
        and ca_comm.fully_connected
    )


def maybe_init_gemm_rs(vllm_config: VllmConfig, use_sequence_parallel: bool) -> bool:
    """Set up the fused `wo_b` GEMM + reduce-scatter when opted in.

    Sequence parallel is the only topology where `wo_b` ends in a
    reduce-scatter, so the kernel is bound to RS mode. The workspace is a
    process-wide singleton shared with any other model code in this worker
    (the DSpark drafter reuses it), and its NVLink multicast rendezvous is
    collective, so every TP rank must take the same decision here.
    """
    if not (use_sequence_parallel and envs.VLLM_ENABLE_GEMM_RS):
        return False
    if vllm_config.lora_config is not None:
        # The fused kernel reads wo_b's base weight and has no LoRA epilogue.
        logger.warning_once(
            "DeepSeek-V4.1 GEMM-RS is disabled because LoRA is enabled."
        )
        return False

    # The kernel module pulls in cute_dsl, so import it only once opted in.
    from vllm.model_executor.kernels.linear.cute_dsl.gemm_rs_ar import (
        maybe_init_gemm_rs_ar,
    )

    hidden_size = vllm_config.model_config.hf_config.hidden_size
    if not maybe_init_gemm_rs_ar(vllm_config, N=hidden_size, all_reduce=False):
        return False
    logger.info_once("To disable DeepSeek-V4.1 GEMM-RS, set VLLM_ENABLE_GEMM_RS=0.")
    return True


def _resolve_layer_mhc_stream(
    mhc_stream: torch.cuda.Stream | None,
    *,
    ampere_mhc: bool,
    num_tokens: int,
    max_tokens: int,
) -> tuple[torch.cuda.Stream | None, BreakableCUDAGraphCapture | None]:
    """Return `(active_mhc_stream, active_capture)` for a decoder layer.

    Enables side-stream overlap in FULL graphs and inside active breakable
    PIECEWISE segments on the CuTe DSL path (`ampere_mhc`), where pending side
    streams join automatically before any eager break.
    """
    capture = BreakableCUDAGraphCapture.current()
    if mhc_stream is not None and (
        (
            in_piecewise_cudagraph()
            and not (ampere_mhc and capture is not None and capture._capturing)
        )
        or not 0 < num_tokens <= max_tokens
        or not torch.cuda.is_current_stream_capturing()
    ):
        return None, capture
    return mhc_stream, capture


class DeepseekV4DecoderLayer(nn.Module):
    _shared_pf_streams: typing.ClassVar[dict[int, torch.cuda.Stream]] = {}

    def __init__(
        self,
        vllm_config,
        prefix,
        topk_indices_buffer: torch.Tensor | None = None,
        aux_stream_list: list[torch.cuda.Stream] | None = None,
        candidate_block_buffer: torch.Tensor | None = None,
        engram_layout: EngramLayout | None = None,
        engram_prefetch_stream: torch.cuda.Stream | None = None,
        run_gemm_rs: bool = False,
        mhc_stream: torch.cuda.Stream | None = None,
        fuse_mhc_all_reduce: bool = False,
        token_parallel_end: int = 0,
    ):
        super().__init__()

        config = vllm_config.model_config.hf_config
        self.hidden_size = config.hidden_size
        self.mhc_stream = mhc_stream
        self.fuse_mhc_all_reduce = fuse_mhc_all_reduce
        # SM80 runs every mHC boundary through its CuTe DSL kernels, SM90 the
        # small ones, with the coefficients on mhc_stream in FULL graphs of up
        # to this many tokens.
        self.ampere_mhc = use_ampere_mhc()
        self.mhc_overlap_max_tokens = (
            ampere_mhc_max_tokens() if self.ampere_mhc else MHC_OVERLAP_MAX_TOKENS
        )
        # A token-parallel layer keeps its rows sharded: it gathers the
        # tensor-parallel experts' input and reduce-scatters their output.
        self.token_parallel = extract_layer_index(prefix) < token_parallel_end
        # Whether this step shards the layer's rows (see token_parallel_min_tokens).
        self.token_parallel_step = self.token_parallel
        self.use_sequence_parallel = (
            _use_sequence_parallel(vllm_config) or self.token_parallel
        )

        self.engram: Engram | None = None
        if engram_layout is not None:
            layer_id = extract_layer_index(prefix)
            if layer_id in engram_layout.layer_ids:
                engram_cls = Engram
                engram_config = vllm_config.engram_config
                if engram_config and engram_config.peer_group_store is not None:
                    from .ops.engram_pool import PoolEngram as engram_cls
                shard_wkv_gate = (
                    engram_cls is Engram
                    and envs.VLLM_DSV41_ENGRAM_SHARD_WKV
                    and current_platform.is_cuda()
                    and current_platform.is_device_capability_family(120)
                )
                self.engram = engram_cls(
                    config,
                    vllm_config.quant_config,
                    engram_layout,
                    engram_layout.layer_ids.index(layer_id),
                    use_sequence_parallel=self.use_sequence_parallel,
                    prefix=f"{prefix}.engram",
                    prefetch_stream=engram_prefetch_stream,
                    row_parallel_wkv=True,
                    shard_wkv_gate=shard_wkv_gate,
                )

        self.rms_norm_eps = config.rms_norm_eps
        self.attn = _select_dsv4_attn_cls(vllm_config)(
            vllm_config,
            prefix=f"{prefix}.attn",
            topk_indices_buffer=topk_indices_buffer,
            aux_stream_list=aux_stream_list,
            candidate_block_buffer=candidate_block_buffer,
            token_parallel=self.token_parallel,
        )
        if (
            self.use_sequence_parallel or fuse_mhc_all_reduce
        ) and not self.token_parallel:
            self.attn.wo_b.reduce_results = False
            if run_gemm_rs:
                # Binds only when wo_b's kernel and shape qualify; otherwise
                # forward keeps the separate reduce-scatter below.
                self.attn.bind_gemm_rs()
        self.attn.shard_fused_wqa_wkv = (
            not self.token_parallel and _shard_fused_wqa_wkv(vllm_config)
        )
        self.ffn = DeepseekV4MoE(
            vllm_config,
            prefix=f"{prefix}.ffn",
            use_sequence_parallel=self.use_sequence_parallel
            and not self.token_parallel,
            reduce_results=not (fuse_mhc_all_reduce or self.token_parallel),
            gate_outside_runner=self.token_parallel,
        )

        # SM12x decode steps up to `VLLM_DSV41_L2_PREFETCH_MAX_ROWS` prefetch
        # the projections' weights into L2 during the boundaries' all-reduces
        # (ops/weight_prefetch.py). Skip at TP=1 where there is no boundary
        # all-reduce to hide behind, or when disabled (`=0`).
        self.weight_prefetch = None
        l2_prefetch_max_rows = envs.VLLM_DSV41_L2_PREFETCH_MAX_ROWS
        if (
            l2_prefetch_max_rows > 0
            and current_platform.is_cuda()
            and current_platform.is_device_capability_family(120)
            and self.attn.wo_b.tp_size > 1
        ):
            from .ops.weight_prefetch import LayerWeightPrefetch

            attn = self.attn
            engram_wkv = (
                getattr(self.engram, "wkv", None) if self.engram is not None else None
            )
            # In the order a step reads them.
            self.weight_prefetch = LayerWeightPrefetch(
                [
                    engram_wkv,
                    attn.fused_wqa_wkv,
                    attn.compressor,
                    attn.indexer,
                    attn.q_norm,
                    attn.kv_norm,
                    attn.wq_b,
                    attn.wo_a,
                    attn.wo_b,
                ],
                [self.ffn.gate, self.ffn.shared_experts],
                max_rows=l2_prefetch_max_rows,
            )
        # The attention output's all-reduce runs in the second boundary instead
        # of wo_b, after the MoE front's prefetch is launched (or to fuse with
        # SM120 Lamport 4+4 PostCollapse + RMSNorm when enabled), so that
        # prefetch streams during the all-reduce rather than beside mHC.
        self.reduce_attn_in_boundary = (
            (
                self.weight_prefetch is not None
                or (
                    envs.VLLM_DSV41_FUSED_AR_POST_COLLAPSE
                    and current_platform.is_cuda()
                    and current_platform.is_device_capability_family(120)
                )
            )
            and self.attn.wo_b.reduce_results
            and self.attn.wo_b.tp_size > 1
        )
        if self.reduce_attn_in_boundary:
            self.attn.wo_b.reduce_results = False

        self.attn_norm = RMSNorm(self.hidden_size, self.rms_norm_eps)
        self.ffn_norm = RMSNorm(self.hidden_size, self.rms_norm_eps)
        self.hc_mult = config.hc_mult
        boundary_layer = (
            dsv41_encoder_only_boundary_layer(config)
            if getattr(vllm_config, "uses_dsv41_encoder_only_handoff", False) is True
            else None
        )
        self.boundary_cache: DeepseekV4BoundaryCache | None = (
            DeepseekV4BoundaryCache(
                hidden_size=self.hidden_size,
                hc_mult=self.hc_mult,
                window_size=config.sliding_window,
                model_dtype=typing.cast(torch.dtype, vllm_config.model_config.dtype),
                prefix=f"{prefix}.boundary_cache",
                max_block_size=(
                    vllm_config.kv_transfer_config.get_dsv41_boundary_block_size()
                    if vllm_config.kv_transfer_config is not None
                    else None
                ),
            )
            if boundary_layer is not None
            and extract_layer_index(prefix) == boundary_layer
            else None
        )
        self.hc_sinkhorn_iters = config.hc_sinkhorn_iters
        self.hc_eps = config.hc_eps
        self.hc_post_alpha = 2.0
        if vllm_config.kernel_config.enable_jit_warmup and current_platform.is_cuda():
            from vllm.model_executor.kernels.mhc.tilelang_kernels import (
                mhc_fused_post_pre_splits,
            )
            from vllm.model_executor.kernels.mhc.warmup import (
                HC_PRENORM_GEMM_KERNEL,
                MHC_PRE_NORM_KERNEL,
                compute_mhc_pre_num_splits,
            )
            from vllm.utils.deep_gemm import is_deep_gemm_supported

            max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
            if self.use_sequence_parallel:
                tp_size = vllm_config.parallel_config.tensor_parallel_size
                max_tokens = (max_tokens + tp_size - 1) // tp_size
            if is_deep_gemm_supported():
                hc_dim = self.hc_mult * self.hidden_size
                is_broadcast_layer = (
                    get_pp_group().is_first_rank and extract_layer_index(prefix) == 0
                )
                for k in (hc_dim, self.hidden_size)[: 1 + is_broadcast_layer]:
                    HC_PRENORM_GEMM_KERNEL.register_warmup(
                        max_tokens=max_tokens,
                        n=self.hc_mult * (2 + self.hc_mult),
                        k=k,
                        num_splits=compute_mhc_pre_num_splits,
                    )
            # The epilogue compiles per projection width and per pre-mix mode.
            # The first layer projects the broadcast embedding, so it reads one
            # hidden_size-wide row and selects stream zero; every later sublayer
            # projects the full hc stream, and collapses it with the pre-mix the
            # previous sublayer carried in. Those later shapes also arrive
            # through the fused post + pre-norm GEMM, which picks split-k
            # factors the token sweep below never produces, and on SM80
            # through the split-k prefill projection.
            broadcast_embedding = {
                "rms_numel": self.hidden_size,
                "use_pre_mix_in": False,
                "extra_splits": ampere_projection_splits(),
            }
            hc_stream = {
                "rms_numel": self.hc_mult * self.hidden_size,
                "extra_splits": (
                    *mhc_fused_post_pre_splits(self.hidden_size, self.hc_mult),
                    *ampere_projection_splits(),
                ),
            }
            variants = [
                broadcast_embedding,
                {**hc_stream, "use_pre_mix_in": False},
                {**hc_stream, "use_pre_mix_in": True},
            ]
            if vllm_config.speculative_config is not None:
                # Draft setups read aux hidden states out of the same collapse,
                # which is its own specialization of the kernel.
                variants.append(
                    {**hc_stream, "use_pre_mix_in": True, "write_aux": True}
                )
            # Shifted mHC splits the epilogue in two: the input collapse on the
            # caller stream and coefficient generation on a side stream.
            split_modes = (
                ("fused", "stats", "input")
                if mhc_stream is not None and not self.ampere_mhc
                else ("fused",)
            )
            for variant in variants:
                for split_mode in split_modes:
                    MHC_PRE_NORM_KERNEL.register_warmup(
                        split_mode=split_mode,
                        max_tokens=(
                            max_tokens
                            if split_mode == "fused"
                            else min(max_tokens, MHC_OVERLAP_MAX_TOKENS)
                        ),
                        hidden_size=self.hidden_size,
                        rms_eps=self.rms_norm_eps,
                        hc_pre_eps=self.hc_eps,
                        hc_sinkhorn_eps=self.hc_eps,
                        hc_post_mult_value=self.hc_post_alpha,
                        sinkhorn_repeat=self.hc_sinkhorn_iters,
                        norm_eps=self.rms_norm_eps,
                        hc_mult=self.hc_mult,
                        **variant,
                    )
        mix_hc = (2 + self.hc_mult) * self.hc_mult
        hc_dim = self.hc_mult * self.hidden_size
        self.hc_attn_fn = nn.Parameter(
            torch.empty(
                (mix_hc, hc_dim),
                dtype=torch.float32,
            ),
            requires_grad=False,
        )
        self.hc_attn_fn_broadcast: torch.Tensor | None = None
        self.hc_ffn_fn = nn.Parameter(
            torch.empty(
                (mix_hc, hc_dim),
                dtype=torch.float32,
            ),
            requires_grad=False,
        )
        self.hc_attn_base = nn.Parameter(
            torch.empty(
                mix_hc,
                dtype=torch.float32,
            ),
            requires_grad=False,
        )
        self.hc_ffn_base = nn.Parameter(
            torch.empty(
                mix_hc,
                dtype=torch.float32,
            ),
            requires_grad=False,
        )
        self.hc_attn_scale = nn.Parameter(
            torch.empty(
                3,
                dtype=torch.float32,
            ),
            requires_grad=False,
        )
        self.hc_ffn_scale = nn.Parameter(
            torch.empty(
                3,
                dtype=torch.float32,
            ),
            requires_grad=False,
        )
        # The mixer weights laid out for the CuTe DSL mHC boundary, filled after
        # loading; None where that kernel cannot run.
        for name in ("hc_attn_boundary_weight", "hc_ffn_boundary_weight"):
            weight = mhc_boundary_weight(
                self.hidden_size, self.hc_mult, self.hc_attn_fn.device
            )
            self.register_buffer(name, weight, persistent=False)
        self._mhc_fuse_attn_mxfp8 = False

    def _maybe_enable_b12x_wo_b_prequantized(self) -> None:
        """Enable direct pre-swizzled MXFP8 handoff from multi-group b12x
        `wo_a` to b12x `wo_b`, once both projections have packed weights."""
        if getattr(self.attn, "gemm_rs", None) is not None:
            return
        wo_a = getattr(self.attn, "wo_a", None)
        wo_b = getattr(self.attn, "wo_b", None)
        if wo_a is None or wo_b is None:
            return
        from vllm.model_executor.kernels.linear.mxfp8.b12x import (
            B12xMxfp8LinearKernel,
        )
        from vllm.model_executor.kernels.linear.mxfp8.b12x_bmm import (
            PackedGroupedMxfp8Weight,
        )

        packed_a = getattr(wo_a, "b12x_mxfp8_packed_weight", None)
        packed_b = getattr(wo_b, "b12x_mxfp8_packed_weight", None)
        wo_b_kernel = getattr(getattr(wo_b, "quant_method", None), "kernel", None)
        if (
            packed_a is None
            or packed_b is None
            or type(wo_b_kernel) is not B12xMxfp8LinearKernel
            or getattr(wo_a, "bias", None) is not None
            or getattr(wo_b, "requires_unquantized_input", False)
            or not getattr(wo_b, "input_is_parallel", True)
        ):
            return
        if (
            isinstance(packed_a, PackedGroupedMxfp8Weight)
            and packed_a.num_groups > 1
            and packed_a.out_features % 128 == 0
        ):
            total_k = packed_a.num_groups * packed_a.out_features
            if (
                getattr(packed_b, "in_features", None) == total_k
                and getattr(packed_b, "padded_in_features", None) == total_k
            ):
                wo_b.prequantized_input = True
        elif (
            envs.VLLM_TP8_FUSED_WO_A_MXFP8
            and not isinstance(packed_a, PackedGroupedMxfp8Weight)
            and getattr(self.attn, "n_local_groups", None) == 1
        ):
            in_a = getattr(packed_a, "in_features", None)
            padded_in_a = getattr(packed_a, "padded_in_features", None)
            out_a = getattr(packed_a, "out_features", None)
            if (
                isinstance(in_a, int)
                and isinstance(out_a, int)
                and in_a == padded_in_a
                and in_a % 128 == 0
                and out_a % 128 == 0
                and getattr(packed_b, "in_features", None) == out_a
                and getattr(packed_b, "padded_in_features", None) == out_a
            ):
                wo_b.prequantized_input = True

    def _maybe_enable_b12x_wqa_prequantized(self) -> None:
        """Enable direct pre-swizzled MXFP8 handoff from SM12x CuTe DSL
        `PostCollapse` into b12x `fused_wqa_wkv`."""
        self._mhc_fuse_attn_mxfp8 = False
        if (
            not envs.VLLM_DSV41_MHC_FUSE_MXFP8
            or not self.ampere_mhc
            or not current_platform.is_cuda()
            or not current_platform.is_device_capability_family(120)
            or self.hidden_size % 128 != 0
        ):
            return
        fused_wqa_wkv = getattr(self.attn, "fused_wqa_wkv", None)
        if fused_wqa_wkv is None:
            return
        from vllm.model_executor.kernels.linear.mxfp8.b12x import (
            B12xMxfp8LinearKernel,
        )

        packed = getattr(fused_wqa_wkv, "b12x_mxfp8_packed_weight", None)
        kernel = getattr(getattr(fused_wqa_wkv, "quant_method", None), "kernel", None)
        if (
            packed is not None
            and type(kernel) is B12xMxfp8LinearKernel
            and not getattr(fused_wqa_wkv, "requires_unquantized_input", False)
            and getattr(packed, "in_features", None) == self.hidden_size
            and getattr(packed, "padded_in_features", None) == self.hidden_size
        ):
            setattr(fused_wqa_wkv, "prequantized_input", True)
            self._mhc_fuse_attn_mxfp8 = True

    def _maybe_enable_b12x_wqb_prequantized(self) -> None:
        """Mark `attn.wq_b` and `attn.indexer.wq_b` for prequantized MXFP8
        warmup when D18 fused `q_kv_rmsnorm_quant` is active on SM120."""
        if not (
            current_platform.is_cuda()
            and current_platform.is_device_capability_family(120)
        ):
            return
        from vllm.models.deepseek_v41.common.ops.query_quant import (
            can_fuse_query_quant,
            is_b12x_query_quant_consumer,
        )

        wq_b = getattr(self.attn, "wq_b", None)
        if wq_b is None:
            return
        linears = [wq_b]
        indexer = getattr(self.attn, "indexer", None)
        if indexer is not None and getattr(indexer, "wq_b", None) is not None:
            linears.append(indexer.wq_b)
        if is_b12x_query_quant_consumer(linears) and can_fuse_query_quant(linears):
            for lin in linears:
                setattr(lin, "prequantized_input", True)

    def process_weights_after_loading(self) -> None:
        """Lay out the mHC mixer weights for the CuTe DSL boundary kernel (see
        ops/mhc_boundary.py), in place so captured graphs see reloads; enable
        shared MXFP8 activation handoff between shared and routed experts and
        between multi-group `wo_a` and `wo_b`."""
        self.ffn.take_mxfp8_rows()
        self._maybe_enable_b12x_wo_b_prequantized()
        self._maybe_enable_b12x_wqa_prequantized()
        self._maybe_enable_b12x_wqb_prequantized()
        self._prepare_c_last_l2_prefetch()
        if self.hc_attn_boundary_weight is None:
            return
        from .ops.mhc_boundary import prepare_boundary_weight, warmup_mhc_boundary

        if not is_weights_pre_processed():
            self.hc_attn_boundary_weight.copy_(prepare_boundary_weight(self.hc_attn_fn))
            self.hc_ffn_boundary_weight.copy_(prepare_boundary_weight(self.hc_ffn_fn))
        vllm_config = get_current_vllm_config_or_none()
        if vllm_config is not None and vllm_config.kernel_config.enable_jit_warmup:
            warmup_mhc_boundary(
                self.hidden_size,
                self.hc_sinkhorn_iters,
                vllm_config.compilation_config.cudagraph_capture_sizes or [],
            )

    def _collect_attn_prefetch_tensors(self, num_tokens: int) -> list[torch.Tensor]:
        """Collect SM120 L2-prefetchable `L+1` attention projection weights
        (`decode_gemv` or `b12x_mxfp8_packed_weight`), capped at 48 MiB."""
        from vllm.model_executor.kernels.linear.decode_gemv import (
            SM12X_DECODE_GEMV,
            decode_gemv_bypasses_layer_to_b12x_zcgemv,
        )

        use_gemv = num_tokens <= SM12X_DECODE_GEMV.max_rows
        attn = self.attn
        modules = [
            getattr(attn, "fused_wqa_wkv", None),
            getattr(attn, "wq_b", None),
            getattr(attn, "compressor", None),
            getattr(attn, "indexer", None),
        ]
        max_bytes = 48 << 20
        seen: set[int] = set()
        tensors: list[torch.Tensor] = []
        total_bytes = 0

        def _add(t: object) -> None:
            nonlocal total_bytes
            if not isinstance(t, torch.Tensor) or not t.is_cuda or t.numel() == 0:
                return
            ptr = t.data_ptr()
            if ptr in seen:
                return
            nbytes = t.numel() * t.element_size()
            if nbytes <= 0 or total_bytes + nbytes > max_bytes:
                return
            seen.add(ptr)
            tensors.append(t)
            total_bytes += nbytes

        def _visit(mod: nn.Module | None) -> None:
            if mod is None:
                return
            bypass_to_zcgemv = use_gemv and decode_gemv_bypasses_layer_to_b12x_zcgemv(
                mod, num_tokens
            )
            gemv = (
                getattr(mod, "decode_gemv", None)
                if (use_gemv and not bypass_to_zcgemv)
                else None
            )
            if gemv is not None:
                _add(getattr(gemv, "blocks", None))
                _add(getattr(gemv, "scales", None))
                return
            packed = getattr(mod, "b12x_mxfp8_packed_weight", None)
            if packed is not None:
                wobj = getattr(packed, "weight", None)
                if wobj is not None:
                    _add(getattr(wobj, "values", None))
                    _add(getattr(wobj, "scale_mma", None))
                    return
            for p in mod._parameters.values():
                _add(p)
            for b in mod._buffers.values():
                _add(b)
            for child in mod.children():
                _visit(child)

        for m in modules:
            _visit(m)
        _add(getattr(self, "hc_attn_fn", None))
        return tensors

    def _resolve_l2_prefetch_side_stream(
        self, device: torch.device
    ) -> torch.cuda.Stream:
        """Select a CUDA-graph-safe side stream for `C(last)` TMA L2 prefetch.

        When a hardware compute GreenCtx is active and `C(last)` is not placed
        on `moe_stream` (`UNCHAIN_COMBINE=0` or `C_LAST_STREAM` in
        `("comm", "primary")`), reuse `gctx.compute_stream` (156 compute SMs,
        idle between `MoE(last)` and next-layer `MoE(0)`) so TMA prefetch has
        zero SM contention with comm GreenCtx `C(1)/C(2)` and zero contention
        with Engram's `compute_aux_stream`.
        """
        unchain_off = envs.VLLM_FLASHINFER_RDMA_UNCHAIN_COMBINE in (
            "",
            "0",
            "false",
            "no",
            "off",
        )
        c_last_not_moe = unchain_off or envs.VLLM_FLASHINFER_RDMA_C_LAST_STREAM in (
            "comm",
            "primary",
        )
        if c_last_not_moe:
            from vllm.utils.cuda_green_ctx import get_comm_compute_green_ctx

            gctx = get_comm_compute_green_ctx(device)
            if gctx is not None and gctx.compute_stream is not None:
                return gctx.compute_stream
        dev_idx = device.index or 0
        cls_streams = type(self)._shared_pf_streams
        side_stream = cls_streams.get(dev_idx)
        if side_stream is None:
            side_stream = torch.cuda.Stream(device)
            cls_streams[dev_idx] = side_stream
        return side_stream

    def _prepare_c_last_l2_prefetch(self) -> None:
        """Pre-build both SM120 L2Prefetch buckets (GEMV `<= max_rows` and
        MXFP8 `> max_rows`) and optional side-stream events outside CUDA Graph
        capture so FULL CG capture never skips `bucket=0` or falls back inline."""
        if (
            not envs.VLLM_DSV41_DECODE_OVERLAP_QKV_COMBINE
            or self.weight_prefetch is not None
            or not self.ampere_mhc
            or self.fuse_mhc_all_reduce
            or self.use_sequence_parallel
            or self.token_parallel
            or not current_platform.is_cuda()
            or not current_platform.is_device_capability_family(120)
            or not torch.cuda.is_available()
            or torch.cuda.is_current_stream_capturing()
        ):
            return
        from vllm.model_executor.kernels.l2_prefetch import L2Prefetch
        from vllm.model_executor.kernels.linear.decode_gemv import (
            SM12X_DECODE_GEMV,
            sm120_decode_gemv_b12x_zcgemv_max_m,
        )

        cache = getattr(self, "_l2_prefetch_tables", None)
        if cache is None:
            cache = {}
            self._l2_prefetch_tables = cache
        dev: torch.device | None = None
        zc_max_m = sm120_decode_gemv_b12x_zcgemv_max_m()
        probe_buckets: list[tuple[int, int]] = [
            (0, SM12X_DECODE_GEMV.max_rows),
            (1, SM12X_DECODE_GEMV.max_rows + 1),
        ]
        if zc_max_m > 0:
            probe_buckets.append((2, zc_max_m))
        for bucket, probe_tokens in probe_buckets:
            if bucket in cache:
                if dev is None and getattr(cache[bucket], "_addrs", None) is not None:
                    dev = cache[bucket]._addrs.device
                continue
            tensors = self._collect_attn_prefetch_tensors(probe_tokens)
            if not tensors:
                continue
            dev = tensors[0].device
            cache[bucket] = L2Prefetch(tensors, dev)
        if (
            envs.VLLM_DSV41_L2_PREFETCH_STREAM
            and dev is not None
            and getattr(self, "_l2_prefetch_stream", None) is None
        ):
            self._l2_prefetch_stream = self._resolve_l2_prefetch_side_stream(dev)
            self._l2_pf_start_ev = torch.cuda.Event()
            self._l2_pf_done_ev = torch.cuda.Event()

    def _launch_c_last_l2_prefetch(self, num_tokens: int) -> torch.cuda.Event | None:
        """Issue fast TMA `cp.async.bulk.prefetch.L2.global` while `C(last)` is
        in flight (`~8-12 us` issue time at `BLOCK_KB=1024`).

        When `VLLM_DSV41_L2_PREFETCH_STREAM=1`, launches on a persistent side
        stream (reusing the hardware compute GreenCtx `compute_stream` when
        active and idle) and returns a completion event that the caller MUST
        join on the current stream before `self.attn` (100% FULL CG safe).
        Set `VLLM_D16_C_LAST_L2_PREFETCH=0` to skip cleanly.
        """
        if (
            not envs.VLLM_D16_C_LAST_L2_PREFETCH
            or not current_platform.is_cuda()
            or not current_platform.is_device_capability_family(120)
        ):
            return None
        from vllm.model_executor.kernels.linear.decode_gemv import (
            SM12X_DECODE_GEMV,
            sm120_decode_gemv_b12x_zcgemv_max_m,
        )

        zc_max_m = sm120_decode_gemv_b12x_zcgemv_max_m()
        if zc_max_m > 0 and 0 < num_tokens <= zc_max_m:
            bucket = 2
        elif num_tokens <= SM12X_DECODE_GEMV.max_rows:
            bucket = 0
        else:
            bucket = 1
        cache = getattr(self, "_l2_prefetch_tables", None)
        if cache is None:
            cache = {}
            self._l2_prefetch_tables = cache
        table = cache.get(bucket)
        if table is None:
            if torch.cuda.is_current_stream_capturing():
                return None
            from vllm.model_executor.kernels.l2_prefetch import L2Prefetch

            tensors = self._collect_attn_prefetch_tensors(num_tokens)
            dev = (
                tensors[0].device
                if tensors
                else torch.device("cuda", torch.accelerator.current_device_index())
            )
            table = L2Prefetch(tensors, dev)
            cache[bucket] = table
        if table.num_chunks == 0:
            return None

        if envs.VLLM_DSV41_L2_PREFETCH_STREAM:
            from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
            from vllm.forward_context import in_piecewise_cudagraph

            if (
                not in_piecewise_cudagraph()
                and BreakableCUDAGraphCapture.current() is None
            ):
                side_stream = getattr(self, "_l2_prefetch_stream", None)
                if side_stream is None:
                    if torch.cuda.is_current_stream_capturing():
                        table.launch()
                        return None
                    dev = table._addrs.device
                    side_stream = self._resolve_l2_prefetch_side_stream(dev)
                    self._l2_prefetch_stream = side_stream
                    self._l2_pf_start_ev = torch.cuda.Event()
                    self._l2_pf_done_ev = torch.cuda.Event()
                cur = torch.cuda.current_stream()
                if side_stream is cur:
                    table.launch()
                    return None
                start_ev = self._l2_pf_start_ev
                done_ev = self._l2_pf_done_ev
                start_ev.record(cur)
                side_stream.wait_event(start_ev)
                with torch.cuda.stream(side_stream):
                    table.launch()
                    done_ev.record(side_stream)
                return done_ev

        table.launch()
        return None

    def forward(
        self,
        x: torch.Tensor | MoEOutput,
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
        mega_gate_metadata: MegaGateRoutingMetadata | None = None,
        precomputed_engram: tuple[torch.Tensor, torch.Tensor | None] | None = None,
    ) -> tuple[
        torch.Tensor | MoEOutput,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
    ]:
        previous_aux: torch.Tensor | None = None
        prefetch = self.weight_prefetch
        if prefetch is not None and (
            # The side stream would stay forked across the attention break or
            # a DBO microbatch yield inside FFN.
            in_piecewise_cudagraph()
            or dbo_enabled()
            or not 0 < positions.shape[0] <= prefetch.max_rows
        ):
            prefetch = None
        _l2_pf_done_ev: torch.cuda.Event | None = None
        if prefetch is not None:
            prefetch.launch("attention", positions.shape[0])
        elif (
            residual is not None
            and envs.VLLM_DSV41_DECODE_OVERLAP_QKV_COMBINE > 0
            and has_pending_chunk_combine()
            and self.ampere_mhc
            and not self.fuse_mhc_all_reduce
            and not self.use_sequence_parallel
            and not self.token_parallel_step
            and not self.token_parallel
        ):
            _l2_pf_done_ev = self._launch_c_last_l2_prefetch(positions.shape[0])
        mhc_stream, capture = _resolve_layer_mhc_stream(
            self.mhc_stream,
            ampere_mhc=self.ampere_mhc,
            num_tokens=positions.shape[0],
            max_tokens=self.mhc_overlap_max_tokens,
        )
        mhc_pre: Callable[
            ..., tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
        ]
        if self.ampere_mhc:
            mhc_pre = partial(mhc_pre_delayed_ampere, stream=mhc_stream)
        else:
            mhc_pre = (
                partial(mhc_pre_delayed_overlap, stream=mhc_stream)
                if mhc_stream is not None
                else mhc_pre_delayed_tilelang
            )
        # The reference collapses each sublayer's input with the *previous*
        # sublayer's pre-mix: attention uses the pre-mix carried in (identity
        # for the first layer), the FFN uses this layer's attention pre-mix.
        pending_mhc_tail: list[tuple[int, Callable[[], None]]] = []
        attn_mxfp8_out: list[
            tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]
        ] = []
        attn_mxfp8_tail_out: list[
            tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]
        ] = []
        can_fuse_attn_mxfp8 = (
            self._mhc_fuse_attn_mxfp8
            and envs.VLLM_DSV41_MHC_FUSE_MXFP8
            and not torch.compiler.is_compiling()
            and not self.use_sequence_parallel
            and not self.token_parallel_step
            and not self.fuse_mhc_all_reduce
            and positions.shape[0] > SM12X_DECODE_GEMV.max_rows
        )
        from .specialized_decode.ampere.mhc.kernels import (
            FUSED_MIN_ROWS_SINGLE_CHUNK,
            _prefill_mhc_prenorm_mode,
        )

        prefill_mhc_active = (
            current_platform.is_cuda()
            and current_platform.is_device_capability_family(120)
            and not torch.compiler.is_compiling()
            and not dbo_enabled()
            and positions.shape[0] >= FUSED_MIN_ROWS_SINGLE_CHUNK
            and _prefill_mhc_prenorm_mode() in ("fused", "fused_hilo")
        )
        sm120_post_v2_prefetch = (
            envs.VLLM_DSV41_MHC_POST_V2_PREFETCH
            and current_platform.is_cuda()
            and current_platform.is_device_capability_family(120)
        )
        can_inplace_residual_prefill = (
            (sm120_post_v2_prefetch or prefill_mhc_active)
            and mhc_stream is None
            and capture is None
            and not in_piecewise_cudagraph()
            and not torch.cuda.is_current_stream_capturing()
            and not torch.compiler.is_compiling()
            and envs.VLLM_DSV41_MHC_INPLACE_RESIDUAL
        )
        can_inplace_residual_ffn = (
            (mhc_stream is not None or can_inplace_residual_prefill)
            and capture is None
            and not torch.compiler.is_compiling()
            and envs.VLLM_DSV41_MHC_INPLACE_RESIDUAL
        )
        if residual is None:
            assert isinstance(x, torch.Tensor)
            if x.dim() == 2:
                # First layer: the stream is the embedding broadcast to hc
                # copies and the identity pre-mix selects copy 0.
                assert self.hc_attn_fn_broadcast is not None
                residual = hc_expand(x, self.hc_mult)
                l0_mxfp8_kwargs: dict[str, typing.Any] = (
                    {"mxfp8_mode": 1, "mxfp8_out": attn_mxfp8_out}
                    if can_fuse_attn_mxfp8
                    else {}
                )
                post_mix, res_mix, x, attn_pre = mhc_pre(
                    residual,
                    self.hc_attn_fn_broadcast,
                    self.hc_attn_scale,
                    self.hc_attn_base,
                    self.rms_norm_eps,
                    self.hc_eps,
                    self.hc_eps,
                    self.hc_post_alpha,
                    self.hc_sinkhorn_iters,
                    x=x,
                    norm_weight=self.attn_norm.weight,
                    norm_eps=self.attn_norm.variance_epsilon,
                    **l0_mxfp8_kwargs,
                )
            else:
                # External 3D residual (e.g. boundary-skip subgraph input):
                # only own it if Engram replaces it with a fresh tensor.
                if self.engram is None or engram_hashes is None:
                    can_inplace_residual_ffn = False
                residual = x
                if self.engram is not None and engram_hashes is not None:
                    residual = self.engram(
                        residual,
                        engram_hashes[:, self.engram.layer_hash_index],
                        engram_mask,
                    )
                post_mix, res_mix, x, attn_pre = mhc_pre(
                    residual,
                    self.hc_attn_fn,
                    self.hc_attn_scale,
                    self.hc_attn_base,
                    self.rms_norm_eps,
                    self.hc_eps,
                    self.hc_eps,
                    self.hc_post_alpha,
                    self.hc_sinkhorn_iters,
                    pre_mix=pre_mix,
                    norm_weight=self.attn_norm.weight,
                    norm_eps=self.attn_norm.variance_epsilon,
                )
        elif self.engram is not None and engram_hashes is not None:
            # Engram injection happens between the previous sublayer's post
            # and this block's pre, on the full hc stream, so the mix
            # coefficients see the injected stream. The injection also keeps
            # the post out of the pre-norm GEMM's fused prologue. The layer
            # before an engram layer finalizes its own MoE.
            assert isinstance(x, torch.Tensor)
            assert post_mix is not None and res_mix is not None
            layer_hash_ids = engram_hashes[:, self.engram.layer_hash_index]
            try:
                _dec_ovl = envs.VLLM_DSV41_DECODE_OVERLAP_QKV_COMBINE
                _allow_prefill_engram_ovl = (
                    envs.VLLM_DSV41_OVERLAP_QKV_COMBINE >= 2 and mhc_stream is None
                )
                from vllm.compilation.breakable_cudagraph import (
                    BreakableCUDAGraphCapture,
                )

                _allow_decode_engram_ovl = (
                    _dec_ovl >= 2 and BreakableCUDAGraphCapture.current() is None
                )
                if (
                    precomputed_engram is None
                    and has_pending_chunk_combine()
                    and (_allow_prefill_engram_ovl or _allow_decode_engram_ovl)
                    and not self.fuse_mhc_all_reduce
                    and not self.use_sequence_parallel
                    and not self.token_parallel_step
                    and not self.token_parallel
                    and hasattr(self.engram, "try_precompute_wkv_cublas")
                ):
                    precomputed_engram = self.engram.try_precompute_wkv_cublas(
                        layer_hash_ids,
                        allow_capture=_allow_decode_engram_ovl,
                    )
            except Exception:
                flush_pending_chunk_combine()
                raise
            use_engram_fused_mhc = (
                envs.VLLM_DSV41_ENGRAM_FUSED_MHC
                and mhc_stream is None
                and not self.fuse_mhc_all_reduce
                and not self.use_sequence_parallel
                and not self.token_parallel_step
                and not self.token_parallel
                and not torch.compiler.is_compiling()
                and not torch.cuda.is_current_stream_capturing()
                and hasattr(self.engram, "can_use_fused_mhc_post_pre")
                and self.engram.can_use_fused_mhc_post_pre()
                and can_use_engram_fused_mhc(residual, self.attn_norm.weight, pre_mix)
            )
            can_fuse_engram_post_cute = (
                not self.fuse_mhc_all_reduce
                and not use_engram_fused_mhc
                and supports_sm120_mhc_post_cute(x, residual, post_mix, res_mix)
            )
            engram_x_extras, engram_x_ka = claim_or_flush_pending_wave_combine_for_mhc(
                x, allow_fuse=can_fuse_engram_post_cute
            )
            if self.fuse_mhc_all_reduce:
                x = boundary_all_reduce(x)
            if use_engram_fused_mhc:
                assert pre_mix is not None
                if precomputed_engram is not None:
                    kv_head, emb_tail = precomputed_engram
                    precomputed_engram = None
                    kv_head_box: list[torch.Tensor] = [kv_head]
                    del kv_head
                    tail_box: list[torch.Tensor] = (
                        [emb_tail] if emb_tail is not None else []
                    )
                    del emb_tail

                    def _compute_tail_kv() -> torch.Tensor:
                        assert self.engram is not None
                        tail_in = tail_box.pop()
                        return self.engram.wkv(tail_in)

                    compute_tail_fn = _compute_tail_kv if tail_box else None
                else:
                    kv_head_box = [self.engram.compute_wkv_unsharded(layer_hash_ids)]
                    compute_tail_fn = None
                residual, post_mix, res_mix, x, attn_pre, aux = (
                    mhc_engram_fused_post_pre(
                        x,
                        residual,
                        post_mix,
                        res_mix,
                        self.hc_attn_fn,
                        self.hc_attn_scale,
                        self.hc_attn_base,
                        self.rms_norm_eps,
                        self.hc_eps,
                        self.hc_eps,
                        self.hc_post_alpha,
                        self.hc_sinkhorn_iters,
                        pre_mix,
                        self.attn_norm.weight,
                        self.attn_norm.variance_epsilon,
                        self.engram,
                        kv_head_box,
                        compute_tail_fn,
                        token_mask=engram_mask,
                        capture_aux=capture_previous_aux,
                        mxfp8_out=attn_mxfp8_out if can_fuse_attn_mxfp8 else None,
                    )
                )
                del kv_head_box
                if capture_previous_aux:
                    previous_aux = aux
            else:
                if supports_sm120_mhc_post_cute(x, residual, post_mix, res_mix):
                    engram_extra_kw: dict[str, tuple[torch.Tensor, ...]] = (
                        {"x_extras": engram_x_extras} if engram_x_extras else {}
                    )
                    previous_post, post_aux = mhc_post_cute(
                        x,
                        residual,
                        post_mix,
                        res_mix,
                        write_aux=capture_previous_aux,
                        **engram_extra_kw,
                    )
                    del engram_x_ka
                    if capture_previous_aux:
                        previous_aux = post_aux
                else:
                    previous_post = mhc_post_tilelang(x, residual, post_mix, res_mix)
                    if capture_previous_aux:
                        previous_aux = previous_post.mean(dim=1)
                if precomputed_engram is not None:
                    kv_pre, emb_tail = precomputed_engram
                    precomputed_engram = None
                    residual = self.engram.finish_from_precomputed_wkv(
                        previous_post, kv_pre, emb_tail, engram_mask
                    )
                    del kv_pre, emb_tail
                else:
                    residual = self.engram(
                        previous_post,
                        layer_hash_ids,
                        engram_mask,
                    )
                del previous_post
                engram_mxfp8_kwargs: dict[str, typing.Any] = (
                    {"mxfp8_mode": 1, "mxfp8_out": attn_mxfp8_out}
                    if can_fuse_attn_mxfp8 and self.ampere_mhc
                    else {}
                )
                post_mix, res_mix, x, attn_pre = mhc_pre(
                    residual,
                    self.hc_attn_fn,
                    self.hc_attn_scale,
                    self.hc_attn_base,
                    self.rms_norm_eps,
                    self.hc_eps,
                    self.hc_eps,
                    self.hc_post_alpha,
                    self.hc_sinkhorn_iters,
                    pre_mix=pre_mix,
                    norm_weight=self.attn_norm.weight,
                    norm_eps=self.attn_norm.variance_epsilon,
                    **engram_mxfp8_kwargs,
                )
        else:
            # The collapse already reads the post-mapped streams, so the mean
            # aux consumers want comes out of the same kernel.
            allow_qkv_overlap = (
                envs.VLLM_DSV41_OVERLAP_QKV_COMBINE > 0
                and mhc_stream is None
                and not self.fuse_mhc_all_reduce
                and not self.use_sequence_parallel
                and not self.token_parallel_step
                and not self.token_parallel
            )
            fuse_split_attn_mxfp8 = (
                can_fuse_attn_mxfp8
                and allow_qkv_overlap
                and envs.VLLM_PREFILL_QUANT_FUSION
                and envs.VLLM_DSV41_PREFILL_MHC_MXFP8
            )
            fuse_this_attn = (can_fuse_attn_mxfp8 and not allow_qkv_overlap) or (
                fuse_split_attn_mxfp8
            )
            residual, post_mix, res_mix, x, attn_pre, aux = mhc_shifted_post_pre(
                x,
                residual,
                post_mix,
                res_mix,
                self.hc_attn_fn,
                self.hc_attn_scale,
                self.hc_attn_base,
                self.rms_norm_eps,
                self.hc_eps,
                self.hc_eps,
                self.hc_post_alpha,
                self.hc_sinkhorn_iters,
                pre_mix=pre_mix,
                norm_weight=self.attn_norm.weight,
                norm_eps=self.attn_norm.variance_epsilon,
                capture_aux=capture_previous_aux,
                stream=mhc_stream,
                reduce_results=self.fuse_mhc_all_reduce,
                boundary_weight=self.hc_attn_boundary_weight,
                defer_tail_out=pending_mhc_tail if allow_qkv_overlap else None,
                inplace_residual=can_inplace_residual_ffn,
                mxfp8_mode=1 if fuse_this_attn else 0,
                mxfp8_out=attn_mxfp8_out if fuse_this_attn else None,
                mxfp8_tail_out=attn_mxfp8_tail_out if fuse_split_attn_mxfp8 else None,
            )
            if capture_previous_aux:
                previous_aux = aux
        if mhc_stream is not None and capture is not None:
            capture.register_pending_stream(mhc_stream)

        attn_quant: QuantizedActivation | None = None
        if attn_mxfp8_out:
            attn_codes, _, attn_scales_swiz = attn_mxfp8_out[0]
            attn_quant = QuantizedActivation(
                attn_codes,
                attn_scales_swiz,
                x.dtype,
                attn_codes.shape,
                kMxfp8Dynamic,
            )

        if _l2_pf_done_ev is not None:
            torch.cuda.current_stream().wait_event(_l2_pf_done_ev)
        if self.token_parallel_step:
            # Every head on the local rows: the output is this rank's shard.
            x = self.attn(sp_shard(positions), x, None)
        elif self.token_parallel:
            # Every head on every row.
            x = (
                self.attn(positions, x, None, quantized_hidden_states=attn_quant)
                if attn_quant is not None
                else self.attn(positions, x, None)
            )
        else:
            if self.use_sequence_parallel:
                x = sp_all_gather(x)[: positions.shape[0]]
            mhc_tail = pending_mhc_tail[0] if pending_mhc_tail else None
            try:
                if attn_quant is not None and mhc_tail is None:
                    x = self.attn(
                        positions, x, None, quantized_hidden_states=attn_quant
                    )
                elif attn_quant is not None and mhc_tail is not None:
                    x = self.attn(
                        positions,
                        x,
                        None,
                        pending_mhc_tail=mhc_tail,
                        quantized_hidden_states=attn_quant,
                        quantized_tail_out=attn_mxfp8_tail_out,
                    )
                else:
                    x = self.attn(positions, x, None, pending_mhc_tail=mhc_tail)
            finally:
                if mhc_tail is not None:
                    mhc_tail[1]()
            # With GEMM-RS bound, the attention output is already this rank's
            # sequence-parallel shard (see DeepseekV4Attention._wo_b_proj).
            if self.use_sequence_parallel and self.attn.gemm_rs is None:
                x = sp_reduce_scatter(x)

        assert isinstance(x, torch.Tensor)
        if mhc_stream is not None:
            if capture is not None:
                capture.join_pending_stream(mhc_stream)
            else:
                torch.cuda.current_stream().wait_stream(mhc_stream)
        if prefetch is not None:
            prefetch.launch("ffn", positions.shape[0])
        deferred_mhc_coeff: list[Callable[[torch.cuda.Event | None], None]] = []
        can_defer_mhc_coeff = (
            mhc_stream is not None
            and capture is None
            and self.ampere_mhc
            and envs.VLLM_DSV41_MHC_ASYNC_POST_FIRST
            and envs.VLLM_DSV41_MHC_DEFER_TO_EXPERT_PIPELINE
            and not torch.compiler.is_compiling()
            and not self.token_parallel_step
            and not self.token_parallel
            and not self.fuse_mhc_all_reduce
            and not self.reduce_attn_in_boundary
            and not self.ffn.defers_finalize(residual.shape[0])
            and self._ffn_uses_expert_pipeline()
        )
        ffn_mxfp8_out: list[tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]] = []
        can_fuse_ffn_mxfp8 = (
            envs.VLLM_DSV41_MHC_FUSE_MXFP8
            and self.ampere_mhc
            and current_platform.is_cuda()
            and current_platform.is_device_capability_family(120)
            and not torch.compiler.is_compiling()
            and not self.token_parallel_step
            and not self.token_parallel
            and not self.fuse_mhc_all_reduce
            and (not self.reduce_attn_in_boundary or envs.VLLM_DSV41_TP_MHC_FFN_MXFP8)
            and not getattr(self.ffn, "use_native_mega_moe", False)
            and (
                not self.ffn.defers_finalize(x.shape[0])
                or envs.VLLM_DSV41_TP_MHC_FFN_MXFP8
            )
            and (
                not envs.VLLM_DSV41_TP_MHC_FFN_MXFP8
                or positions.shape[0] > SM12X_DECODE_GEMV.max_rows
            )
            and self.ffn.can_take_prequantized_routed_mxfp8_rows(x)
        )
        residual, post_mix, res_mix, x, ffn_pre, _ = mhc_shifted_post_pre(
            x,
            residual,
            post_mix,
            res_mix,
            self.hc_ffn_fn,
            self.hc_ffn_scale,
            self.hc_ffn_base,
            self.rms_norm_eps,
            self.hc_eps,
            self.hc_eps,
            self.hc_post_alpha,
            self.hc_sinkhorn_iters,
            pre_mix=attn_pre,
            norm_weight=self.ffn_norm.weight,
            norm_eps=self.ffn_norm.variance_epsilon,
            stream=mhc_stream,
            reduce_results=self.fuse_mhc_all_reduce or self.reduce_attn_in_boundary,
            boundary_weight=self.hc_ffn_boundary_weight,
            defer_coefficients_out=(
                deferred_mhc_coeff if can_defer_mhc_coeff else None
            ),
            inplace_residual=can_inplace_residual_ffn,
            mxfp8_mode=2 if can_fuse_ffn_mxfp8 else 0,
            mxfp8_out=ffn_mxfp8_out if can_fuse_ffn_mxfp8 else None,
        )
        if deferred_mhc_coeff:
            register_pending_mhc_coefficients(deferred_mhc_coeff[0])
        elif mhc_stream is not None and capture is not None:
            capture.register_pending_stream(mhc_stream)
        try:
            if self.token_parallel_step:
                tp_size = get_tensor_model_parallel_world_size()
                out = self.ffn.forward_token_parallel(
                    x,
                    positions.shape[0],
                    input_ids,
                    output_row_multiple=tp_size,
                )
                if isinstance(out, MoEOutput):
                    # Padded to the reduce-scatter's rows in the same pass.
                    out = finalize_moe_output(out, tp_size)
                x = sp_reduce_scatter(out)
            elif self.ffn.defers_finalize(x.shape[0]):
                # The next layer's first boundary finalizes it with the all-reduce,
                # or this layer's tail does.
                if ffn_mxfp8_out:
                    ffn_codes, ffn_scales_compact, ffn_scales_swiz = ffn_mxfp8_out[0]
                    assert ffn_scales_compact is not None
                    routed_quant = QuantizedActivation(
                        ffn_codes,
                        ffn_scales_compact,
                        x.dtype,
                        ffn_codes.shape,
                        kMxfp8Dynamic,
                    )
                    shared_quant: torch.Tensor | QuantizedActivation = (
                        QuantizedActivation(
                            ffn_codes,
                            ffn_scales_swiz,
                            x.dtype,
                            ffn_codes.shape,
                            kMxfp8Dynamic,
                        )
                        if (
                            getattr(self.ffn, "shared_experts", None) is not None
                            and self.ffn.can_take_prequantized_mxfp8_rows(x)
                        )
                        else x
                    )
                    x = self.ffn.forward_unfinalized(
                        x,
                        input_ids,
                        shared_experts_input=shared_quant,
                        prequant_hidden_states=routed_quant,
                    )
                else:
                    x = self.ffn.forward_unfinalized(x, input_ids)
                if self.ffn.finalize_in_layer:
                    x = moe_all_reduce(x)
            elif self.token_parallel:
                x = tensor_model_parallel_all_reduce(self.ffn(x, input_ids))
            elif ffn_mxfp8_out:
                ffn_codes, ffn_scales_compact, ffn_scales_swiz = ffn_mxfp8_out[0]
                assert ffn_scales_compact is not None
                routed_quant = QuantizedActivation(
                    ffn_codes,
                    ffn_scales_compact,
                    x.dtype,
                    ffn_codes.shape,
                    kMxfp8Dynamic,
                )
                shared_quant = (
                    QuantizedActivation(
                        ffn_codes,
                        ffn_scales_swiz,
                        x.dtype,
                        ffn_codes.shape,
                        kMxfp8Dynamic,
                    )
                    if (
                        getattr(self.ffn, "shared_experts", None) is not None
                        and self.ffn.can_take_prequantized_mxfp8_rows(x)
                    )
                    else x
                )
                x = self.ffn.forward_prequantized(
                    x,
                    input_ids,
                    mega_gate_metadata,
                    prequant_hidden_states=routed_quant,
                    shared_experts_input=shared_quant,
                )
            else:
                x = self.ffn(x, input_ids, mega_gate_metadata)
        except Exception:
            if deferred_mhc_coeff:
                pop_pending_mhc_coefficients()
            raise
        if deferred_mhc_coeff:
            unconsumed = pop_pending_mhc_coefficients()
            if unconsumed is not None:
                unconsumed(None)
        if mhc_stream is not None:
            if capture is not None:
                capture.join_pending_stream(mhc_stream)
            else:
                torch.cuda.current_stream().wait_stream(mhc_stream)
        deferred_mhc_coeff.clear()
        if prefetch is not None:
            prefetch.join()
        return x, residual, post_mix, res_mix, ffn_pre, previous_aux

    def _ffn_uses_expert_pipeline(self) -> bool:
        experts = getattr(self.ffn, "experts", None)
        routed = getattr(experts, "routed_experts", None)
        moe_kernel = getattr(getattr(routed, "quant_method", None), "moe_kernel", None)
        rdma_pf = getattr(moe_kernel, "prepare_finalize", None)
        return bool(
            rdma_pf is not None
            and getattr(rdma_pf, "supports_expert_pipeline", lambda: False)()
        )

    def set_token_parallel_step(self, active: bool) -> None:
        """Shard this token-parallel layer's rows this step, or run every row
        on every rank."""
        assert self.token_parallel
        if self.token_parallel_step == active:
            return
        self.token_parallel_step = active
        self.attn.set_token_parallel_group(
            get_token_parallel_group() if active else None
        )
        if self.engram is not None:
            self.engram.use_sequence_parallel = active

    def write_kv(
        self,
        x: torch.Tensor | MoEOutput,
        positions: torch.Tensor,
        input_ids: torch.Tensor | None,
        pre_mix: torch.Tensor,
        post_mix: torch.Tensor,
        res_mix: torch.Tensor,
        residual: torch.Tensor,
        group: GroupCoordinator | None = None,
    ) -> None:
        """Write the KV `forward` would for the replay layers' inputs, skipping
        the rest of the layer; the replay batch then reruns its rows. With
        `group`, the inputs are this rank's token shard of it."""
        # The replay batch rules out Engram and sequence parallel here.
        assert self.engram is None and not self.use_sequence_parallel
        *_, x, _, _ = mhc_shifted_post_pre(
            x,
            residual,
            post_mix,
            res_mix,
            self.hc_attn_fn,
            self.hc_attn_scale,
            self.hc_attn_base,
            self.rms_norm_eps,
            self.hc_eps,
            self.hc_eps,
            self.hc_post_alpha,
            self.hc_sinkhorn_iters,
            pre_mix=pre_mix,
            norm_weight=self.attn_norm.weight,
            norm_eps=self.attn_norm.variance_epsilon,
            reduce_results=self.fuse_mhc_all_reduce,
            boundary_weight=self.hc_attn_boundary_weight,
            skip_next_mix=envs.VLLM_DSV41_MHC_SKIP_NEXT_MIX,
        )
        self.attn.forward_kv(positions, x, group)

    def write_global_cache(
        self,
        x: torch.Tensor | MoEOutput,
        positions: torch.Tensor,
        pre_mix: torch.Tensor,
        post_mix: torch.Tensor,
        res_mix: torch.Tensor,
        residual: torch.Tensor,
        group: GroupCoordinator | None = None,
        full_positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run the boundary pre-mix and publish global cache state only."""
        if self.engram is not None:
            raise RuntimeError("The encoder-only boundary cannot be an Engram layer.")

        mhc_stream = self.mhc_stream
        if mhc_stream is not None and (
            in_piecewise_cudagraph()
            or not 0 < positions.shape[0] <= self.mhc_overlap_max_tokens
            or not torch.cuda.is_current_stream_capturing()
        ):
            mhc_stream = None
        can_inplace_wgc = (
            envs.VLLM_DSV41_MHC_POST_V2_PREFETCH
            and current_platform.is_cuda()
            and current_platform.is_device_capability_family(120)
            and envs.VLLM_DSV41_MHC_INPLACE_RESIDUAL
            and mhc_stream is None
            and not in_piecewise_cudagraph()
            and not torch.cuda.is_current_stream_capturing()
            and not torch.compiler.is_compiling()
        )
        residual, post_mix, res_mix, x, _, _ = mhc_shifted_post_pre(
            x,
            residual,
            post_mix,
            res_mix,
            self.hc_attn_fn,
            self.hc_attn_scale,
            self.hc_attn_base,
            self.rms_norm_eps,
            self.hc_eps,
            self.hc_eps,
            self.hc_post_alpha,
            self.hc_sinkhorn_iters,
            pre_mix=pre_mix,
            norm_weight=self.attn_norm.weight,
            norm_eps=self.attn_norm.variance_epsilon,
            capture_aux=False,
            stream=mhc_stream,
            reduce_results=self.fuse_mhc_all_reduce,
            boundary_weight=self.hc_attn_boundary_weight,
            skip_next_mix=envs.VLLM_DSV41_MHC_SKIP_NEXT_MIX,
            inplace_residual=can_inplace_wgc,
        )
        if group is None and self.use_sequence_parallel:
            x = sp_all_gather(x)[: positions.shape[0]]
        _publish_encoder_boundary_caches(
            self.attn,
            self.boundary_cache,
            positions,
            x,
            residual,
            pre_mix,
            group,
            full_positions,
            self.use_sequence_parallel,
            mhc_stream,
            use_pcp=getattr(self.attn, "use_pcp", False),
        )
        if group is not None:
            full_tokens = (
                full_positions.shape[0]
                if full_positions is not None
                else positions.shape[0]
            )
            return x.new_empty((full_tokens, self.hidden_size))
        return x


@eager_break_during_capture
def _publish_encoder_boundary_caches(
    attn: typing.Any,
    boundary_cache: DeepseekV4BoundaryCache | None,
    positions: torch.Tensor,
    x: torch.Tensor,
    residual: torch.Tensor,
    pre_mix: torch.Tensor,
    group: GroupCoordinator | None,
    full_positions: torch.Tensor | None,
    use_sequence_parallel: bool,
    mhc_stream: torch.cuda.Stream | None,
    use_pcp: bool = False,
    row_slice: tuple[int, int] | None = None,
) -> None:
    """Publish L20 global KV + boundary cache inside a single eager graph break
    so PIECEWISE prefill graphs read live per-step slot/export metadata."""
    if row_slice is not None:
        attn.write_global_cache(
            positions,
            x,
            group=group,
            full_positions=full_positions,
            row_slice=row_slice,
        )
    else:
        attn.write_global_cache(
            positions, x, group=group, full_positions=full_positions
        )
    if mhc_stream is not None:
        torch.cuda.current_stream().wait_stream(mhc_stream)
    if boundary_cache is not None:
        _write_boundary_cache(
            boundary_cache,
            residual,
            pre_mix,
            positions,
            group,
            full_positions,
            use_sequence_parallel,
            use_pcp=use_pcp,
            row_slice=row_slice,
        )


@eager_break_during_capture
def _write_boundary_cache(
    boundary_cache: DeepseekV4BoundaryCache,
    residual: torch.Tensor,
    pre_mix: torch.Tensor,
    positions: torch.Tensor,
    group: GroupCoordinator | None,
    full_positions: torch.Tensor | None,
    use_sequence_parallel: bool,
    use_pcp: bool = False,
    row_slice: tuple[int, int] | None = None,
) -> None:
    """Persist `(residual_20, pre_mix_19)` into `boundary_cache` on P."""
    if not is_forward_context_available():
        return
    attn_metadata = get_forward_context().attn_metadata
    if isinstance(attn_metadata, list):
        attn_metadata = attn_metadata[dbo_current_ubatch_id()]
    if not isinstance(attn_metadata, dict):
        return
    meta = attn_metadata.get(boundary_cache.prefix)
    if not isinstance(meta, DeepseekV4BoundaryCacheMetadata):
        return
    if group is not None:
        assert row_slice is None
        if meta.token_parallel_export is not None:
            export_rows, import_slots = meta.token_parallel_export
            boundary_cache.store_token_parallel(
                residual, pre_mix, export_rows, import_slots, group
            )
        else:
            full_tokens = (
                full_positions.shape[0]
                if full_positions is not None
                else positions.shape[0]
            )
            full_res, full_pm = all_gather_coalesced_rows(group, (residual, pre_mix))
            boundary_cache.store(
                full_res[:full_tokens], full_pm[:full_tokens], meta.slot_mapping
            )
    elif use_pcp:
        assert row_slice is None
        full_res, full_pm = all_gather_coalesced_rows(
            get_pcp_group(), (residual, pre_mix)
        )
        boundary_cache.store(full_res, full_pm, meta.slot_mapping)
    elif use_sequence_parallel:
        assert row_slice is None
        full_tokens = positions.shape[0]
        full_res, full_pm = all_gather_coalesced_rows(
            get_tp_group(), (residual, pre_mix)
        )
        boundary_cache.store(
            full_res[:full_tokens], full_pm[:full_tokens], meta.slot_mapping
        )
    else:
        slot_mapping = meta.slot_mapping
        if row_slice is not None:
            s0 = min(row_slice[0], slot_mapping.numel())
            s1 = min(row_slice[1], slot_mapping.numel())
            slot_mapping = slot_mapping[s0:s1]
        boundary_cache.store(residual, pre_mix, slot_mapping)


_ENCODER_ONLY_BOUNDARY_KEEP_PREFIXES = (
    "attn_norm.",
    "hc_attn_",
    "attn.compressor.",
    "attn.indexer.wk.",
    "attn.indexer.k_norm.",
)


def _pad_dim0(
    tensor: torch.Tensor, target_len: int, fill: int | float | bool = 0
) -> torch.Tensor:
    pad_rows = target_len - tensor.shape[0]
    if pad_rows <= 0:
        return tensor
    return torch.cat((tensor, tensor.new_full((pad_rows, *tensor.shape[1:]), fill)), 0)


def is_dsv41_encoder_only_unused_weight(
    name: str, boundary_layer: int | None = 20
) -> bool:
    """Return True for checkpoint weights omitted on encoder-only prefill.

    Keeps `embed_tokens`, full `layers.0..boundary_layer-1`, and only the
    global-cache producer weights on `layers.{boundary_layer}` (`attn_norm`,
    `hc_attn_*`, `attn.compressor.*`, `attn.indexer.{wk,k_norm}.*`). Drops
    the boundary layer's attention/MoE/indexer-scoring weights, all decoder
    replay layers `layers.{boundary_layer+1}..`, `norm`, `lm_head`, and `mtp`.
    """
    if boundary_layer is None:
        return False
    stripped = name.removeprefix("language_model.").removeprefix("model.")
    if stripped.startswith(("norm.", "head.", "lm_head.", "mtp.", "context_wkv_proj.")):
        return True
    if stripped.startswith("layers."):
        idx_str, dot, rest = stripped[len("layers.") :].partition(".")
        if dot and idx_str.isdigit():
            layer_idx = int(idx_str)
            if layer_idx > boundary_layer:
                return True
            if layer_idx == boundary_layer:
                return not rest.startswith(_ENCODER_ONLY_BOUNDARY_KEEP_PREFIXES)
    return False


class DeepseekV4EncoderBoundaryLayer(nn.Module):
    """Minimal L20 boundary layer for DeepSeek-V4.1 encoder-only prefill.

    Instantiates only the attention pre-mix (`attn_norm`, `hc_attn_*`) and
    `DeepseekV4GlobalCacheWriter` (`compressor` + `indexer.{wk,k_norm,k_cache}`),
    omitting L20's attention Q/K/V/O projections, SWA cache, indexer query/scoring
    projections, and the entire MoE FFN sublayer.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str,
        aux_stream_list: list[torch.cuda.Stream] | None = None,
        mhc_stream: torch.cuda.Stream | None = None,
        fuse_mhc_all_reduce: bool = False,
    ) -> None:
        super().__init__()
        config = vllm_config.model_config.hf_config
        self.hidden_size = config.hidden_size
        self.rms_norm_eps = config.rms_norm_eps
        self.hc_mult = config.hc_mult
        self.hc_sinkhorn_iters = config.hc_sinkhorn_iters
        self.hc_eps = config.hc_eps
        self.hc_post_alpha = 2.0
        self.mhc_stream = mhc_stream
        self.fuse_mhc_all_reduce = fuse_mhc_all_reduce
        self.ampere_mhc = use_ampere_mhc()
        self.mhc_overlap_max_tokens = (
            ampere_mhc_max_tokens() if self.ampere_mhc else MHC_OVERLAP_MAX_TOKENS
        )
        self.use_sequence_parallel = _use_sequence_parallel(vllm_config)
        self.use_pcp = vllm_config.parallel_config.prefill_context_parallel_size > 1
        self.token_parallel = False
        self.engram = None
        self.ffn = None

        self.attn = DeepseekV4GlobalCacheWriter(
            vllm_config,
            prefix=f"{prefix}.attn",
            attn_cls=_select_dsv4_attn_cls(vllm_config),
            aux_stream_list=aux_stream_list,
        )
        self.boundary_cache = DeepseekV4BoundaryCache(
            hidden_size=self.hidden_size,
            hc_mult=self.hc_mult,
            window_size=config.sliding_window,
            model_dtype=typing.cast(torch.dtype, vllm_config.model_config.dtype),
            prefix=f"{prefix}.boundary_cache",
            max_block_size=(
                vllm_config.kv_transfer_config.get_dsv41_boundary_block_size()
                if vllm_config.kv_transfer_config is not None
                else None
            ),
        )
        self.attn_norm = RMSNorm(self.hidden_size, self.rms_norm_eps)

        mix_hc = (2 + self.hc_mult) * self.hc_mult
        hc_dim = self.hc_mult * self.hidden_size
        self.hc_attn_fn = nn.Parameter(
            torch.empty((mix_hc, hc_dim), dtype=torch.float32),
            requires_grad=False,
        )
        self.hc_attn_base = nn.Parameter(
            torch.empty(mix_hc, dtype=torch.float32),
            requires_grad=False,
        )
        self.hc_attn_scale = nn.Parameter(
            torch.empty(3, dtype=torch.float32),
            requires_grad=False,
        )
        weight = mhc_boundary_weight(
            self.hidden_size, self.hc_mult, self.hc_attn_fn.device
        )
        self.register_buffer("hc_attn_boundary_weight", weight, persistent=False)

    def process_weights_after_loading(self) -> None:
        if self.hc_attn_boundary_weight is None:
            return
        from .ops.mhc_boundary import prepare_boundary_weight, warmup_mhc_boundary

        if not is_weights_pre_processed():
            self.hc_attn_boundary_weight.copy_(prepare_boundary_weight(self.hc_attn_fn))
        vllm_config = get_current_vllm_config_or_none()
        if vllm_config is not None and vllm_config.kernel_config.enable_jit_warmup:
            warmup_mhc_boundary(
                self.hidden_size,
                self.hc_sinkhorn_iters,
                vllm_config.compilation_config.cudagraph_capture_sizes or [],
            )

    def write_global_cache(
        self,
        x: torch.Tensor | MoEOutput,
        positions: torch.Tensor,
        pre_mix: torch.Tensor,
        post_mix: torch.Tensor,
        res_mix: torch.Tensor,
        residual: torch.Tensor,
        group: GroupCoordinator | None = None,
        full_positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run the boundary pre-mix and publish global cache state only."""
        mhc_stream = self.mhc_stream
        if mhc_stream is not None and (
            in_piecewise_cudagraph()
            or not 0 < positions.shape[0] <= self.mhc_overlap_max_tokens
            or not torch.cuda.is_current_stream_capturing()
        ):
            mhc_stream = None
        pending_mhc_tail: list[tuple[int, Callable[[], None]]] = []
        allow_wgc_overlap = (
            envs.VLLM_DSV41_MHC_OVERLAP_WGC
            and envs.VLLM_DSV41_OVERLAP_QKV_COMBINE > 0
            and group is None
            and not self.use_pcp
            and not self.use_sequence_parallel
            and mhc_stream is None
            and not self.fuse_mhc_all_reduce
            and not in_piecewise_cudagraph()
            and not torch.compiler.is_compiling()
            and not torch.cuda.is_current_stream_capturing()
            and isinstance(self.attn, DeepseekV4GlobalCacheWriter)
            and self.attn.compress_ratio == 1
            and self.attn.compressor.state_cache is None
            and self.attn.compressor.akr is None
        )
        can_inplace_wgc = (
            envs.VLLM_DSV41_MHC_POST_V2_PREFETCH
            and current_platform.is_cuda()
            and current_platform.is_device_capability_family(120)
            and envs.VLLM_DSV41_MHC_INPLACE_RESIDUAL
            and mhc_stream is None
            and not in_piecewise_cudagraph()
            and not torch.cuda.is_current_stream_capturing()
            and not torch.compiler.is_compiling()
        )
        residual, post_mix, res_mix, x, _, _ = mhc_shifted_post_pre(
            x,
            residual,
            post_mix,
            res_mix,
            self.hc_attn_fn,
            self.hc_attn_scale,
            self.hc_attn_base,
            self.rms_norm_eps,
            self.hc_eps,
            self.hc_eps,
            self.hc_post_alpha,
            self.hc_sinkhorn_iters,
            pre_mix=pre_mix,
            norm_weight=self.attn_norm.weight,
            norm_eps=self.attn_norm.variance_epsilon,
            capture_aux=False,
            stream=mhc_stream,
            reduce_results=self.fuse_mhc_all_reduce,
            boundary_weight=self.hc_attn_boundary_weight,
            defer_tail_out=pending_mhc_tail if allow_wgc_overlap else None,
            skip_next_mix=envs.VLLM_DSV41_MHC_SKIP_NEXT_MIX,
            inplace_residual=can_inplace_wgc,
        )
        if group is None and self.use_sequence_parallel:
            x = sp_all_gather(x)[: positions.shape[0]]
        mhc_tail = pending_mhc_tail[0] if pending_mhc_tail else None
        total_rows = int(positions.shape[0])
        can_split_publish = (
            mhc_tail is not None
            and 0 < mhc_tail[0] < total_rows
            and is_forward_context_available()
            and isinstance(get_forward_context().attn_metadata, dict)
        )
        if can_split_publish:
            assert mhc_tail is not None
            ready_rows, finish_tail = mhc_tail
            try:
                _publish_encoder_boundary_caches(
                    self.attn,
                    self.boundary_cache,
                    positions[:ready_rows],
                    x[:ready_rows],
                    residual[:ready_rows],
                    pre_mix[:ready_rows],
                    None,
                    None,
                    False,
                    None,
                    use_pcp=False,
                    row_slice=(0, ready_rows),
                )
            finally:
                finish_tail()
            _publish_encoder_boundary_caches(
                self.attn,
                self.boundary_cache,
                positions[ready_rows:],
                x[ready_rows:],
                residual[ready_rows:],
                pre_mix[ready_rows:],
                None,
                None,
                False,
                None,
                use_pcp=False,
                row_slice=(ready_rows, total_rows),
            )
        else:
            if mhc_tail is not None:
                mhc_tail[1]()
            _publish_encoder_boundary_caches(
                self.attn,
                self.boundary_cache,
                positions,
                x,
                residual,
                pre_mix,
                group,
                full_positions,
                self.use_sequence_parallel,
                mhc_stream,
                use_pcp=self.use_pcp,
            )
        if group is not None:
            full_tokens = (
                full_positions.shape[0]
                if full_positions is not None
                else positions.shape[0]
            )
            return x.new_empty((full_tokens, self.hidden_size))
        return x


def _per_dtype(
    tensors: tuple[torch.Tensor, ...],
    collective: Callable[[torch.Tensor], torch.Tensor],
) -> list[torch.Tensor]:
    """Run `collective` once per dtype on the tensors' rows packed side by side.

    Dtypes go in the tensors' order, the same on every rank, so the ranks
    issue the same collectives in the same order.
    """
    outputs: list[torch.Tensor] = [torch.empty(0)] * len(tensors)
    for dtype in dict.fromkeys(t.dtype for t in tensors):
        picked = [i for i, t in enumerate(tensors) if t.dtype == dtype]
        packed = collective(torch.cat([tensors[i].flatten(1) for i in picked], dim=1))
        widths = [tensors[i].shape[1:].numel() for i in picked]
        for i, part in zip(picked, packed.split(widths, dim=1)):
            outputs[i] = part.contiguous().view(-1, *tensors[i].shape[1:])
    return outputs


def defer_moe_finalize(
    layers: Sequence[DeepseekV4DecoderLayer | DeepseekV4EncoderBoundaryLayer],
    replay_start: DeepseekV4DecoderLayer | None,
    fuse_mhc_all_reduce: bool,
) -> None:
    """Leave each layer's MoE finalize to a consumer that can take it open.

    The next layer's first mHC boundary takes it, unless that layer is an
    Engram layer (whose own all-reduce comes first) or the first replay layer
    (the replay gathers a step's rows by index), or this layer is
    token-parallel or the last one. With the fused boundary kernels only those
    open outputs defer; on SM12x the other layers defer too and finalize in
    their own tail.
    """
    every = defers_every_moe_finalize()
    if not (fuse_mhc_all_reduce or every):
        return
    for layer, successor in zip(layers, [*layers[1:], None]):
        if layer.ffn is None:
            continue
        if (
            successor is not None
            and successor.engram is None
            and successor is not replay_start
            and not layer.token_parallel
        ):
            layer.ffn.defer_finalize()
        elif every:
            layer.ffn.defer_finalize(finalize_in_layer=True)


def defer_last_chunk_combine(
    layers: Sequence[DeepseekV4DecoderLayer | DeepseekV4EncoderBoundaryLayer],
    finalize_boundary_layer: DeepseekV4DecoderLayer | None,
    *,
    defer_final_wave_add: bool = False,
) -> None:
    """Allow cross-chunk RDMA MoE layers to defer final-chunk combine `C(last)`
    to the successor layer's chunked prefill mHC (or Engram cuBLASLt `wkv`
    overlap when `VLLM_DSV41_OVERLAP_QKV_COMBINE >= 2`), and allow whole-tensor
    wave/shared-expert adds to defer into the successor mHC boundary when
    `VLLM_DSV41_FUSE_WAVE_COMBINE_MHC=1`."""
    for layer, successor in zip(layers, [*layers[1:], None]):
        successor_engram = getattr(successor, "engram", None)
        if (
            isinstance(layer, DeepseekV4DecoderLayer)
            and layer.ffn is not None
            and not layer.token_parallel
            and isinstance(layer.ffn.experts, MoERunner)
        ):
            if successor is not None:
                if successor_engram is not None:
                    layer.ffn.experts._is_pre_engram_layer = True
                if successor is not finalize_boundary_layer:
                    layer.ffn.experts._defer_wave_add_to_next_mhc = True
                    if (
                        successor_engram is None
                        or envs.VLLM_DSV41_DECODE_OVERLAP_QKV_COMBINE > 0
                        or (
                            envs.VLLM_DSV41_OVERLAP_QKV_COMBINE >= 2
                            and hasattr(successor_engram, "try_precompute_wkv_cublas")
                        )
                    ):
                        layer.ffn.experts._defer_last_combine_to_next_mhc = True
            elif defer_final_wave_add:
                layer.ffn.experts._defer_wave_add_to_next_mhc = True


def defer_wave_add_to_next_mhc(
    layers: Sequence[DeepseekV4DecoderLayer],
) -> None:
    """Allow RDMA MoE layers whose output feeds directly into an mHC post-mix
    boundary (e.g. DSpark draft layers) to defer whole-tensor wave/shared adds
    when `VLLM_DSV41_FUSE_WAVE_COMBINE_MHC=1`."""
    for layer in layers:
        if (
            isinstance(layer, DeepseekV4DecoderLayer)
            and layer.ffn is not None
            and not layer.token_parallel
            and isinstance(layer.ffn.experts, MoERunner)
        ):
            layer.ffn.experts._defer_wave_add_to_next_mhc = True


class DeepseekV4Model(nn.Module, EagleModelMixin):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()

        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        self.config = config
        self.quant_config = quant_config
        self.parallel_config = vllm_config.parallel_config
        pp_size = self.parallel_config.pipeline_parallel_size
        boundaries = (
            get_pipeline_boundaries(
                config,
                [
                    get_pp_indices(config.num_hidden_layers, rank, pp_size)
                    for rank in range(pp_size)
                ],
            )
            if pp_size > 1
            else ()
        )
        needs_relay = any(boundary.needs_relay for boundary in boundaries)
        if needs_relay and (
            self.parallel_config.prefill_context_parallel_size != 1
            or self.parallel_config.decode_context_parallel_size != 1
            or self.parallel_config.use_ubatching
            or vllm_config.speculative_config is not None
            or vllm_config.kv_transfer_config is not None
            or _select_dsv4_attn_cls(vllm_config)
            not in (DeepseekV4FlashMLAAttention, DeepseekV4MegaAttnAttention)
        ):
            raise NotImplementedError(
                "DeepSeek-V4.1 cross-stage cache relay requires packed FlashMLA "
                "caches and PCP=DCP=1, without microbatching, "
                "speculative decoding or KV transfer."
            )
        pp_rank = get_pp_group().rank_in_group if needs_relay else 0
        self.pipeline_relay = (
            PipelineRelay(
                vllm_config,
                prefix,
                boundaries[pp_rank - 1] if pp_rank > 0 else PipelineBoundary(),
                boundaries[pp_rank] if pp_rank < pp_size - 1 else PipelineBoundary(),
            )
            if needs_relay
            else None
        )
        kv_transfer_config = vllm_config.kv_transfer_config
        pcp_kv_transfer_unsupported = kv_transfer_config is not None and (
            kv_transfer_config.dsv41_handoff_nixl_role() != "kv_producer"
        )
        if self.parallel_config.prefill_context_parallel_size > 1 and (
            self.parallel_config.decode_context_parallel_size != 1
            or self.parallel_config.use_ubatching
            or (
                vllm_config.speculative_config is not None
                and (
                    self.parallel_config.pipeline_parallel_size > 1
                    or not vllm_config.speculative_config.use_dspark()
                    or vllm_config.speculative_config.enable_adaptive_verification
                )
            )
            or pcp_kv_transfer_unsupported
            or (
                vllm_config.cache_config.enable_prefix_caching
                and not vllm_config.cache_config.swa_bounded_replay
            )
            or vllm_config.kernel_config.moe_backend in MEGA_MOE_BACKENDS
        ):
            raise NotImplementedError(
                "DeepSeek-V4.1 PCP currently requires DCP=1, with no "
                "microbatching or MegaMoE, and KV transfer is limited to "
                "replicated-KV NixlConnector kv_producer. "
                "Speculative decoding requires fixed-length DSpark with PP=1. "
                "Prefix caching requires SWA bounded replay."
            )
        self.use_native_mega_moe = (
            vllm_config.kernel_config.moe_backend in NATIVE_MEGA_MOE_BACKENDS
        )
        self.use_mega_gate = _use_mega_gate(vllm_config)
        self.use_sequence_parallel = _use_sequence_parallel(vllm_config)
        if (
            self.use_native_mega_moe
            and not vllm_config.parallel_config.enable_expert_parallel
        ):
            raise NotImplementedError(
                "DeepSeek V4 MegaMoE currently requires expert parallel. "
                "Enable it with --enable-expert-parallel, or pick a different "
                "moe backend."
            )
        self.vocab_size = config.vocab_size
        self.hc_eps = config.hc_eps
        self.hc_mult = config.hc_mult
        self.hc_dim = self.hc_mult * config.hidden_size
        self.rms_norm_eps = config.rms_norm_eps
        self.encoder_only_prefill = bool(
            getattr(vllm_config, "is_dsv41_encoder_only_prefill", False)
        )
        self.exact_yoco_prefill = bool(
            getattr(vllm_config, "is_dsv41_exact_yoco_prefill", False)
        )
        self.encoder_only_boundary_layer: int | None = None
        if self.encoder_only_prefill:
            self.encoder_only_boundary_layer = dsv41_encoder_only_boundary_layer(config)

        # Three aux streams: one per non-default input GEMM in
        # DeepseekV4Attention._run_parallel_input_projections
        # (compressor kv_score, indexer.weights_proj). fused_wqa_wkv stays on
        # the default stream.
        aux_stream_list = [torch.cuda.Stream() for _ in range(3)]
        # Keep mHC independent of the streams used inside attention.
        mhc_overlap = supports_mhc_overlap(vllm_config)
        ampere_mhc_overlap = supports_ampere_mhc_overlap(vllm_config)
        mhc_stream = torch.cuda.Stream() if mhc_overlap or ampere_mhc_overlap else None
        # SM100's overlap path and SM90's SM80-kernel boundaries (which
        # supports_mhc_all_reduce tells apart) fuse the all-reduce; SM80's
        # boundaries take it with their own two-shot kernel.
        fused_all_reduce = supports_mhc_all_reduce(vllm_config)
        ampere_all_reduce = (
            ampere_mhc_overlap
            and not self.use_sequence_parallel
            and supports_ampere_all_reduce(vllm_config)
        )
        self.fuse_mhc_all_reduce = (
            (mhc_overlap or ampere_mhc_overlap) and fused_all_reduce
        ) or ampere_all_reduce
        if use_ampere_mhc():
            prepare_ampere_mhc(config.hidden_size)
        if self.fuse_mhc_all_reduce:
            if fused_all_reduce:
                init_mhc_all_reduce(vllm_config)
            else:
                from .specialized_decode.ampere.indexer import init_ampere_all_gather

                init_ampere_all_reduce(vllm_config)
                # The row-sharded indexers' gathers need the same peer access.
                init_ampere_all_gather(vllm_config)

        # Reserved topk indices buffer for all Indexer layers to reuse.
        self.topk_indices_buffer = torch.empty(
            vllm_config.scheduler_config.max_num_batched_tokens,
            config.index_topk,
            dtype=torch.int32,
        )

        # Two-level candidate filtering: the indexer at
        # candidate_source_layer_id publishes the top candidate blocks of
        # compressed positions here; later ratio-1 indexers (24/28/32/36)
        # mask their scores with it.
        candidate_source_layer = getattr(config, "candidate_source_layer_id", -1)
        candidate_topk_blocks = getattr(config, "candidate_topk_blocks", 0)
        if (
            candidate_source_layer >= 0
            and candidate_topk_blocks > 0
            and not (
                self.encoder_only_prefill
                and self.encoder_only_boundary_layer is not None
                and candidate_source_layer >= self.encoder_only_boundary_layer
            )
        ):
            self.candidate_block_buffer = torch.empty(
                vllm_config.scheduler_config.max_num_batched_tokens,
                candidate_topk_blocks,
                dtype=torch.int32,
            )
        else:
            self.candidate_block_buffer = None

        if get_pp_group().is_first_rank:
            replicate_embed = envs.VLLM_REPLICATE_EMBED
            if replicate_embed and getattr(config, "tie_word_embeddings", False):
                assert get_tensor_model_parallel_world_size() == 1, (
                    "VLLM_REPLICATE_EMBED is unsupported with tied word embeddings "
                    "(the replicated table cannot tie to a vocab-parallel lm_head)"
                )
            # On SM80 embed_input_ids sums the vocabulary shards with the
            # two-shot kernel too (and so does the DSpark draft model, which
            # shares this module).
            # Token-parallel layers take their rows of the sum: the forward
            # reduce-scatters the shards' partial embeddings itself unless
            # `embed_tokens` is replicated (`disable_tp=True`).
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                quant_config=quant_config,
                disable_tp=replicate_embed,
                reduce_results=replicate_embed
                or not (ampere_all_reduce or _token_parallel_end(vllm_config)),
                prefix=f"{prefix}.embed_tokens",
            )
        else:
            self.embed_tokens = PPMissingLayer()

        self.engram_layout = EngramLayout.from_config(config)
        engram_config = vllm_config.engram_config
        self.vllm_config = vllm_config
        engram_prefetch_stream = (
            torch.cuda.Stream()
            if self.engram_layout is not None
            and engram_config is not None
            and engram_config.cpu_offload
            else None
        )
        if (
            self.engram_layout is not None
            and engram_config is not None
            and engram_config.dp_shared_memory
        ):
            engram_config.dp_shared_memory = can_share_engram_tables(self.engram_layout)

        if self.engram_layout is not None and engram_config and engram_config.use_thp:
            # Release old checkpoint cache before allocating the Engram host tables.
            drop_checkpoint_cache_if_needed(vllm_config, prefix)

        # GEMM-RS uses NCCL symmetric-memory multicast, which requires all TP
        # ranks to belong to one NVLink domain. Collective: run before layers.
        self.run_gemm_rs = maybe_init_gemm_rs(vllm_config, self.use_sequence_parallel)

        self.token_parallel_end = _token_parallel_end(vllm_config)
        self.token_parallel_min_tokens = token_parallel_min_tokens(vllm_config)
        self.token_parallel_step = bool(self.token_parallel_end)
        if self.token_parallel_end and self.fuse_mhc_all_reduce:
            raise NotImplementedError(
                "DeepSeek-V4.1 token-parallel layers reduce-scatter outside "
                "the mHC boundaries; turn off the fused mHC all-reduce."
            )

        if self.encoder_only_prefill:
            assert self.encoder_only_boundary_layer is not None
            cut_idx = self.encoder_only_boundary_layer
            self.start_layer = 0
            self.end_layer = cut_idx + 1
            self.layers = nn.ModuleList(
                [
                    DeepseekV4DecoderLayer(
                        vllm_config,
                        prefix=f"{prefix}.layers.{i}",
                        topk_indices_buffer=self.topk_indices_buffer,
                        aux_stream_list=aux_stream_list,
                        candidate_block_buffer=self.candidate_block_buffer,
                        engram_layout=self.engram_layout,
                        engram_prefetch_stream=engram_prefetch_stream,
                        run_gemm_rs=self.run_gemm_rs,
                        mhc_stream=mhc_stream,
                        fuse_mhc_all_reduce=self.fuse_mhc_all_reduce,
                        token_parallel_end=self.token_parallel_end,
                    )
                    for i in range(cut_idx)
                ]
                + [
                    DeepseekV4EncoderBoundaryLayer(
                        vllm_config,
                        prefix=f"{prefix}.layers.{cut_idx}",
                        aux_stream_list=aux_stream_list,
                        mhc_stream=mhc_stream,
                        fuse_mhc_all_reduce=self.fuse_mhc_all_reduce,
                    )
                ]
                + [
                    PPMissingLayer()
                    for _ in range(cut_idx + 1, config.num_hidden_layers)
                ]
            )
            logger.info_once(
                "DeepSeek-V4.1 encoder-only prefill: instantiated layers 0-%d "
                "(full) + layer %d (global-cache boundary) and omitted decoder "
                "replay layers %d-%d, final norm, and lm_head.",
                cut_idx - 1,
                cut_idx,
                cut_idx + 1,
                config.num_hidden_layers - 1,
            )
        else:
            self.start_layer, self.end_layer, self.layers = make_layers(
                config.num_hidden_layers,
                lambda prefix: DeepseekV4DecoderLayer(
                    vllm_config,
                    prefix=prefix,
                    topk_indices_buffer=self.topk_indices_buffer,
                    aux_stream_list=aux_stream_list,
                    candidate_block_buffer=self.candidate_block_buffer,
                    engram_layout=self.engram_layout,
                    engram_prefetch_stream=engram_prefetch_stream,
                    run_gemm_rs=self.run_gemm_rs,
                    mhc_stream=mhc_stream,
                    fuse_mhc_all_reduce=self.fuse_mhc_all_reduce,
                    token_parallel_end=self.token_parallel_end,
                ),
                prefix=f"{prefix}.layers",
            )
        if self.pipeline_relay is not None:
            self.pipeline_relay.configure(
                self.layers[self.start_layer].attn, vllm_config
            )
            replica = self.pipeline_relay.incoming.kv_source
            if replica is not None:
                # The replica is updated each step, so its first reader always gathers.
                replica_prefix = f"{prefix}.layers.{replica}.attn"
                first_reader = next(
                    (
                        layer.attn
                        for layer in islice(
                            self.layers, self.start_layer, self.end_layer
                        )
                        if layer.attn.compressed_cache_prefix == replica_prefix
                    ),
                    None,
                )
                if first_reader is not None:
                    first_reader.always_gathers_compressed_kv = True
        batch_cls = EngramBatch
        if engram_config and engram_config.peer_group_store is not None:
            from .ops.engram_pool import PoolEngramBatch as batch_cls
        self.engram_batch = batch_cls.create(
            [
                layer.engram
                for layer in islice(self.layers, self.start_layer, self.end_layer)
                if getattr(layer, "engram", None) is not None
            ],
            vllm_config.scheduler_config.max_num_batched_tokens,
        )
        # SM80 and SM90 gather the Engram columns, and the logits (in the
        # causal LM), with the Lamport kernel of columns.py.
        self.column_gathers = False
        if (is_ampere() or is_hopper()) and not self.use_sequence_parallel:
            from .specialized_decode.ampere.columns import supports_column_gathers

            self.column_gathers = supports_column_gathers(vllm_config)
        if self.column_gathers:
            self._init_engram_column_gathers(vllm_config)
        # Decoder-side SWA bounded replay: in eager prefill steps the layers past
        # the last KV source run on each request's trailing window only
        # (decoder_replay_layers.py).
        self.decoder_replay_layers: DecoderReplayLayers | None = None
        self.decoder_replay_start = (
            self.encoder_only_boundary_layer
            if self.encoder_only_prefill
            and self.encoder_only_boundary_layer is not None
            else self.end_layer
        )
        cut = max(config.kv_source_layer_ids)
        if (
            not self.encoder_only_prefill
            and cut < self.end_layer - 1
            and self._decoder_replay_supported(vllm_config, cut)
            and self.layers[cut].attn.swa_cache_layer.bounded_replay
            and vllm_config.lora_config is None
        ):
            assert self.layers[cut].attn.compress_ratio <= 1
            # The last KV source writes every row's KV, then replays.
            self.decoder_replay_start = cut
            # The attention metadata keys the replay layers read.
            metadata_prefixes = set()
            for layer in islice(self.layers, cut, self.end_layer):
                attn = typing.cast(DeepseekV4DecoderLayer, layer).attn
                metadata_prefixes.add(attn.swa_cache_layer.prefix)
                if attn.compressed_cache_prefix is not None:
                    metadata_prefixes.add(attn.compressed_cache_prefix)
                if attn.indexer is not None:
                    metadata_prefixes.add(attn.indexer.k_cache.prefix)
            cut_attn = typing.cast(DeepseekV4DecoderLayer, self.layers[cut]).attn
            write_prefixes = {cut_attn.swa_cache_layer.prefix}
            if cut_attn.compressed_cache_prefix is not None:
                write_prefixes.add(cut_attn.compressed_cache_prefix)
            if cut_attn.indexer is not None:
                write_prefixes.add(cut_attn.indexer.k_cache.prefix)
            self.decoder_replay_layers = DecoderReplayLayers(
                config.sliding_window,
                self._run_replay_layers,
                self.layers[cut].write_kv,
                metadata_prefixes,
                self.layers[cut].attn.swa_cache_layer.prefix,
                lambda: any(i < cut for i in self.aux_hidden_state_layers),
                frozenset(write_prefixes),
            )
            logger.info_once(
                "Decoder SWA bounded replay: in eager prefill steps, layer %d "
                "writes its KV for every token, and the rest of it and layers "
                "%d-%d run on each request's last %d tokens only.",
                cut,
                cut + 1,
                self.end_layer - 1,
                config.sliding_window,
            )
        elif self.exact_yoco_prefill:
            raise ValueError(
                "dsv41_exact_yoco_handoff producer requires active "
                "DecoderReplayLayers to restrict L20..39 to each request's "
                "trailing sliding window."
            )
        self.boundary_layer_idx: int | None = (
            dsv41_encoder_only_boundary_layer(config)
            if getattr(vllm_config, "uses_dsv41_encoder_only_handoff", False) is True
            else None
        )
        self.boundary_cache: DeepseekV4BoundaryCache | None = (
            getattr(self.layers[self.boundary_layer_idx], "boundary_cache", None)
            if self.boundary_layer_idx is not None
            and self.start_layer <= self.boundary_layer_idx < self.end_layer
            else None
        )
        self._boundary_skip_batches: dict[int, BoundarySkipBatch | None] = {}
        self.encoder_prefix_metadata_prefixes: set[str] = set()
        self.decoder_boundary_metadata_prefixes: set[str] = set()
        if not self.encoder_only_prefill and self.boundary_cache is not None:
            assert self.boundary_layer_idx is not None
            for layer in islice(self.layers, self.start_layer, self.boundary_layer_idx):
                attn = typing.cast(DeepseekV4DecoderLayer, layer).attn
                self.encoder_prefix_metadata_prefixes.add(attn.swa_cache_layer.prefix)
                if attn.compressed_cache_prefix is not None:
                    self.encoder_prefix_metadata_prefixes.add(
                        attn.compressed_cache_prefix
                    )
                if attn.indexer is not None:
                    self.encoder_prefix_metadata_prefixes.add(
                        attn.indexer.k_cache.prefix
                    )
                if (
                    attn.compressor is not None
                    and attn.compressor.state_cache is not None
                ):
                    self.encoder_prefix_metadata_prefixes.add(
                        attn.compressor.state_cache.prefix
                    )
            for layer in islice(self.layers, self.boundary_layer_idx, self.end_layer):
                attn = typing.cast(DeepseekV4DecoderLayer, layer).attn
                self.decoder_boundary_metadata_prefixes.add(attn.swa_cache_layer.prefix)
                if attn.compressed_cache_prefix is not None:
                    self.decoder_boundary_metadata_prefixes.add(
                        attn.compressed_cache_prefix
                    )
                if attn.indexer is not None:
                    self.decoder_boundary_metadata_prefixes.add(
                        attn.indexer.k_cache.prefix
                    )
                if (
                    attn.compressor is not None
                    and attn.compressor.state_cache is not None
                ):
                    self.decoder_boundary_metadata_prefixes.add(
                        attn.compressor.state_cache.prefix
                    )
        # Experts with LoRA always finalize themselves.
        if vllm_config.lora_config is None:
            finalize_boundary_layer: DeepseekV4DecoderLayer | None = None
            if self.decoder_replay_layers is not None:
                finalize_boundary_layer = typing.cast(
                    DeepseekV4DecoderLayer, self.layers[self.decoder_replay_start]
                )
            elif not self.encoder_only_prefill and self.boundary_cache is not None:
                assert self.boundary_layer_idx is not None
                finalize_boundary_layer = typing.cast(
                    DeepseekV4DecoderLayer, self.layers[self.boundary_layer_idx]
                )
            local_layers = typing.cast(
                list[DeepseekV4DecoderLayer | DeepseekV4EncoderBoundaryLayer],
                list(islice(self.layers, self.start_layer, self.end_layer)),
            )
            defer_moe_finalize(
                local_layers,
                finalize_boundary_layer,
                self.fuse_mhc_all_reduce,
            )
            # On TP=1 non-SP non-Engram boundaries, let cross-chunk RDMA MoE
            # defer C(last) to the successor layer's chunked prefill mHC so
            # leading mHC rows [0:last_start] overlap with C(last).
            if (
                self.parallel_config.tensor_parallel_size == 1
                and not self.use_sequence_parallel
                and not self.fuse_mhc_all_reduce
            ):
                defer_last_chunk_combine(
                    local_layers,
                    finalize_boundary_layer,
                    defer_final_wave_add=get_pp_group().is_last_rank,
                )
        if self.token_parallel_end not in (0, self.decoder_replay_start):
            raise NotImplementedError(
                "DeepSeek-V4.1 token-parallel layers gather every row back "
                "for the decoder SWA bounded replay, which is off here."
            )
        # The attention metadata keys the token-parallel layers read, which the
        # model state rebuilds for this rank's token shard.
        self.token_parallel_prefixes: set[str] = set()
        for layer in islice(self.layers, self.start_layer, self.token_parallel_end):
            attn = typing.cast(DeepseekV4DecoderLayer, layer).attn
            self.token_parallel_prefixes.add(attn.swa_cache_layer.prefix)
            if attn.compressed_cache_prefix is not None:
                self.token_parallel_prefixes.add(attn.compressed_cache_prefix)
            if attn.indexer is not None:
                self.token_parallel_prefixes.add(attn.indexer.k_cache.prefix)
            if attn.compressor is not None and attn.compressor.state_cache is not None:
                self.token_parallel_prefixes.add(attn.compressor.state_cache.prefix)

        # The n-gram hash needs a slot-keyed rolling store of compressed ids
        # (chunked prefill / decode lookback); key it off the sliding-window KV
        # cache of the first local layer whose metadata spans the whole batch,
        # since the hash does. Only PP ranks owning an engram layer need it.
        self.engram_hash: NgramHashState | None = None
        self.engram_dp_shared_memory = bool(
            vllm_config.engram_config and vllm_config.engram_config.dp_shared_memory
        )
        self.engram_swa_prefix: str | None = None
        if self.engram_layout is not None:
            engram = next(
                (
                    layer.engram
                    for layer in islice(self.layers, self.start_layer, self.end_layer)
                    if isinstance(layer, DeepseekV4DecoderLayer)
                    and layer.engram is not None
                ),
                None,
            )
            if engram is not None:
                # Shared host tables and GPU peer reads look up only local tokens.
                self.engram_dp_shared_memory = engram.embed_tokens.dp_size == 1
                # Token-parallel steps replace these layers' metadata with the
                # rank's shard: the token-parallel layers' always, the first
                # replay layer's write when only the replay rows gather.
                shard_prefixes = set(self.token_parallel_prefixes)
                if self.token_parallel_end and self.decoder_replay_layers is not None:
                    shard_prefixes |= self.decoder_replay_layers.write_prefixes
                if self.encoder_only_prefill:
                    assert self.encoder_only_boundary_layer is not None
                    # The boundary global-cache layer is unsharded and always
                    # carries full-batch query_start_loc metadata.
                    boundary_layer = typing.cast(
                        DeepseekV4EncoderBoundaryLayer,
                        self.layers[self.encoder_only_boundary_layer],
                    )
                    swa_cache_module: nn.Module = boundary_layer.attn
                    engram_swa_prefix: str = boundary_layer.attn.prefix
                else:
                    swa_cache_layer = next(
                        typing.cast(DeepseekV4DecoderLayer, layer).attn.swa_cache_layer
                        for layer in islice(
                            self.layers, self.start_layer, self.end_layer
                        )
                        if typing.cast(
                            DeepseekV4DecoderLayer, layer
                        ).attn.swa_cache_layer.prefix
                        not in shard_prefixes
                    )
                    swa_cache_module = swa_cache_layer
                    engram_swa_prefix = swa_cache_layer.prefix
                self.engram_hash = NgramHashState(
                    vllm_config, self.engram_layout, swa_cache_module
                )
                self.engram_swa_prefix = engram_swa_prefix

        if get_pp_group().is_last_rank and not self.encoder_only_prefill:
            self.norm = RMSNorm(config.hidden_size, self.rms_norm_eps)
        else:
            self.norm = PPMissingLayer()

        spec_config = vllm_config.speculative_config
        if (
            get_pp_group().is_last_rank
            and not self.encoder_only_prefill
            and needs_mtp_hidden_buffer(spec_config)
        ):
            self._mtp_hidden_buffer = torch.empty(
                vllm_config.scheduler_config.max_num_batched_tokens,
                self.hc_dim,
                dtype=vllm_config.model_config.dtype,
            )
        else:
            self._mtp_hidden_buffer = None

        if (
            envs.VLLM_DSV41_FUSED_AR_POST_COLLAPSE
            and vllm_config.lora_config is None
            and self._can_fuse_final_mhc_norm()
            and not self.use_sequence_parallel
            and self.end_layer > self.start_layer
        ):
            last_layer = self.layers[self.end_layer - 1]
            if (
                isinstance(last_layer, DeepseekV4DecoderLayer)
                and last_layer.ffn is not None
                and not last_layer.token_parallel
                and last_layer.ffn.finalize_in_layer
            ):
                last_layer.ffn.finalize_in_layer = False

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed_tokens(input_ids)
        if not self.embed_tokens.reduce_results:
            x = boundary_all_reduce(x)
        return x

    def make_empty_intermediate_tensors(
        self,
        batch_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> IntermediateTensors:
        # PP intermediate tensors carry the multi-stream hidden_states
        # of shape (num_tokens, hc_mult, hidden_size) — V4 expands the
        # token embedding to hc_mult streams before the first decoder
        # layer and keeps that shape until the final hc collapse — plus the
        # (num_tokens, hc_mult) pre-mix the next rank's first layer needs
        # for its attention collapse. With sequence parallelism, each TP rank
        # receives its own rows of both.
        rows = batch_size
        if self.use_sequence_parallel:
            rows = cdiv(batch_size, get_tensor_model_parallel_world_size())
        tensors = {
            "hidden_states": torch.zeros(
                (rows, self.hc_mult, self.config.hidden_size),
                dtype=dtype,
                device=device,
            ),
            "pre_mix": torch.zeros(
                (rows, self.hc_mult),
                dtype=torch.float32,
                device=device,
            ),
        }
        if self.pipeline_relay is not None:
            tensors.update(
                self.pipeline_relay.empty_tensors(
                    self.pipeline_relay.incoming, batch_size, device
                )
            )
        return IntermediateTensors(tensors)

    def set_boundary_skip_batch(
        self, batch: BoundarySkipBatch | None, ubatch_idx: int = 0
    ) -> None:
        self._boundary_skip_batches[ubatch_idx] = batch

    def get_boundary_skip_batch(
        self, ubatch_idx: int | None = None
    ) -> BoundarySkipBatch | None:
        if ubatch_idx is None:
            ubatch_idx = dbo_current_ubatch_id()
        return self._boundary_skip_batches.get(ubatch_idx)

    def _prepare_engram_embeddings(
        self, engram_hashes: torch.Tensor, layer_end: int
    ) -> None:
        if self.engram_batch is not None:
            self.engram_batch.prepare_embeddings(engram_hashes)
            return
        gathered_hashes = gather_engram_hashes(
            engram_hashes, dp_shared_memory=self.engram_dp_shared_memory
        )
        for layer in islice(self.layers, self.start_layer, layer_end):
            engram = getattr(layer, "engram", None)
            if engram is not None:
                engram.prepare_embeddings(gathered_hashes[:, engram.layer_hash_index])

    def _run_boundary_encoder_subgraph(
        self,
        dec_input_ids: torch.Tensor,
        dec_positions: torch.Tensor,
        dec_engram_hashes: torch.Tensor | None = None,
        dec_engram_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Graph-capturable L0..boundary-1 subgraph for Case 2 non-boundary rows."""
        assert self.boundary_layer_idx is not None
        boundary_layer = self.boundary_layer_idx
        dec_hidden = self.embed_input_ids(dec_input_ids)
        if dec_engram_hashes is not None:
            self._prepare_engram_embeddings(dec_engram_hashes, boundary_layer)
        dec_x, dec_res, dec_post_mix, dec_res_mix, dec_pre_mix = self._run_layers(
            range(self.start_layer, boundary_layer),
            dec_hidden,
            dec_positions,
            dec_input_ids,
            None,
            None,
            None,
            None,
            {},
            dec_engram_hashes,
            dec_engram_mask,
        )
        assert isinstance(dec_x, torch.Tensor)
        can_fuse_enc_post = (
            not self.fuse_mhc_all_reduce
            and supports_sm120_mhc_post_cute(dec_x, dec_res, dec_post_mix, dec_res_mix)
        )
        enc_x_extras, enc_x_ka = claim_or_flush_pending_wave_combine_for_mhc(
            dec_x, allow_fuse=can_fuse_enc_post
        )
        if self.fuse_mhc_all_reduce:
            dec_x = boundary_all_reduce(dec_x)
        if supports_sm120_mhc_post_cute(dec_x, dec_res, dec_post_mix, dec_res_mix):
            enc_extra_kw: dict[str, tuple[torch.Tensor, ...]] = (
                {"x_extras": enc_x_extras} if enc_x_extras else {}
            )
            dec_res_20, _ = mhc_post_cute(
                dec_x, dec_res, dec_post_mix, dec_res_mix, **enc_extra_kw
            )
            del enc_x_ka
        else:
            dec_res_20 = mhc_post_tilelang(dec_x, dec_res, dec_post_mix, dec_res_mix)
        return (dec_res_20, dec_pre_mix)

    def _run_boundary_decoder_subgraph(
        self,
        full_res_20: torch.Tensor,
        positions: torch.Tensor,
        input_ids: torch.Tensor | None,
        full_pm_19: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        """Graph-capturable L{boundary}..end subgraph for boundary-skip steps."""
        assert self.boundary_layer_idx is not None
        boundary_layer = self.boundary_layer_idx
        aux_hidden_by_layer: dict[int, torch.Tensor] = {}
        if boundary_layer in self.aux_hidden_state_layers:
            aux_hidden_by_layer[boundary_layer] = full_res_20.mean(dim=1)
        hidden_states, residual, post_mix, res_mix, pre_mix = self._run_layers(
            range(boundary_layer, self.end_layer),
            full_res_20,
            positions,
            input_ids,
            full_pm_19,
            None,
            None,
            None,
            aux_hidden_by_layer,
        )
        hidden_states = self._collapse(
            hidden_states,
            residual,
            post_mix,
            res_mix,
            aux_hidden_by_layer,
            positions.shape[0],
            pre_mix=pre_mix,
            fuse_final_norm=self._can_fuse_final_mhc_norm(),
        )
        aux_outputs = [
            aux_hidden_by_layer[layer_id]
            for layer_id in self.aux_hidden_state_layers
            if layer_id in aux_hidden_by_layer
        ]
        return (hidden_states, pre_mix, *aux_outputs)

    def _forward_layer_slice(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None,
        lookback_token_ids: torch.Tensor | None,
        layer_slice: tuple[int, int],
        layer_slice_state: dict[str, typing.Any] | None,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]] | dict[str, typing.Any]:
        """Execute a contiguous layer slice `[s, e)` for preemptive P/D time-multiplexing.

        When `e < self.end_layer`, flushes any pending deferred RDMA combine so
        all comm streams are quiesced, clones the mHC/Engram cross-layer state
        into dedicated GPU tensors, and returns `{"_layer_slice_state": ...}`.
        When `e >= self.end_layer`, runs the remaining replay/collapse layers
        and returns normal final hidden states (and aux hidden states if active).
        """
        s, e = layer_slice
        assert self.start_layer <= s < e <= self.end_layer, (
            f"Invalid layer_slice={layer_slice} for [{self.start_layer}, {self.end_layer})"
        )
        assert get_pp_group().is_first_rank and get_pp_group().is_last_rank, (
            "VLLM_LAYER_PREEMPTIVE_PD currently requires pp_size == 1"
        )
        replay_start = (
            self.decoder_replay_start
            if self.decoder_replay_start is not None
            else self.end_layer
        )
        full_num_tokens = positions.shape[0]
        if self.use_native_mega_moe and input_ids is not None:
            input_ids = input_ids.to(torch.int64)
        local_input_ids = input_ids

        engram_hashes: torch.Tensor | None = None
        engram_mask: torch.Tensor | None = None
        aux_hidden_by_layer: dict[int, torch.Tensor] = {}

        if s == self.start_layer:
            if inputs_embeds is not None:
                hidden_states: torch.Tensor | MoEOutput = inputs_embeds
            else:
                hidden_states = self.embed_input_ids(input_ids)
            residual: torch.Tensor | None = None
            post_mix: torch.Tensor | None = None
            res_mix: torch.Tensor | None = None
            pre_mix: torch.Tensor | None = None

            if (
                self.engram_hash is not None
                and input_ids is not None
                and is_forward_context_available()
            ):
                attn_metadata = get_forward_context().attn_metadata
                if isinstance(attn_metadata, list):
                    attn_metadata = attn_metadata[dbo_current_ubatch_id()]
                if isinstance(attn_metadata, dict) and self.engram_hash.ensure_cache():
                    assert self.engram_swa_prefix is not None
                    swa_metadata = typing.cast(
                        "DeepseekSparseSWAMetadata", attn_metadata[self.engram_swa_prefix]
                    )
                    image_mask = image_sentinel_mask(input_ids)
                    engram_mask = ~image_mask
                    if lookback_token_ids is None:
                        raise NotImplementedError(
                            "engram needs `lookback_token_ids` from the model runner"
                        )
                    engram_hashes = self.engram_hash(
                        input_ids,
                        positions,
                        swa_metadata.query_start_loc,
                        image_mask,
                        lookback_token_ids,
                        image_sentinel_mask(lookback_token_ids),
                    )
                else:
                    engram_hashes, engram_mask = self.engram_hash.dummy_hashes(input_ids)
        else:
            if layer_slice_state is not None and (
                layer_slice_state["hidden_states"].shape[0] == full_num_tokens
            ):
                hidden_states = layer_slice_state["hidden_states"]
                residual = layer_slice_state["residual"]
                post_mix = layer_slice_state["post_mix"]
                res_mix = layer_slice_state["res_mix"]
                pre_mix = layer_slice_state["pre_mix"]
                engram_hashes = layer_slice_state["engram_hashes"]
                engram_mask = layer_slice_state["engram_mask"]
                aux_hidden_by_layer = dict(layer_slice_state["aux_hidden_by_layer"])
            else:
                # Fallback strictly for dummy DP ranks that joined mid-slice or
                # changed dummy pad width between slices.
                hidden_states = (
                    inputs_embeds
                    if inputs_embeds is not None
                    else self.embed_input_ids(input_ids)
                )
                hc_mult = getattr(self.config, "hc_mult", 4)
                residual = torch.zeros(
                    (full_num_tokens, hc_mult, hidden_states.shape[-1]),
                    dtype=hidden_states.dtype,
                    device=hidden_states.device,
                )
                post_mix = torch.zeros(
                    (full_num_tokens, hc_mult),
                    dtype=torch.float32,
                    device=hidden_states.device,
                )
                res_mix = torch.zeros(
                    (full_num_tokens, hc_mult, hc_mult),
                    dtype=torch.float32,
                    device=hidden_states.device,
                )
                pre_mix = torch.zeros(
                    (full_num_tokens, hc_mult),
                    dtype=torch.float32,
                    device=hidden_states.device,
                )
                if self.engram_hash is not None and input_ids is not None:
                    engram_hashes, engram_mask = self.engram_hash.dummy_hashes(input_ids)

        enc_end = min(e, replay_start)
        in_flight_engram_lids: set[int] | None = None
        if s < enc_end:
            # Prepare Engram ONLY for Engram layers inside [s, enc_end) so later
            # Engram prefetch buffers are never clobbered by interleaved Decode.
            if engram_hashes is not None:
                has_engram_in_slice = any(
                    getattr(self.layers[lid], "engram", None) is not None
                    for lid in range(s, enc_end)
                )
                if has_engram_in_slice:
                    if self.engram_batch is not None:
                        self.engram_batch.prepare_embeddings(engram_hashes)
                    else:
                        gathered_hashes = gather_engram_hashes(
                            engram_hashes, dp_shared_memory=self.engram_dp_shared_memory
                        )
                        for lid in range(s, enc_end):
                            engram = getattr(self.layers[lid], "engram", None)
                            if engram is not None:
                                engram.prepare_embeddings(
                                    gathered_hashes[:, engram.layer_hash_index]
                                )
                                if getattr(engram, "_prefetch_stream", None) is not None:
                                    if in_flight_engram_lids is None:
                                        in_flight_engram_lids = set()
                                    in_flight_engram_lids.add(lid)

            hidden_states, residual, post_mix, res_mix, pre_mix = self._run_layers(
                range(s, enc_end),
                hidden_states,
                positions,
                input_ids,
                pre_mix,
                post_mix,
                res_mix,
                residual,
                aux_hidden_by_layer,
                engram_hashes,
                engram_mask,
                in_flight_engram_lids=in_flight_engram_lids,
            )

        if e < self.end_layer:
            # Quiesce all async RDMA/comm streams before pausing across Decode.
            flush_pending_chunk_combine()
            if isinstance(hidden_states, MoEOutput):
                hidden_states = moe_all_reduce(hidden_states)
            elif isinstance(hidden_states, torch.Tensor):
                claim_or_flush_pending_wave_combine_for_mhc(
                    hidden_states, allow_fuse=False
                )
                if self.fuse_mhc_all_reduce:
                    hidden_states = boundary_all_reduce(hidden_states)
            assert isinstance(hidden_states, torch.Tensor)
            return {
                "_layer_slice_state": {
                    "next_layer": e,
                    "hidden_states": hidden_states.clone(),
                    "residual": residual.clone() if residual is not None else None,
                    "post_mix": post_mix.clone() if post_mix is not None else None,
                    "res_mix": res_mix.clone() if res_mix is not None else None,
                    "pre_mix": pre_mix.clone() if pre_mix is not None else None,
                    "engram_hashes": (
                        engram_hashes.clone() if engram_hashes is not None else None
                    ),
                    "engram_mask": (
                        engram_mask.clone() if engram_mask is not None else None
                    ),
                    "aux_hidden_by_layer": {
                        k: v.clone() for k, v in aux_hidden_by_layer.items()
                    },
                }
            }

        # Final slice (e >= self.end_layer): run replay layers [replay_start, end_layer)
        # + collapse + final norm, matching full forward() bit-for-bit.
        late_aux: list[torch.Tensor] = []
        if self.decoder_replay_layers is not None:
            hidden_states, pre_mix, *late_aux = self.decoder_replay_layers(
                hidden_states,
                positions,
                local_input_ids
                if self.decoder_replay_layers.replay_batch is not None
                else input_ids,
                pre_mix,
                post_mix,
                res_mix,
                residual,
            )
        else:
            assert residual is not None and post_mix is not None and res_mix is not None
            hidden_states = self._collapse(
                hidden_states,
                residual,
                post_mix,
                res_mix,
                aux_hidden_by_layer,
                full_num_tokens,
                pre_mix=pre_mix,
                fuse_final_norm=self._can_fuse_final_mhc_norm(),
            )

        aux_hidden_states = [
            aux_hidden_by_layer[layer_id]
            for layer_id in self.aux_hidden_state_layers
            if layer_id in aux_hidden_by_layer
        ] + late_aux

        if self._mtp_hidden_buffer is not None:
            start = dbo_current_ubatch_token_offset()
            end = start + hidden_states.shape[0]
            self._mtp_hidden_buffer[start:end].copy_(hidden_states.flatten(1))

        if hidden_states.ndim == 3:
            assert pre_mix is not None
            hidden_states = hc_collapse_triton(hidden_states, pre_mix)
            hidden_states = self.norm(hidden_states)
        if len(aux_hidden_states) > 0:
            return hidden_states, aux_hidden_states
        return hidden_states

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None,
        inputs_embeds: torch.Tensor | None = None,
        lookback_token_ids: torch.Tensor | None = None,
        decode_step: "DecodeStep | None" = None,
        layer_slice: tuple[int, int] | None = None,
        layer_slice_state: dict[str, typing.Any] | None = None,
    ) -> (
        torch.Tensor
        | tuple[torch.Tensor, list[torch.Tensor]]
        | IntermediateTensors
        | dict[str, typing.Any]
    ):
        if layer_slice is not None:
            return self._forward_layer_slice(
                input_ids=input_ids,
                positions=positions,
                inputs_embeds=inputs_embeds,
                lookback_token_ids=lookback_token_ids,
                layer_slice=layer_slice,
                layer_slice_state=layer_slice_state,
            )
        if not self.encoder_only_prefill and self.boundary_cache is not None:
            boundary_skip = self.get_boundary_skip_batch()
            if boundary_skip is not None:
                assert decode_step is None
                return self._forward_with_boundary_skip(
                    boundary_skip,
                    input_ids,
                    positions,
                    inputs_embeds,
                    lookback_token_ids,
                )
        # A specialized decode step embeds from the executor's copy of the
        # table, which writes the first layer's hc streams too.
        embedding = (
            decode_step.executor.embedding
            if decode_step is not None and not self.use_sequence_parallel
            else None
        )
        streams: torch.Tensor | None = None
        if self.token_parallel_end and not dbo_enabled():
            # A microbatched step keeps the mode the model state set for it,
            # so both microbatches run alike.
            self.set_token_parallel_step(
                shards_token_parallel_rows(
                    positions.shape[0],
                    self.token_parallel_min_tokens,
                    get_forward_context().cudagraph_runtime_mode
                    if is_forward_context_available()
                    else CUDAGraphMode.NONE,
                )
            )
        # Whether hidden_states already holds only this rank's token rows.
        embedded_rows = False
        if get_pp_group().is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            elif embedding is not None and embedding.accepts(input_ids):
                hidden_states, streams = embedding(input_ids)
            elif self.token_parallel_step:
                if self.embed_tokens.tp_size == 1:
                    hidden_states = sp_shard(self.embed_tokens(input_ids))
                else:
                    hidden_states = sp_reduce_scatter(self.embed_tokens(input_ids))
                embedded_rows = True
            else:
                hidden_states = self.embed_input_ids(input_ids)
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
            if self.pipeline_relay is not None:
                self.pipeline_relay.transfer(
                    positions,
                    self.topk_indices_buffer,
                    self.candidate_block_buffer,
                    intermediate_tensors,
                )

        if self.use_native_mega_moe:
            input_ids = input_ids.to(torch.int64)

        # Engram n-gram hashes for the whole (flattened) batch, computed once
        # on the full token stream — before any sequence-parallel sharding —
        # and consumed by the engram layers (1 and 14) below. Profile runs
        # (KV cache unbound) look up dead rows instead.
        engram_hashes: torch.Tensor | None = None
        engram_mask: torch.Tensor | None = None
        deferred_engram_prep: dict[int, list[typing.Any]] | None = None
        gathered_engram_hashes: torch.Tensor | None = None
        in_flight_engram_lids: set[int] | None = None
        if (
            self.engram_hash is not None
            and input_ids is not None
            and is_forward_context_available()
        ):
            attn_metadata = get_forward_context().attn_metadata
            if isinstance(attn_metadata, list):
                attn_metadata = attn_metadata[dbo_current_ubatch_id()]
            if isinstance(attn_metadata, dict) and self.engram_hash.ensure_cache():
                assert self.engram_swa_prefix is not None
                swa_metadata = typing.cast(
                    "DeepseekSparseSWAMetadata", attn_metadata[self.engram_swa_prefix]
                )
                # Image-span tokens are dead: they break n-grams (hash op
                # takes True=dead) and their gate is zeroed (Engram.forward
                # takes True=keep).
                image_mask = image_sentinel_mask(input_ids)
                engram_mask = ~image_mask
                if lookback_token_ids is None:
                    raise NotImplementedError(
                        "engram needs `lookback_token_ids` from the model runner"
                    )
                engram_hashes = self.engram_hash(
                    input_ids,
                    positions,
                    swa_metadata.query_start_loc,
                    image_mask,
                    lookback_token_ids,
                    image_sentinel_mask(lookback_token_ids),
                )
            else:
                # DP-sharded lookups are collective, so a replica skipping the
                # hash still has to reach them; the memory profile also has to
                # see the Engram activations.
                engram_hashes, engram_mask = self.engram_hash.dummy_hashes(input_ids)
            if engram_hashes is not None:
                # Gather all Engram rows before entering the decoder layers.
                # One gather feeds every layer sharing the DP-split table.
                if self.engram_batch is not None:
                    self.engram_batch.prepare_embeddings(engram_hashes)
                else:
                    gathered_hashes = gather_engram_hashes(
                        engram_hashes, dp_shared_memory=self.engram_dp_shared_memory
                    )
                    # --- D17_DEFER_LATE_ENGRAM ---
                    # Any Engram layer with an active `_prefetch_stream` can
                    # defer L14 lookup to L12 entry (max(start_layer + 2, lid - 2))
                    # for 2x overlap slack (not only dp_shared_memory).
                    can_defer_late_engram = (
                        decode_step is None
                        and not dbo_enabled()
                        and not (
                            torch.cuda.is_available()
                            and torch.cuda.is_current_stream_capturing()
                        )
                        and not in_piecewise_cudagraph()
                        and positions.shape[0] >= envs.VLLM_ENGRAM_DEFER_MIN_TOKENS
                    )
                    engram_layer_end = (
                        self.encoder_only_boundary_layer
                        if self.encoder_only_prefill
                        and self.encoder_only_boundary_layer is not None
                        else (
                            self.decoder_replay_start
                            if self.decoder_replay_start is not None
                            else self.end_layer
                        )
                    )
                    for lid in range(self.start_layer, self.end_layer):
                        layer = self.layers[lid]
                        engram = getattr(layer, "engram", None)
                        if engram is not None:
                            if (
                                can_defer_late_engram
                                and engram._prefetch_stream is not None
                                and lid > self.start_layer + 1
                                and lid < engram_layer_end
                            ):
                                if deferred_engram_prep is None:
                                    deferred_engram_prep = {}
                                    gathered_engram_hashes = gathered_hashes
                                defer_start_lid = max(self.start_layer + 2, lid - 2)
                                deferred_engram_prep.setdefault(
                                    defer_start_lid, []
                                ).append(engram)
                            else:
                                engram.prepare_embeddings(
                                    gathered_hashes[:, engram.layer_hash_index]
                                )
                                if (
                                    engram._prefetch_stream is not None
                                    and lid < engram_layer_end
                                ):
                                    if in_flight_engram_lids is None:
                                        in_flight_engram_lids = set()
                                    in_flight_engram_lids.add(lid)

        full_num_tokens = positions.shape[0]
        if self.use_sequence_parallel:
            if envs.VLLM_MOE_SKIP_PADDING and is_forward_context_available():
                forward_context = get_forward_context()
                forward_context.is_padding = sp_padding_mask(
                    forward_context.is_padding, positions
                )
            if get_pp_group().is_first_rank:
                hidden_states = sp_shard(hidden_states)
            input_ids = sp_shard(input_ids)

        local_input_ids = input_ids
        if (
            input_ids is not None
            and self.parallel_config.prefill_context_parallel_size > 1
            and not self.parallel_config.enable_expert_parallel
        ):
            input_ids = get_pcp_group().all_gather(input_ids, dim=0)

        if decode_step is not None:
            return decode_step.run(
                hidden_states,
                positions,
                input_ids,
                engram_hashes,
                engram_mask,
                streams=streams,
            )

        if self.token_parallel_step and not embedded_rows:
            # The experts take every row, so input_ids stay whole.
            hidden_states = sp_shard(hidden_states)

        residual, post_mix, res_mix = None, None, None
        pre_mix: torch.Tensor | None = None
        if not get_pp_group().is_first_rank:
            assert intermediate_tensors is not None
            pre_mix = intermediate_tensors["pre_mix"]
        aux_hidden_by_layer: dict[int, torch.Tensor] = {}
        layer_end = (
            self.encoder_only_boundary_layer
            if self.encoder_only_prefill
            else self.decoder_replay_start
        )
        assert layer_end is not None
        hidden_states, residual, post_mix, res_mix, pre_mix = self._run_layers(
            range(self.start_layer, layer_end),
            hidden_states,
            positions,
            input_ids,
            pre_mix,
            post_mix,
            res_mix,
            residual,
            aux_hidden_by_layer,
            engram_hashes,
            engram_mask,
            deferred_engram_prep=deferred_engram_prep,
            gathered_engram_hashes=gathered_engram_hashes,
            in_flight_engram_lids=in_flight_engram_lids,
        )
        if self.encoder_only_prefill:
            layer = self.layers[layer_end]
            assert isinstance(
                layer, (DeepseekV4DecoderLayer, DeepseekV4EncoderBoundaryLayer)
            )
            if getattr(self, "token_parallel_step", False):
                group = get_token_parallel_group()
                with dbo_handoff_slot(
                    dbo_should_serialize_comm() and not dbo_in_handoff_slot()
                ):
                    return layer.write_global_cache(
                        hidden_states,
                        sp_shard(positions),
                        pre_mix,
                        post_mix,
                        res_mix,
                        residual,
                        group=group,
                        full_positions=positions,
                    )
            return layer.write_global_cache(
                hidden_states,
                positions,
                pre_mix,
                post_mix,
                res_mix,
                residual,
            )
        late_aux: list[torch.Tensor] = []
        if self.token_parallel_step:
            assert self.decoder_replay_layers is not None
            assert isinstance(hidden_states, torch.Tensor)
            states = (
                hidden_states,
                positions,
                local_input_ids,
                pre_mix,
                post_mix,
                res_mix,
                residual,
            )
            if in_piecewise_cudagraph():
                # Which rows gather is the step's choice: one graph break
                # hands the shards to the replay layers.
                hidden_states, pre_mix, *late_aux = (
                    self.decoder_replay_layers.run_in_graph_break(
                        self._replay_token_parallel, *states
                    )
                )
            else:
                hidden_states, pre_mix, *late_aux = self._replay_token_parallel(*states)
        elif self.decoder_replay_layers is not None:
            hidden_states, pre_mix, *late_aux = self.decoder_replay_layers(
                hidden_states,
                positions,
                local_input_ids
                if self.decoder_replay_layers.replay_batch is not None
                else input_ids,
                pre_mix,
                post_mix,
                res_mix,
                residual,
            )
        else:
            hidden_states = self._collapse(
                hidden_states,
                residual,
                post_mix,
                res_mix,
                aux_hidden_by_layer,
                full_num_tokens,
                pre_mix=pre_mix,
                fuse_final_norm=self._can_fuse_final_mhc_norm(),
            )

        aux_hidden_states = [
            aux_hidden_by_layer[layer_id]
            for layer_id in self.aux_hidden_state_layers
            if layer_id in aux_hidden_by_layer
        ] + late_aux

        if not get_pp_group().is_last_rank:
            return IntermediateTensors(
                {
                    "hidden_states": hidden_states,
                    "pre_mix": pre_mix,
                    **(
                        self.pipeline_relay.transfer(
                            positions,
                            self.topk_indices_buffer,
                            self.candidate_block_buffer,
                        )
                        if self.pipeline_relay is not None
                        else {}
                    ),
                }
            )

        # MTP needs full HC states; otherwise collapse and normalize locally
        # before gathering to reduce communication.
        if self._mtp_hidden_buffer is not None:
            if self.use_sequence_parallel:
                hidden_states = sp_all_gather(hidden_states)[:full_num_tokens]
                pre_mix = sp_all_gather(pre_mix)[:full_num_tokens]
            # A microbatch fills its own rows of the step's buffer.
            start = dbo_current_ubatch_token_offset()
            end = start + hidden_states.shape[0]
            self._mtp_hidden_buffer[start:end].copy_(hidden_states.flatten(1))

        # Collapse the hc copies with the pre-mix from the last layer's FFN
        # mixes — the mix the reference applies via
        # ``last_layer.hc_pre(h, pre_mix)`` (v4.1 has no learned hc_head).
        if hidden_states.ndim == 3:
            assert pre_mix is not None
            hidden_states = hc_collapse_triton(hidden_states, pre_mix)
            hidden_states = self.norm(hidden_states)
        if self.use_sequence_parallel and self._mtp_hidden_buffer is None:
            # Without MTP, gather only the collapsed and normalized hidden states.
            hidden_states = sp_all_gather(hidden_states)[:full_num_tokens]
        if len(aux_hidden_states) > 0:
            return hidden_states, aux_hidden_states
        return hidden_states

    def _mega_gate_metadata(
        self, input_ids: torch.Tensor | None
    ) -> MegaGateRoutingMetadata | None:
        if not self.use_mega_gate:
            return None
        assert input_ids is not None
        return prepare_mega_gate_routing_metadata(
            input_ids,
            has_hash_routing=False,
            image_sentinel_base_id=IMAGE_SENTINEL_BASE_ID
            if getattr(self.config, "vision_n_layers", 0) > 0
            else None,
        )

    @staticmethod
    def _layer_uses_expert_pipeline(layer: nn.Module) -> bool:
        ffn = getattr(layer, "ffn", None)
        experts = getattr(ffn, "experts", None)
        routed = getattr(experts, "routed_experts", None)
        moe_kernel = getattr(getattr(routed, "quant_method", None), "moe_kernel", None)
        rdma_pf = getattr(moe_kernel, "prepare_finalize", None)
        return bool(
            rdma_pf is not None
            and getattr(rdma_pf, "supports_expert_pipeline", lambda: False)()
        )

    def _run_layers(
        self,
        layer_ids: range,
        hidden_states: torch.Tensor | MoEOutput,
        positions: torch.Tensor,
        input_ids: torch.Tensor | None,
        pre_mix: torch.Tensor | None,
        post_mix: torch.Tensor | None,
        res_mix: torch.Tensor | None,
        residual: torch.Tensor | None,
        aux_hidden_by_layer: dict[int, torch.Tensor],
        engram_hashes: torch.Tensor | None = None,
        engram_mask: torch.Tensor | None = None,
        deferred_engram_prep: dict[int, list[typing.Any]] | None = None,
        gathered_engram_hashes: torch.Tensor | None = None,
        in_flight_engram_lids: set[int] | None = None,
    ) -> tuple[
        torch.Tensor | MoEOutput, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
    ]:
        # Every layer's post runs inside the next layer's fused pre, so aux
        # hidden states are read back from there instead of recomputed.
        full_num_tokens = positions.shape[0]
        mega_gate_metadata = self._mega_gate_metadata(input_ids)
        pending_precomputed_engram: tuple[torch.Tensor, torch.Tensor | None] | None = (
            None
        )
        for idx in layer_ids:
            if deferred_engram_prep is not None:
                prep_list = deferred_engram_prep.get(idx)
                if prep_list:
                    assert gathered_engram_hashes is not None
                    for engram in prep_list:
                        engram.prepare_embeddings(
                            gathered_engram_hashes[:, engram.layer_hash_index]
                        )
                        if getattr(engram, "_prefetch_stream", None) is not None:
                            if in_flight_engram_lids is None:
                                in_flight_engram_lids = set()
                            engram_lid = getattr(engram, "layer_id", None)
                            in_flight_engram_lids.add(
                                engram_lid if engram_lid is not None else idx + 1
                            )
            if in_flight_engram_lids is not None:
                in_flight_engram_lids.discard(idx)
            if not torch.compiler.is_compiling():
                layer_attn = getattr(self.layers[idx], "attn", None)
                if layer_attn is not None:
                    layer_attn._engram_in_flight = bool(in_flight_engram_lids)
            cur_precomputed_engram = pending_precomputed_engram
            pending_precomputed_engram = None
            next_engram_box: list[tuple[torch.Tensor, torch.Tensor | None]] = []
            armed_sms_reserve = False
            armed_c1_overlap = False
            if (
                engram_hashes is not None
                and not torch.compiler.is_compiling()
                and self._layer_uses_expert_pipeline(self.layers[idx])
            ):
                # 12-1A: When an un-deferred late Engram prefetch (e.g. L14)
                # shares the compute GreenCtx with L00 MoE, reserve its CTAs
                # so static-persistent Humming avoids a 2-wave cliff on L00.
                if (
                    idx == self.start_layer
                    and envs.VLLM_DSV41_ENGRAM_CG_COMPUTE_AUX_STREAM
                ):
                    deferred_engrams = (
                        {e for lst in deferred_engram_prep.values() for e in lst}
                        if deferred_engram_prep
                        else set()
                    )
                    reserve_ctas = 0
                    for late_lid in range(idx + 2, layer_ids.stop):
                        late_engram = getattr(self.layers[late_lid], "engram", None)
                        if (
                            late_engram is not None
                            and late_engram not in deferred_engrams
                            and getattr(late_engram, "_prefetch_stream", None)
                            is not None
                            and hasattr(late_engram, "prefetch_reserved_ctas")
                        ):
                            reserve_ctas = max(
                                reserve_ctas,
                                late_engram.prefetch_reserved_ctas(positions.device),
                            )
                    if reserve_ctas > 0:
                        register_pending_engram_moe_sms_reserve(reserve_ctas)
                        armed_sms_reserve = True

                # 12-1B: Overlap next-layer Engram.wkv (non-persistent cuBLASLt)
                # with this layer's solo C1 (108 CTAs, 80 idle SMs) inside FULL CG.
                if (
                    idx + 1 < layer_ids.stop
                    and envs.VLLM_DSV41_ENGRAM_CG_WKV_OVERLAP
                    and not dbo_enabled()
                    and not in_piecewise_cudagraph()
                ):
                    next_layer = self.layers[idx + 1]
                    next_engram = getattr(next_layer, "engram", None)
                    if (
                        isinstance(next_layer, DeepseekV4DecoderLayer)
                        and next_engram is not None
                        and hasattr(next_engram, "try_precompute_wkv_cublas")
                        and not next_layer.fuse_mhc_all_reduce
                        and not next_layer.use_sequence_parallel
                        and not next_layer.token_parallel_step
                        and not next_layer.token_parallel
                    ):
                        next_hash_ids = engram_hashes[:, next_engram.layer_hash_index]

                        def _precompute_next_engram_wkv(
                            _eng: typing.Any = next_engram,
                            _hids: torch.Tensor = next_hash_ids,
                            _box: list[
                                tuple[torch.Tensor, torch.Tensor | None]
                            ] = next_engram_box,
                        ) -> None:
                            res = _eng.try_precompute_wkv_cublas(
                                _hids, allow_capture=True
                            )
                            if res is not None:
                                _box.append(res)

                        register_pending_post_moe1_overlap(_precompute_next_engram_wkv)
                        armed_c1_overlap = True

            layer_extra_kwargs: dict[str, typing.Any] = (
                {"precomputed_engram": cur_precomputed_engram}
                if cur_precomputed_engram is not None
                else {}
            )
            try:
                hidden_states, residual, post_mix, res_mix, pre_mix, previous_aux = (
                    self.layers[idx](
                        hidden_states,
                        positions,
                        input_ids,
                        pre_mix,
                        post_mix,
                        res_mix,
                        residual,
                        engram_hashes,
                        engram_mask,
                        capture_previous_aux=idx in self.aux_hidden_state_layers,
                        mega_gate_metadata=mega_gate_metadata,
                        **layer_extra_kwargs,
                    )
                )
            finally:
                if armed_sms_reserve:
                    pop_pending_engram_moe_sms_reserve()
                if armed_c1_overlap:
                    pop_pending_post_moe1_overlap()
            if next_engram_box:
                pending_precomputed_engram = next_engram_box.pop()
            if previous_aux is not None:
                # idx is the one-based id of the layer whose post this is.
                if self.use_sequence_parallel or (
                    self.token_parallel_step and idx < self.token_parallel_end
                ):
                    previous_aux = sp_all_gather(previous_aux)[:full_num_tokens]
                aux_hidden_by_layer[idx] = previous_aux
        assert residual is not None and post_mix is not None
        assert res_mix is not None and pre_mix is not None
        return hidden_states, residual, post_mix, res_mix, pre_mix

    def _can_fuse_final_mhc_norm(self) -> bool:
        return (
            envs.VLLM_DSV41_FUSED_FINAL_MHC_NORM
            and get_pp_group().is_last_rank
            and self._mtp_hidden_buffer is None
            and isinstance(self.norm, RMSNorm)
        )

    def _collapse(
        self,
        hidden_states: torch.Tensor | MoEOutput,
        residual: torch.Tensor,
        post_mix: torch.Tensor,
        res_mix: torch.Tensor,
        aux_hidden_by_layer: dict[int, torch.Tensor],
        full_num_tokens: int,
        *,
        pre_mix: torch.Tensor | None = None,
        fuse_final_norm: bool = False,
    ) -> torch.Tensor:
        need_final_aux = self.end_layer in self.aux_hidden_state_layers
        if isinstance(hidden_states, MoEOutput):
            flush_pending_chunk_combine()
            if (
                fuse_final_norm
                and isinstance(self.norm, RMSNorm)
                and (
                    fused := try_pcie_ipc_fused_moe_post_collapse(
                        hidden_states,
                        residual,
                        post_mix,
                        res_mix,
                        pre_mix,
                        self.norm.weight,
                        self.norm.variance_epsilon,
                        write_aux=need_final_aux,
                    )
                )
                is not None
            ):
                _, normed, final_aux = fused
                if need_final_aux:
                    if self.use_sequence_parallel:
                        final_aux = sp_all_gather(final_aux)[:full_num_tokens]
                    aux_hidden_by_layer[self.end_layer] = final_aux
                return normed
            hidden_states = moe_all_reduce(hidden_states)
        # The last layer has no successor to fold its post into.
        elif self.fuse_mhc_all_reduce:
            flush_pending_chunk_combine()
            hidden_states = boundary_all_reduce(hidden_states)
        assert isinstance(hidden_states, torch.Tensor)
        can_fuse_final_norm = (
            fuse_final_norm
            and isinstance(self.norm, RMSNorm)
            and supports_sm120_mhc_post_collapse_norm_final(
                hidden_states,
                residual,
                post_mix,
                res_mix,
                pre_mix,
                self.norm.weight,
            )
        )
        can_fuse_final_post = not can_fuse_final_norm and supports_sm120_mhc_post_cute(
            hidden_states, residual, post_mix, res_mix
        )
        final_x_extras, final_x_ka = claim_or_flush_pending_wave_combine_for_mhc(
            hidden_states,
            allow_fuse=(
                not self.fuse_mhc_all_reduce
                and (can_fuse_final_norm or can_fuse_final_post)
            ),
        )
        if can_fuse_final_norm:
            assert pre_mix is not None
            assert isinstance(self.norm, RMSNorm)
            final_extra_kw: dict[str, tuple[torch.Tensor, ...]] = (
                {"x_extras": final_x_extras} if final_x_extras else {}
            )
            normed, final_aux = mhc_post_collapse_norm_final_cute(
                hidden_states,
                residual,
                post_mix,
                res_mix,
                pre_mix,
                self.norm.weight,
                self.norm.variance_epsilon,
                write_aux=need_final_aux,
                **final_extra_kw,
            )
            del final_x_ka
            if need_final_aux:
                if self.use_sequence_parallel:
                    final_aux = sp_all_gather(final_aux)[:full_num_tokens]
                aux_hidden_by_layer[self.end_layer] = final_aux
            return normed
        if supports_sm120_mhc_post_cute(hidden_states, residual, post_mix, res_mix):
            final_post_kw: dict[str, tuple[torch.Tensor, ...]] = (
                {"x_extras": final_x_extras} if final_x_extras else {}
            )
            hidden_states, final_aux = mhc_post_cute(
                hidden_states,
                residual,
                post_mix,
                res_mix,
                write_aux=need_final_aux,
                **final_post_kw,
            )
            del final_x_ka
            if need_final_aux:
                if self.use_sequence_parallel:
                    final_aux = sp_all_gather(final_aux)[:full_num_tokens]
                aux_hidden_by_layer[self.end_layer] = final_aux
        else:
            hidden_states = mhc_post_tilelang(
                hidden_states, residual, post_mix, res_mix
            )
            if need_final_aux:
                final_aux = hidden_states.mean(dim=1)
                if self.use_sequence_parallel:
                    final_aux = sp_all_gather(final_aux)[:full_num_tokens]
                aux_hidden_by_layer[self.end_layer] = final_aux
        return hidden_states

    def set_token_parallel_step(self, active: bool) -> None:
        """Shard the token-parallel layers' rows this step, or run every row.
        The model state sets it before each step: a graph replay skips
        `forward`, and its breaks read the layers' mode."""
        if self.token_parallel_step == active:
            return
        self.token_parallel_step = active
        for layer in islice(self.layers, self.start_layer, self.token_parallel_end):
            typing.cast(DeepseekV4DecoderLayer, layer).set_token_parallel_step(active)

    def _replay_token_parallel(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        input_ids: torch.Tensor | None,
        pre_mix: torch.Tensor,
        post_mix: torch.Tensor,
        res_mix: torch.Tensor,
        residual: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        """Hand the token-parallel layers' shards to the replay layers: only
        the replay batch's rows gather when its first layer writes every row's
        KV from the shards, else every row gathers."""
        replay = self.decoder_replay_layers
        assert replay is not None
        replay_batch = replay.replay_batch
        if replay_batch is not None and replay_batch.shard_write:
            return self._replay_from_shards(
                hidden_states,
                positions,
                input_ids,
                pre_mix,
                post_mix,
                res_mix,
                residual,
            )
        # Keep lockstep with a peer microbatch taking `_replay_from_shards`,
        # whose `write_kv` hands off its shared-bus KV/latent gather in a slot.
        with dbo_handoff_slot(
            dbo_should_serialize_comm() and not dbo_in_handoff_slot()
        ):
            pass
        num_tokens = positions.shape[0]
        hidden_states, residual, post_mix, res_mix, pre_mix = _per_dtype(
            (hidden_states, residual, post_mix, res_mix, pre_mix),
            lambda t: sp_all_gather(t)[:num_tokens],
        )
        return replay.run_eager(
            hidden_states, positions, input_ids, pre_mix, post_mix, res_mix, residual
        )

    def _replay_from_shards(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        input_ids: torch.Tensor | None,
        pre_mix: torch.Tensor,
        post_mix: torch.Tensor,
        res_mix: torch.Tensor,
        residual: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        """Token parallel: the first replay layer writes every row's KV from this
        rank's shard, and only the replay batch's rows gather."""
        replay = self.decoder_replay_layers
        assert replay is not None and replay.replay_batch is not None
        group = get_token_parallel_group()
        with dbo_handoff_slot(
            dbo_should_serialize_comm() and not dbo_in_handoff_slot()
        ):
            self.layers[self.decoder_replay_start].write_kv(
                hidden_states,
                sp_shard(positions),
                input_ids,
                pre_mix,
                post_mix,
                res_mix,
                residual,
                group,
            )
        replay_batch = replay.replay_batch
        rows = replay_batch.rows
        shard = hidden_states.shape[0]
        rank = group.rank_in_group
        tp_group = get_tp_group()
        pynccl = getattr(tp_group.device_communicator, "pynccl_comm", None)
        assert pynccl is not None

        shard_sizes = replay_batch.shard_row_sizes
        if (
            shard_sizes is not None
            and replay_batch.shard_size == shard
            and len(shard_sizes) == group.world_size
            and list(group.ranks) == list(tp_group.ranks)
            and sum(shard_sizes) == rows.shape[0]
        ):
            start = sum(shard_sizes[:rank])
            end = start + shard_sizes[rank]
            local_owned = rows[start:end] - rank * shard
            total_rows = rows.shape[0]
            sizes_list = list(shard_sizes)

            def gather_owned(t: torch.Tensor) -> torch.Tensor:
                out = t.new_empty((total_rows, *t.shape[1:]))
                pynccl.all_gatherv(out, t, sizes_list)
                return out

            # Rows are strictly ordered by token index, so each rank's owned
            # subset forms a contiguous slice gathered directly without
            # zero-padding or reduce-phase wire traffic.
            hidden, resid, post, res_m, pre = _per_dtype(
                tuple(
                    t.index_select(0, local_owned)
                    for t in (hidden_states, residual, post_mix, res_mix, pre_mix)
                ),
                lambda t: dbo_comm_handoff(gather_owned, t),
            )
        else:
            local = rows - rank * shard
            owned = (local >= 0) & (local < shard)
            local = local.clamp(0, shard - 1)

            def owned_rows(t: torch.Tensor) -> torch.Tensor:
                picked = t.index_select(0, local)
                return torch.where(owned.view(-1, *[1] * (t.dim() - 1)), picked, 0)

            # Every row has one owner, so summing the ranks' rows gathers them
            # exactly. One hand-off per dtype, like the gather of every row.
            hidden, resid, post, res_m, pre = _per_dtype(
                tuple(
                    owned_rows(t)
                    for t in (hidden_states, residual, post_mix, res_mix, pre_mix)
                ),
                lambda t: dbo_comm_handoff(pynccl.all_reduce, t),
            )
        return replay.run_rows(
            [
                hidden,
                positions.index_select(0, rows),
                None if input_ids is None else input_ids.index_select(0, rows),
                pre,
                post,
                res_m,
                resid,
            ],
            positions.shape[0],
        )

    def _run_replay_layers(
        self,
        hidden_states: torch.Tensor | MoEOutput,
        positions: torch.Tensor,
        input_ids: torch.Tensor | None,
        pre_mix: torch.Tensor,
        post_mix: torch.Tensor,
        res_mix: torch.Tensor,
        residual: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        """Layers `decoder_replay_start`.. on the given rows; returns their output,
        the last FFN's pre-mix and the aux hidden states they capture."""
        assert self.decoder_replay_layers is not None
        if (
            input_ids is not None
            and self.parallel_config.prefill_context_parallel_size > 1
            and not self.parallel_config.enable_expert_parallel
            and self.decoder_replay_layers.replay_batch is not None
        ):
            input_ids = get_pcp_group().all_gather(input_ids, dim=0)
        aux_hidden_by_layer: dict[int, torch.Tensor] = {}
        hidden_states, residual, post_mix, res_mix, pre_mix = self._run_layers(
            range(self.decoder_replay_start, self.end_layer),
            hidden_states,
            positions,
            input_ids,
            pre_mix,
            post_mix,
            res_mix,
            residual,
            aux_hidden_by_layer,
        )
        hidden_states = self._collapse(
            hidden_states,
            residual,
            post_mix,
            res_mix,
            aux_hidden_by_layer,
            positions.shape[0],
            pre_mix=pre_mix,
            fuse_final_norm=self._can_fuse_final_mhc_norm(),
        )
        return (
            hidden_states,
            pre_mix,
            *(
                aux_hidden_by_layer[layer_id]
                for layer_id in self.aux_hidden_state_layers
                if layer_id in aux_hidden_by_layer
            ),
        )

    def _init_engram_column_gathers(self, vllm_config: VllmConfig) -> None:
        """All-gather the TP-sharded Engram layers' heads and wkv output with
        the side-by-side Lamport kernel (`columns.py`). Collective over the
        TP group."""
        from .specialized_decode.ampere.columns import (
            all_gather_columns,
            init_column_gathers,
        )

        engrams = [
            layer.engram
            for layer in islice(self.layers, self.start_layer, self.end_layer)
            if getattr(layer, "engram", None) is not None
            and layer.engram.embed_tokens.tp_size > 1
            and layer.engram.embed_tokens.dp_size == 1
            and layer.engram._batch is None
        ]
        if not engrams:
            return
        dtype = vllm_config.model_config.dtype
        assert isinstance(dtype, torch.dtype)
        dtype_bytes = dtype.itemsize
        table = engrams[0].embed_tokens
        init_column_gathers(
            [
                # The staged BF16 rows of a rank's heads, and its wkv columns.
                table.part_n_hash_cols * table.dim * 2,
                engrams[0].wkv.output_size_per_partition * dtype_bytes,
            ]
        )
        for engram in engrams:
            engram.set_column_gather(all_gather_columns)

    def _decoder_replay_supported(self, vllm_config: VllmConfig, cut: int) -> bool:
        """Whether this rank may replay from layer `cut` on; warns when not."""
        spec_config = vllm_config.speculative_config
        draft_config = spec_config.draft_model_config if spec_config else None
        draft_hf_config = getattr(draft_config, "hf_config", None)
        draft_window = getattr(draft_hf_config, "sliding_window", None)
        draft_layer_types = getattr(draft_hf_config, "layer_types", None) or ()
        window = self.config.sliding_window
        if self.start_layer > cut or self.end_layer < self.config.num_hidden_layers:
            reason = (
                "the pipeline stage holding the last KV source layer must also "
                "hold every layer after it"
            )
        elif self.use_sequence_parallel:
            reason = (
                "the replay-layer batch shrinks per rank, which sequence "
                "parallelism cannot follow"
            )
        elif any(i >= cut for i in getattr(self.config, "engram_layer_ids", ())):
            reason = "an Engram layer sits at or after the last KV source layer"
        elif draft_config is not None and (
            draft_window is None
            or draft_window > window
            or any(t != "sliding_attention" for t in draft_layer_types)
        ):
            reason = (
                f"the drafter (sliding window {draft_window}) reads hidden states "
                f"outside the target's {window}-token window"
            )
        else:
            return True
        logger.warning_once("Decoder SWA bounded replay is off: %s.", reason)
        return False

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        stacked_params_mapping = [
            # (param_name, shard_name, shard_id)
            ("gate_up_proj", "w1", 0),
            ("gate_up_proj", "w3", 1),
            ("attn.fused_wqa_wkv", "attn.wq_a", 0),
            ("attn.fused_wqa_wkv", "attn.wkv", 1),
            ("compressor.fused_wkv_wgate", "compressor.wkv", 0),
            ("compressor.fused_wkv_wgate", "compressor.wgate", 1),
        ]
        params_dict = dict(self.named_parameters())
        loaded_params: set[str] = set()

        # Pre-compute expert mapping lookup ONCE (supports per-layer initial_placement).
        expert_lookup = build_deepseek_v4_expert_mapping_lookup(
            self,
            self.layers,
            self.start_layer,
            self.end_layer,
            self.config.n_routed_experts,
        )

        # Block-FP8 shared experts: pad the intermediate up to the TP-uniform
        # block count so the standard loaders below slice it evenly (trailing
        # ranks land on the zero pad). SP / unquantized ones need no padding.
        pad_shared_expert = (
            getattr(self.quant_config, "weight_block_size", None) is not None
            and not self.use_sequence_parallel
        )

        for name, loaded_weight in weights:
            if name.startswith(("vision.", "aligner.", "image_")):
                # Vision weights are loaded by the outer multimodal wrapper.
                logger.warning_once("Skipping non-text weight: %s", name)
                continue
            if self.encoder_only_prefill and is_dsv41_encoder_only_unused_weight(
                name, self.encoder_only_boundary_layer
            ):
                continue
            if ".shared_experts." in name:
                if is_pp_missing_parameter(name, self):
                    continue
                experts = self.layers[extract_layer_index(name)].ffn.experts
                if getattr(experts, "has_fused_shared_experts", False):
                    loaded_params.add(
                        experts.load_shared_expert_weight(name, loaded_weight)
                    )
                    continue
            if pad_shared_expert and ".shared_experts." in name:
                loaded_weight = self._pad_shared_expert_weight(
                    self.quant_config, name, loaded_weight
                )
            for param_name, weight_name, shard_id in stacked_params_mapping:
                # Skip non-stacked layers and experts (experts handled below).
                if ".experts." in name:
                    continue
                if weight_name not in name:
                    continue
                name = name.replace(weight_name, param_name)

                if is_pp_missing_parameter(name, self):
                    break
                if name not in params_dict:
                    head, _, leaf = name.rpartition(".")
                    suffixed = f"{head}.base_layer.{leaf}"
                    if suffixed in params_dict:
                        name = suffixed
                param = params_dict[name]
                weight_loader = param.weight_loader
                weight_loader(param, loaded_weight, shard_id)
                loaded_params.add(name)
                break
            else:
                if ".experts." in name:
                    # E8M0 scales are stored as float8_e8m0fnu in
                    # checkpoints but the MoE param is uint8. copy_()
                    # would do a numeric conversion (e.g. 2^-7 → 0),
                    # destroying the raw exponent bytes.
                    if (
                        "weight_scale" in name
                        and loaded_weight.dtype == torch.float8_e8m0fnu
                    ):
                        loaded_weight = loaded_weight.view(torch.uint8)
                    name_mapped = None
                    for (
                        param_name,
                        weight_name,
                        expert_id,
                        expert_shard_id,
                    ) in expert_lookup(name):
                        if weight_name not in name:
                            continue
                        candidate_name = name.replace(weight_name, param_name)
                        if is_pp_missing_parameter(candidate_name, self):
                            continue
                        name_mapped = candidate_name
                        param = params_dict[candidate_name]
                        # Load into every local replica slot assigned to this
                        # logical expert (e.g. under a custom initial_placement).
                        weight_loader = typing.cast(
                            Callable[..., bool], param.weight_loader
                        )
                        weight_loader(
                            param,
                            loaded_weight,
                            candidate_name,
                            shard_id=expert_shard_id,
                            expert_id=expert_id,
                            return_success=True,
                        )
                    if name_mapped is not None:
                        loaded_params.add(name_mapped)
                    continue
                else:
                    if is_pp_missing_parameter(name, self):
                        continue
                    # Non-LoRA params on a LoRA-wrapped module live at
                    # ``<head>.base_layer.<leaf>``; the checkpoint is plain.
                    if name not in params_dict:
                        head, _, leaf = name.rpartition(".")
                        suffixed = f"{head}.base_layer.{leaf}"
                        if suffixed in params_dict:
                            name = suffixed
                    param = params_dict[name]
                    weight_loader = getattr(
                        param, "weight_loader", default_weight_loader
                    )
                    weight_loader(param, loaded_weight)
                    loaded_params.add(name)
                    # Engram.wkv_row: this rank's input rows of the same wkv.
                    row_name = name.replace(".engram.wkv.", ".engram.wkv_row.")
                    if row_name != name and row_name in params_dict:
                        row_param = params_dict[row_name]
                        row_param.weight_loader(row_param, loaded_weight)
                        loaded_params.add(row_name)
                    continue

        return loaded_params

    @staticmethod
    def _pad_shared_expert_weight(
        quant_config: QuantizationConfig | None,
        name: str,
        loaded_weight: torch.Tensor,
    ) -> torch.Tensor:
        """Zero-pad a block-FP8 shared-expert weight/scale on its intermediate
        axis so the standard TP loaders split it into even, block-aligned shards
        (trailing ranks get the zero pad). gate (w1)/up (w3) [I, H] pad dim 0;
        down (w2 -> down_proj) [H, I] pads dim 1.
        """
        block_size = getattr(quant_config, "weight_block_size", None)
        assert block_size is not None
        # Round the intermediate axis up to a whole number of TP shards. The axis
        # is in elements for weights (step = block) and in blocks for scales.
        step = (
            1 if name.endswith(("weight_scale_inv", "weight_scale")) else block_size[0]
        )
        dim = 1 if ".down_proj." in name else 0
        mult = get_tensor_model_parallel_world_size() * step
        pad = cdiv(loaded_weight.shape[dim], mult) * mult - loaded_weight.shape[dim]
        if pad == 0:
            return loaded_weight
        pad_shape = list(loaded_weight.shape)
        pad_shape[dim] = pad
        return torch.cat([loaded_weight, loaded_weight.new_zeros(pad_shape)], dim=dim)

    def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:
        first_layer = next(iter(islice(self.layers, self.start_layer, self.end_layer)))
        if first_layer.ffn.use_native_mega_moe:
            return make_deepseek_v4_expert_params_mapping(self.config.n_routed_experts)
        # Params for weights, fp8 weight scales, fp8 activation scales
        # (param_name, weight_name, expert_id, shard_id)
        return fused_moe_make_expert_params_mapping(
            self,
            ckpt_gate_proj_name="w1",
            ckpt_down_proj_name="w2",
            ckpt_up_proj_name="w3",
            num_experts=self.config.n_routed_experts,
            num_redundant_experts=first_layer.ffn.n_redundant_experts,
        )

    def process_weights_after_loading(self) -> None:
        """Materialize plain tensor buffers created under meta init so all
        layers sharing them see device tensors."""
        buffers = (
            self.topk_indices_buffer,
            self.candidate_block_buffer,
            self._mtp_hidden_buffer,
        )
        needs_buffers = any(buf is not None and buf.is_meta for buf in buffers)
        needs_engram_batch = (
            self.engram_batch is not None and self.engram_batch.packed_rows.is_meta
        )
        if not needs_buffers and not needs_engram_batch:
            return
        device = next((p.device for p in self.parameters() if p.is_cuda), None)
        if device is None:
            device = next((p.device for p in self.parameters() if not p.is_meta), None)
        if device is None:
            return
        for buffer in buffers:
            if buffer is not None and buffer.is_meta:
                torch.utils.swap_tensors(
                    buffer, torch.empty_like(buffer, device=device)
                )
        if needs_engram_batch and self.engram_batch is not None:
            self.engram_batch.materialize(device)

    def finalize_mhc_broadcast_weights(self) -> None:
        if not get_pp_group().is_first_rank or self.start_layer >= self.end_layer:
            return
        layer = self.layers[self.start_layer]
        if isinstance(layer, DeepseekV4DecoderLayer):
            broadcast = (
                layer.hc_attn_fn.detach()
                .view(-1, layer.hc_mult, layer.hidden_size)
                .sum(dim=1)
            )
            if layer.hc_attn_fn_broadcast is None:
                layer.hc_attn_fn_broadcast = broadcast
            else:
                layer.hc_attn_fn_broadcast.copy_(broadcast)

    def prepack_mhc_weights(self) -> None:
        """Eagerly pre-pack `hc_{attn,ffn}_fn` for SM120 `CoefficientsMmaP2`
        prepack modes before CUDA Graph capture so every batch-size bucket
        hits the prepacked cache without capture-time misses."""
        if not (
            current_platform.is_cuda()
            and current_platform.is_device_capability_family(120)
            and self.start_layer < self.end_layer
        ):
            return
        from .specialized_decode.ampere.mhc.kernels import (
            _mhc_coeff_mode,
            _mhc_coeff_p2_flags,
        )

        is_p2, use_prepack = _mhc_coeff_p2_flags(_mhc_coeff_mode())
        if not (is_p2 and use_prepack):
            return
        from .specialized_decode.ampere.mhc.packing import prepack_mhc_fn

        for layer in islice(self.layers, self.start_layer, self.end_layer):
            if isinstance(layer, DeepseekV4DecoderLayer):
                prepack_mhc_fn(layer.hc_attn_fn)
                prepack_mhc_fn(layer.hc_ffn_fn)

    def _forward_with_boundary_skip(
        self,
        boundary_skip: BoundarySkipBatch,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None,
        lookback_token_ids: torch.Tensor | None,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]] | IntermediateTensors:
        assert self.boundary_cache is not None and self.boundary_layer_idx is not None
        assert get_pp_group().is_first_rank

        full_num_tokens = positions.shape[0]
        boundary_layer = self.boundary_layer_idx

        rep_res_20, rep_pm_19 = self.boundary_cache.load_full(
            boundary_skip.boundary_slots
        )
        n_boundary = boundary_skip.boundary_rows.numel()
        n_full = (
            0
            if (boundary_skip.full_is_dummy or boundary_skip.full_rows is None)
            else boundary_skip.full_rows.numel()
        )
        alloc_full = (
            torch.empty
            if (
                envs.VLLM_DSV41_BOUNDARY_LOAD_FUSED
                and n_boundary + n_full == full_num_tokens
            )
            else torch.zeros
        )
        full_res_20 = alloc_full(
            (full_num_tokens, self.hc_mult, self.config.hidden_size),
            dtype=rep_res_20.dtype,
            device=rep_res_20.device,
        )
        full_pm_19 = alloc_full(
            (full_num_tokens, self.hc_mult),
            dtype=rep_pm_19.dtype,
            device=rep_pm_19.device,
        )
        if boundary_skip.boundary_rows.numel() > 0:
            full_res_20.index_copy_(0, boundary_skip.boundary_rows, rep_res_20)
            full_pm_19.index_copy_(0, boundary_skip.boundary_rows, rep_pm_19)

        if boundary_skip.full_rows is not None or boundary_skip.full_is_dummy:
            dec_input_ids: torch.Tensor | None
            dec_inputs_embeds: torch.Tensor | None
            if boundary_skip.full_is_dummy:
                dec_positions = positions.new_zeros(1)
                if (
                    boundary_skip.encoder_run_graph is not None
                    and not self.use_sequence_parallel
                ):
                    # `_dummy_run()` supplies `inputs_embeds` with `input_ids=None`;
                    # synthesize a zero token id so idle DP ranks replay the
                    # captured encoder CUDA graph in lockstep with active peers.
                    dec_input_ids = positions.new_zeros(1, dtype=torch.int32)
                    dec_inputs_embeds = None
                else:
                    dec_input_ids = (
                        None if input_ids is None else input_ids.new_zeros(1)
                    )
                    dec_inputs_embeds = (
                        None
                        if inputs_embeds is None
                        else inputs_embeds.new_zeros((1, inputs_embeds.shape[-1]))
                    )
                dec_lookback = (
                    None
                    if lookback_token_ids is None
                    else lookback_token_ids.new_full(
                        (1, lookback_token_ids.shape[1]), -1
                    )
                )
            else:
                full_rows = boundary_skip.full_rows
                assert full_rows is not None
                dec_positions = positions.index_select(0, full_rows)
                dec_input_ids = (
                    None if input_ids is None else input_ids.index_select(0, full_rows)
                )
                dec_inputs_embeds = (
                    None
                    if inputs_embeds is None
                    else inputs_embeds.index_select(0, full_rows)
                )
                if lookback_token_ids is not None:
                    assert boundary_skip.full_req_indices is not None
                    dec_lookback = lookback_token_ids.index_select(
                        0, boundary_skip.full_req_indices
                    )
                else:
                    dec_lookback = None

            assert boundary_skip.full_forward_context is not None
            with override_forward_context(boundary_skip.full_forward_context):
                dec_engram_hashes: torch.Tensor | None = None
                dec_engram_mask: torch.Tensor | None = None
                if self.engram_hash is not None and dec_input_ids is not None:
                    if (
                        not boundary_skip.full_is_dummy
                        and boundary_skip.full_swa_query_start_loc is not None
                        and self.engram_hash.ensure_cache()
                    ):
                        image_mask = image_sentinel_mask(dec_input_ids)
                        dec_engram_mask = ~image_mask
                        if dec_lookback is None:
                            raise NotImplementedError(
                                "engram needs `lookback_token_ids` "
                                "from the model runner"
                            )
                        dec_engram_hashes = self.engram_hash(
                            dec_input_ids,
                            dec_positions,
                            boundary_skip.full_swa_query_start_loc,
                            image_mask,
                            dec_lookback,
                            image_sentinel_mask(dec_lookback),
                        )
                    else:
                        dec_engram_hashes, dec_engram_mask = (
                            self.engram_hash.dummy_hashes(dec_input_ids)
                        )

                if (
                    boundary_skip.encoder_run_graph is not None
                    and dec_inputs_embeds is None
                    and dec_input_ids is not None
                    and not self.use_sequence_parallel
                ):
                    enc_inputs: tuple[torch.Tensor, ...] = (
                        (
                            dec_input_ids,
                            dec_positions,
                            dec_engram_hashes,
                            dec_engram_mask,
                        )
                        if dec_engram_hashes is not None and dec_engram_mask is not None
                        else (dec_input_ids, dec_positions)
                    )
                    dec_res_20, dec_pm_19 = boundary_skip.encoder_run_graph(enc_inputs)
                else:
                    if dec_inputs_embeds is not None:
                        dec_hidden = dec_inputs_embeds
                    else:
                        assert dec_input_ids is not None
                        dec_hidden = self.embed_input_ids(dec_input_ids)
                    dec_num_tokens = dec_positions.shape[0]
                    fc = boundary_skip.full_forward_context
                    pad_tokens = (
                        fc.batch_descriptor.num_tokens
                        if fc.cudagraph_runtime_mode != CUDAGraphMode.NONE
                        and fc.batch_descriptor is not None
                        and fc.batch_descriptor.num_tokens > dec_num_tokens
                        else dec_num_tokens
                    )
                    if pad_tokens > dec_num_tokens:
                        dec_hidden = _pad_dim0(dec_hidden, pad_tokens)
                        dec_positions = _pad_dim0(dec_positions, pad_tokens)
                        if dec_input_ids is not None:
                            dec_input_ids = _pad_dim0(dec_input_ids, pad_tokens)
                        if dec_engram_hashes is not None:
                            dec_engram_hashes = _pad_dim0(
                                dec_engram_hashes, pad_tokens, DEAD_ID
                            )
                        if dec_engram_mask is not None:
                            dec_engram_mask = _pad_dim0(
                                dec_engram_mask, pad_tokens, False
                            )
                    if dec_engram_hashes is not None:
                        self._prepare_engram_embeddings(
                            dec_engram_hashes, boundary_layer
                        )
                    eager_ctx = (
                        override_forward_context(
                            replace(
                                fc,
                                cudagraph_runtime_mode=CUDAGraphMode.NONE,
                                is_padding=None
                                if fc.is_padding is None
                                else fc.is_padding[:pad_tokens],
                            )
                        )
                        if fc.cudagraph_runtime_mode != CUDAGraphMode.NONE
                        else nullcontext()
                    )
                    with eager_ctx:
                        if self.use_sequence_parallel:
                            if (
                                envs.VLLM_MOE_SKIP_PADDING
                                and is_forward_context_available()
                            ):
                                active_fc = get_forward_context()
                                active_fc.is_padding = sp_padding_mask(
                                    active_fc.is_padding, dec_hidden
                                )
                            dec_hidden = sp_shard(dec_hidden)
                            dec_input_ids_run = (
                                None
                                if dec_input_ids is None
                                else sp_shard(dec_input_ids)
                            )
                        else:
                            dec_input_ids_run = dec_input_ids

                        dec_x, dec_res, dec_post_mix, dec_res_mix, dec_pre_mix = (
                            self._run_layers(
                                range(self.start_layer, boundary_layer),
                                dec_hidden,
                                dec_positions,
                                dec_input_ids_run,
                                None,
                                None,
                                None,
                                None,
                                {},
                                dec_engram_hashes,
                                dec_engram_mask,
                            )
                        )
                        assert isinstance(dec_x, torch.Tensor)
                        can_fuse_b_post = (
                            not self.fuse_mhc_all_reduce
                            and supports_sm120_mhc_post_cute(
                                dec_x, dec_res, dec_post_mix, dec_res_mix
                            )
                        )
                        b_x_extras, b_x_ka = (
                            claim_or_flush_pending_wave_combine_for_mhc(
                                dec_x, allow_fuse=can_fuse_b_post
                            )
                        )
                        if self.fuse_mhc_all_reduce:
                            dec_x = boundary_all_reduce(dec_x)
                        if supports_sm120_mhc_post_cute(
                            dec_x, dec_res, dec_post_mix, dec_res_mix
                        ):
                            b_extra_kw: dict[str, tuple[torch.Tensor, ...]] = (
                                {"x_extras": b_x_extras} if b_x_extras else {}
                            )
                            dec_res_20, _ = mhc_post_cute(
                                dec_x,
                                dec_res,
                                dec_post_mix,
                                dec_res_mix,
                                **b_extra_kw,
                            )
                            del b_x_ka
                        else:
                            dec_res_20 = mhc_post_tilelang(
                                dec_x, dec_res, dec_post_mix, dec_res_mix
                            )
                        dec_pm_19 = dec_pre_mix
                        if self.use_sequence_parallel:
                            dec_res_20 = sp_all_gather(dec_res_20)[:dec_num_tokens]
                            dec_pm_19 = sp_all_gather(dec_pm_19)[:dec_num_tokens]
                        elif pad_tokens > dec_num_tokens:
                            dec_res_20 = dec_res_20[:dec_num_tokens]
                            dec_pm_19 = dec_pm_19[:dec_num_tokens]

            if not boundary_skip.full_is_dummy:
                assert boundary_skip.full_rows is not None
                full_res_20.index_copy_(
                    0, boundary_skip.full_rows, dec_res_20.to(full_res_20.dtype)
                )
                full_pm_19.index_copy_(
                    0, boundary_skip.full_rows, dec_pm_19.to(full_pm_19.dtype)
                )

        if self.use_sequence_parallel:
            if envs.VLLM_MOE_SKIP_PADDING and is_forward_context_available():
                fc = get_forward_context()
                fc.is_padding = sp_padding_mask(fc.is_padding, full_res_20)
            full_res_20 = sp_shard(full_res_20)
            full_pm_19 = sp_shard(full_pm_19)
            run_input_ids = None if input_ids is None else sp_shard(input_ids)
        else:
            run_input_ids = input_ids

        if boundary_skip.decoder_forward_context is not None:
            dec_fc = boundary_skip.decoder_forward_context
            with override_forward_context(dec_fc):
                if (
                    boundary_skip.decoder_run_graph is not None
                    and not self.use_sequence_parallel
                ):
                    dec_run_input_ids = (
                        positions.new_zeros(full_num_tokens, dtype=torch.int32)
                        if run_input_ids is None
                        else run_input_ids
                    )
                    hidden_states, pre_mix, *aux_hidden_states = (
                        boundary_skip.decoder_run_graph(
                            (full_res_20, positions, dec_run_input_ids, full_pm_19)
                        )
                    )
                else:
                    dec_pad_tokens = (
                        dec_fc.batch_descriptor.num_tokens
                        if dec_fc.cudagraph_runtime_mode != CUDAGraphMode.NONE
                        and dec_fc.batch_descriptor is not None
                        and dec_fc.batch_descriptor.num_tokens > full_num_tokens
                        and not self.use_sequence_parallel
                        else full_num_tokens
                    )
                    if dec_pad_tokens > full_num_tokens:
                        dec_eager_ctx = override_forward_context(
                            replace(
                                dec_fc,
                                cudagraph_runtime_mode=CUDAGraphMode.NONE,
                                is_padding=None
                                if dec_fc.is_padding is None
                                else dec_fc.is_padding[:dec_pad_tokens],
                            )
                        )
                        with dec_eager_ctx:
                            hidden_states, pre_mix, *aux_hidden_states = (
                                self._run_boundary_decoder_subgraph(
                                    _pad_dim0(full_res_20, dec_pad_tokens),
                                    _pad_dim0(positions, dec_pad_tokens),
                                    None
                                    if run_input_ids is None
                                    else _pad_dim0(run_input_ids, dec_pad_tokens),
                                    _pad_dim0(full_pm_19, dec_pad_tokens),
                                )
                            )
                        hidden_states = hidden_states[:full_num_tokens]
                        pre_mix = pre_mix[:full_num_tokens]
                        aux_hidden_states = [
                            t[:full_num_tokens] for t in aux_hidden_states
                        ]
                    else:
                        hidden_states, pre_mix, *aux_hidden_states = (
                            self._run_boundary_decoder_subgraph(
                                full_res_20, positions, run_input_ids, full_pm_19
                            )
                        )
        else:
            hidden_states, pre_mix, *aux_hidden_states = (
                self._run_boundary_decoder_subgraph(
                    full_res_20, positions, run_input_ids, full_pm_19
                )
            )
        if not get_pp_group().is_last_rank:
            if self.use_sequence_parallel:
                hidden_states = sp_all_gather(hidden_states)[:full_num_tokens]
                pre_mix = sp_all_gather(pre_mix)[:full_num_tokens]
            return IntermediateTensors(
                {"hidden_states": hidden_states, "pre_mix": pre_mix}
            )
        if self._mtp_hidden_buffer is not None:
            if self.use_sequence_parallel:
                hidden_states = sp_all_gather(hidden_states)[:full_num_tokens]
                pre_mix = sp_all_gather(pre_mix)[:full_num_tokens]
            start = dbo_current_ubatch_token_offset()
            end = start + hidden_states.shape[0]
            self._mtp_hidden_buffer[start:end].copy_(hidden_states.flatten(1))
        if hidden_states.ndim == 3:
            assert pre_mix is not None
            hidden_states = hc_collapse_triton(hidden_states, pre_mix)
            hidden_states = self.norm(hidden_states)
        if self.use_sequence_parallel and self._mtp_hidden_buffer is None:
            hidden_states = sp_all_gather(hidden_states)[:full_num_tokens]
        if len(aux_hidden_states) > 0:
            return hidden_states, aux_hidden_states
        return hidden_states


def _linear_scale_param_name(vllm_config: VllmConfig, expert_dtype: str) -> str:
    """Parameter name the linear quant method registers for weight scales.

    Native MXFP8 checkpoints ([32, 32] blocks with MXFP4 experts) route linear
    layers through ModelOptLinearMethod, which registers `weight_scale`;
    block-FP8 linear layers register `weight_scale_inv`.
    """
    use_mxfp8 = (
        getattr(vllm_config.quant_config, "weight_block_size", None) == [32, 32]
        and expert_dtype == "fp4"
    )
    return "weight_scale" if use_mxfp8 else "weight_scale_inv"


def _make_deepseek_v4_weights_mapper(
    expert_dtype: str, linear_scale_name: str = "weight_scale_inv"
) -> WeightsMapper:
    if expert_dtype == "fp4":
        # MXFP4 experts use Mxfp4MoEMethod, which registers scales as
        # ``w{1,2,3}_weight_scale`` (no _inv suffix). Linear scales use the
        # parameter name registered by their quantization method.
        scale_regex = {
            # ``.base_layer.``-namespace variant (LoRA-wrapped experts).
            re.compile(
                r"(\.experts\.\d+\.w[123]\.base_layer)\.scale$"
            ): r"\1.weight_scale",
            re.compile(r"(\.experts\.\d+\.w[123])\.scale$"): r"\1.weight_scale",
            # The ``embed.weight`` -> ``embed_tokens.weight`` suffix rule
            # renames the engram fp8 table but not its scale; route the
            # scale explicitly to the same module.
            re.compile(r"(engram\.embed)\.scale$"): r"\1_tokens.weight_scale_inv",
            re.compile(r"\.scale$"): f".{linear_scale_name}",
        }
    else:
        # FP8 experts use Fp8MoEMethod (block_quant=True), which registers
        # scales as ``w{13,2}_weight_scale_inv``. Map all ``.scale`` keys
        # there.
        scale_regex = {
            # ``.base_layer.``-namespace variant of the above.
            re.compile(
                r"(\.experts\.\d+\.w[123]\.base_layer)\.scale$"
            ): r"\1.weight_scale_inv",
            # Same engram reroute as the fp4 branch above.
            re.compile(r"(engram\.embed)\.scale$"): r"\1_tokens.weight_scale_inv",
            re.compile(r"\.scale$"): f".{linear_scale_name}",
        }
    return WeightsMapper(
        orig_to_new_prefix={
            "layers.": "model.layers.",
            "embed.": "model.embed.",
            "norm.": "model.norm.",
            "mtp.": "model.mtp.",
        },
        orig_to_new_regex=scale_regex,
        orig_to_new_suffix={
            "head.weight": "lm_head.weight",
            "embed.weight": "embed_tokens.weight",
            ".ffn.gate.bias": ".ffn.gate.e_score_correction_bias",
        },
        orig_to_new_substr={
            ".shared_experts.w2": ".shared_experts.down_proj",
            "mtp.": None,
            # The v4.1 checkpoint declares the VL arch even for text-only
            # use; the text backbone drops the vision-tower weights.
            "vision.": None,
            "aligner.": None,
            "image_": None,
        },
    )


class DeepseekV41LLMForCausalLM(
    nn.Module,
    SupportsLayerSlicing,
    SupportsPP,
    SupportsEagle3,
    SupportsLoRA,
    DeepseekV4MixtureOfExperts,
):
    model_cls = DeepseekV4Model

    # Default mapper assumes the original FP4-expert checkpoint layout.
    # Overridden per-instance in __init__ when expert_dtype != "fp4".
    hf_to_vllm_mapper = _make_deepseek_v4_weights_mapper("fp4")

    packed_modules_mapping = {
        "gate_up_proj": ["w1", "w3"],
        "fused_wqa_wkv": ["wq_a", "wkv"],
        "fused_wkv_wgate": ["wkv", "wgate"],
    }

    # The MTP draft head is not LoRA-adapted.
    lora_skip_prefixes = ["mtp."]

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()

        config = vllm_config.model_config.hf_config
        self.config = config
        cache_only_prefill = vllm_config.is_dsv41_cache_only_prefill
        # decode_backend=latency_specialized: a decode executor over self.model, built
        # by the model state once the weights are loaded.
        self.specialized_decode_config = (
            None if cache_only_prefill else specialized_decode_config(vllm_config)
        )
        self.specialized_decode: SpecializedDecode | None = None
        # SM80 and SM90 record the metadata builds of FULL decode steps.
        self.records_decode_metadata = (
            False if cache_only_prefill else records_decode_metadata(vllm_config)
        )
        expert_dtype = getattr(config, "expert_dtype", "fp4")
        self.hf_to_vllm_mapper = _make_deepseek_v4_weights_mapper(
            expert_dtype, _linear_scale_param_name(vllm_config, expert_dtype)
        )

        self.model = self.model_cls(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        if get_pp_group().is_last_rank and not cache_only_prefill:
            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                quant_config=vllm_config.quant_config,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
        else:
            self.lm_head = PPMissingLayer()
        if self.model.column_gathers and isinstance(self.lm_head, ParallelLMHead):
            # The vocabulary shards go through the Lamport gather; the DSpark
            # draft model's head (same shape) shares it.
            from .specialized_decode.ampere.columns import (
                AmpereLogitsProcessor,
                init_column_gathers,
            )

            head_dtype = vllm_config.model_config.head_dtype
            init_column_gathers(
                [self.lm_head.num_embeddings_per_partition * head_dtype.itemsize]
            )
            self.logits_processor = AmpereLogitsProcessor(config.vocab_size)
        else:
            self.logits_processor = LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = (  # type: ignore[method-assign]
            self.model.make_empty_intermediate_tensors
        )

        self.set_moe_parameters()

    def set_moe_parameters(self) -> None:
        self.num_expert_groups = getattr(self.config, "n_group", 1)
        self.num_moe_layers = self.config.num_hidden_layers
        self.moe_layers: list[nn.Module] = []
        self.moe_mlp_layers: list[DeepseekV4MoE] = []
        example_moe: DeepseekV4MoE | None = None
        for layer in self.model.layers:
            if isinstance(layer, PPMissingLayer):
                continue
            if not isinstance(layer, DeepseekV4DecoderLayer):
                continue
            if isinstance(layer.ffn, DeepseekV4MoE):
                example_moe = layer.ffn
                self.moe_mlp_layers.append(layer.ffn)
                self.moe_layers.append(layer.ffn.experts)

        self.num_moe_layers = len(self.moe_layers)
        self.extract_moe_parameters(example_moe)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor | None:
        logits = self.logits_processor(self.lm_head, hidden_states)
        return logits

    def compute_logits_local(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        return self.logits_processor(self.lm_head, hidden_states, skip_gather=True)

    def build_specialized_decode(self) -> "SpecializedDecode":
        from .specialized_decode.logits.logits import SpecializedDecodeLogitsProcessor
        from .specialized_decode.runtime.decode import SpecializedDecode

        assert self.specialized_decode_config is not None
        self.specialized_decode = SpecializedDecode.for_target(
            self.model, self.specialized_decode_config, self.lm_head
        )
        self.logits_processor = SpecializedDecodeLogitsProcessor(
            self.config.vocab_size, self.specialized_decode.all_gather
        )
        return self.specialized_decode

    def get_model_state_cls(self):
        if self.specialized_decode_config is not None:
            from .specialized_decode.runtime.model_state import (
                DeepseekV41SpecializedDecodeModelState,
            )

            return DeepseekV41SpecializedDecodeModelState
        if self.records_decode_metadata:
            from .specialized_decode.runtime.model_state import (
                DeepseekV41MetadataGraphModelState,
            )

            return DeepseekV41MetadataGraphModelState
        from .model_state import DeepseekV41ModelState

        return DeepseekV41ModelState

    @property
    def token_lookback_depth(self) -> int:
        """Tokens before a chunk start the engram hash needs; the model runner
        passes them as `lookback_token_ids`."""
        engram_hash = self.model.engram_hash
        return engram_hash.lookback_depth if engram_hash is not None else 0

    @property
    def decoder_replay_layers(self) -> DecoderReplayLayers | None:
        return self.model.decoder_replay_layers

    @property
    def token_parallel_prefixes(self) -> set[str]:
        return self.model.token_parallel_prefixes

    def set_token_parallel_step(self, active: bool) -> None:
        self.model.set_token_parallel_step(active)

    @property
    def boundary_cache(self) -> DeepseekV4BoundaryCache | None:
        return self.model.boundary_cache

    @property
    def encoder_prefix_metadata_prefixes(self) -> set[str]:
        return self.model.encoder_prefix_metadata_prefixes

    @property
    def decoder_boundary_metadata_prefixes(self) -> set[str]:
        return self.model.decoder_boundary_metadata_prefixes

    @property
    def use_sequence_parallel(self) -> bool:
        return self.model.use_sequence_parallel

    @property
    def engram_hash(self) -> NgramHashState | None:
        return self.model.engram_hash

    def set_boundary_skip_batch(
        self, batch: BoundarySkipBatch | None, ubatch_idx: int = 0
    ) -> None:
        self.model.set_boundary_skip_batch(batch, ubatch_idx)

    def _run_boundary_encoder_subgraph(
        self,
        dec_input_ids: torch.Tensor,
        dec_positions: torch.Tensor,
        dec_engram_hashes: torch.Tensor | None = None,
        dec_engram_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.model._run_boundary_encoder_subgraph(
            dec_input_ids, dec_positions, dec_engram_hashes, dec_engram_mask
        )

    def _run_boundary_decoder_subgraph(
        self,
        full_res_20: torch.Tensor,
        positions: torch.Tensor,
        input_ids: torch.Tensor | None,
        full_pm_19: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        return self.model._run_boundary_decoder_subgraph(
            full_res_20, positions, input_ids, full_pm_19
        )

    supports_layer_slicing: typing.ClassVar[typing.Literal[True]] = True

    def get_safe_layer_cuts(self) -> tuple[int, ...]:
        return resolve_safe_layer_cuts(self.config)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        lookback_token_ids: torch.Tensor | None = None,
        layer_slice: tuple[int, int] | None = None,
        layer_slice_state: dict[str, typing.Any] | None = None,
    ) -> torch.Tensor | IntermediateTensors | dict[str, typing.Any]:
        if layer_slice is not None:
            return self.model(
                input_ids,
                positions,
                intermediate_tensors,
                inputs_embeds,
                lookback_token_ids=lookback_token_ids,
                decode_step=None,
                layer_slice=layer_slice,
                layer_slice_state=layer_slice_state,
            )
        decode = self.specialized_decode
        step = None if decode is None else decode.plan(positions, intermediate_tensors)
        hidden_states = self.model(
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds,
            lookback_token_ids=lookback_token_ids,
            decode_step=step,
        )
        return hidden_states

    def get_mtp_target_hidden_states(self) -> torch.Tensor | None:
        """Pre-collapse residual stream buffer (max_num_batched_tokens,
        hc_mult * hidden_size) for the MTP draft model. Populated by
        forward(); valid after each target step."""
        return getattr(self.model, "_mtp_hidden_buffer", None)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)

    def is_unused_checkpoint_weight(self, name: str) -> bool:
        if name.startswith(("mtp.", "vision.", "aligner.", "image_")):
            return True
        if self.model.exact_yoco_prefill:
            stripped = name.removeprefix("language_model.").removeprefix("model.")
            if stripped.startswith(("lm_head.", "head.")):
                return True
        return bool(
            self.model.encoder_only_prefill
            and is_dsv41_encoder_only_unused_weight(
                name, self.model.encoder_only_boundary_layer
            )
        )

    def process_weights_after_loading(self) -> None:
        from vllm.model_executor.model_loader.weight_snapshot import (
            is_restoring_weight_snapshot,
        )

        self.model.finalize_mhc_broadcast_weights()
        self.model.prepack_mhc_weights()
        if is_weights_pre_processed():
            return
        config = self.model.vllm_config
        if config.engram_config and config.engram_config.use_thp:
            # Loading weights refills the file cache; release it before
            # MADV_COLLAPSE. On a weight-snapshot hit, the checkpoint shards
            # were never read and _allocate_huge_page_storage already collapsed
            # the tables before pinning, so skip retrying MADV_COLLAPSE.
            restoring_snapshot = is_restoring_weight_snapshot()
            if not restoring_snapshot:
                model_config = config.model_config
                drop_checkpoint_cache(
                    model_config.model_weights or model_config.model,
                    revision=model_config.revision,
                    cache_dir=config.load_config.download_dir,
                    keep_weights=is_dspark_checkpoint_weight
                    if shared_dspark_checkpoint(config)
                    else None,
                )
            for layer in islice(
                self.model.layers, self.model.start_layer, self.model.end_layer
            ):
                if layer.engram is not None:
                    layer.engram.embed_tokens.collapse_huge_pages(
                        retry=not restoring_snapshot
                    )

    def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:
        return self.model.get_expert_mapping()
