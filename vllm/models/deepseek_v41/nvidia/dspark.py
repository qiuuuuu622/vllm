# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DSpark draft model for DeepSeek-V4.1 (semi-autoregressive speculative decoding).

See: qwen3_dspark.py for base architecture. This one is specialized to the
DSV4.1 DSpark, which reuses the target model's architecture similarly to MTP.
Its weights ship in the target checkpoint under the `mtp.{0,1,2}.*` prefix.

To implement non-causal attention, we leverage the sparse attention implementation to
include the future query tokens in the top-k indices for each query token.
"""

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, cast

import regex as re
import torch
import torch.nn as nn

import vllm.envs as envs
from vllm.config import VllmConfig, get_current_vllm_config
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.model_executor.kernels.mhc.tilelang import (
    mhc_post_tilelang,
)
from vllm.model_executor.kernels.mhc.triton import hc_collapse_triton
from vllm.model_executor.layers.fused_moe import (
    fused_moe_make_expert_params_mapping,
)
from vllm.model_executor.layers.fused_moe.moe_output import MoEOutput
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    UnquantizedEmbeddingMethod,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import (
    default_weight_loader,
    drop_checkpoint_cache,
)
from vllm.model_executor.models.qwen3_dspark import (
    DSparkConfidenceHead,
    DSparkMarkovHead,
)
from vllm.model_executor.models.utils import extract_layer_index, maybe_prefix
from vllm.model_executor.utils import is_weights_pre_processed
from vllm.models.common.ops.sequence_parallel import (
    sp_all_gather,
    sp_padding_mask,
    sp_shard,
)
from vllm.models.deepseek_v4.common.eplb_util import collect_moe_layers
from vllm.models.deepseek_v4.common.spec_decode import (
    context_wkv_quant_config,
    duplicate_context_wkv_weights,
)
from vllm.models.deepseek_v4.nvidia.dspark import dspark_context_kv_modules
from vllm.models.deepseek_v41.common.ops.fused_compress_quant_cache import (
    rope_quant_insert,
)
from vllm.platforms import current_platform
from vllm.v1.worker.gpu.spec_decode.dspark.l2_persist import (
    get_markov_l2_persist_weight,
    prepare_markov_l2_persist,
)

from ..common.mm_preprocess import IMAGE_SENTINEL_BASE_ID
from .dspark_checkpoint import is_dspark_checkpoint_weight, shared_dspark_checkpoint
from .model import (
    DeepseekV4DecoderLayer,
    DeepseekV4MixtureOfExperts,
    DeepseekV4Model,
    DeepseekV4MoE,
    DeepseekV41LLMForCausalLM,
    _linear_scale_param_name,
    _use_mega_gate,
    _use_sequence_parallel,
    defer_moe_finalize,
    defer_wave_add_to_next_mhc,
    make_deepseek_v4_expert_params_mapping,
    maybe_init_gemm_rs,
    prepare_mega_gate_routing_metadata,
)
from .ops.fused_markov import (
    FusedMarkovSampler,
    markov_bias_from_fp8,
    markov_w2_quant_mode,
    quantize_markov_w2_fp8,
)
from .ops.mhc import (
    ampere_all_reduce_ready,
    boundary_all_reduce,
    claim_or_flush_pending_wave_combine_for_mhc,
    hc_expand,
    mhc_all_reduce_ready,
    mhc_post_collapse_norm_final_cute,
    mhc_post_cute,
    moe_all_reduce,
    supports_ampere_mhc_overlap,
    supports_sm120_mhc_post_collapse_norm_final,
    supports_sm120_mhc_post_cute,
    try_pcie_ipc_fused_moe_post_collapse,
)
from .specialized_decode import decode_backend, register_draft
from .specialized_decode.ampere import is_ampere
from .specialized_decode.hopper import is_hopper

if TYPE_CHECKING:
    from .specialized_decode.runtime.decode import DecodeStep, SpecializedDecode
    from .specialized_decode.runtime.draft import DraftDecode
    from .specialized_decode.sampling.sharded_markov import ShardedMarkovSampling

logger = init_logger(__name__)

# MoE expert scale suffix differs by expert dtype (mirrors deepseek_v4 loaders):
# fp4 experts register ``.weight_scale``; block-fp8 experts ``.weight_scale_inv``.
_EXPERT_SCALE_RE = re.compile(r"\.experts\.\d+\.w[123]\.scale$")


# Below this many tokens a context-K/V-only drafter projects every row itself:
# the whole-row GEMMs cost less than the gather, and the per-rank shards would
# take the small-row kernels.
_SPLIT_CONTEXT_ROWS_MIN_TOKENS = 2048


class DSparkDeepseekV4Model(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        assert vllm_config.speculative_config is not None
        config = vllm_config.speculative_config.draft_model_config.hf_config
        self.config = config
        self.hidden_size = config.hidden_size
        self.hc_mult = config.hc_mult
        self.hc_eps = config.hc_eps
        self.rms_norm_eps = config.rms_norm_eps
        self.num_hidden_layers = config.num_hidden_layers
        self.target_layer_ids = tuple(config.dspark_target_layer_ids)
        self.use_mega_gate = _use_mega_gate(vllm_config)
        self.use_sequence_parallel = _use_sequence_parallel(vllm_config)

        self.num_dspark_layers = (
            getattr(config, "n_mtp_layers", None)
            or getattr(config, "num_nextn_predict_layers", None)
            or 3
        )

        # Shared with the target (aliased by the speculator's loading utility).
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            disable_tp=envs.VLLM_REPLICATE_EMBED,
            prefix=maybe_prefix(prefix, "embed_tokens"),
        )

        # A drafter that only stores its context K/V (a prefill instance) splits
        # the rows across the TP ranks: each rank projects its rows with the
        # whole main_proj and context_wkv_proj, and the normalized K/V rows
        # gather, a third of the bytes of main_proj's output.
        self.split_context_rows = (
            vllm_config.speculative_config.prefill_context_kv_only
            and get_tensor_model_parallel_world_size() > 1
            and not self.use_sequence_parallel
        )
        # Each rank projects its slice of the output and the slices are
        # gathered; under sequence parallelism the ranks hold different rows.
        self.main_proj = ColumnParallelLinear(
            config.hidden_size * len(self.target_layer_ids),
            config.hidden_size,
            bias=False,
            gather_output=True,
            return_bias=False,
            quant_config=vllm_config.quant_config,
            prefix=maybe_prefix(prefix, "main_proj"),
            disable_tp=self.use_sequence_parallel or self.split_context_rows,
        )
        self.main_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        self.topk_indices_buffer = torch.empty(
            vllm_config.scheduler_config.max_num_batched_tokens,
            config.index_topk,
            dtype=torch.int32,
        )

        current_vllm_config = get_current_vllm_config()
        # The target model already holds the GEMM-RS workspace (same hidden
        # size, same TP group); this only re-checks and binds the draft layers.
        run_gemm_rs = maybe_init_gemm_rs(
            current_vllm_config, self.use_sequence_parallel
        )
        # SM80 and SM90 compute the draft layers' mHC coefficients on a side
        # stream too, as the target's.
        mhc_stream = (
            torch.cuda.Stream()
            if supports_ampere_mhc_overlap(current_vllm_config)
            else None
        )
        # The draft layers' boundaries take the TP all-reduce with the
        # target's kernel: SM80's two-shot one, and SM90's fused one up to its
        # rows. Their MoE (top-3) finalizes itself there: those kernels' fused
        # top-k finalize is built for the target's top-6.
        self.fuse_mhc_all_reduce = (
            mhc_stream is not None
            and not self.use_sequence_parallel
            and (ampere_all_reduce_ready() or mhc_all_reduce_ready())
        )
        self.layers = nn.ModuleList(
            [
                DeepseekV4DecoderLayer(
                    current_vllm_config,
                    prefix=maybe_prefix(prefix, f"layers.{self.num_hidden_layers + i}"),
                    topk_indices_buffer=self.topk_indices_buffer,
                    run_gemm_rs=run_gemm_rs,
                    mhc_stream=mhc_stream,
                    fuse_mhc_all_reduce=self.fuse_mhc_all_reduce,
                )
                for i in range(self.num_dspark_layers)
            ]
        )
        # On SM12x the layers leave their MoE finalize open, as in the target
        # model; elsewhere the draft's layers finalize their own.
        if vllm_config.lora_config is None:
            defer_moe_finalize(
                cast(list[DeepseekV4DecoderLayer], list(self.layers)),
                None,
                fuse_mhc_all_reduce=False,
            )
            if (
                vllm_config.parallel_config.tensor_parallel_size == 1
                and not self.use_sequence_parallel
                and not self.fuse_mhc_all_reduce
            ):
                defer_wave_add_to_next_mhc(
                    cast(list[DeepseekV4DecoderLayer], list(self.layers))
                )
        self.context_wkv_proj = MergedColumnParallelLinear(
            config.hidden_size,
            [config.head_dim] * self.num_dspark_layers,
            bias=False,
            return_bias=False,
            quant_config=context_wkv_quant_config(
                vllm_config.quant_config,
                maybe_prefix(prefix, f"layers.{self.num_hidden_layers}.attn.wkv"),
            ),
            prefix=maybe_prefix(prefix, "context_wkv_proj"),
            disable_tp=True,
        )

        # Heads: final norm, and the Markov + confidence heads.
        # Loaded from the "final" MTP layer weights (mtp.*) in the target
        # checkpoint. v4.1 has no learned hc_head: the hc copies are
        # collapsed with a pre-mix derived from the last layer's hc_ffn
        # projection at the end of forward().
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        draft_vocab_size = (
            getattr(config, "draft_vocab_size", None) or config.vocab_size
        )
        self.markov_head = DSparkMarkovHead(
            config.vocab_size,
            draft_vocab_size,
            config.dspark_markov_rank,
            prefix=maybe_prefix(prefix, "markov_head"),
        )
        self.confidence_head: DSparkConfidenceHead | None = None
        if getattr(config, "enable_confidence_head", True):
            self.confidence_head = DSparkConfidenceHead(
                config.hidden_size + config.dspark_markov_rank,
                prefix=maybe_prefix(prefix, "confidence_head"),
            )
        spec_config = vllm_config.speculative_config
        self._use_confidence_head = bool(
            spec_config is not None
            and getattr(spec_config, "enable_adaptive_verification", False)
            and self.confidence_head is not None
        )
        # D28-B: Static contract — when enabled and confidence_head is unused
        # (no consumer needs pre-norm head_hidden), forward() emits post-norm
        # hidden states via single-kernel mhc_post + hc_collapse + RMSNorm and
        # compute_logits skips redundant self.model.norm().
        self.fuse_final_mhc_norm = bool(
            envs.VLLM_DSV41_FUSED_FINAL_MHC_NORM
            and not self._use_confidence_head
            and decode_backend(vllm_config) != "latency_specialized"
            and current_platform.is_cuda()
            and current_platform.is_device_capability_family(120)
            and self.hc_mult == 4
            and config.hidden_size % 512 == 0
            and self.norm.weight.dtype == torch.bfloat16
        )
        if (
            envs.VLLM_DSV41_FUSED_AR_POST_COLLAPSE
            and vllm_config.lora_config is None
            and self.fuse_final_mhc_norm
            and not self.use_sequence_parallel
            and len(self.layers) > 0
        ):
            last_layer = cast(DeepseekV4DecoderLayer, self.layers[-1])
            if (
                last_layer.ffn is not None
                and not last_layer.token_parallel
                and last_layer.ffn.finalize_in_layer
            ):
                last_layer.ffn.finalize_in_layer = False

    def process_weights_after_loading(self) -> None:
        """Materialize plain tensor buffers created under meta init so all
        draft layers sharing `topk_indices_buffer` see the device tensor."""
        buffer = self.topk_indices_buffer
        if not buffer.is_meta:
            return
        device = next((p.device for p in self.parameters() if p.is_cuda), None)
        if device is None:
            device = next((p.device for p in self.parameters() if not p.is_meta), None)
        if device is None:
            return
        torch.utils.swap_tensors(buffer, torch.empty_like(buffer, device=device))

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed_tokens(input_ids)
        # The target's embedding leaves the shards' sum to its caller on SM80
        # and under token parallelism.
        if not self.embed_tokens.reduce_results:
            x = boundary_all_reduce(x)
        return x

    def combine_hidden_states(self, aux_hidden_states: torch.Tensor) -> torch.Tensor:
        """main_x = main_norm(main_proj(concat of target aux hidden states)).

        `aux_hidden_states` is [T, hidden_size * len(target_layer_ids)].
        """
        return self.main_norm(self.main_proj(aux_hidden_states))

    @torch.inference_mode()
    def precompute_and_store_context_kv(
        self,
        main_x: torch.Tensor,
        context_positions: torch.Tensor,
        context_slot_mappings: list[torch.Tensor | None] | None = None,
    ) -> None:
        """Insert the sliding-window context KV for every draft layer.

        Mirrors the reference DSparkAttention: each layer derives its context KV
        from the SAME projected target hidden `main_x`, via that layer's own
        `wkv` + `kv_norm` + RoPE + quant, then writes it at the
        layer's context slots.

        `context_slot_mappings` is a per-layer list (each entry is the context
        slot mapping for that layer's kv-cache group, since the hybrid manager may
        place draft layers in different groups). `None` (or a `None` entry)
        runs the projection to reserve workspace but writes nothing (profiling).
        """
        self._insert_context_kv(
            self._context_kv(main_x), context_positions, context_slot_mappings
        )

    @torch.inference_mode()
    def store_context_kv(
        self,
        aux_hidden_states: torch.Tensor,
        context_positions: torch.Tensor,
        context_slot_mappings: list[torch.Tensor | None] | None = None,
    ) -> None:
        """`precompute_and_store_context_kv` of the target's aux hidden states,
        on this rank's rows when `split_context_rows` and the step is large."""
        if (
            not self.split_context_rows
            or aux_hidden_states.shape[0] < _SPLIT_CONTEXT_ROWS_MIN_TOKENS
        ):
            self.precompute_and_store_context_kv(
                self.combine_hidden_states(aux_hidden_states),
                context_positions,
                context_slot_mappings,
            )
            return
        num_tokens = aux_hidden_states.shape[0]
        rows = self._context_kv(self.combine_hidden_states(sp_shard(aux_hidden_states)))
        all_kv = sp_all_gather(torch.cat(rows, dim=1))[:num_tokens]
        # One copy turns the gathered [T, layers * D] rows into each layer's
        # contiguous [T, D], as the cache insert takes them.
        all_kv = all_kv.view(num_tokens, len(rows), -1).transpose(0, 1).contiguous()
        self._insert_context_kv(
            all_kv.unbind(0), context_positions, context_slot_mappings
        )

    def _context_kv(self, main_x: torch.Tensor) -> list[torch.Tensor]:
        """Each draft layer's normalized context KV `[T, head_dim]`."""
        all_kv = self.context_wkv_proj(main_x).view(
            main_x.shape[0], self.num_dspark_layers, self.config.head_dim
        )
        return [
            layer.attn.kv_norm(kv)
            for layer, kv in zip(self.layers, all_kv.unbind(1), strict=True)
        ]

    def _insert_context_kv(
        self,
        layer_kv: Sequence[torch.Tensor],
        context_positions: torch.Tensor,
        context_slot_mappings: list[torch.Tensor | None] | None,
    ) -> None:
        if context_slot_mappings is None:
            return
        for layer, kv, slot_mapping in zip(
            self.layers, layer_kv, context_slot_mappings, strict=True
        ):
            if slot_mapping is not None:
                _insert_context_kv(layer.attn, kv, context_positions, slot_mapping)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        decode_step: "DecodeStep | None" = None,
    ) -> torch.Tensor:
        if inputs_embeds is None:
            inputs_embeds = self.embed_input_ids(input_ids)
        full_num_tokens = positions.shape[0]
        if self.use_sequence_parallel:
            if envs.VLLM_MOE_SKIP_PADDING and is_forward_context_available():
                forward_context = get_forward_context()
                forward_context.is_padding = sp_padding_mask(
                    forward_context.is_padding, inputs_embeds
                )
            inputs_embeds = sp_shard(inputs_embeds)
            input_ids = sp_shard(input_ids)
        mega_gate_metadata = None
        if self.use_mega_gate:
            mega_gate_metadata = prepare_mega_gate_routing_metadata(
                input_ids,
                has_hash_routing=False,
                image_sentinel_base_id=IMAGE_SENTINEL_BASE_ID
                if getattr(self.config, "vision_n_layers", 0) > 0
                else None,
            )
        # Expand to hc_mult copies for hyper-connections ([T, H] -> [T, hc, H]).
        hidden_states = hc_expand(inputs_embeds, self.hc_mult)
        if decode_step is not None:
            hidden_states = decode_step.run(hidden_states, positions, input_ids)
            assert isinstance(hidden_states, torch.Tensor)
            return hidden_states

        residual = post_mix = res_mix = pre_mix = None
        for layer in self.layers:
            hidden_states, residual, post_mix, res_mix, pre_mix, _ = layer(
                hidden_states,
                positions,
                input_ids,
                pre_mix,
                post_mix,
                res_mix,
                residual,
                mega_gate_metadata=mega_gate_metadata,
            )
        assert (
            residual is not None
            and post_mix is not None
            and res_mix is not None
            and pre_mix is not None
        )
        if isinstance(hidden_states, MoEOutput):
            claim_or_flush_pending_wave_combine_for_mhc(residual, allow_fuse=False)
            if (
                self.fuse_final_mhc_norm
                and (
                    fused := try_pcie_ipc_fused_moe_post_collapse(
                        hidden_states,
                        residual,
                        post_mix,
                        res_mix,
                        pre_mix,
                        self.norm.weight,
                        self.norm.variance_epsilon,
                        write_aux=False,
                    )
                )
                is not None
            ):
                _, hidden_states, _ = fused
                if self.use_sequence_parallel:
                    hidden_states = sp_all_gather(hidden_states)[:full_num_tokens]
                return hidden_states
            hidden_states = moe_all_reduce(hidden_states)
        elif self.fuse_mhc_all_reduce:
            claim_or_flush_pending_wave_combine_for_mhc(hidden_states, allow_fuse=False)
            hidden_states = boundary_all_reduce(hidden_states)
        assert isinstance(hidden_states, torch.Tensor)
        can_fuse_draft_final_norm = (
            self.fuse_final_mhc_norm
            and supports_sm120_mhc_post_collapse_norm_final(
                hidden_states,
                residual,
                post_mix,
                res_mix,
                pre_mix,
                self.norm.weight,
            )
        )
        can_fuse_draft_post_cute = (
            not can_fuse_draft_final_norm
            and supports_sm120_mhc_post_cute(
                hidden_states, residual, post_mix, res_mix
            )
        )
        draft_x_extras, draft_x_ka = claim_or_flush_pending_wave_combine_for_mhc(
            hidden_states,
            allow_fuse=(
                not self.fuse_mhc_all_reduce
                and (can_fuse_draft_final_norm or can_fuse_draft_post_cute)
            ),
        )
        if self.fuse_final_mhc_norm:
            if can_fuse_draft_final_norm:
                draft_extra_kw: dict[str, tuple[torch.Tensor, ...]] = (
                    {"x_extras": draft_x_extras} if draft_x_extras else {}
                )
                hidden_states, _ = mhc_post_collapse_norm_final_cute(
                    hidden_states,
                    residual,
                    post_mix,
                    res_mix,
                    pre_mix,
                    self.norm.weight,
                    self.norm.variance_epsilon,
                    write_aux=False,
                    **draft_extra_kw,
                )
                del draft_x_ka
            else:
                if supports_sm120_mhc_post_cute(
                    hidden_states, residual, post_mix, res_mix
                ):
                    draft_post_kw: dict[str, tuple[torch.Tensor, ...]] = (
                        {"x_extras": draft_x_extras} if draft_x_extras else {}
                    )
                    hidden_states, _ = mhc_post_cute(
                        hidden_states,
                        residual,
                        post_mix,
                        res_mix,
                        **draft_post_kw,
                    )
                    del draft_x_ka
                else:
                    hidden_states = mhc_post_tilelang(
                        hidden_states, residual, post_mix, res_mix
                    )
                hidden_states = hc_collapse_triton(hidden_states, pre_mix)
                hidden_states = self.norm(hidden_states)
        else:
            if supports_sm120_mhc_post_cute(hidden_states, residual, post_mix, res_mix):
                draft_post_kw = {"x_extras": draft_x_extras} if draft_x_extras else {}
                hidden_states, _ = mhc_post_cute(
                    hidden_states,
                    residual,
                    post_mix,
                    res_mix,
                    **draft_post_kw,
                )
                del draft_x_ka
            else:
                hidden_states = mhc_post_tilelang(
                    hidden_states, residual, post_mix, res_mix
                )
            # Collapse the hc copies with the pre-mix from the last layer's FFN
            # mixes — the mix the reference forward_head applies (hc_pre with the
            # last block's ffn pre-mix). Return the PRE-norm head hidden;
            # compute_logits applies self.norm.
            hidden_states = hc_collapse_triton(hidden_states, pre_mix)
        if self.use_sequence_parallel:
            hidden_states = sp_all_gather(hidden_states)[:full_num_tokens]
        return hidden_states


def _insert_context_kv(
    attn: nn.Module,
    kv: torch.Tensor,
    positions: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    """Insert normalized context KV without constructing an unused query."""
    # The bound cache already is [num_blocks, block_size, bytes_per_token], so
    # the record width needs no per-layer attribute -- one whose name the
    # attention layer is free to change (kv_bytes_per_token has to become
    # swa_bytes_per_token once the sliding-window and compressed records can
    # differ). block_size stays the layer's, so the op's size(1) check still
    # cross-checks the two rather than restating the tensor.
    cache = cast(torch.Tensor, attn.swa_cache_layer.kv_cache)
    if getattr(attn, "kv_footer_scales", False) and cache.dtype == torch.uint8:
        rope_quant_insert(
            kv.contiguous(),
            positions.contiguous(),
            cast(torch.Tensor, attn.rotary_emb.cos_sin_cache),
            cache,
            slot_mapping.contiguous(),
            1,
            footer_scales=True,
        )
        return
    torch.ops._C.fused_deepseek_v4_kv_rope_insert(
        kv,
        cache,
        slot_mapping,
        positions,
        attn.rotary_emb.cos_sin_cache,
        attn.swa_cache_layer.block_size,
        attn._flashinfer_fp8_kv_scale if cache.dtype == torch.float8_e4m3fn else None,
        attn.kv_mxfp8,
    )


def _is_sm120() -> bool:
    return current_platform.is_cuda() and current_platform.is_device_capability_family(
        120
    )


def _uses_fused_markov(vllm_config: VllmConfig, has_confidence_head: bool) -> bool:
    """Whether `FusedMarkovSampler` replaces the speculator's Markov loop.

    Enabled by `additional_config={"dspark_fused_markov": true}`, by
    `decode_backend="latency_specialized"`, and by default on SM80, SM90 and
    SM120 unless explicitly disabled. With adaptive verification it needs a
    confidence head.
    """
    spec_config = vllm_config.speculative_config
    assert spec_config is not None
    parallel_config = vllm_config.parallel_config
    extra = vllm_config.additional_config
    if not isinstance(extra, dict):
        extra = {}
    return bool(
        (
            decode_backend(vllm_config) == "latency_specialized"
            or extra.get(
                "dspark_fused_markov", is_ampere() or is_hopper() or _is_sm120()
            )
        )
        and (
            spec_config.draft_sample_method == "probabilistic"
            or (
                _is_sm120()
                and spec_config.draft_sample_method == "greedy"
                and envs.VLLM_DSPARK_FUSED_MARKOV
            )
        )  # VLLM_DSPARK_FUSED_MARKOV
        # Adaptive verification reads the confidence head (the sampler feeds
        # it every step's Markov embedding); without the head it fits an
        # estimator on draft logits this sampler does not return.
        and (not spec_config.enable_adaptive_verification or has_confidence_head)
        and not vllm_config.model_config.use_fp64_gumbel
        and getattr(vllm_config, "watermark_config", None) is None
        and not parallel_config.enable_batch_sharded_sampling
        and not envs.VLLM_DSPARK_VOCAB_SHARDED_VERIFY
    )


class DSparkDeepseekV4ForCausalLM(nn.Module, DeepseekV4MixtureOfExperts):
    # Draft weights ship in the target checkpoint (mtp.*) without embed/head, so
    # load_dspark_model always aliases the target's.
    has_own_embed_tokens = False
    has_own_lm_head = False
    # Full-vocab draft: draft ids are target ids, no remapping needed.
    draft_id_to_target_id = None

    packed_modules_mapping = DeepseekV41LLMForCausalLM.packed_modules_mapping

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        assert vllm_config.speculative_config is not None
        self.vllm_config = vllm_config
        self.draft_model_config = vllm_config.speculative_config.draft_model_config
        self.config = self.draft_model_config.hf_config
        self.quant_config = vllm_config.quant_config
        self.linear_scale_name = _linear_scale_param_name(
            vllm_config, getattr(self.config, "expert_dtype", "fp4")
        )
        self.pad_shared_expert = getattr(
            self.quant_config, "weight_block_size", None
        ) is not None and not _use_sequence_parallel(vllm_config)
        self.model = DSparkDeepseekV4Model(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        # Shared with the target (aliased by the speculator's load utility).
        self.lm_head = ParallelLMHead(
            self.config.vocab_size,
            self.config.hidden_size,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        logits_processor_cls = LogitsProcessor
        if is_ampere() or is_hopper():
            from .specialized_decode.ampere.columns import (
                AmpereLogitsProcessor,
                column_gathers_ready,
            )

            if column_gathers_ready():
                # The target's Lamport gather of the vocabulary shards (same
                # head).
                logits_processor_cls = AmpereLogitsProcessor
        self.logits_processor = logits_processor_cls(self.config.vocab_size)
        # decode_backend=latency_specialized: a decode executor over self.model, built
        # by the target model's state on the target's executor.
        specialized_decode_requested = (
            decode_backend(vllm_config) == "latency_specialized"
        )
        self.specialized_decode: DraftDecode | None = None
        if specialized_decode_requested:
            register_draft(self)
        spec_config = vllm_config.speculative_config
        if _uses_fused_markov(vllm_config, self.model.confidence_head is not None):
            self.sample_sequential: FusedMarkovSampler | ShardedMarkovSampling
            self.sample_sequential = FusedMarkovSampler(
                vllm_config.scheduler_config.max_num_seqs,
                self.config.vocab_size,
                self.config.dspark_markov_rank,
                self.draft_model_config.dtype,
                spec_config.num_speculative_tokens,
            )
            # The sharded chain's settings, for build_specialized_decode.
            self.markov_cache_dtype = vllm_config.model_config.head_dtype
            self.max_num_reqs = vllm_config.scheduler_config.max_num_seqs
            self.num_speculative_steps = spec_config.num_speculative_tokens

        self.set_moe_parameters()

    def set_moe_parameters(self) -> None:
        collect_moe_layers(
            self,
            self.model.layers,
            self.config,
            decoder_layer_type=DeepseekV4DecoderLayer,
            moe_type=DeepseekV4MoE,
        )

    def build_specialized_decode(self, target: "SpecializedDecode") -> "DraftDecode":
        """Build this model's decode executor on `target`, the target
        model's, compute logits with the low-batch LM head and, at small
        batches, sample on the vocabulary-sharded Markov chain. Every TP rank
        calls it, in the same order: the chain's set-up is collective."""
        from .specialized_decode.logits.logits import SpecializedDecodeLogitsProcessor

        self.specialized_decode = target.for_draft(self.model)
        self.model.fuse_final_mhc_norm = False
        self.logits_processor = SpecializedDecodeLogitsProcessor(self.config.vocab_size)
        fused = getattr(self, "sample_sequential", None)
        if isinstance(fused, FusedMarkovSampler):
            from .specialized_decode.sampling.sharded_markov import (
                build_sharded_markov_sampling,
            )

            self.sample_sequential = build_sharded_markov_sampling(self, fused)
        return self.specialized_decode

    # --- Hooks used by the speculator -------------------------------------

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def combine_hidden_states(self, aux_hidden_states: torch.Tensor) -> torch.Tensor:
        return self.model.combine_hidden_states(aux_hidden_states)

    def context_kv_modules(self) -> list[nn.Module]:
        return dspark_context_kv_modules(self.model)

    def get_draft_kv_cache_layer_names(self) -> list[str]:
        # DSV4 MLA path: each draft layer's sliding-window cache is a separate
        # layer, named by its prefix.
        return [layer.attn.swa_cache_layer.prefix for layer in self.model.layers]

    def precompute_and_store_context_kv(
        self,
        context_states: torch.Tensor,
        context_positions: torch.Tensor,
        context_slot_mappings: list[torch.Tensor | None] | None = None,
    ) -> None:
        self.model.precompute_and_store_context_kv(
            context_states, context_positions, context_slot_mappings
        )

    def store_context_kv(
        self,
        aux_hidden_states: torch.Tensor,
        context_positions: torch.Tensor,
        context_slot_mappings: list[torch.Tensor | None] | None = None,
    ) -> None:
        self.model.store_context_kv(
            aux_hidden_states, context_positions, context_slot_mappings
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Returns the pre-norm collapsed head hidden ([T, hidden_size]).
        decode = self.specialized_decode
        step = None if decode is None else decode.plan(positions)
        return self.model(input_ids, positions, inputs_embeds, decode_step=step)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Base logits U_k = lm_head(norm(head_hidden))."""
        normed = (
            hidden_states
            if self.model.fuse_final_mhc_norm
            else self.model.norm(hidden_states)
        )
        return self.logits_processor(self.lm_head, normed)

    def compute_draft_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # Full-vocab draft: base logits, no d2t scatter.
        return self.compute_logits(hidden_states)

    def compute_logits_local(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """This TP rank's vocab shard of compute_logits, not gathered."""
        normed = (
            hidden_states
            if self.model.fuse_final_mhc_norm
            else self.model.norm(hidden_states)
        )
        return self.logits_processor(self.lm_head, normed, skip_gather=True)

    def draft_logits_shard(self) -> tuple[int, int] | None:
        """`(first column, width)` of `compute_logits_local` within
        the full draft logits, or None when it is not a plain slice of them
        (vocabulary padding or added vocabulary in the shard)."""
        head = self.lm_head
        shard = head.shard_indices
        width = shard.num_org_elements
        if (
            self.logits_processor.logits_as_input
            or self.logits_processor.org_vocab_size != self.config.vocab_size
            or shard.num_elements_padded != width
            or head.num_embeddings_per_partition != width
            or shard.org_vocab_start_index != head.tp_rank * width
        ):
            return None
        return shard.org_vocab_start_index, width

    def map_draft_to_target(self, draft_ids: torch.Tensor) -> torch.Tensor:
        return draft_ids  # full-vocab: draft ids are target ids

    def markov_embed(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.model.markov_head.embed(token_ids)

    def markov_bias(self, markov_embed: torch.Tensor) -> torch.Tensor:
        fp8_pair = self.markov_bias_weight_fp8()
        if fp8_pair is not None:
            w_fp8, w_scale = fp8_pair
            return markov_bias_from_fp8(markov_embed, w_fp8, w_scale)
        return self.model.markov_head.bias(markov_embed, self.logits_processor)

    def _plain_markov_processor(self) -> bool:
        processor = self.logits_processor
        return (
            processor.scale == 1.0
            and processor.soft_cap is None
            and not processor.logits_as_input
            and processor.head_dtype in (None, torch.bfloat16)
        )

    def markov_bias_weight(self) -> torch.Tensor | None:
        """The `[vocab, rank]` matrix `markov_bias` multiplies by, for the
        vocabulary-sharded Markov chain, when `markov_bias` is a plain BF16
        product with it (else None)."""
        head = self.model.markov_head.markov_w2
        if (
            not isinstance(head.quant_method, UnquantizedEmbeddingMethod)
            or head.weight.dtype != torch.bfloat16
            or head.weight.numel() == 0
            or not self._plain_markov_processor()
        ):
            return None
        return head.weight

    def markov_bias_weight_fp8(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Per-row FP8 E4M3 `(weight [vocab, rank], row_scale [vocab])` when
        `VLLM_DSPARK_MARKOV_W2_QUANT=fp8` materialized quantized `markov_w2`."""
        head = self.model.markov_head.markov_w2
        w_fp8 = getattr(head, "_markov_w2_fp8", None)
        w_scale = getattr(head, "_markov_w2_fp8_scale", None)
        if (
            not isinstance(w_fp8, torch.Tensor)
            or not isinstance(w_scale, torch.Tensor)
            or w_fp8.numel() == 0
            or w_fp8.dtype != torch.float8_e4m3fn
            or w_scale.dtype != torch.float32
            or not self._plain_markov_processor()
        ):
            return None
        return w_fp8, w_scale

    def _maybe_quantize_markov_w2(self) -> None:
        """Quantize `markov_w2` once post-load when `VLLM_DSPARK_MARKOV_W2_QUANT=fp8`
        and release the BF16 weight storage (~32.6 MB VRAM saved)."""
        if markov_w2_quant_mode() != "fp8":
            return
        if (
            decode_backend(self.vllm_config) == "latency_specialized"
            or envs.VLLM_DSPARK_VOCAB_SHARDED_VERIFY
        ):
            return
        head = self.model.markov_head.markov_w2
        existing = getattr(head, "_markov_w2_fp8", None)
        if isinstance(existing, torch.Tensor) and existing.numel() > 0:
            return
        weight = self.markov_bias_weight()
        if weight is None or weight.dim() != 2 or weight.is_meta:
            return
        before_mb = weight.nbytes / (1024 * 1024)
        w_fp8, w_scale = quantize_markov_w2_fp8(weight.data)
        head.register_buffer("_markov_w2_fp8", w_fp8)
        head.register_buffer("_markov_w2_fp8_scale", w_scale)
        # Release the 66.2 MB BF16 tensor while preserving dtype/device metadata.
        head.weight = nn.Parameter(
            torch.empty(
                (0, weight.shape[1]),
                dtype=weight.dtype,
                device=weight.device,
            ),
            requires_grad=False,
        )
        after_mb = (w_fp8.nbytes + w_scale.nbytes) / (1024 * 1024)
        logger.info_once(
            "DSpark markov_w2 quantized to per-row FP8 E4M3: "
            "shape=%s (%.1f -> %.1f MB)",
            tuple(w_fp8.shape),
            before_mb,
            after_mb,
        )

    def compute_confidence(
        self, head_hidden: torch.Tensor, markov_embed: torch.Tensor
    ) -> torch.Tensor:
        """Per-position acceptance probability for each drafted token."""
        assert self.model.confidence_head is not None
        assert not self.model.fuse_final_mhc_norm
        return torch.sigmoid(self.model.confidence_head(head_hidden, markov_embed))

    # --- Weight loading ----------------------------------------------------

    def is_unused_checkpoint_weight(self, name: str) -> bool:
        """Whether the shared checkpoint's weight `name` is the target's: the
        loader reads only the shards that hold draft weights."""
        return self._remap_dspark_name(name) is None

    def process_weights_after_loading(self) -> None:
        sampler = getattr(self, "sample_sequential", None)
        if isinstance(sampler, FusedMarkovSampler):
            device = next((p.device for p in self.parameters() if p.is_cuda), None)
            if device is None:
                device = next(
                    (p.device for p in self.parameters() if not p.is_meta), None
                )
            if device is not None:
                sampler.materialize(device)
        self._maybe_quantize_markov_w2()
        if envs.VLLM_DSPARK_MARKOV_L2_PERSIST:
            prepare_markov_l2_persist(get_markov_l2_persist_weight(self))
        if is_weights_pre_processed():
            return
        from vllm.model_executor.model_loader.weight_snapshot import (
            is_restoring_weight_snapshot,
        )

        # The target left the shards holding draft weights in the page cache
        # for this load (`DeepseekV41LLMForCausalLM.process_weights_after_loading`).
        # On a snapshot hit, the draft shards were never read.
        if is_restoring_weight_snapshot():
            return
        engram_config = self.vllm_config.engram_config
        if engram_config and engram_config.use_thp:
            checkpoint = shared_dspark_checkpoint(self.vllm_config)
            if checkpoint is not None:
                drop_checkpoint_cache(
                    checkpoint,
                    revision=self.draft_model_config.revision,
                    cache_dir=self.vllm_config.load_config.download_dir,
                    only_weights=is_dspark_checkpoint_weight,
                )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Load the `mtp.{0,1,2}.*` draft weights from the target checkpoint.

        Non-mtp weights (embed/head/main layers) belong to the target model and
        are skipped here. `embed_tokens`/`lm_head` are aliased from the target.
        """
        first_layer = self.model.layers[0]
        use_native_mega_moe = first_layer.ffn.use_native_mega_moe
        # Draft MoE layers use the dspark_* expert counts, not the
        # backbone's (see DeepseekV4MoE and the reference
        # ModelArgs.get_moe_config).
        n_draft_experts = (
            getattr(self.config, "dspark_n_routed_experts", 0)
            or self.config.n_routed_experts
        )
        if use_native_mega_moe:
            expert_mapping = make_deepseek_v4_expert_params_mapping(n_draft_experts)
        else:
            expert_mapping = fused_moe_make_expert_params_mapping(
                self,
                ckpt_gate_proj_name="w1",
                ckpt_down_proj_name="w2",
                ckpt_up_proj_name="w3",
                num_experts=n_draft_experts,
                num_redundant_experts=first_layer.ffn.n_redundant_experts,
            )
        expert_scale_suffix = (
            ".weight_scale"
            if getattr(self.config, "expert_dtype", "fp4") == "fp4"
            else ".weight_scale_inv"
        )

        # (param_name, ckpt_shard_name, shard_id) for non-expert stacked params.
        stacked_params_mapping = [
            ("gate_up_proj", "w1", 0),
            ("gate_up_proj", "w3", 1),
            ("attn.fused_wqa_wkv", "attn.wq_a", 0),
            ("attn.fused_wqa_wkv", "attn.wkv", 1),
        ]

        params_dict = dict(self.named_parameters())
        loaded_params: set[str] = set()

        weights = duplicate_context_wkv_weights(weights, len(self.model.layers))
        for name, loaded_weight in weights:
            mapped = self._remap_dspark_name(name)
            if mapped is None:
                continue
            name = mapped
            # ``.scale`` -> per-method scale suffix.
            if name.endswith(".scale"):
                suffix = (
                    expert_scale_suffix
                    if _EXPERT_SCALE_RE.search(name)
                    else f".{self.linear_scale_name}"
                )
                name = name.removesuffix(".scale") + suffix
            if ".shared_experts." in name:
                experts = self.model.layers[extract_layer_index(name)].ffn.experts
                if getattr(experts, "has_fused_shared_experts", False):
                    loaded_params.add(
                        experts.load_shared_expert_weight(name, loaded_weight)
                    )
                    continue
            if ".shared_experts.w2" in name:
                name = name.replace(".shared_experts.w2", ".shared_experts.down_proj")
            if self.pad_shared_expert and ".shared_experts." in name:
                loaded_weight = DeepseekV4Model._pad_shared_expert_weight(
                    self.quant_config, name, loaded_weight
                )

            if name.startswith("model.context_wkv_proj."):
                param = params_dict[name]
                param.weight_loader(param, loaded_weight, loaded_weight.shard_id)
                loaded_params.add(name)
                continue

            # E8M0 expert scales: keep raw exponent bytes.
            if ".experts." in name:
                if (
                    "weight_scale" in name
                    and loaded_weight.dtype == torch.float8_e8m0fnu
                ):
                    loaded_weight = loaded_weight.view(torch.uint8)
                # A checkpoint expert can map to multiple local physical replicas.
                # Load every local slot or the remaining replicas stay uninitialized.
                for param_name, weight_name, expert_id, shard_id in expert_mapping:
                    if weight_name not in name:
                        continue
                    name_mapped = name.replace(weight_name, param_name)
                    param = params_dict[name_mapped]
                    success = param.weight_loader(
                        param,
                        loaded_weight,
                        name_mapped,
                        shard_id=shard_id,
                        expert_id=expert_id,
                        return_success=True,
                    )
                    if success:
                        loaded_params.add(name_mapped)
                continue

            # Stacked rules only apply to decoder-layer weights. Head-stack params
            # (main_proj/norm/markov_head/confidence_head) load directly —
            # otherwise e.g. "markov_w1" would collide with the "w1" shard rule.
            is_layer_param = name.startswith("model.layers.")
            for param_name, weight_name, stacked_shard_id in stacked_params_mapping:
                if not is_layer_param or weight_name not in name:
                    continue
                name = name.replace(weight_name, param_name)
                param = params_dict[name]
                param.weight_loader(param, loaded_weight, stacked_shard_id)
                loaded_params.add(name)
                break
            else:
                if name.endswith(".ffn.gate.bias"):
                    name = name.replace(
                        ".ffn.gate.bias", ".ffn.gate.e_score_correction_bias"
                    )
                param = params_dict[name]
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                weight_loader(param, loaded_weight)
                loaded_params.add(name)

        logger.info_once("DSpark draft model loaded: %d params", len(loaded_params))
        return loaded_params

    def _remap_dspark_name(self, name: str) -> str | None:
        """Map a checkpoint `mtp.{i}.*` name to this model's parameter path.

        Returns None for non-mtp weights (owned by the target model).
        """
        if name.startswith("context_wkv_proj."):
            return f"model.{name}"
        m = re.match(r"mtp\.(\d+)\.(.*)", name)
        if m is None:
            return None
        stage = int(m.group(1))
        rest = m.group(2)
        if rest.startswith("confidence_head.") and self.model.confidence_head is None:
            return None
        # The checkpoint calls the Markov head's factors ``embed``/``head``;
        # DSparkMarkovHead registers them as ``markov_w1``/``markov_w2``.
        if rest.startswith("markov_head.embed."):
            return "model.markov_head.markov_w1." + rest.removeprefix(
                "markov_head.embed."
            )
        if rest.startswith("markov_head.head."):
            return "model.markov_head.markov_w2." + rest.removeprefix(
                "markov_head.head."
            )
        # Head-stack params live at model level (mtp.last), context combiner at
        # model level (mtp.0); everything else is a per-layer decoder block.
        head_prefixes = (
            "norm.",
            "markov_head.",
            "confidence_head.",
        )
        if rest.startswith(("main_proj.", "main_norm.")) or rest.startswith(
            head_prefixes
        ):
            return f"model.{rest}"
        return f"model.layers.{stage}.{rest}"
