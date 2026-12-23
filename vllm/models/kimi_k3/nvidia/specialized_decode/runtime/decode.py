# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The specialized decode executor over the stock Kimi K3 backbone: one routing
decision per step, then every layer's prepared providers in one loop."""

from functools import partial
from typing import Any, NamedTuple

import torch

import vllm.envs as envs
from vllm.config import CUDAGraphMode, get_current_vllm_config
from vllm.distributed import get_tp_group
from vllm.distributed import tensor_model_parallel_all_reduce as all_reduce
from vllm.distributed.device_communicators.nvlink_fabric import (
    SymmetricMemoryTopology,
    get_symmetric_memory_topology,
)
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.platforms import current_platform
from vllm.utils.math_utils import round_up

from ...ops import attn_res
from ..cutedsl.attn_res.prepared import (
    PreparedAttnRes,
    statistics_blocks,
    statistics_rows,
)
from ..cutedsl.common.embedding import PreparedEmbedding
from ..cutedsl.common.twoshot import TwoShot
from ..cutedsl.kda.prepared import PreparedKda
from ..cutedsl.moe.dense import PreparedDenseMLP
from ..cutedsl.moe.experts_runtime import PersistentExperts
from ..cutedsl.moe.front import SharedFront
from ..cutedsl.moe.prepared import MoEScratch, PreparedMoE
from ..cutedsl.moe.small_batch import chain as small_batch_chain
from ..cutedsl.moe.tail_runtime import MoeTailBox, PreparedTail
from ..cutedsl.moe.wide import WideMoE, WideScratch, wide_batches
from ..cutedsl.oproj.prepared import OprojMailbox
from ..recoverssm.state import install_layers as install_recoverssm_layers
from ..recoverssm.state import install_model_state as install_recoverssm_model_state
from . import verify_keys as captured_verify_keys
from .logits_gather import install_logits_gather
from .prefetch import PrefetchController
from .providers import (
    BATCHES,
    PREPARED_MAX,
    WIDE_ROWS,
    Attention,
    attention_kind,
    pack_dsa_projection,
    pack_front,
    step_cap,
    wide_attention_max,
    wide_caps,
    wide_moe_max,
)

logger = init_logger(__name__)

# The attention layer kinds of the wide-step caps.
WIDE = sorted({*(kind for kind, _ in WIDE_ROWS), "kda"})
_WIDE_ATTN_RES_MIN_M = 65
_WIDE_ATTN_RES_MAX_M = 768
_WIDE_ATTN_RES_HIDDEN = 7168
_WIDE_OPROJ_FULL_IN = 12288


def _wide_attn_res_enabled() -> bool:
    """Fail-closed SM100/SM103 gate for persistent multi-row WideAttnRes."""
    return bool(
        envs.VLLM_KIMI_K3_B300_WIDE_ATTN_RES
        and current_platform.is_cuda()
        and current_platform.is_device_capability_family(100)
    )


def _wide_oproj_fusion_enabled(tp: int) -> bool:
    """Fail-closed SM100/SM103 gate for wide o_proj + TwoShot + WideAttnRes."""
    if not envs.VLLM_KIMI_K3_B300_WIDE_OPROJ_FUSION:
        return False
    if tp not in (8, 16):
        return False
    if not (
        current_platform.is_cuda()
        and current_platform.is_device_capability_family(100)
    ):
        return False
    vllm_config = get_current_vllm_config()
    if vllm_config.parallel_config.use_ubatching:
        return False
    return (
        get_symmetric_memory_topology(get_tp_group().cpu_group)
        is not SymmetricMemoryTopology.UNSUPPORTED
    )


def _wide_residual_ar_fusion_enabled(tp: int) -> bool:
    """Fail-closed SM100/SM103 gate for wide embedding + dense-MLP TwoShot +
    WideAttnRes fusion (eliminating standalone twoshotAllreduceKernel<true>)."""
    if not envs.VLLM_KIMI_K3_B300_WIDE_RESIDUAL_AR_FUSION:
        return False
    if tp not in (8, 16):
        return False
    if not (
        current_platform.is_cuda()
        and current_platform.is_device_capability_family(100)
    ):
        return False
    vllm_config = get_current_vllm_config()
    if vllm_config.parallel_config.use_ubatching:
        return False
    return (
        get_symmetric_memory_topology(get_tp_group().cpu_group)
        is not SymmetricMemoryTopology.UNSUPPORTED
    )


def _can_use_wide_dense_mlp_fusion(decoder, tp: int) -> bool:
    """Per-layer fail-closed check for wide dense KimiMLP down_proj + FP32
    TwoShot + next-layer WideAttnRes fusion."""
    if tp not in (8, 16) or getattr(decoder, "is_moe_layer", True):
        return False
    if not getattr(decoder, "use_attn_res", False):
        return False
    mlp = getattr(decoder, "mlp", None)
    if mlp is None:
        return False
    if getattr(mlp, "shard_sequence_parallel", False):
        return False
    if getattr(mlp, "gemm_rs_ar", None) is not None:
        return False
    if not callable(getattr(mlp, "_forward_gate_up_act", None)):
        return False
    down_proj = getattr(mlp, "down_proj", None)
    if down_proj is None:
        return False
    if getattr(down_proj, "bias", None) is not None:
        return False
    if not getattr(down_proj, "reduce_results", True):
        return False
    if not getattr(down_proj, "input_is_parallel", True):
        return False
    if isinstance(getattr(down_proj, "quant_method", None), UnquantizedLinearMethod):
        weight = getattr(down_proj, "weight", None)
        return (
            weight is not None
            and weight.ndim == 2
            and weight.shape[0] == _WIDE_ATTN_RES_HIDDEN
            and weight.dtype == torch.bfloat16
            and weight.is_contiguous()
        )
    return (
        getattr(down_proj, "quant_method", None) is not None
        and getattr(down_proj, "output_size_per_partition", 0) == _WIDE_ATTN_RES_HIDDEN
    )


def _can_use_wide_oproj_fusion(decoder, tp: int) -> bool:
    """Per-layer fail-closed check for wide o_proj + FP32 TwoShot + WideAttnRes."""
    if tp not in (8, 16) or not getattr(decoder, "use_attn_res", False):
        return False
    attn = getattr(decoder, "self_attn", None)
    if attn is None or getattr(attn, "gemm_rs_ar", None) is not None:
        return False
    o_proj = getattr(attn, "o_proj", None)
    if o_proj is None:
        return False
    if not isinstance(getattr(o_proj, "quant_method", None), UnquantizedLinearMethod):
        return False
    if getattr(o_proj, "bias", None) is not None:
        return False
    if not getattr(o_proj, "reduce_results", True):
        return False
    weight = getattr(o_proj, "weight", None)
    if weight is None:
        return False
    return (
        tuple(weight.shape) == (_WIDE_ATTN_RES_HIDDEN, _WIDE_OPROJ_FULL_IN // tp)
        and weight.dtype == torch.bfloat16
        and weight.is_contiguous()
    )


class Step(NamedTuple):
    q: int  # tokens per request
    metadata: list  # per layer
    slot_mapping: Any
    # A wide step: more rows than the specialized step serves (``run_wide``).
    wide: bool = False
    positions: Any = None


def attention_layer(module):
    """The registered attention layer of a decoder's attention: a K3.1 DSA layer's
    inner sparse MLA layer, else the module itself."""
    return module.mla_attn.mla_attn if hasattr(module, "dsa_indexer") else module


def layer_name(module):
    module = attention_layer(module)
    return getattr(module, "prefix", getattr(module, "layer_name", None))


def decode_metadata(attention, context, q, b):
    """One layer's metadata if this step is a pure decode (q = 1) or a uniform
    verify step of b tokens, else None."""
    md = context.attn_metadata
    md = md.get(layer_name(attention)) if isinstance(md, dict) else None
    if md is None:
        return None
    if q > 1:
        return md if is_uniform_verify(md, q, b) else None
    if md.num_prefills or getattr(md, "num_spec_decodes", 0):
        return None
    return md


def is_uniform_verify(md, q, b):
    """Whether every request of the b // q graph rows verifies q tokens (FULL graphs
    pad whole requests: KDA stages NULL state rows, MLA zero-length decodes)."""
    if md.num_prefills:
        return False
    if not hasattr(md, "num_spec_decodes"):
        return md.num_decode_tokens == md.num_decodes * q == b
    rows, tokens = md.spec_state_indices_tensor, md.num_spec_decode_tokens
    full = rows is not None and rows.shape[0] * q == b
    return full and not md.num_decodes and tokens == md.num_spec_decodes * q


def step_query_len(rows, queries):
    """Infer this step's uniform query length from per-layer metadata, or 0 if
    non-uniform / outside `queries`."""
    for md in rows:
        n = getattr(md, "num_spec_decodes", 0)
        if n > 0:
            tokens = getattr(md, "num_spec_decode_tokens", 0)
            if tokens <= 0 or tokens % n != 0:
                return 0
            q = tokens // n
            return q if q in queries else 0
    return 1


def caches_of(attention):
    cache = getattr(attention_layer(attention), "kv_cache", ())
    return [cache] if isinstance(cache, torch.Tensor) else list(cache)


class SpecializedDecode:
    """Built once the weights are loaded; owns every prepared provider, the
    mailboxes and the decode buffers. Reads the backbone, never modifies it (but
    for the deferred RecoverSSM's per-instance KDA verify, `recoverssm.state`)."""

    attention: dict[int, Any]
    feed_forward: dict[int, Any]
    wide_moe: dict[int, Any]

    def __init__(self, backbone, config):
        # The deferred RecoverSSM's KDA layers, before any provider reads them.
        install_recoverssm_layers(
            backbone.layers[backbone.start_layer : backbone.end_layer]
        )
        self.backbone, self.buffers = backbone, {}
        self.kv_prepared = False  # prepare_kv for the bound KV cache
        self.cache_config = get_current_vllm_config().cache_config
        q = config.q
        decode_shapes = getattr(config, "decode_shapes", ())
        if decode_shapes:
            rounded = {n * s_q for n, s_q in decode_shapes}
            verify_qs = sorted({s_q for _, s_q in decode_shapes if s_q > 1})
            self.queries = (1, *verify_qs)
            self.verify_shapes: set[tuple[int, int]] | None = {
                (n * s_q, s_q) for n, s_q in decode_shapes if s_q > 1
            }
            wide_candidates = {n * s_q for n, s_q in decode_shapes if s_q > 1}
        else:
            # Verify steps decode q tokens per request at M = requests * q tokens; FULL
            # verify graphs round each capture size up to whole requests.
            rounded = {round_up(s, q) for s in config.capture_sizes}
            self.queries = (1, q) if q > 1 else (1,)
            self.verify_shapes = None
            wide_candidates = rounded if q > 1 else set()
        verify = {m for m in rounded if m <= PREPARED_MAX}
        # Steps up to the model's specialized-vs-stock crossover (wider: stock).
        cap = step_cap(config.dsa, config.dcp > 1)
        cap = min(cap, PREPARED_MAX)
        # The decode loop runs only while a CUDA graph is captured (`plan`), so only
        # the captured sizes are prepared; BATCHES when none are known.
        batches = {b for b in verify if b <= cap} or {b for b in BATCHES if b <= cap}
        self.batches, self.q = tuple(sorted(batches)), config.q
        # Wide verify steps (cap < rows <= ATTENTION_MAX): the stock layer loop with
        # each attention layer kind's projection and core specialized up to its own
        # crossover (providers.WIDE_ROWS); kinds and rows past it run stock.
        decoders = backbone.layers[backbone.start_layer : backbone.end_layer]
        recoverssm = any(
            getattr(d.self_attn, "recoverssm_records", None) is not None
            for d in decoders
        )
        attn_max = wide_attention_max(config.dcp)
        self.wide_cap = wide_caps(config.dcp > 1, recoverssm, attn_max=attn_max)
        kinds = ("kda", "mla", "dsa") if config.dsa else ("kda", "mla")
        widest_attn = min(max(self.wide_cap[kind] for kind in kinds), attn_max)
        # WideAttention and WideMoE caps are independently configurable under
        # DCP=1 (`W_step = W_attn | W_moe`); default-off preserves stock
        # `min(widest_attn, ATTENTION_MAX)` (0 when no wide attention exists).
        self.wide_moe_cap = wide_moe_max(config.dcp, default_cap=widest_attn)
        wide_limit = max(widest_attn, self.wide_moe_cap)
        wide = {m for m in wide_candidates if cap < m <= wide_limit}
        self.wide = tuple(sorted(wide))
        attn_wide = tuple(m for m in self.wide if m <= widest_attn)
        self.attention_rows = max((*self.batches, *attn_wide))
        logger.info_once(
            "Specialized decode steps: batches %s, wide %s "
            "(attention_max %d, moe_max %d)",
            self.batches,
            self.wide,
            attn_max,
            self.wide_moe_cap,
        )
        # The longest sequence the deployment serves bounds the MLA split count.
        self.max_context, self.fi_kernels = config.max_context, config.fi_kernels
        self.prims_ts_rows = config.prims_ts_rows
        # Decode context parallel over the TP ranks: MLA KV is sequence-sharded.
        self.dcp, self.dcp_box, self.mla_layers = config.dcp, None, 0
        self.dsa_dcp_box, self.dsa_layers = None, 0
        group = get_tp_group()
        self.tp, self.rank = group.world_size, group.rank_in_group
        self.group = group.device_group
        self.device = torch.device(current_platform.current_device())

        layers = backbone.layers[backbone.start_layer : backbone.end_layer]
        self.layers = layers = tuple(layers)
        # DEP (TP1 attention per DP rank, EP MoE): the stock layer loop with the
        # TP1-specialized attention layers (runtime.dep), every step a wide one.
        self.dep = self.tp == 1
        self.hybrid = None
        if self.dep:
            self.build_dep(rounded)
            return
        # Hybrid (TP-G attention groups + EP MoE over every rank): runtime.hybrid.
        if get_current_vllm_config().parallel_config.enable_expert_parallel:
            from .hybrid import HybridStep

            self.hybrid = HybridStep(self, rounded)
            return
        from vllm.model_executor.warmup.scheduler import schedule_warmup_items_for_rank

        self.build_providers()
        self.embedding = PreparedEmbedding(backbone.embed_tokens, self.tp, self.rank)
        before_map = {
            d.layer_idx: PreparedAttnRes.for_target(d, has_delta=d is not layers[0])
            for d in schedule_warmup_items_for_rank(layers)
        }
        self.before = {d.layer_idx: before_map[d.layer_idx] for d in layers}
        # The final AttnRes also applies the backbone's final norm.
        self.final = PreparedAttnRes.for_target(backbone, final=True)
        # The next (or final) AttnRes consumes each MoE output from its MoE tail output
        # row.
        self.fused_before = {}
        self.wide_fused_before: dict[int, Any] = {}
        followers = [self.before[f.layer_idx] for f in layers[1:]] + [self.final]
        for layer, consumer in zip(layers, followers):
            moe = self.feed_forward[layer.layer_idx]
            if isinstance(moe, PreparedMoE):
                consumer.bind_ring(moe.tail.tail_box.out.buffer)
                self.fused_before[layer.layer_idx] = consumer
        # Opt-in WideMoE tail fusion directly into the next (or final) AttnRes:
        # eliminates all 92 LamportCopyKernel launches and intermediate hidden copies
        # by polling & re-arming KimiK3LatentMoETailOp's mailbox directly.
        # When VLLM_KIMI_K3_B300_WIDE_ATTN_RES=1 (SM100/103), replaces 7*M-CTA
        # ClusterAttnRes with persistent 148-CTA multi-row Pre-PDL WideAttnRes.
        use_wide_attn_res = _wide_attn_res_enabled()
        all_attn_res = all(getattr(layer, "use_attn_res", False) for layer in layers)
        no_aux_ar_stream = not getattr(backbone, "_aux_attn_res_stream", False)
        if (
            (envs.VLLM_KIMI_K3_B300_WIDE_MOE_TAIL_FUSE_ATTN_RES or use_wide_attn_res)
            and no_aux_ar_stream
            and all_attn_res
        ):
            for layer, consumer in zip(layers, followers):
                wmoe = self.wide_moe.get(layer.layer_idx)
                if wmoe is not None and wmoe.tail_op is not None:
                    consumer.bind_wide_ring(
                        wmoe.tail_op._up_projection._mailbox,
                        use_wide_attn_res=use_wide_attn_res,
                    )
                    self.wide_fused_before[layer.layer_idx] = consumer
            if self.wide_fused_before:
                logger.info_once(
                    "Kimi K3.1 WideMoE tail direct %s fusion enabled "
                    "(%d layers; LamportCopyKernel eliminated)",
                    "WideAttnRes" if use_wide_attn_res else "ClusterAttnRes",
                    len(self.wide_fused_before),
                )
        # Opt-in persistent multi-row Pre-PDL WideAttnRes (Part A) and FP32-exact
        # wide o_proj + TwoShot AR + WideAttnRes (Part B) across M=65..768.
        self.wide_pre_attn: dict[int, Any] = {}
        self.wide_post_attn: dict[int, Any] = {}
        self.wide_post_oproj: dict[int, Any] = {}
        self.wide_dense_fused_before: dict[int, Any] = {}
        self.wide_embed_pre_attn: Any = None
        self.wide_final: Any = None
        self.wide_post_hidden: torch.Tensor | None = None
        self.wide_oproj_partial: torch.Tensor | None = None
        self.wide_twoshot: Any = None
        wide_ar_rows = [
            b for b in self.wide if _WIDE_ATTN_RES_MIN_M <= b <= _WIDE_ATTN_RES_MAX_M
        ]
        wide_ar_cap = max(wide_ar_rows, default=0)
        use_wide_oproj = (
            wide_ar_cap > 0
            and no_aux_ar_stream
            and all_attn_res
            and _wide_oproj_fusion_enabled(self.tp)
        )
        use_wide_residual_ar = (
            wide_ar_cap > 0
            and no_aux_ar_stream
            and all_attn_res
            and _wide_residual_ar_fusion_enabled(self.tp)
        )
        aux_layer_set = set(backbone.aux_hidden_state_layers)
        end_layer_idx = layers[-1].layer_idx + 1
        if (
            (use_wide_attn_res or use_wide_oproj or use_wide_residual_ar)
            and wide_ar_cap > 0
            and all_attn_res
            and no_aux_ar_stream
        ):
            from ..cutedsl.attn_res.wide import PreparedWideAttnRes

            if use_wide_attn_res:
                for layer in layers:
                    self.wide_post_attn[layer.layer_idx] = (
                        PreparedWideAttnRes.for_post_attn(layer)
                    )
                    if layer is not layers[0]:
                        self.wide_pre_attn[layer.layer_idx] = (
                            PreparedWideAttnRes.for_target(layer, has_delta=True)
                        )
                self.wide_final = PreparedWideAttnRes.for_target(
                    backbone, final=True, has_delta=True
                )
                logger.info_once(
                    "Kimi K3.1 persistent Pre-PDL WideAttnRes enabled "
                    "(max_m=%d, post_attn=%d, pre_attn=%d, final=1)",
                    wide_ar_cap,
                    len(self.wide_post_attn),
                    len(self.wide_pre_attn),
                )
            oproj_layers = (
                [
                    layer
                    for layer in layers
                    if _can_use_wide_oproj_fusion(layer, self.tp)
                ]
                if use_wide_oproj
                else []
            )
            dense_mlp_pairs = (
                [
                    (
                        layer,
                        layers[idx + 1] if idx + 1 < len(layers) else None,
                    )
                    for idx, layer in enumerate(layers)
                    if _can_use_wide_dense_mlp_fusion(layer, self.tp)
                ]
                if use_wide_residual_ar
                else []
            )
            need_embed_twoshot = bool(
                use_wide_residual_ar
                and layers[0].is_block_write_layer
                and layers[0].prev_valid_blocks == 0
                and self.embedding.weight.shape[1] == _WIDE_ATTN_RES_HIDDEN
            )
            if oproj_layers or dense_mlp_pairs or need_embed_twoshot:
                # Parity 0/1 alternate across o_proj layers; dedicated parity 2
                # serves wide embedding and dense KimiMLP down_proj (each pair
                # of parity-2 uses is separated by an o_proj cross-rank barrier
                # on parity 0 or 1, spending zero extra multicast objects).
                twoshot_parities = (
                    3 if (dense_mlp_pairs or need_embed_twoshot) else 2
                )
                self.wide_twoshot = TwoShot(
                    self.group,
                    self.device,
                    self.tp,
                    self.rank,
                    width=_WIDE_ATTN_RES_HIDDEN,
                    cap=wide_ar_cap,
                    parities=twoshot_parities,
                )
            if oproj_layers:
                assert self.wide_twoshot is not None
                for layer in oproj_layers:
                    post_ar = self.wide_post_attn.get(layer.layer_idx)
                    if post_ar is None:
                        post_ar = PreparedWideAttnRes.for_post_attn(
                            layer, compile_ordinary=False
                        )
                    post_ar.bind_twoshot(self.wide_twoshot, layer.layer_idx % 2)
                    self.wide_post_oproj[layer.layer_idx] = post_ar
                logger.info_once(
                    "Kimi K3.1 FP32-exact wide o_proj + TwoShot + "
                    "WideAttnRes fusion enabled (tp=%d, max_m=%d, "
                    "layers=%d)",
                    self.tp,
                    wide_ar_cap,
                    len(self.wide_post_oproj),
                )
            if need_embed_twoshot:
                assert self.wide_twoshot is not None
                embed_ar = PreparedWideAttnRes.for_target(
                    layers[0], has_delta=False, compile_ordinary=False
                )
                if backbone.start_layer in aux_layer_set:
                    embed_ar.bind_aux()
                embed_ar.bind_twoshot(self.wide_twoshot, 2)
                self.wide_embed_pre_attn = embed_ar
            if dense_mlp_pairs:
                assert self.wide_twoshot is not None
                for layer, next_layer in dense_mlp_pairs:
                    if next_layer is None:
                        consumer_ar = self.wide_final
                        if consumer_ar is None:
                            consumer_ar = PreparedWideAttnRes.for_target(
                                backbone,
                                final=True,
                                has_delta=True,
                                compile_ordinary=False,
                            )
                            self.wide_final = consumer_ar
                        target_aux_idx = end_layer_idx
                    else:
                        consumer_ar = self.wide_pre_attn.get(next_layer.layer_idx)
                        if consumer_ar is None:
                            consumer_ar = PreparedWideAttnRes.for_target(
                                next_layer,
                                has_delta=True,
                                compile_ordinary=False,
                            )
                        target_aux_idx = next_layer.layer_idx
                    if target_aux_idx in aux_layer_set:
                        consumer_ar.bind_aux()
                    consumer_ar.bind_twoshot(self.wide_twoshot, 2)
                    self.wide_dense_fused_before[layer.layer_idx] = consumer_ar
            if self.wide_embed_pre_attn is not None or self.wide_dense_fused_before:
                logger.info_once(
                    "Kimi K3.1 FP32-exact wide residual TwoShot + WideAttnRes "
                    "fusion enabled (tp=%d, max_m=%d, embed=%d, dense_mlp=%d)",
                    self.tp,
                    wide_ar_cap,
                    int(self.wide_embed_pre_attn is not None),
                    len(self.wide_dense_fused_before),
                )
        # The AttnRes entering each aux layer (or the final one) also stores the
        # updated prefix: the stock aux stream (prefix sum plus the last MLP output).
        self.aux_layers = tuple(backbone.aux_hidden_state_layers)
        end = layers[-1].layer_idx + 1
        for index in self.aux_layers:
            (self.final if index == end else self.before[index]).bind_aux()
        self.bind_statistics_ahead(layers)
        empty = partial(torch.empty, device=self.device, dtype=torch.bfloat16)
        self.hidden = (empty((64, 7168)), empty((64, 7168)))
        self.prefix = empty((64, 7168))
        self.blocks = empty((64, backbone.num_attn_res_blocks, 7168))
        wide_cap = max(
            (
                wmoe.tail_op.contract.max_num_tokens
                for idx in self.wide_fused_before
                if (wmoe := self.wide_moe.get(idx)) is not None
                and wmoe.tail_op is not None
            ),
            default=0,
        )
        if (
            self.wide_pre_attn
            or self.wide_embed_pre_attn is not None
            or self.wide_dense_fused_before
        ):
            wide_cap = max(wide_cap, wide_ar_cap)
        self.wide_hidden = empty((wide_cap, 7168)) if wide_cap > 0 else None
        if (
            self.wide_post_attn
            or self.wide_post_oproj
            or self.wide_embed_pre_attn is not None
            or self.wide_dense_fused_before
        ):
            self.wide_post_hidden = empty((wide_ar_cap, 7168))
        if (
            self.wide_post_oproj
            or self.wide_embed_pre_attn is not None
            or self.wide_dense_fused_before
        ):
            self.wide_oproj_partial = empty((wide_ar_cap, 7168))

    def bind_statistics_ahead(self, layers):
        """For the `statistics_rows` of this (TP, DCP), each KDA layer that follows
        a KDA layer and reads one of the `statistics_blocks` saved-block counts
        takes its AttnRes saved-block statistics precomputed by the previous layer's
        fused o-projection, whose own AttnRes reads the same saved blocks; FP32 rows
        in two parities by the computing layer. Other layers and rows: unchanged."""
        rows = statistics_rows(self.tp, self.dcp) & set(self.batches)
        counts = statistics_blocks(self.tp, self.dcp)
        if not rows:
            return
        cap = round_up(max(rows), 8)  # 16-byte aligned parity rows
        dtype = dict(device=self.device, dtype=torch.float32)
        mixture = torch.zeros((2, cap, 7168), **dtype)
        scal = torch.zeros((2, cap, 2), **dtype)
        self.buffers["attn_res.statistics"] = mixture, scal
        bound = []
        for host, target in zip(layers, layers[1:]):
            kinds = {attention_kind(d.self_attn) for d in (host, target)}
            nb = target.prev_valid_blocks
            same = nb == host.prev_valid_blocks + host.is_block_write_layer
            if kinds != {"kda"} or nb not in counts or not same:
                continue
            parity = host.layer_idx % 2
            views = mixture[parity], scal[parity]
            output = self.attention[host.layer_idx].output
            batches = output.bind_ahead(target, *views, rows)
            if batches:
                self.before[target.layer_idx].bind_statistics(*views, batches)
                bound.append(target.layer_idx)
        logger.info_once(
            "Specialized decode AttnRes statistics ahead: rows %s, %d layers %s",
            tuple(sorted(rows)),
            len(bound),
            tuple(bound),
        )

    def build_dep(self, rounded):
        """DEP: no full specialized step (its MoE, o-projection and AttnRes
        providers are TP8 / TP16 ones); every decode or uniform verify step of up
        to the KV cache dtype's DEP_ROWS rows runs `run_wide` with the DEP_KINDS
        attention layers specialized at TP1 (runtime.dep.DepAttention), the rest
        stock."""
        from .dep import (
            DEP_KINDS,
            DEP_ROWS,
            DepAttention,
            DepKda,
            DepMoe,
            dep_moe_supported,
        )

        self.batches = ()
        self.aux_layers = tuple(self.backbone.aux_hidden_state_layers)
        cap = DEP_ROWS.get(self.cache_config.cache_dtype, 0)
        self.wide = tuple(sorted(m for m in rounded if m <= cap))
        self.wide_cap = {kind: cap * (kind in DEP_KINDS) for kind in WIDE}
        self.attention_rows = max(self.wide, default=0)
        self.attention = {}
        self.feed_forward = {}
        self.wide_moe = {}
        self.wide_fused_before = {}
        self.wide_pre_attn = {}
        self.wide_post_attn = {}
        self.wide_post_oproj = {}
        self.wide_dense_fused_before = {}
        self.wide_embed_pre_attn = None
        self.wide_final = None
        self.wide_hidden = None
        self.wide_post_hidden = None
        self.wide_oproj_partial = None
        self.wide_twoshot = None
        if not self.wide:
            return
        providers = {"dsa": DepAttention, "kda": DepKda}
        side = None  # the DEP MoE layers' side stream (one per rank)
        for layer in self.layers:
            kind = attention_kind(layer.self_attn)
            if kind in DEP_KINDS:
                self.attention[layer.layer_idx] = providers[kind](layer, self)
            if layer.is_moe_layer and dep_moe_supported(layer.mlp):
                side = side or torch.cuda.Stream()
                moe = DepMoe(layer.mlp, self.wide, side)
                self.wide_moe[layer.layer_idx] = moe

    def verify_keys(self, rows):
        """The (requests, q) keys of the captured uniform verify steps among the
        `rows`-token batches (`runtime.verify_keys`)."""
        return captured_verify_keys(rows, self.queries, self.verify_shapes)

    def attention_shapes(self, rows) -> list[tuple[int, int]]:
        """The reachable `(batch, q)` step shapes among `rows`, matching `plan()`.

        Reuses `verify_keys(rows)` for `q > 1` so verify reachability stays in
        one place; `q = 1` is added only for narrow batches (`b in self.batches`)
        or DEP (`self.dep`), preventing unreachable wide `(b, 1)` shapes past
        512 tokens from disabling `FusedIndexer` or wasting CuTe compiles.
        """
        narrow = set(self.batches)
        shapes: list[tuple[int, int]] = []
        if 1 in self.queries:
            for b in rows:
                if b in narrow or self.dep:
                    shapes.append((b, 1))
        for reqs, q in self.verify_keys(rows):
            shapes.append((reqs * q, q))
        order = {b: i for i, b in enumerate(rows)}
        shapes.sort(key=lambda s: (order[s[0]], s[1]))
        return shapes

    def wide_batches(self, kind):
        """The wide step rows whose `kind` attention layers run the specialized
        projection and core."""
        return tuple(b for b in self.wide if b <= self.wide_cap[kind])

    def build_providers(self):
        """Every layer's attention and feed-forward providers, the model's mailboxes
        and the prefetch side stream. All collective allocations, weight packing and
        kernel compiles finish here, before KV binding and CUDA graph capture."""
        config, layers = self.backbone.config, self.layers
        beta = config.activation_situ_beta
        linear_beta = config.activation_situ_linear_beta
        tp, rank, device, batches = self.tp, self.rank, self.device, self.batches
        owner = self.group, device, tp, rank
        packed = {
            d.layer_idx: pack_front(d.mlp, rank, tp) for d in layers if d.is_moe_layer
        }
        for d in layers:  # before the prefetch tables take the weight addresses
            if attention_kind(d.self_attn) == "dsa":
                pack_dsa_projection(d.self_attn)
        self.packed = packed
        prefetch = self.prefetch = PrefetchController(self, layers, packed)
        state = self.moe_state = MoEScratch(tp, device, batches)
        mailbox, tail_box, moe_layers = (
            OprojMailbox(*owner),
            MoeTailBox(*owner),
            list(packed),
        )
        twoshot = TwoShot(*owner)
        front_box = OprojMailbox(*owner, (1, 64, 3584 + 2 * 896))
        small_batch = small_batch_chain.SmallBatchBox(*owner)
        self.attention = {}
        self.feed_forward = {}
        # Wide steps' MoE layers (moe.wide), bounded independently by wide_moe_cap.
        self.wide_moe = {}
        self.wide_fused_before = {}
        self.wide_pre_attn = {}
        self.wide_post_attn = {}
        self.wide_post_oproj = {}
        self.wide_dense_fused_before = {}
        self.wide_embed_pre_attn = None
        self.wide_final = None
        self.wide_hidden = None
        self.wide_post_hidden = None
        self.wide_oproj_partial = None
        self.wide_twoshot = None
        moe_rows = tuple(b for b in self.wide if b <= self.wide_moe_cap)
        wide = wide_batches(moe_rows)
        wide_state = WideScratch(tp, device, wide) if wide else None
        for layer in layers:
            index, module = layer.layer_idx, layer.mlp
            boxes = (mailbox, small_batch, twoshot)
            self.attention[index] = Attention(layer, self, prefetch, *boxes)
            if not layer.is_moe_layer:
                reduce = all_reduce if module.down_proj.reduce_results else None
                self.feed_forward[index] = PreparedDenseMLP(module, batches, reduce)
                continue
            args = (module, packed[index], front_box, state.front, batches, beta)
            shared = dict(plan=state.plan, counters=state.shared, q=self.q)
            front = SharedFront(*args, linear_beta, **shared)
            routed = module.experts.routed_experts
            w13, w2 = (
                w.view(torch.uint8) for w in (routed.w13_weight, routed.w2_weight)
            )
            weights = w13, routed.w13_weight_scale, w2, routed.w2_weight_scale
            experts = PersistentExperts(*weights, beta=beta, linear_beta=linear_beta)
            norm = module.routed_expert_norm.weight
            up = module.routed_expert_up_proj.weight
            op = module.experts._k3_latent_moe_tail_op
            placement = tail_box, moe_layers.index(index), len(moe_layers)
            tail = PreparedTail(op, norm, up, batches, placement, dcp=self.dcp)
            moe = PreparedMoE(
                front, experts, tail, state, prefetch=prefetch, layer_idx=index
            )
            moe.small_batch = small_batch_chain.SmallBatchChain(
                small_batch, module, experts, tail, index, beta, linear_beta, prefetch
            )
            self.feed_forward[index] = moe
            if wide_state is not None:
                self.wide_moe[index] = WideMoE(
                    module,
                    experts,
                    wide_state,
                    beta,
                    linear_beta,
                    packed=packed[index],
                )

    def bind_model_state(self, state):
        """Install the runner-state side of the deferred RecoverSSM on the model
        runner state (`recoverssm.state.install_model_state`), and the TP
        specialized decode's target logits gather (`logits_gather`)."""
        install_recoverssm_model_state(state)
        model = getattr(state, "language_model", None)
        if model is not None and not self.dep and self.hybrid is None:
            install_logits_gather(
                model, self.group, self.tp, self.rank, self.device, self.dcp
            )

    @torch.no_grad()
    def process_weights_after_loading(self):
        """After a weight reload: re-derive, in place, the copies built from the
        weights. Everything else reads the backbone's tensors directly, which a
        reload refills at the same addresses."""
        for layer in self.layers:
            if layer.is_moe_layer:
                fresh = pack_front(layer.mlp, self.rank, self.tp)
                self.packed[layer.layer_idx].copy_(fresh)
            else:
                self.feed_forward[layer.layer_idx].process_weights_after_loading(
                    layer.mlp
                )
            core = self.attention[layer.layer_idx].core
            # KDA keeps derived copies; MLA reads the backbone's tensors
            if isinstance(core, PreparedKda):
                core.process_weights_after_loading(layer.self_attn)

    def prepare_kv(self):
        """Compile each layer's cores for its bound KV cache layout. The memory
        profiling's throwaway cache is left unprepared (its compiles would all be
        thrown away: every KV-dependent kernel is specialized to its cache's block
        count), so its steps run the stock forward; the worker records the real
        cache's block count before binding it, the profiling one only after."""
        self.kv_prepared = False
        if self.cache_config.num_gpu_blocks is None:  # the profiling cache
            return
        from vllm.model_executor.warmup.scheduler import schedule_warmup_items_for_rank

        for layer in schedule_warmup_items_for_rank(self.layers):
            attention = self.attention.get(layer.layer_idx)
            if attention is not None:  # DEP: the specialized kinds only
                attention.prepare_layout(caches_of(layer.self_attn))
        self.kv_prepared = True

    def embed_input_ids(self, ids):
        rows = ids.shape[0] if ids.ndim == 1 and ids.is_contiguous() else 0
        if self.dep or self.hybrid or not 1 <= rows <= PREPARED_MAX:
            return self.backbone.embed_input_ids(ids)
        table = self.backbone.embed_tokens.weight
        return self.embedding.run(ids, table.new_empty((ids.shape[0], table.shape[1])))

    def plan(self, positions, intermediate_tensors):
        """This step's decode plan, or None to run the stock forward instead.

        Steps that run the stock forward:
        - pipeline-parallel stage inputs (`intermediate_tensors`);
        - token counts without prepared providers (not in `batches`, and not a
          wide verify step: q > 1 and in `wide`, the rows past the step cap
          that some attention layer kind's projection and core take, run_wide);
        - steps before `prepare_kv` bound the KV cache (the memory profiling's
          cache is never prepared);
        - steps outside a CUDA graph capture (profiling, warmup and the warmup run
          before each capture), so every stock kernel runs before its capture;
        - PIECEWISE steps, keyed by token count alone and so captured as stock;
        - steps with prompt rows (prefills, chunked prefills, fresh prompts);
        - speculative steps whose requests do not all verify q tokens (partial
          drafts, verify rows mixed with plain decode rows).

        Every predicate is the same on all TP ranks: the mailboxes of the specialized
        decode need every rank to take the same path.
        """
        b = positions.shape[0]
        wide = b in self.wide
        if intermediate_tensors is not None or not (b in self.batches or wide):
            return None
        if not self.kv_prepared:  # KV cache not prepared (memory profiling)
            return None
        if not torch.cuda.is_current_stream_capturing():
            return None
        if not is_forward_context_available():
            return None
        context = get_forward_context()
        if context.cudagraph_runtime_mode == CUDAGraphMode.PIECEWISE:
            return None
        by_layer = context.attn_metadata
        rows: list[Any] = list(by_layer.values()) if isinstance(by_layer, dict) else []
        q = step_query_len(rows, self.queries)
        # Wide steps verify (TP8 / TP16); DEP steps also decode one token each.
        if q == 0 or b % q or (wide and q == 1 and not self.dep):
            return None
        if (
            self.verify_shapes is not None
            and q > 1
            and (b, q) not in self.verify_shapes
        ):
            return None
        metadata = [decode_metadata(d.self_attn, context, q, b) for d in self.layers]
        if any(md is None for md in metadata):
            return None
        return Step(q, metadata, context.slot_mapping, wide, positions)

    def run(self, step, input_ids, inputs_embeds):
        """Normalized hidden states (and the aux streams) of a planned step."""
        if self.hybrid is not None:
            return self.hybrid.run(step, input_ids, inputs_embeds)
        if step.wide:
            return self.run_wide(step, input_ids, inputs_embeds)
        x = inputs_embeds
        if x is None:
            x = self.embed_input_ids(input_ids)
        out = torch.empty_like(x)
        # The stock aux streams: the AttnRes prefix entering each aux layer.
        aux_out = [torch.empty_like(x) for _ in self.aux_layers]
        aux = dict(zip(self.aux_layers, aux_out))
        b, q, slots = x.shape[0], step.q, step.slot_mapping
        prefix, blocks = self.prefix[:b], self.blocks[:b]
        first, second = self.hidden[0][:b], self.hidden[1][:b]
        hidden, pre_ready = x, False
        for layer, md in zip(self.layers, step.metadata):
            index, caches = layer.layer_idx, caches_of(layer.self_attn)
            if not pre_ready:
                self.before[index].run(hidden, prefix, blocks, first, aux.get(index))
            self.attention[index].run(
                first, second, prefix, blocks, caches, md, slots, q
            )
            consumer = self.fused_before.get(index)
            pre_ready = consumer is not None
            if consumer is not None:
                target = out if consumer is self.final else first
                stream = aux.get(index + 1)
                consume = partial(consumer.run_ring, prefix, blocks, aux=stream)
                hidden = self.feed_forward[index].run(second, target, consume=consume)
            else:
                hidden = self.feed_forward[index].run(second, first)
                first, second = second, first
        if not pre_ready:
            self.final.run(hidden, prefix, blocks, out, aux.get(index + 1))
        self.prefetch.join()
        return (out, aux_out) if aux_out else out

    def run_wide(self, step, input_ids, inputs_embeds):
        """A wide step: the stock decoder layer loop (KimiLinearModel.forward without
        pipeline or sequence parallelism: AttnRes, o_proj + all-reduce, MoE / dense
        MLP), with the attention layers whose kind serves this many rows running the
        specialized input projection and core instead of the stock module's."""
        backbone = self.backbone
        q, slots, positions = step.q, step.slot_mapping, step.positions
        wide_pre_attn = getattr(self, "wide_pre_attn", None) or {}
        wide_post_attn = getattr(self, "wide_post_attn", None) or {}
        wide_post_oproj = getattr(self, "wide_post_oproj", None) or {}
        wide_dense_fused_before = getattr(self, "wide_dense_fused_before", None) or {}
        wide_embed_pre_attn = getattr(self, "wide_embed_pre_attn", None)
        wide_final = getattr(self, "wide_final", None)
        wide_hidden = getattr(self, "wide_hidden", None)
        wide_post_hidden = getattr(self, "wide_post_hidden", None)
        wide_oproj_partial = getattr(self, "wide_oproj_partial", None)
        embedding = getattr(self, "embedding", None)
        if (
            inputs_embeds is None
            and input_ids is not None
            and wide_embed_pre_attn is not None
            and embedding is not None
            and input_ids.ndim == 1
            and input_ids.is_contiguous()
            and input_ids.dtype in embedding.kernels
            and 65 <= input_ids.shape[0] <= 768
            and wide_oproj_partial is not None
            and input_ids.shape[0] <= wide_oproj_partial.shape[0]
            and wide_hidden is not None
            and input_ids.shape[0] <= wide_hidden.shape[0]
        ):
            b = input_ids.shape[0]
            partial_embed = wide_oproj_partial[:b]
            embedding.kernels[input_ids.dtype](
                input_ids,
                embedding.weight,
                partial_embed,
                embedding.start,
                embedding.vocab,
            )
            prefix_sum = torch.empty(
                (b, _WIDE_ATTN_RES_HIDDEN),
                dtype=torch.bfloat16,
                device=input_ids.device,
            )
            residual = torch.empty(
                (b, backbone.num_attn_res_blocks, _WIDE_ATTN_RES_HIDDEN),
                dtype=torch.bfloat16,
                device=input_ids.device,
            )
            aux0 = (
                torch.empty(
                    (b, _WIDE_ATTN_RES_HIDDEN),
                    dtype=torch.bfloat16,
                    device=input_ids.device,
                )
                if backbone.start_layer in self.aux_layers
                else None
            )
            aux = [aux0] if aux0 is not None else []
            hidden = wide_embed_pre_attn.run_twoshot(
                partial_embed,
                prefix_sum,
                residual,
                wide_hidden[:b],
                aux=aux0,
            )
            x = prefix_sum
            wide_ar_batch = True
            pre_ready = True
        else:
            x = inputs_embeds
            if x is None:
                x = backbone.embed_input_ids(input_ids)
            b = x.shape[0]
            aux = [x] if backbone.start_layer in self.aux_layers else []
            residual = x.new_empty(b, backbone.num_attn_res_blocks, x.shape[1])
            has_wide_in_place = bool(
                self.wide_fused_before
                or wide_pre_attn
                or wide_post_attn
                or wide_post_oproj
                or wide_dense_fused_before
                or wide_final is not None
            )
            prefix_sum = (
                x.clone()
                if (
                    (
                        inputs_embeds is not None
                        or backbone.start_layer in self.aux_layers
                    )
                    and has_wide_in_place
                )
                else x
            )
            wide_ar_batch = 65 <= b <= 768 and x.shape[1] == 7168
            hidden, pre_ready = None, False
        for layer, md in zip(self.layers, step.metadata):
            if not pre_ready:
                pre_ar = wide_pre_attn.get(layer.layer_idx)
                if (
                    pre_ar is not None
                    and wide_ar_batch
                    and hidden is not None
                    and hidden.is_contiguous()
                    and hidden.dtype == torch.bfloat16
                    and prefix_sum is not None
                    and prefix_sum.is_contiguous()
                    and residual.is_contiguous()
                    and prefix_sum.dtype == torch.bfloat16
                ):
                    if (
                        wide_hidden is not None
                        and b <= wide_hidden.shape[0]
                        and hidden.data_ptr() != wide_hidden.data_ptr()
                    ):
                        pre_target = wide_hidden[:b]
                    else:
                        pre_target = torch.empty(
                            (b, x.shape[1]), dtype=x.dtype, device=x.device
                        )
                    hidden = pre_ar.run(hidden, prefix_sum, residual, pre_target)
                else:
                    hidden, prefix_sum, residual = layer._pre_attn_norm(
                        hidden, residual, prefix_sum
                    )
            attention = self.attention.get(layer.layer_idx)
            post_oproj = wide_post_oproj.get(layer.layer_idx)
            if (
                post_oproj is not None
                and wide_ar_batch
                and attention is not None
                and b in attention.wide
                and wide_oproj_partial is not None
                and b <= wide_oproj_partial.shape[0]
                and prefix_sum is not None
                and prefix_sum.is_contiguous()
                and residual.is_contiguous()
                and prefix_sum.dtype == torch.bfloat16
            ):
                caches = caches_of(layer.self_attn)
                local = attention.run_wide_local(hidden, caches, md, slots, q)
                partial_out = wide_oproj_partial[:b]
                torch.mm(local, layer.self_attn.o_proj.weight.t(), out=partial_out)
                if wide_post_hidden is not None and b <= wide_post_hidden.shape[0]:
                    post_target = wide_post_hidden[:b]
                else:
                    post_target = torch.empty(
                        (b, x.shape[1]), dtype=x.dtype, device=x.device
                    )
                hidden = post_oproj.run_twoshot(
                    partial_out, prefix_sum, residual, post_target
                )
            else:
                if attention is not None and b in attention.wide:
                    caches = caches_of(layer.self_attn)
                    hidden = attention.run_wide(hidden, caches, md, slots, q)
                else:
                    hidden = layer._run_self_attn(positions, hidden)
                post_ar = wide_post_attn.get(layer.layer_idx)
                if (
                    post_ar is not None
                    and wide_ar_batch
                    and hidden is not None
                    and hidden.is_contiguous()
                    and hidden.dtype == torch.bfloat16
                    and prefix_sum is not None
                    and prefix_sum.is_contiguous()
                    and residual.is_contiguous()
                    and prefix_sum.dtype == torch.bfloat16
                ):
                    if (
                        wide_post_hidden is not None
                        and b <= wide_post_hidden.shape[0]
                        and hidden.data_ptr() != wide_post_hidden.data_ptr()
                    ):
                        post_target = wide_post_hidden[:b]
                    else:
                        post_target = torch.empty(
                            (b, x.shape[1]), dtype=x.dtype, device=x.device
                        )
                    hidden = post_ar.run(hidden, prefix_sum, residual, post_target)
                else:
                    hidden, prefix_sum, residual = layer._post_attn_norm(
                        hidden, residual, prefix_sum
                    )
            # moe.wide for the rows it prepared (65-WIDE_ROWS); dense MLP and any
            # other wide rows (a step cap below 64): stock.
            moe = self.wide_moe.get(layer.layer_idx)
            consumer = self.wide_fused_before.get(layer.layer_idx)
            pre_ready = False
            want_aux = layer.layer_idx + 1 in self.aux_layers
            if moe is not None and moe.serves(b):
                if (
                    consumer is not None
                    and prefix_sum is not None
                    and prefix_sum.is_contiguous()
                    and residual.is_contiguous()
                    and prefix_sum.dtype == torch.bfloat16
                    and x.shape[1] == 7168
                ):
                    aux_out = (
                        torch.empty((b, x.shape[1]), dtype=x.dtype, device=x.device)
                        if want_aux
                        else None
                    )
                    # Pre-allocate (or slice static scratch) BEFORE moe.run() so
                    # nothing can raise/OOM between run_to_mailbox() and re-arm.
                    is_final = consumer is getattr(self, "final", None)
                    if (
                        wide_hidden is not None
                        and not is_final
                        and b <= wide_hidden.shape[0]
                    ):
                        target = wide_hidden[:b]
                    else:
                        target = torch.empty(
                            (b, x.shape[1]), dtype=x.dtype, device=x.device
                        )
                    consumed = [False]

                    def _consume(
                        _c=consumer,
                        _p=prefix_sum,
                        _r=residual,
                        _t=target,
                        _a=aux_out,
                        _flag=consumed,
                    ):
                        _flag[0] = True
                        return _c.run_wide_ring(_p, _r, _t, aux=_a)

                    hidden = moe.run(hidden, consume=_consume)
                    pre_ready = consumed[0]
                    if pre_ready and aux_out is not None:
                        aux.append(aux_out)
                else:
                    hidden = moe.run(hidden)
            else:
                dense_consumer = wide_dense_fused_before.get(layer.layer_idx)
                fused_dense_ran = False
                if (
                    dense_consumer is not None
                    and wide_ar_batch
                    and hidden is not None
                    and wide_oproj_partial is not None
                    and b <= wide_oproj_partial.shape[0]
                    and prefix_sum is not None
                    and prefix_sum.is_contiguous()
                    and residual.is_contiguous()
                    and prefix_sum.dtype == torch.bfloat16
                ):
                    act = layer.mlp._forward_gate_up_act(hidden)
                    down_proj = layer.mlp.down_proj
                    partial_mlp: torch.Tensor | None = None
                    if (
                        isinstance(act, torch.Tensor)
                        and act.dtype == torch.bfloat16
                        and isinstance(
                            getattr(down_proj, "quant_method", None),
                            UnquantizedLinearMethod,
                        )
                        and act.shape == (b, down_proj.weight.shape[1])
                    ):
                        partial_mlp = wide_oproj_partial[:b]
                        torch.mm(act, down_proj.weight.t(), out=partial_mlp)
                    elif getattr(down_proj, "quant_method", None) is not None:
                        cand = down_proj.quant_method.apply(
                            down_proj, act, bias=None
                        )
                        if (
                            isinstance(cand, torch.Tensor)
                            and cand.dtype == torch.bfloat16
                            and cand.is_contiguous()
                            and cand.shape == (b, x.shape[1])
                        ):
                            partial_mlp = cand
                    if partial_mlp is not None:
                        aux_out = (
                            torch.empty(
                                (b, x.shape[1]), dtype=x.dtype, device=x.device
                            )
                            if want_aux
                            else None
                        )
                        is_final = dense_consumer is wide_final
                        if (
                            wide_hidden is not None
                            and not is_final
                            and b <= wide_hidden.shape[0]
                        ):
                            target = wide_hidden[:b]
                        else:
                            target = torch.empty(
                                (b, x.shape[1]), dtype=x.dtype, device=x.device
                            )
                        hidden = dense_consumer.run_twoshot(
                            partial_mlp,
                            prefix_sum,
                            residual,
                            target,
                            aux=aux_out,
                        )
                        pre_ready = True
                        fused_dense_ran = True
                        if aux_out is not None:
                            aux.append(aux_out)
                if not fused_dense_ran:
                    hidden = layer.mlp(hidden)
            if want_aux and not pre_ready:
                aux.append(
                    backbone._capture_aux_hidden_stream(
                        layer.layer_idx, prefix_sum, hidden, residual
                    )
                )
        if pre_ready:
            return (hidden, aux) if aux else hidden
        if (
            wide_final is not None
            and wide_ar_batch
            and hidden is not None
            and hidden.is_contiguous()
            and hidden.dtype == torch.bfloat16
            and prefix_sum is not None
            and prefix_sum.is_contiguous()
            and residual.is_contiguous()
            and prefix_sum.dtype == torch.bfloat16
        ):
            final_out = torch.empty((b, x.shape[1]), dtype=x.dtype, device=x.device)
            hidden = wide_final.run(hidden, prefix_sum, residual, final_out)
            return (hidden, aux) if aux else hidden
        final = backbone.output_attn_res_norm
        hidden = attn_res(
            prefix_sum,
            hidden,
            residual,
            final.weight,
            backbone.output_attn_res_proj.weight.squeeze(0),
            None,
            num_blocks=backbone.num_attn_res_blocks,
            block_write_idx=-1,
            eps=final.variance_epsilon,
            output_norm_eps=0.0,
        )
        return self.normalize((hidden, aux) if aux else hidden)

    def normalize(self, output):
        """A stock step's output with the backbone's final norm applied, as the
        specialized decode's last AttnRes applies it; the aux streams stay pre-norm.

        Runs in chunks of at most 255 rows: the stock RMSNorm kernel reduces with
        1024-thread blocks below 256 rows and 256-thread blocks above, so chunking keeps
        the reduction order `compute_logits` uses for the few sampled rows, and
        prefill logits match stock.
        """
        hidden, aux = output if isinstance(output, tuple) else (output, None)
        norm = self.backbone.norm
        if hidden.ndim == 2 and hidden.shape[0] >= 256:
            chunks = range(0, hidden.shape[0], 255)
            hidden = torch.cat([norm(hidden[i : i + 255], None) for i in chunks])
        else:
            hidden = norm(hidden, None)
        return hidden if aux is None else (hidden, aux)
