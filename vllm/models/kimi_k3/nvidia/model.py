# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi-K3 multimodal model implementation for vLLM."""

import math
import threading
from collections.abc import Hashable, Iterable, Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, cast

import torch
from torch import nn

import vllm.envs as envs
from vllm.config import ParallelConfig, VllmConfig
from vllm.config.compilation import CompilationMode, CUDAGraphMode
from vllm.distributed import (
    get_ep_group,
    get_pp_group,
    get_tensor_model_parallel_world_size,
    get_tp_group,
)
from vllm.forward_context import (
    get_forward_context,
    in_cudagraph_capture_or_warmup,
    in_piecewise_cudagraph,
    is_forward_context_available,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.activation import SiluAndMul, SituAndMul
from vllm.model_executor.layers.fused_moe import (
    FusedMoEFactory,
    expert_params_lookup,
    fused_moe_make_expert_params_mapping,
)
from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import (
    MEGA_MOE_MXFP4,
    DeepGemmMegaMoEExperts,
    MegaMoEActivation,
)
from vllm.model_executor.layers.fused_moe.l2_prefetch import prefetch_next_attention
from vllm.model_executor.layers.fused_moe.prepare_finalize.flashinfer_rdma import (
    FlashInferRdmaPrepareAndFinalize,
    _quantize_mxfp8_packed_into,
    abort_pending_chunk_combine,
    flush_pending_chunk_combine,
    has_pending_chunk_combine,
    pop_pending_chunk_combine,
    wait_pending_chunk_combine,
)
from vllm.model_executor.layers.fused_moe.router.base_router import BaseRouter
from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear
from vllm.model_executor.layers.fused_moe.router.grouped_topk_router import (
    fused_grouped_topk,
)
from vllm.model_executor.layers.fused_moe.router.routing_simulator_router import (
    RoutingSimulatorRouter,
)
from vllm.model_executor.layers.fused_moe.router.zero_expert_router import (
    ZeroExpertRouter,
)
from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
from vllm.model_executor.layers.fusion.mm_input_norm import build_mm_input_norm
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mamba.gdn.kimi_gdn_linear_attn import (
    KimiGatedDeltaNetAttention as KimiLinearGatedDeltaNetAttention,
)
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateCopyFunc,
    MambaStateCopyFuncCalculator,
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.quantization.compressed_tensors import (
    compressed_tensors,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import (
    default_weight_loader,
    maybe_remap_kv_scale_name,
)
from vllm.model_executor.models.interfaces import (
    EagleModelMixin,
    HasInnerState,
    IsHybrid,
    MambaStateShapes,
    MixtureOfExperts,
    SupportsEagle3,
    SupportsEncoderCudaGraph,
    SupportsMultiModal,
    SupportsPP,
    SupportsQuant,
    SupportsReplaySSM,
)
from vllm.model_executor.models.kimi_k25 import KimiK25MediaPixelInputs
from vllm.model_executor.models.kimi_k25_vit import (
    KimiK25MultiModalProjector,
    MoonViT3dPretrainedModel,
    vision_tower_forward,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    StageMissingLayer,
    WeightsMapper,
    init_vllm_registered_model,
    is_pp_missing_parameter,
    make_layers,
    maybe_prefix,
    spec_decode_needs_target_embed,
)
from vllm.model_executor.models.vision import is_vit_use_data_parallel
from vllm.models.common.ops.sequence_parallel import (
    sp_all_gather,
    sp_padding_mask,
    sp_reduce_scatter,
    sp_shard,
)
from vllm.models.kimi_k3.common.dsa_cache import packed_dsa_block_size
from vllm.models.kimi_k3.nvidia.dsa import KimiK3DSAAttention
from vllm.models.kimi_k3.nvidia.gqa_draft import GQADraftKVCacheGrouping
from vllm.models.kimi_k3.nvidia.kda import KimiK3DeltaAttention
from vllm.models.kimi_k3.nvidia.latent_moe_runner import (
    LatentMoERunner,
)
from vllm.models.kimi_k3.nvidia.low_latency_gemm import (
    enable_kimi_k3_low_latency_gemm,
)
from vllm.models.kimi_k3.nvidia.mla import MultiHeadLatentAttention
from vllm.models.kimi_k3.nvidia.ops.attn_res import (
    _sm120_sp_ag_mxfp8_eligible,
    attn_res,
    attn_res_packed_mxfp8,
    attn_res_with_mxfp8,
    uses_native_sm100_attn_res,
)
from vllm.models.kimi_k3.nvidia.ops.sm120_pcie_ipc_ar_attn_res import (
    SM120_IPC_ATTN_RES_MAX_ROWS,
    DeferredCollectiveDelta,
    can_defer_collective_to_attn_res,
    can_defer_mlp_output_collective,
    can_defer_moe_output_collective,
    can_defer_o_proj_all_reduce,
    fused_collective_attn_res,
    fused_collective_attn_res_with_mxfp8,
    materialize_deferred_collective_delta,
    sp_pad_for_reduce_scatter,
    warmup_sm120_pcie_ipc_attn_res,
)
from vllm.models.kimi_k3.nvidia.ring_hop_overlap import (
    sp_embed_tokens_lossless_rs,
    try_run_eager_attention_with_deferred_combine,
    try_run_ring_hop_attention,
    try_run_ring_hop_attention_with_deferred_combine,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import NestedTensors
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors
from vllm.transformers_utils.configs.kimi_k3 import KimiK3Config
from vllm.transformers_utils.configs.kimi_linear import KimiLinearConfig
from vllm.utils.math_utils import cdiv
from vllm.utils.multi_stream_utils import maybe_execute_in_parallel
from vllm.utils.torch_utils import aux_stream, current_stream, is_meta_module

from ..common.mm_preprocess import (
    KimiK3DummyInputsBuilder,
    KimiK3MultiModalProcessor,
    KimiK3ProcessingInfo,
)
from .specialized_decode.runtime import specialized_decode_config

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.model_states.interface import ModelState

    from .specialized_decode.runtime.decode import SpecializedDecode

logger = init_logger(__name__)

# Token-count cutoff for overlapping the MoE router gate with the routed-expert
# down projection on a separate CUDA stream (latent MoE). At or below this many
# tokens the launch-bound decode path benefits from multi-stream overlap; above
# it the GEMMs saturate the device and the cross-stream sync is pure overhead,
# so it falls back to sequential.
_ROUTED_DOWN_PROJ_STREAM_TOKEN_THRESHOLD = 256

# KimiMoE._hybrid_ep before the layer's first forward has built it (or not).
_HYBRID_EP_UNBUILT = object()


class _OverlapRoutingFront:
    """Thread-local one-shot routing handoff from `KimiMoE` to `MoERunner`.

    Allows `KimiMoE._maybe_overlap_router_and_down_proj` to run grouped top-k
    on the main stream concurrently with `routed_expert_down_proj` on the
    auxiliary stream, then hand `(topk_weights, topk_ids)` straight to
    `MoERunner._apply_quant_method` via `MoERunner.routing_front` without
    launching top-k a second time.
    """

    def __init__(self) -> None:
        self._given = threading.local()

    @contextmanager
    def given(
        self, topk_weights: torch.Tensor, topk_ids: torch.Tensor
    ) -> Iterator[None]:
        self._given.routing = (topk_weights, topk_ids)
        try:
            yield
        finally:
            self._given.routing = None

    def __call__(
        self,
        runner: MoERunner,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        input_ids: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        given = getattr(self._given, "routing", None)
        if given is not None:
            self._given.routing = None
        return given


def _record_cross_stream(obj: Any, stream: Any) -> None:
    """Record cross-stream tensor ownership for eager caching-allocator safety.

    Skipped during CUDA Graph warmup/capture (`in_cudagraph_capture_or_warmup`)
    per #67 Rule #3; cross-stream safety under capture is enforced by
    allocating prequantized outputs on the main stream before `event0.record()`
    and keeping all inputs referenced until after `event1.wait()`.
    """
    if not isinstance(stream, torch.cuda.Stream) or in_cudagraph_capture_or_warmup():
        return
    if isinstance(obj, torch.Tensor):
        if obj.is_cuda:
            obj.record_stream(stream)
    elif isinstance(obj, QuantizedActivation):
        for tensor in (obj.data, obj.scale, obj.scale2):
            if isinstance(tensor, torch.Tensor) and tensor.is_cuda:
                tensor.record_stream(stream)


def use_kimi_k3_sequence_parallel(vllm_config: VllmConfig) -> bool:
    """Select Kimi K3's model-level sequence parallel path.

    DeepGEMM MegaMoE requires distinct token shards on the TP/EP ranks, so it
    uses sequence parallelism with or without PP. Other MoE backends use it
    only for DP without PP.
    """
    parallel_config = vllm_config.parallel_config
    use_mega_moe = vllm_config.kernel_config.moe_backend == "deep_gemm_mega_moe"
    return (
        parallel_config.enable_expert_parallel
        and parallel_config.tensor_parallel_size > 1
        and (
            use_mega_moe
            or (
                parallel_config.pipeline_parallel_size == 1
                and parallel_config.data_parallel_size > 1
            )
        )
    )


def shard_sequence_parallel_mlp(
    hidden_size: int,
    intermediate_size: int,
    use_sequence_parallel: bool,
    eligible: bool,
) -> bool:
    """Whether to TP-shard a sequence-parallel MLP instead of replicating it.

    Opt-in via `VLLM_KIMI_K3_SHARD_SP_SHARED_EXPERT`; see `KimiMLP` for
    the trade-off and `vllm.envs` for when it is worth enabling.
    """
    enabled = envs.VLLM_KIMI_K3_SHARD_SP_SHARED_EXPERT
    if not (use_sequence_parallel and eligible and enabled):
        return False
    tp_size = get_tensor_model_parallel_world_size()
    return (
        tp_size > 1 and intermediate_size % tp_size == 0 and hidden_size % tp_size == 0
    )


def can_shard_sequence_parallel_shared_expert(vllm_config: VllmConfig) -> bool:
    """Whether the active MoE backend preserves the SP shared-expert contract.

    MegaMoE invokes the shared expert directly. DeepEP v2, FlashInfer RDMA, and
    AllGather/ReduceScatter invoke it through `MoERunner`, and their EP combine
    returns the routed output in the local sequence-sharded layout (with
    `SharedExperts._disable_shared_experts_overlap` forcing synchronous
    `NO_OVERLAP` when `shard_sequence_parallel=True`), so the shared expert can
    use the same all-gather/partial-GEMM/reduce-scatter implementation.
    """
    return (
        vllm_config.kernel_config.moe_backend == "deep_gemm_mega_moe"
        or vllm_config.parallel_config.all2all_backend
        in ("deepep_v2", "flashinfer_rdma", "allgather_reducescatter")
    )


def maybe_init_gemm_rs_ar(vllm_config: VllmConfig, use_sequence_parallel: bool) -> bool:
    # Both feature flags may be enabled; the worker's static SP topology binds
    # its singleton to exactly one mode.
    all_reduce = not use_sequence_parallel
    mode = "GEMM-AR" if all_reduce else "GEMM-RS"
    enabled = envs.VLLM_KIMI_K3_GEMM_AR if all_reduce else envs.VLLM_ENABLE_GEMM_RS
    if not enabled:
        return False

    # The kernel module pulls in cute_dsl, so import it only once the flag
    # asks for it.
    from vllm.model_executor.kernels.linear.cute_dsl.gemm_rs_ar import (
        maybe_init_gemm_rs_ar as maybe_init_shared_gemm_rs_ar,
    )

    config = vllm_config.model_config.hf_text_config
    if not maybe_init_shared_gemm_rs_ar(
        vllm_config, N=config.hidden_size, all_reduce=all_reduce
    ):
        return False
    flag = "VLLM_KIMI_K3_GEMM_AR" if all_reduce else "VLLM_ENABLE_GEMM_RS"
    logger.info_once("To disable %s, set %s=0.", mode, flag)
    return True


def _sp_all_gather_hidden_list(
    tensors: list[torch.Tensor],
    full_num_tokens: int,
) -> list[torch.Tensor]:
    """All-gather SP-sharded hidden tensors, splitting when a packed buffer
    would exceed the PCIe DMA ring limit and fall back to NCCL RING."""
    assert tensors
    if len(tensors) == 1:
        return [sp_all_gather(tensors[0])[:full_num_tokens]]

    tp_group = get_tp_group()
    tp_size = tp_group.world_size
    single_bytes = max(t.nbytes for t in tensors) * tp_size
    packed_bytes = sum(t.nbytes for t in tensors) * tp_size
    comm = getattr(tp_group, "device_communicator", None)
    ring = getattr(comm, "pcie_dma_ring", None) if comm is not None else None
    max_dma_bytes = (
        int(ring.max_numel) * 2
        if ring is not None and not getattr(ring, "disabled", False)
        else None
    )
    if max_dma_bytes is not None:
        split = packed_bytes > max_dma_bytes and single_bytes <= max_dma_bytes
    else:
        split = packed_bytes > (64 << 20) and full_num_tokens >= 1024

    if split:
        return [sp_all_gather(t.contiguous())[:full_num_tokens] for t in tensors]

    split_sizes = [t.shape[-1] for t in tensors]
    packed = torch.cat(tensors, dim=-1)
    gathered = sp_all_gather(packed)[:full_num_tokens]
    return list(gathered.split(split_sizes, dim=-1))


def _abort_pending_combine_comm_only(pending: Any) -> None:
    """Exception-path wait: order stream after the underlying RDMA event
    without launching deferred tail GEMMs that could fail/mask OOM."""
    ev = getattr(pending, "done_event", None)
    abort_fn = getattr(ev, "abort_wait", None)
    if callable(abort_fn):
        abort_fn()
    else:
        wait_pending_chunk_combine(pending)


def _attn_res_with_pending_combine(
    prefix_sum: torch.Tensor,
    delta: torch.Tensor | None,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    qk_weight: torch.Tensor,
    output_norm_weight: torch.Tensor | None,
    *,
    num_blocks: int,
    block_write_idx: int,
    eps: float,
    output_norm_eps: float,
) -> torch.Tensor:
    """Run ``attn_res``, overlapping rows ``[:ready_rows]`` with any deferred
    final-chunk RDMA MoE combine targeting ``delta``."""
    if delta is None:
        flush_pending_chunk_combine()
        return attn_res(
            prefix_sum,
            delta,
            residual,
            norm_weight,
            qk_weight,
            output_norm_weight,
            num_blocks=num_blocks,
            block_write_idx=block_write_idx,
            eps=eps,
            output_norm_eps=output_norm_eps,
        )
    pending = pop_pending_chunk_combine(delta)
    if pending is None:
        return attn_res(
            prefix_sum,
            delta,
            residual,
            norm_weight,
            qk_weight,
            output_norm_weight,
            num_blocks=num_blocks,
            block_write_idx=block_write_idx,
            eps=eps,
            output_norm_eps=output_norm_eps,
        )
    # Single ownership scope from pop through wait: ANY failure (shape check,
    # OOM in new_empty, or head kernel error) waits the underlying RDMA event
    # without launching tail GEMMs.
    waited = False
    try:
        num_tokens = prefix_sum.shape[0]
        ready_rows = pending.ready_rows
        cand_delta2 = getattr(pending, "delta2", None)
        delta2_invalid = cand_delta2 is not None and not (
            isinstance(cand_delta2, torch.Tensor)
            and cand_delta2.shape == delta.shape
            and cand_delta2.dtype == delta.dtype == prefix_sum.dtype
            and cand_delta2.device == delta.device
            and cand_delta2.is_contiguous()
            and callable(getattr(pending.done_event, "claim_delta2", None))
        )
        # Never bypass SM100/SM103 native CUDA `kimi_k3_attn_res` via Triton
        # `out=`, and keep both Triton slices in the same >=256 reduction regime.
        min_split_rows = 256
        if (
            delta2_invalid
            or not (min_split_rows <= ready_rows <= num_tokens - min_split_rows)
            or not prefix_sum.is_contiguous()
            or not delta.is_contiguous()
            or delta.shape[0] != num_tokens
            or residual.ndim != 3
            or residual.shape[0] != num_tokens
            or uses_native_sm100_attn_res(
                prefix_sum,
                delta,
                residual,
                num_blocks=num_blocks,
                block_write_idx=block_write_idx,
            )
            or in_piecewise_cudagraph()
            or in_cudagraph_capture_or_warmup()
            or torch.compiler.is_compiling()
        ):
            wait_pending_chunk_combine(pending)
            waited = True
            return attn_res(
                prefix_sum,
                delta,
                residual,
                norm_weight,
                qk_weight,
                output_norm_weight,
                num_blocks=num_blocks,
                block_write_idx=block_write_idx,
                eps=eps,
                output_norm_eps=output_norm_eps,
            )
        out = prefix_sum.new_empty(prefix_sum.shape)
        fused_delta2: torch.Tensor | None = None
        if cand_delta2 is not None:
            if not pending.done_event.claim_delta2():
                wait_pending_chunk_combine(pending)
                waited = True
                return attn_res(
                    prefix_sum,
                    delta,
                    residual,
                    norm_weight,
                    qk_weight,
                    output_norm_weight,
                    num_blocks=num_blocks,
                    block_write_idx=block_write_idx,
                    eps=eps,
                    output_norm_eps=output_norm_eps,
                    out=out,
                )
            fused_delta2 = cand_delta2
        if fused_delta2 is not None:
            attn_res(
                prefix_sum[:ready_rows],
                delta[:ready_rows],
                residual[:ready_rows],
                norm_weight,
                qk_weight,
                output_norm_weight,
                num_blocks=num_blocks,
                block_write_idx=block_write_idx,
                eps=eps,
                output_norm_eps=output_norm_eps,
                delta2=fused_delta2[:ready_rows],
                out=out[:ready_rows],
            )
        else:
            attn_res(
                prefix_sum[:ready_rows],
                delta[:ready_rows],
                residual[:ready_rows],
                norm_weight,
                qk_weight,
                output_norm_weight,
                num_blocks=num_blocks,
                block_write_idx=block_write_idx,
                eps=eps,
                output_norm_eps=output_norm_eps,
                out=out[:ready_rows],
            )
        wait_pending_chunk_combine(pending)
        waited = True
    except BaseException:
        if not waited:
            _abort_pending_combine_comm_only(pending)
        raise
    if fused_delta2 is not None:
        attn_res(
            prefix_sum[ready_rows:],
            delta[ready_rows:],
            residual[ready_rows:],
            norm_weight,
            qk_weight,
            output_norm_weight,
            num_blocks=num_blocks,
            block_write_idx=block_write_idx,
            eps=eps,
            output_norm_eps=output_norm_eps,
            delta2=fused_delta2[ready_rows:],
            out=out[ready_rows:],
        )
    else:
        attn_res(
            prefix_sum[ready_rows:],
            delta[ready_rows:],
            residual[ready_rows:],
            norm_weight,
            qk_weight,
            output_norm_weight,
            num_blocks=num_blocks,
            block_write_idx=block_write_idx,
            eps=eps,
            output_norm_eps=output_norm_eps,
            out=out[ready_rows:],
        )
    return out


def _enable_kimi_defer_last_combine(
    layers: Iterable[nn.Module],
    *,
    use_sequence_parallel: bool,
    tp_size: int,
    compilation_mode: CompilationMode,
    cudagraph_mode: CUDAGraphMode,
    defer_mode: int | None = None,
    fuse_moe_add: bool | None = None,
) -> None:
    """Opt Kimi-K3 layers into chunk-pipeline ``C(last)`` deferral when
    explicitly requested via ``VLLM_KIMI_K3_DEFER_LAST_COMBINE`` (1=Phase 1,
    2=Phase 1+2, 3=Phase 1+2+3 next-layer attention projection overlap),
    pure eager execution (``CompilationMode.NONE`` and
    ``CUDAGraphMode.NONE``), and SP/TP=1."""
    mode = (
        int(envs.VLLM_KIMI_K3_DEFER_LAST_COMBINE)
        if defer_mode is None
        else int(defer_mode)
    )
    if (
        mode <= 0
        or compilation_mode != CompilationMode.NONE
        or cudagraph_mode != CUDAGraphMode.NONE
        or not (use_sequence_parallel or tp_size == 1)
    ):
        return
    enable_fuse_moe_add = (
        bool(getattr(envs, "VLLM_KIMI_K3_ATTN_RES_FUSE_MOE_ADD", False))
        and not bool(getattr(envs, "VLLM_BATCH_INVARIANT", False))
        if fuse_moe_add is None
        else bool(fuse_moe_add)
    )
    for layer in layers:
        layer._defer_last_combine_mode = mode
        moe = getattr(layer, "block_sparse_moe", None)
        experts = getattr(moe, "experts", None)
        if isinstance(experts, MoERunner):
            experts._defer_chunk_combine_separate_shared_mode = mode
            experts._defer_chunk_combine_fuse_moe_add = bool(
                mode >= 2
                and enable_fuse_moe_add
                and getattr(layer, "use_attn_res", True)
            )


class KimiMLP(nn.Module):
    """Dense / shared-expert MLP, optionally TP-sharded under sequence parallel.

    Under sequence parallelism each rank owns a distinct slice of the tokens, so
    by default both projections are replicated (`disable_tp`) and the block
    needs no collective. That makes every rank stream the entire weight to serve
    its own token shard.

    With `VLLM_KIMI_K3_SHARD_SP_SHARED_EXPERT` the weights are TP-sharded
    instead. A rank then holds only a slice of the intermediate dim, so it
    cannot finish its own tokens alone: `forward` all-gathers the full token
    set, computes this rank's partial, and reduce-scatters. The reduce-scatter
    sums across TP and restores the sequence sharding in one collective, so the
    block still ends with one collective per direction.
    """

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
        quant_config: QuantizationConfig | None = None,
        reduce_results: bool = True,
        use_sequence_parallel: bool = False,
        can_shard_sequence_parallel: bool = False,
        run_gemm_rs_ar: bool = False,
        prefix: str = "",
        activation_situ_beta: float | None = None,
        activation_situ_linear_beta: float | None = None,
    ) -> None:
        super().__init__()

        self.shard_sequence_parallel = shard_sequence_parallel_mlp(
            hidden_size,
            intermediate_size,
            use_sequence_parallel,
            can_shard_sequence_parallel,
        )
        replicate = use_sequence_parallel and not self.shard_sequence_parallel

        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size] * 2,
            bias=False,
            quant_config=quant_config,
            disable_tp=replicate,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            # Sharded sequence parallel reduces via the reduce-scatter in
            # forward(), which also restores the sequence sharding.
            reduce_results=False if self.shard_sequence_parallel else reduce_results,
            disable_tp=replicate,
            prefix=f"{prefix}.down_proj",
        )
        self.gemm_rs_ar = None
        # RS requires sequence sharding; AR operates on replicated tokens.
        use_gemm_rs_ar = self.shard_sequence_parallel or (
            not use_sequence_parallel and reduce_results
        )
        if use_gemm_rs_ar and run_gemm_rs_ar:
            from vllm.model_executor.kernels.linear.cute_dsl.gemm_rs_ar import (
                get_gemm_rs_ar,
            )

            gemm_rs_ar = get_gemm_rs_ar()
            if gemm_rs_ar.can_run(self.down_proj):
                self.gemm_rs_ar = gemm_rs_ar
            else:
                gemm_rs_ar.warn_incompatible_projection()
        if hidden_act == "silu":
            self.act_fn = SiluAndMul()
        elif hidden_act == "situ":
            self.act_fn = SituAndMul(
                beta=activation_situ_beta or 1.0,
                linear_beta=activation_situ_linear_beta,
            )
        else:
            raise ValueError(
                f"Unsupported activation: {hidden_act}. "
                "Only silu and situ are supported."
            )
        self._down_proj_padded_k = 0
        self._can_fuse_down_proj_mxfp8 = False
        self._can_fuse_down_proj_humming_mxfp8 = False
        self._can_fuse_gate_up_mxfp8_input = False
        self._can_sp_ag_gate_up_mxfp8 = False
        self._humming_down_act_params: Any = None
        self._skip_output_collective = False

    @contextmanager
    def _defer_output_collective(self):
        """Temporarily omit the trailing `sp_reduce_scatter` or `down_proj`
        `all_reduce` so the unreduced partial can fuse into the next AttnRes."""
        prev_skip = getattr(self, "_skip_output_collective", False)
        orig_reduce = getattr(self.down_proj, "reduce_results", False)
        self._skip_output_collective = True
        if not self.shard_sequence_parallel and orig_reduce:
            self.down_proj.reduce_results = False
        try:
            yield
        finally:
            self._skip_output_collective = prev_skip
            if not self.shard_sequence_parallel and orig_reduce:
                self.down_proj.reduce_results = orig_reduce

    def process_weights_after_loading(self) -> None:
        padded_k_weight = getattr(self.down_proj, "b12x_mxfp8_padded_k_weight", None)
        self._down_proj_padded_k = (
            int(padded_k_weight.in_features) if padded_k_weight is not None else 0
        )
        self._can_fuse_down_proj_mxfp8 = False
        self._can_fuse_down_proj_humming_mxfp8 = False
        self._can_fuse_gate_up_mxfp8_input = False
        self._can_sp_ag_gate_up_mxfp8 = False
        self._humming_down_act_params = None
        allow_flashinfer_cutlass = getattr(
            envs, "VLLM_SM120_FLASHINFER_CUTLASS_MXFP8_FUSE", None
        )
        decode_attn_res_fuse = bool(
            getattr(envs, "VLLM_KIMI_K3_SM120_DECODE_ATTN_RES_FUSE", False)
            or getattr(envs, "VLLM_KIMI_K3_SM120_IPC_ATTN_RES_FUSE", False)
        )
        sp_ag_mxfp8 = getattr(envs, "VLLM_KIMI_K3_SM120_SP_AG_MXFP8", False)
        if (
            (
                (decode_attn_res_fuse and not self.shard_sequence_parallel)
                or (sp_ag_mxfp8 and self.shard_sequence_parallel)
            )
            and getattr(self.gate_up_proj, "bias", None) is None
            and not getattr(self.gate_up_proj, "requires_unquantized_input", False)
            and current_platform.is_cuda()
            and current_platform.is_device_capability_family(120)
        ):
            from vllm.model_executor.layers.fusion.mxfp8_swizzled import (
                swizzled_mxfp8_in_features,
            )

            if (
                swizzled_mxfp8_in_features(
                    self.gate_up_proj,
                    allow_flashinfer_cutlass=allow_flashinfer_cutlass,
                )
                == 7168
            ):
                self.gate_up_proj.prequantized_input = True
                if self.shard_sequence_parallel:
                    self._can_sp_ag_gate_up_mxfp8 = True
                else:
                    self._can_fuse_gate_up_mxfp8_input = True
        allow_padded_k_mxfp8 = (
            envs.VLLM_SHARED_EXPERTS_SILU_MXFP8_PAD_K
            and self._down_proj_padded_k > 0
            and padded_k_weight is not None
        )
        if (
            envs.VLLM_PREFILL_QUANT_FUSION
            and envs.VLLM_SHARED_EXPERTS_SILU_MXFP8
            and (self._down_proj_padded_k == 0 or allow_padded_k_mxfp8)
            and self.gemm_rs_ar is None
            and type(self.down_proj) is RowParallelLinear
            and self.down_proj.input_is_parallel
            and self.down_proj.bias is None
            and not getattr(self.down_proj, "requires_unquantized_input", False)
            and isinstance(self.act_fn, (SiluAndMul, SituAndMul))
            and current_platform.is_cuda()
            and current_platform.is_device_capability_family(120)
        ):
            from vllm.model_executor.kernels.linear.mxfp4.humming import (
                HummingMxFp4LinearKernel,
            )
            from vllm.model_executor.kernels.linear.mxfp8.b12x import (
                B12xMxfp8LinearKernel,
            )
            from vllm.model_executor.layers.fusion.mxfp8_swizzled import (
                swizzled_mxfp8_in_features,
            )

            packed_down = getattr(self.down_proj, "b12x_mxfp8_packed_weight", None)
            down_kernel = getattr(
                getattr(self.down_proj, "quant_method", None), "kernel", None
            )
            down_in = int(getattr(packed_down, "in_features", 0))
            padded_ok = (
                allow_padded_k_mxfp8
                and down_in > 0
                and down_in % 32 == 0
                and self._down_proj_padded_k >= down_in
                and self._down_proj_padded_k % 128 == 0
                and int(getattr(padded_k_weight, "in_features", 0))
                == self._down_proj_padded_k
                and int(getattr(padded_k_weight, "padded_in_features", 0))
                == self._down_proj_padded_k
            )
            if swizzled_mxfp8_in_features(
                self.down_proj,
                allow_flashinfer_cutlass=allow_flashinfer_cutlass,
            ) is not None or (
                packed_down is not None
                and type(down_kernel) is B12xMxfp8LinearKernel
                and padded_ok
            ):
                self.down_proj.prequantized_input = True
                self._can_fuse_down_proj_mxfp8 = True
            elif (
                type(down_kernel) is HummingMxFp4LinearKernel
                and down_kernel.supports_prequantized_humming_mxfp8(self.down_proj)
            ):
                from vllm.model_executor.layers.quantization.utils.humming.masked_activation import (  # noqa: E501
                    MaskedActivationParams,
                )

                if isinstance(self.act_fn, SituAndMul):
                    if float(self.act_fn.beta) > 0.0:
                        linear_beta = self.act_fn.linear_beta
                        clamped = linear_beta is not None and float(linear_beta) > 0.0
                        self._humming_down_act_params = MaskedActivationParams(
                            clamped=clamped,
                            limit=float(linear_beta) if clamped else 0.0,
                            alpha=0.0,
                            beta=float(self.act_fn.beta),
                            is_situ=True,
                        )
                        self._can_fuse_down_proj_humming_mxfp8 = True
                else:
                    self._humming_down_act_params = MaskedActivationParams(
                        clamped=False,
                        limit=0.0,
                        alpha=1.0,
                        beta=0.0,
                        is_situ=False,
                    )
                    self._can_fuse_down_proj_humming_mxfp8 = True

    def _forward_gate_up_act(
        self, x: torch.Tensor | QuantizedActivation
    ) -> torch.Tensor | QuantizedActivation:
        from vllm.model_executor.kernels.linear.decode_gemv import SM12X_DECODE_GEMV

        num_rows = (
            int(x.data.shape[0])
            if isinstance(x, QuantizedActivation)
            else int(x.shape[0])
        )
        padded_k_mxfp8 = (
            self._down_proj_padded_k > 0 and envs.VLLM_SHARED_EXPERTS_SILU_MXFP8_PAD_K
        )
        allow_small_m = bool(
            getattr(envs, "VLLM_SM120_SITU_MXFP8_ALLOW_SMALL_M", False)
        )
        if allow_small_m and isinstance(self.act_fn, SituAndMul):
            from vllm.model_executor.kernels.linear.decode_gemv import (
                linear_uses_decode_gemv,
            )

            rows_eligible = num_rows > 0 and not linear_uses_decode_gemv(
                self.down_proj, num_rows
            )
        else:
            rows_eligible = num_rows > SM12X_DECODE_GEMV.max_rows
        use_fused_act_mxfp8 = (
            self._can_fuse_down_proj_mxfp8
            and envs.VLLM_PREFILL_QUANT_FUSION
            and envs.VLLM_SHARED_EXPERTS_SILU_MXFP8
            and (self._down_proj_padded_k == 0 or padded_k_mxfp8)
            and self.gemm_rs_ar is None
            and rows_eligible
            and not torch.compiler.is_compiling()
            and not envs.VLLM_BATCH_INVARIANT
        )
        fused_padded_w = self._down_proj_padded_k if padded_k_mxfp8 else 0
        if (
            envs.VLLM_PREFILL_POST_GEMM_QUANT
            and use_fused_act_mxfp8
            and num_rows >= 9216
            and not getattr(self.gate_up_proj, "requires_unquantized_input", False)
            and not getattr(self.gate_up_proj, "gather_output", False)
        ):
            from vllm.model_executor.kernels.linear.mxfp8.b12x import (
                try_l2_striped_gate_up_silu_mxfp8,
            )

            if isinstance(self.act_fn, SituAndMul):
                striped_act = try_l2_striped_gate_up_silu_mxfp8(
                    self.gate_up_proj,
                    x,
                    situ=True,
                    situ_beta=self.act_fn.beta,
                    situ_linear_beta=self.act_fn.linear_beta,
                    padded_width=fused_padded_w,
                )
            else:
                striped_act = try_l2_striped_gate_up_silu_mxfp8(
                    self.gate_up_proj,
                    x,
                    clamped=False,
                    padded_width=fused_padded_w,
                )
            if striped_act is not None:
                return striped_act

        gate_up, _ = self.gate_up_proj(x)
        valid_fused_width = (
            gate_up.ndim == 2
            and gate_up.shape[1] % 64 == 0
            and self._down_proj_padded_k >= gate_up.shape[1] // 2
            and self._down_proj_padded_k % 128 == 0
            if padded_k_mxfp8
            else (gate_up.ndim == 2 and gate_up.shape[1] % 256 == 0)
        )
        if (
            use_fused_act_mxfp8
            and gate_up.is_cuda
            and gate_up.dtype == torch.bfloat16
            and gate_up.is_contiguous()
            and valid_fused_width
        ):
            from vllm.model_executor.layers.quantization.utils.mxfp8_activation import (
                is_situ_and_mul_mxfp8_swizzled_warmed,
                silu_and_mul_mxfp8_swizzled,
                situ_and_mul_mxfp8_swizzled,
            )

            if isinstance(self.act_fn, SituAndMul):
                n = gate_up.shape[1] // 2
                padded_n = fused_padded_w if fused_padded_w > 0 else n
                if (
                    not in_cudagraph_capture_or_warmup()
                    or is_situ_and_mul_mxfp8_swizzled_warmed(
                        gate_up.device,
                        n,
                        padded_n,
                        self.act_fn.linear_beta is not None,
                    )
                ):
                    return situ_and_mul_mxfp8_swizzled(
                        gate_up,
                        beta=self.act_fn.beta,
                        linear_beta=self.act_fn.linear_beta,
                        padded_width=fused_padded_w,
                    )
            else:
                return silu_and_mul_mxfp8_swizzled(
                    gate_up,
                    clamped=False,
                    padded_width=fused_padded_w,
                )
        if (
            getattr(self, "_can_fuse_down_proj_humming_mxfp8", False)
            and getattr(self, "_humming_down_act_params", None) is not None
            and envs.VLLM_PREFILL_QUANT_FUSION
            and envs.VLLM_SHARED_EXPERTS_SILU_MXFP8
            and self.gemm_rs_ar is None
            and num_rows > SM12X_DECODE_GEMV.max_rows
            and not torch.compiler.is_compiling()
            and not in_cudagraph_capture_or_warmup()
            and not envs.VLLM_BATCH_INVARIANT
            and gate_up.is_cuda
            and gate_up.dtype == torch.bfloat16
            and gate_up.ndim == 2
            and gate_up.is_contiguous()
            and gate_up.shape[1] % 64 == 0
        ):
            from vllm.model_executor.layers.quantization.utils.humming.masked_activation import (  # noqa: E501
                contiguous_gated_activation_mxfp8,
            )
            from vllm.model_executor.layers.quantization.utils.quant_utils import (
                kMxfp8Dynamic,
            )

            rows, width = gate_up.shape
            n = width // 2
            packed_groups = (n // 32 + 3) // 4
            out_fp8 = torch.empty(
                (rows, n), dtype=torch.float8_e4m3fn, device=gate_up.device
            )
            group_scales = torch.empty(
                (rows, packed_groups), dtype=torch.int32, device=gate_up.device
            )
            contiguous_gated_activation_mxfp8(
                gate_up, out_fp8, group_scales, self._humming_down_act_params
            )
            return QuantizedActivation(
                data=out_fp8,
                scale=group_scales,
                orig_dtype=gate_up.dtype,
                orig_shape=torch.Size((rows, n)),
                quant_key=kMxfp8Dynamic,
            )
        return self.act_fn(gate_up)

    def can_consume_prequantized_mxfp8(self, hidden_states: torch.Tensor) -> bool:
        """Whether `_post_attn_norm` may fuse swizzled MXFP8 quantization into
        AttnRes for this dense `KimiMLP` on SM120 decode (CUDA-Graph safe)."""
        if not (
            (
                envs.VLLM_KIMI_K3_SM120_DECODE_ATTN_RES_FUSE
                or getattr(envs, "VLLM_KIMI_K3_SM120_IPC_ATTN_RES_FUSE", False)
            )
            and getattr(self, "_can_fuse_gate_up_mxfp8_input", False)
            and not getattr(self, "shard_sequence_parallel", False)
            and hidden_states.is_cuda
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.ndim == 2
            and 0 < hidden_states.shape[0] <= 256
            and hidden_states.shape[1] == 7168
            and hidden_states.is_contiguous()
            and current_platform.is_cuda()
            and current_platform.is_device_capability(120)
            and not torch.compiler.is_compiling()
            and not envs.VLLM_BATCH_INVARIANT
        ):
            return False
        from vllm.model_executor.kernels.linear.decode_gemv import (
            linear_uses_decode_gemv,
        )

        return not linear_uses_decode_gemv(self.gate_up_proj, hidden_states.shape[0])

    @property
    def tp_all_gather_widths(self) -> tuple[tuple[int, torch.dtype], ...]:
        """Packed int32 row width when sharded SP MLP uses MXFP8 SP all-gather."""
        if (
            getattr(self, "shard_sequence_parallel", False)
            and getattr(self, "_can_sp_ag_gate_up_mxfp8", False)
            and getattr(envs, "VLLM_KIMI_K3_SM120_SP_AG_MXFP8", False)
            and not getattr(envs, "VLLM_BATCH_INVARIANT", False)
        ):
            from vllm.models.kimi_k3.nvidia.ops.sp_ag_mxfp8 import (
                packed_mxfp8_i32_cols,
            )

            return ((packed_mxfp8_i32_cols(7168), torch.int32),)
        return ()

    def _can_sp_ag_mxfp8(self, x: torch.Tensor) -> bool:
        """Whether this TP-sharded SP `KimiMLP` may pack MXFP8 locally before
        `sp_all_gather` (CUDA-Graph safe on SM120 decode)."""
        if not (
            getattr(envs, "VLLM_KIMI_K3_SM120_SP_AG_MXFP8", False)
            and getattr(self, "_can_sp_ag_gate_up_mxfp8", False)
            and getattr(self, "shard_sequence_parallel", False)
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and x.ndim == 2
            and 0 < x.shape[0] <= 256
            and x.shape[1] == 7168
            and x.is_contiguous()
            and current_platform.is_cuda()
            and current_platform.is_device_capability(120)
            and not torch.compiler.is_compiling()
            and not envs.VLLM_BATCH_INVARIANT
        ):
            return False
        from vllm.model_executor.kernels.linear.decode_gemv import (
            linear_uses_decode_gemv,
        )

        full_rows = x.shape[0] * get_tensor_model_parallel_world_size()
        return not linear_uses_decode_gemv(self.gate_up_proj, full_rows)

    def supports_split_forward(self, *, allow_sp_sharded: bool = False) -> bool:
        """Whether this MLP can split into `forward_gate_up_act` (w13 + act)
        and `forward_down_proj` (w2) with identical kernels and 1.0x weight
        reads. When `allow_sp_sharded=True`, TP-sharded SP MLPs
        (`shard_sequence_parallel=True`, `gemm_rs_ar is None`) are also
        splittable (`sp_all_gather + gate_up + act` -> `down_proj +
        sp_reduce_scatter`)."""
        if self.gemm_rs_ar is not None:
            return False
        if self.shard_sequence_parallel:
            return bool(allow_sp_sharded)
        return not (
            getattr(self.down_proj, "reduce_results", False)
            and getattr(self.down_proj, "tp_size", 1) > 1
        )

    def forward_gate_up_act(
        self,
        x: torch.Tensor | QuantizedActivation,
        *,
        allow_sp_sharded: bool = False,
    ) -> torch.Tensor | QuantizedActivation:
        """Phase 1 of split shared-expert overlap: optional SP all-gather
        (including MXFP8 packing when eligible) + `gate_up_proj` + activation
        (+ fused MXFP8 pre-quantization when eligible)."""
        assert allow_sp_sharded or not self.shard_sequence_parallel, (
            "KimiMLP.forward_gate_up_act does not support shard_sequence_parallel."
        )
        if self.shard_sequence_parallel:
            assert isinstance(x, torch.Tensor)
            if self._can_sp_ag_mxfp8(x):
                from vllm.models.kimi_k3.nvidia.ops.sp_ag_mxfp8 import (
                    pack_mxfp8_rows_i32,
                    sp_all_gather_packed_mxfp8,
                )

                packed_i32 = pack_mxfp8_rows_i32(x)
                full_rows = x.shape[0] * get_tensor_model_parallel_world_size()
                x, _ = sp_all_gather_packed_mxfp8(
                    packed_i32,
                    full_rows,
                    x.shape[1],
                    x.dtype,
                )
            else:
                x = sp_all_gather(x)
        return self._forward_gate_up_act(x)

    def forward_down_proj(
        self,
        x: torch.Tensor | QuantizedActivation,
        *,
        allow_sp_sharded: bool = False,
    ) -> torch.Tensor:
        """Phase 2 of split shared-expert overlap: `down_proj` (w2) + optional
        SP reduce-scatter."""
        assert (
            allow_sp_sharded or not self.shard_sequence_parallel
        ) and self.gemm_rs_ar is None, (
            "KimiMLP.forward_down_proj does not support shard_sequence_parallel "
            "or gemm_rs_ar."
        )
        out, _ = self.down_proj(x)
        if self.shard_sequence_parallel and not getattr(
            self, "_skip_output_collective", False
        ):
            out = sp_reduce_scatter(out)
        return out

    def forward(self, x: torch.Tensor | QuantizedActivation):
        if self.shard_sequence_parallel:
            # Each rank holds a weight shard but only its own tokens, so it
            # cannot finish those tokens alone: gather the full token set,
            # compute this rank's partial for all of them, then reduce-scatter,
            # which sums across TP and restores the sequence sharding.
            assert isinstance(x, torch.Tensor)
            if self._can_sp_ag_mxfp8(x):
                from vllm.models.kimi_k3.nvidia.ops.sp_ag_mxfp8 import (
                    pack_mxfp8_rows_i32,
                    sp_all_gather_packed_mxfp8,
                )

                packed_i32 = pack_mxfp8_rows_i32(x)
                full_rows = x.shape[0] * get_tensor_model_parallel_world_size()
                x, _ = sp_all_gather_packed_mxfp8(
                    packed_i32,
                    full_rows,
                    x.shape[1],
                    x.dtype,
                )
            else:
                x = sp_all_gather(x)
        x = self._forward_gate_up_act(x)

        skip_collective = getattr(self, "_skip_output_collective", False)
        if (
            not skip_collective
            and self.gemm_rs_ar is not None
            and self.gemm_rs_ar.should_run(x)
        ):
            return self.gemm_rs_ar.apply(x, self.down_proj)

        x, _ = self.down_proj(x)
        if self.shard_sequence_parallel and not skip_collective:
            x = sp_reduce_scatter(x)
        return x


class KimiRoutedOutputTransform(nn.Module):
    supports_direct_out: bool = True
    supports_cublas_overlap_out: bool = True

    def __init__(
        self,
        norm: RMSNorm | None,
        up_proj: ReplicatedLinear,
    ) -> None:
        super().__init__()
        self.norm = norm
        self.up_proj = up_proj
        self._can_fuse_norm_mxfp8 = False
        self._fused_norm_in_features = 0

    def process_weights_after_loading(self) -> None:
        self._can_fuse_norm_mxfp8 = False
        self._fused_norm_in_features = 0
        if (
            not envs.VLLM_PREFILL_QUANT_FUSION
            or self.norm is None
            or type(self.norm) is not RMSNorm
            or not getattr(self.norm, "has_weight", False)
            or getattr(self.norm, "weight", None) is None
            or getattr(self.norm, "variance_size_override", None) is not None
            or getattr(self.up_proj, "bias", None) is not None
            or getattr(self.up_proj, "requires_unquantized_input", False)
            or not current_platform.is_cuda()
            or not current_platform.is_device_capability(120)
        ):
            return
        from vllm.model_executor.layers.fusion.mxfp8_swizzled import (
            swizzled_mxfp8_in_features,
        )

        in_feat = swizzled_mxfp8_in_features(
            self.up_proj,
            allow_flashinfer_cutlass=getattr(
                envs, "VLLM_SM120_FLASHINFER_CUTLASS_MXFP8_FUSE", None
            ),
        )
        if (
            in_feat is None
            or in_feat > 16384
            or int(self.norm.weight.shape[0]) != in_feat
        ):
            return
        self.up_proj.prequantized_input = True
        self._can_fuse_norm_mxfp8 = True
        self._fused_norm_in_features = in_feat

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None = None,
        *,
        out: torch.Tensor | None = None,
        prefer_cublas_mxfp8: bool = False,
    ) -> torch.Tensor:
        """Project the routed latent back to the hidden dim.

        Args:
            hidden_states: Routed expert output in latent space.
            residual: Optional tensor of the up-projection's output shape to
                accumulate into. Unquantized projections fuse the addition
                into the GEMM epilogue.
            out: Optional contiguous destination buffer to write into directly
                when ``residual is None`` (zero copy for MXFP8 / unquantized
                ``up_proj``).
            prefer_cublas_mxfp8: When True alongside
                ``VLLM_SM120_DEFER_COMBINE_CUBLAS_MXFP8=1`` (during deferred
                ``C(last)`` overlap), prefer non-persistent cuBLASLt MXFP8 so
                ``up_proj`` co-resides on the 156 free SMs instead of
                serializing persistent CUTLASS/b12x CTAs against 32-SM GreenCtx.

        """
        want_cublas_overlap = bool(
            prefer_cublas_mxfp8
            and residual is None
            and getattr(envs, "VLLM_SM120_DEFER_COMBINE_CUBLAS_MXFP8", False)
        )

        def _try_up_proj_cublas(
            x_in: torch.Tensor | QuantizedActivation,
            dst: torch.Tensor | None,
        ) -> torch.Tensor | None:
            if not want_cublas_overlap:
                return None
            from vllm.model_executor.layers.fusion.mxfp8_swizzled import (
                apply_cublas_mxfp8_overlap_out,
                supports_cublas_mxfp8_overlap_linear,
            )

            if dst is not None:
                return (
                    dst
                    if apply_cublas_mxfp8_overlap_out(self.up_proj, x_in, dst)
                    else None
                )
            if not supports_cublas_mxfp8_overlap_linear(self.up_proj):
                return None
            n_out = getattr(self.up_proj, "output_size_per_partition", None)
            if n_out is None:
                return None
            m_rows = (
                int(x_in.orig_shape[0])
                if isinstance(x_in, QuantizedActivation)
                else int(x_in.shape[0])
            )
            out_buf = hidden_states.new_empty((m_rows, int(n_out)))
            if apply_cublas_mxfp8_overlap_out(self.up_proj, x_in, out_buf):
                return out_buf
            return None

        if (
            getattr(self, "_can_fuse_norm_mxfp8", False)
            and self.norm is not None
            and envs.VLLM_PREFILL_QUANT_FUSION
            and hidden_states.is_cuda
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.ndim == 2
            and hidden_states.is_contiguous()
            and hidden_states.shape[1] == self._fused_norm_in_features
            and not torch.compiler.is_compiling()
            and not in_cudagraph_capture_or_warmup()
            and not envs.VLLM_BATCH_INVARIANT
        ):
            from vllm.model_executor.kernels.linear.decode_gemv import (
                SM12X_DECODE_GEMV,
            )

            if hidden_states.shape[0] > SM12X_DECODE_GEMV.max_rows:
                from vllm.model_executor.layers.quantization.utils.mxfp8_activation import (  # noqa: E501
                    rms_norm_mxfp8_swizzled,
                )

                q_act = rms_norm_mxfp8_swizzled(
                    hidden_states,
                    self.norm.weight,
                    self.norm.variance_epsilon,
                )
                cublas_res = _try_up_proj_cublas(q_act, out)
                if cublas_res is not None:
                    return cublas_res
                if residual is None and out is not None:
                    try:
                        from vllm.model_executor.kernels.linear.mxfp8.b12x import (
                            run_b12x_mxfp8_prequantized_out,
                        )
                    except ImportError:
                        run_b12x_mxfp8_prequantized_out = None
                    if run_b12x_mxfp8_prequantized_out is not None and (
                        run_b12x_mxfp8_prequantized_out(self.up_proj, q_act, out)
                    ):
                        return out
                    if getattr(envs, "VLLM_SM120_FLASHINFER_CUTLASS_MXFP8_FUSE", False):
                        from vllm.model_executor.layers.fusion.mxfp8_swizzled import (
                            run_flashinfer_cutlass_mxfp8_out,
                        )

                        if run_flashinfer_cutlass_mxfp8_out(self.up_proj, q_act, out):
                            return out
                hidden_states, _ = self.up_proj(q_act)
                if residual is not None:
                    return residual.add_(hidden_states)
                if out is not None:
                    out.copy_(hidden_states)
                    return out
                return hidden_states
        if self.norm is not None:
            hidden_states = self.norm(hidden_states)
        if residual is not None and isinstance(
            self.up_proj.quant_method, UnquantizedLinearMethod
        ):
            return residual.addmm_(hidden_states, self.up_proj.weight.t())
        cublas_res = _try_up_proj_cublas(hidden_states, out)
        if cublas_res is not None:
            return cublas_res
        if residual is None and out is not None:
            if (
                isinstance(self.up_proj.quant_method, UnquantizedLinearMethod)
                and getattr(self.up_proj, "bias", None) is None
                and out.is_contiguous()
            ):
                return torch.mm(hidden_states, self.up_proj.weight.t(), out=out)
            if getattr(envs, "VLLM_SM120_FLASHINFER_CUTLASS_MXFP8_FUSE", False):
                from vllm.model_executor.layers.fusion.mxfp8_swizzled import (
                    run_flashinfer_cutlass_mxfp8_out,
                )

                if run_flashinfer_cutlass_mxfp8_out(self.up_proj, hidden_states, out):
                    return out
        hidden_states, _ = self.up_proj(hidden_states)
        if residual is not None:
            return residual.add_(hidden_states)
        if out is not None:
            out.copy_(hidden_states)
            return out
        return hidden_states


def make_kimi_k3_mega_moe_expert_params_mapping(
    num_experts: int,
) -> list[tuple[str, str, int, str]]:
    mapping = []
    for expert_id in range(num_experts):
        for shard_id in ("w1", "w2", "w3"):
            param_prefix = "w13" if shard_id in ("w1", "w3") else "w2"
            for suffix in ("weight_packed", "weight_scale"):
                param_suffix = "weight" if suffix == "weight_packed" else suffix
                mapping.append(
                    (
                        f"experts.{param_prefix}_{param_suffix}",
                        f"experts.{expert_id}.{shard_id}.{suffix}",
                        expert_id,
                        shard_id,
                    )
                )
    return mapping


def mega_moe_expert_counts(
    num_experts: int,
    ep_size: int,
    parallel_config: ParallelConfig,
    register_with_eplb: bool,
) -> tuple[int, int, int]:
    """Redundant, physical and per-EP-rank expert counts of a MegaMoE layer.

    A layer the model registers with EPLB holds `num_redundant_experts` physical
    replicas beyond its logical experts; any other layer, such as the MTP
    block's, holds only the logical experts.
    """
    num_redundant_experts = (
        (parallel_config.eplb_config.num_redundant_experts or 0)
        if register_with_eplb
        else 0
    )
    num_physical_experts = num_experts + num_redundant_experts
    if num_physical_experts % ep_size != 0:
        raise ValueError(
            f"Kimi K3 physical experts {num_physical_experts} "
            f"(num_experts={num_experts} + num_redundant_experts="
            f"{num_redundant_experts}) must be divisible by EP size {ep_size}."
        )
    return num_redundant_experts, num_physical_experts, num_physical_experts // ep_size


class KimiMoE(nn.Module):
    def __init__(
        self,
        config: KimiLinearConfig,
        vllm_config: VllmConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        layer_idx: int = 0,
        use_sequence_parallel: bool = False,
        run_gemm_rs_ar: bool = False,
        register_with_eplb: bool = False,
    ):
        super().__init__()
        hidden_size = config.hidden_size
        moe_intermediate_size = config.moe_intermediate_size
        num_experts = config.num_experts
        num_experts_per_token = config.num_experts_per_token
        assert moe_intermediate_size is not None
        assert num_experts is not None
        assert num_experts_per_token is not None
        moe_renormalize = config.moe_renormalize
        routed_expert_hidden_size = config.routed_expert_hidden_size
        self.use_latent_moe = routed_expert_hidden_size is not None
        self.moe_hidden_size = (
            routed_expert_hidden_size
            if routed_expert_hidden_size is not None
            else hidden_size
        )
        self.latent_moe_use_norm = config.latent_moe_use_norm
        self.tp_size = get_tensor_model_parallel_world_size()
        self.use_sequence_parallel = use_sequence_parallel
        self.routed_scaling_factor = config.routed_scaling_factor
        self.moe_renormalize = moe_renormalize
        self.use_grouped_topk = config.use_grouped_topk
        self.num_expert_group = config.num_expert_group
        self.topk_group = config.topk_group
        self.moe_router_activation_func = config.moe_router_activation_func
        self.num_shared_experts = config.num_shared_experts
        self.layer_idx = layer_idx
        self.use_mega_moe = (
            vllm_config.kernel_config.moe_backend == "deep_gemm_mega_moe"
        )
        if self.use_mega_moe and not vllm_config.parallel_config.enable_expert_parallel:
            raise NotImplementedError(
                "Kimi K3 MegaMoE requires expert parallel. Enable it with "
                "--enable-expert-parallel."
            )
        if self.use_mega_moe and config.hidden_act != "situ":
            raise ValueError("Kimi K3 MegaMoE requires SITU activation.")
        if self.use_mega_moe and not self.use_latent_moe:
            raise ValueError("Kimi K3 MegaMoE requires latent MoE projections.")
        if self.use_mega_moe and not self.use_grouped_topk:
            raise ValueError("Kimi K3 MegaMoE requires grouped top-k routing.")
        if self.use_mega_moe and (self.num_expert_group != 1 or self.topk_group != 1):
            raise NotImplementedError(
                "Kimi K3 MegaMoE currently requires one expert group."
            )
        self.padded_moe_intermediate_size = moe_intermediate_size
        min_moe_intermediate_per_partition = getattr(
            config, "min_moe_intermediate_per_partition", 256
        )
        if self.tp_size > 1 and not vllm_config.parallel_config.enable_expert_parallel:
            moe_intermediate_per_partition = moe_intermediate_size // self.tp_size
            if moe_intermediate_per_partition < min_moe_intermediate_per_partition:
                self.padded_moe_intermediate_size = (
                    min_moe_intermediate_per_partition * self.tp_size
                )
        activation_situ_beta = (
            config.activation_situ_beta if config.hidden_act == "situ" else None
        )
        activation_situ_linear_beta = (
            config.activation_situ_linear_beta if config.hidden_act == "situ" else None
        )

        # Route with fp32 logits for numerically stable expert selection.
        self.gate = GateLinear(
            input_size=hidden_size,
            output_size=num_experts,
            bias=False,
            out_dtype=torch.float32,
            prefix=f"{prefix}.gate",
        )

        self.gate.e_score_correction_bias = nn.Parameter(
            torch.empty(num_experts, dtype=torch.float32)
        )

        if self.num_shared_experts is not None:
            shared_intermediate_size = moe_intermediate_size * self.num_shared_experts
            self.shared_experts = KimiMLP(
                hidden_size=config.hidden_size,
                intermediate_size=shared_intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                # MegaMoE adds the shared output locally, so without sequence
                # parallelism (PP > 1) the TP-sharded partials must be reduced.
                reduce_results=self.use_mega_moe and not use_sequence_parallel,
                use_sequence_parallel=use_sequence_parallel,
                # MegaMoE calls the shared expert directly. DeepEP v2 hands it
                # to MoERunner, but preserves the local SP output layout needed
                # by the sharded shared-expert path.
                can_shard_sequence_parallel=can_shard_sequence_parallel_shared_expert(
                    vllm_config
                ),
                run_gemm_rs_ar=run_gemm_rs_ar,
                prefix=f"{prefix}.shared_experts",
                activation_situ_beta=activation_situ_beta,
                activation_situ_linear_beta=activation_situ_linear_beta,
            )
        else:
            self.shared_experts = None

        self.routed_expert_down_proj: ReplicatedLinear | None
        self.routed_expert_norm: RMSNorm | None
        self.routed_expert_up_proj: ReplicatedLinear | None
        self.routed_output_transform: KimiRoutedOutputTransform | None
        if self.use_latent_moe:
            self.routed_expert_down_proj = ReplicatedLinear(
                hidden_size,
                self.moe_hidden_size,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.routed_expert_down_proj",
            )
            self.routed_expert_norm = (
                RMSNorm(self.moe_hidden_size, eps=config.rms_norm_eps)
                if self.latent_moe_use_norm
                else None
            )
            # Replicated up-proj: the full weight lives on every rank and
            # produces the full hidden dim locally. This lets LatentMoERunner
            # fuse the latent and shared reductions into a single all-reduce
            # (concat the two partials, reduce once), then run the up-proj and
            # shared add locally with no further collective.
            self.routed_expert_up_proj = ReplicatedLinear(
                self.moe_hidden_size,
                hidden_size,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.routed_expert_up_proj",
            )

            self.routed_output_transform = KimiRoutedOutputTransform(
                self.routed_expert_norm, self.routed_expert_up_proj
            )
            # Auxiliary CUDA stream to overlap the router gate with the routed
            # down projection on decode-sized batches (gated by
            # _ROUTED_DOWN_PROJ_STREAM_TOKEN_THRESHOLD).
            self._down_proj_stream: torch.cuda.Stream | None = aux_stream()
            self._down_proj_events = (torch.cuda.Event(), torch.cuda.Event())
        else:
            self.routed_expert_down_proj = None
            self.routed_expert_norm = None
            self.routed_expert_up_proj = None
            self.routed_output_transform = None

        # Whether the model registers this layer with EPLB (the main model's MoE
        # layers under --enable-eplb). The router keeps choosing logical experts;
        # MegaMoE / FusedMoE maps them to physical replicas through EPLB state.
        self.registers_with_eplb = register_with_eplb
        # The hybrid DEP MoE schedule: a DepMoe or None once the first forward
        # has decided (_hybrid_ep_layer).
        self._hybrid_ep: Any = _HYBRID_EP_UNBUILT

        parallel_config = vllm_config.parallel_config
        ep_group = get_ep_group()
        self.ep_size = ep_group.world_size
        self.ep_rank = ep_group.rank_in_group
        self.enable_eplb = (
            self.registers_with_eplb
            if self.use_mega_moe
            else parallel_config.enable_eplb
        )
        self.n_routed_experts = num_experts
        self.n_shared_experts = config.num_shared_experts or 0
        self.n_logical_experts = self.n_routed_experts

        if self.use_mega_moe:
            ep_size = self.ep_size
            ep_rank = self.ep_rank
            (
                self.n_redundant_experts,
                self.n_physical_experts,
                num_local_experts,
            ) = mega_moe_expert_counts(
                num_experts,
                ep_size,
                parallel_config,
                self.registers_with_eplb,
            )
            self.n_local_physical_experts = num_local_experts
            max_num_tokens = vllm_config.scheduler_config.max_num_batched_tokens
            if use_sequence_parallel:
                # The layer only sees this rank's shard of the batch.
                max_num_tokens = cdiv(max_num_tokens, self.tp_size)
            self.experts = DeepGemmMegaMoEExperts(
                vllm_config,
                max_num_tokens=max_num_tokens,
                num_experts=self.n_physical_experts,
                num_local_experts=num_local_experts,
                experts_start_idx=ep_rank * num_local_experts,
                num_logical_experts=num_experts,
                top_k=num_experts_per_token,
                hidden_size=self.moe_hidden_size,
                intermediate_size=self.padded_moe_intermediate_size,
                activation=MegaMoEActivation(
                    "situ",
                    alpha=activation_situ_beta or 1.0,
                    beta=activation_situ_linear_beta or 0.0,
                ),
                weight_format=MEGA_MOE_MXFP4,
                prefix=f"{prefix}.experts",
            )
        else:
            self.n_redundant_experts = (
                parallel_config.eplb_config.num_redundant_experts or 0
                if self.enable_eplb
                else 0
            )
            self.n_physical_experts = self.n_logical_experts + self.n_redundant_experts
            self.experts = FusedMoEFactory(
                shared_experts=self.shared_experts,
                num_experts=num_experts,
                top_k=num_experts_per_token,
                hidden_size=self.moe_hidden_size,
                intermediate_size=self.padded_moe_intermediate_size,
                intermediate_size_unpadded=moe_intermediate_size,
                activation=config.hidden_act,
                activation_situ_beta=activation_situ_beta,
                activation_situ_linear_beta=activation_situ_linear_beta,
                renormalize=moe_renormalize,
                quant_config=quant_config,
                use_grouped_topk=config.use_grouped_topk,
                num_expert_group=config.num_expert_group,
                topk_group=config.topk_group,
                prefix=f"{prefix}.experts",
                scoring_func=config.moe_router_activation_func,
                e_score_correction_bias=self.gate.e_score_correction_bias,
                routed_scaling_factor=self.routed_scaling_factor,
                enable_eplb=self.enable_eplb,
                num_redundant_experts=self.n_redundant_experts,
                # Down projection runs outside MoERunner so it can overlap the
                # router gate on the aux stream (see forward()); the original
                # hidden states are passed to forward() as shared_experts_input
                # so shared experts still see the untransformed input.
                routed_input_transform=None,
                routed_output_transform=self.routed_output_transform,
                is_sequence_parallel=use_sequence_parallel,
                skip_padding=True,
                runner_cls=LatentMoERunner if self.use_latent_moe else None,
            )
            self.n_local_physical_experts = (
                self.experts.expert_map_manager.local_num_experts
            )
        if self.padded_moe_intermediate_size != moe_intermediate_size:
            # Zero what a direct reload zero-fills at begin (weights and scales,
            # whatever their names), so a cold start matches a reload.
            for param in self.experts.routed_experts.parameters(recurse=False):
                if getattr(param, "fill_on_reload", False):
                    param.data.zero_()
        self._can_share_mxfp8_input = False
        self._can_share_humming_mxfp8_input = False
        self._can_down_proj_mxfp8_input = False

    def process_weights_after_loading(self) -> None:
        routed_xform = getattr(self, "routed_output_transform", None)
        if routed_xform is not None and hasattr(
            routed_xform, "process_weights_after_loading"
        ):
            routed_xform.process_weights_after_loading()
        self._can_share_mxfp8_input = False
        self._can_share_humming_mxfp8_input = False
        self._can_down_proj_mxfp8_input = False
        if (
            not (
                envs.VLLM_PREFILL_QUANT_FUSION
                or envs.VLLM_KIMI_K3_SM120_DECODE_ATTN_RES_FUSE
                or getattr(envs, "VLLM_KIMI_K3_SM120_IPC_ATTN_RES_FUSE", False)
            )
            or self.use_mega_moe
            or self.routed_expert_down_proj is None
            or not current_platform.is_cuda()
            or not current_platform.is_device_capability_family(120)
            or (
                isinstance(self.experts, LatentMoERunner)
                and self.experts._use_fused_path()
            )
        ):
            return
        from vllm.model_executor.layers.fusion.mxfp8_swizzled import (
            swizzled_mxfp8_in_features,
        )

        allow_flashinfer_cutlass = getattr(
            envs, "VLLM_SM120_FLASHINFER_CUTLASS_MXFP8_FUSE", None
        )

        down_in_feat = swizzled_mxfp8_in_features(
            self.routed_expert_down_proj,
            allow_flashinfer_cutlass=allow_flashinfer_cutlass,
        )
        if down_in_feat is None:
            return
        self.routed_expert_down_proj.prequantized_input = True
        self._can_down_proj_mxfp8_input = True

        if self.shared_experts is None or self.shared_experts.shard_sequence_parallel:
            return
        shared_gate_up = self.shared_experts.gate_up_proj
        shared_in_feat = swizzled_mxfp8_in_features(
            shared_gate_up,
            allow_flashinfer_cutlass=allow_flashinfer_cutlass,
        )
        if shared_in_feat == down_in_feat:
            shared_gate_up.prequantized_input = True
            self._can_share_mxfp8_input = True
            return
        if getattr(shared_gate_up, "bias", None) is not None or getattr(
            shared_gate_up, "requires_unquantized_input", False
        ):
            return
        from vllm.model_executor.kernels.linear.mxfp4.humming import (
            HummingMxFp4LinearKernel,
        )

        shared_kernel = getattr(
            getattr(shared_gate_up, "quant_method", None), "kernel", None
        )
        shared_humming = getattr(shared_kernel, "humming", None)
        shared_layer_config = (
            shared_humming.layer_config
            if shared_humming is not None
            else getattr(shared_kernel, "layer_config", None)
        )
        if (
            type(shared_kernel) is HummingMxFp4LinearKernel
            and shared_kernel.supports_prequantized_humming_mxfp8(shared_gate_up)
            and int(getattr(shared_layer_config, "shape_k", 0)) == down_in_feat
        ):
            # Do not set `shared_gate_up.prequantized_input = True`:
            # `flashinfer_rdma` uses that flag to pass b12x uint8 scales,
            # whereas Humming W4A8 requires packed int32 row-major UE8M0 scales
            # emitted alongside the shared FP8 codes by `attn_res_with_mxfp8`.
            self._can_share_humming_mxfp8_input = True

    def _can_precompute_modular_routing(self) -> bool:
        """Whether `self.experts` accepts precomputed `(topk_weights, topk_ids)`
        via `MoERunner.routing_front` identically to `_apply_quant_method`."""
        experts = getattr(self, "experts", None)
        if not isinstance(experts, MoERunner):
            return False
        if (
            experts.gate is not None
            or experts.do_naive_dispatch_combine
            or experts.moe_config.pcp_size != 1
        ):
            return False
        routed_experts = experts.routed_experts
        quant_method = routed_experts.quant_method
        if quant_method.is_monolithic:
            return False
        router = experts.router
        if not isinstance(router, BaseRouter) or isinstance(
            router, (RoutingSimulatorRouter, ZeroExpertRouter)
        ):
            return False
        if (
            router.capture_fn is not None
            or router._routing_replay_out is not None
            or getattr(routed_experts, "expert_substitution", None) is not None
        ):
            return False
        existing_front = getattr(experts, "routing_front", None)
        own_front = getattr(self, "_overlap_routing_front", None)
        if existing_front is not None and existing_front is not own_front:
            return False
        moe_kernel = getattr(quant_method, "moe_kernel", None)
        prepare_finalize = (
            moe_kernel.prepare_finalize if moe_kernel is not None else None
        )
        return not (
            router.eplb_state is not None
            and prepare_finalize is not None
            and prepare_finalize.supports_fused_eplb()
        )

    def _can_prequantize_routed_mxfp8_on_down_proj(
        self, hidden_states: torch.Tensor
    ) -> bool:
        """Whether `routed_expert_down_proj` output can be packed into Humming
        MXFP8 (`kMxfp8Dynamic`) on `_down_proj_stream` and consumed zero-copy
        by `FlashInferRdmaPrepareAndFinalize`."""
        experts = getattr(self, "experts", None)
        if not isinstance(experts, MoERunner):
            return False
        moe_hidden_size = getattr(self, "moe_hidden_size", 0)
        if (
            hidden_states.dtype != torch.bfloat16
            or hidden_states.ndim != 2
            or not hidden_states.is_cuda
            or moe_hidden_size <= 0
            or moe_hidden_size % 128 != 0
            or moe_hidden_size != experts.moe_config.hidden_dim
            or experts.moe_config.is_lora_enabled
            or experts.moe_config.pcp_size != 1
            or experts.do_naive_dispatch_combine
            or experts.routed_input_transform is not None
        ):
            return False
        if isinstance(experts, LatentMoERunner) and experts._use_fused_path():
            return False
        routed_experts = experts.routed_experts
        if getattr(routed_experts, "apply_router_weight_on_input", False):
            return False
        quant_method = routed_experts.quant_method
        if quant_method.is_monolithic:
            return False
        moe_kernel = getattr(quant_method, "moe_kernel", None)
        if moe_kernel is None:
            return False
        prepare_finalize = getattr(moe_kernel, "prepare_finalize", None)
        if not isinstance(prepare_finalize, FlashInferRdmaPrepareAndFinalize):
            return False
        if moe_hidden_size not in prepare_finalize.SUPPORTED_HIDDEN_SIZES:
            return False
        if getattr(moe_kernel.fused_experts, "_lora_context", None) is not None:
            return False
        if not prepare_finalize.supports_prequantized_input():
            return False
        return experts.routed_input_quant_key == kMxfp8Dynamic

    def _ensure_overlap_routing_front(self) -> _OverlapRoutingFront:
        front = getattr(self, "_overlap_routing_front", None)
        if front is None:
            front = _OverlapRoutingFront()
            self._overlap_routing_front = front
        if getattr(self.experts, "routing_front", None) is None:
            self.experts.routing_front = front
        return front

    def _overlap_router_topk_and_down_proj_quant(
        self,
        *,
        hidden_states: torch.Tensor,
        down_proj: nn.Module,
        down_in: torch.Tensor | QuantizedActivation,
        overlap_stream: torch.cuda.Stream,
        precompute_routing: bool,
        prequantize_mxfp8: bool,
    ) -> tuple[
        torch.Tensor | QuantizedActivation,
        torch.Tensor,
        tuple[torch.Tensor, torch.Tensor] | None,
    ]:
        num_tokens = hidden_states.shape[0]
        event0, event1 = self._down_proj_events
        main_stream = (
            current_stream()
            if torch.cuda.is_available()
            and isinstance(overlap_stream, torch.cuda.Stream)
            else None
        )
        # Pre-allocate packed MXFP8 outputs on the main stream before
        # `event0.record()` so their caching-allocator blocks belong to the
        # main stream and never cross stream pools under CUDA Graph capture.
        x_q: torch.Tensor | None = None
        x_scales: torch.Tensor | None = None
        if prequantize_mxfp8:
            x_q = torch.empty(
                (num_tokens, self.moe_hidden_size),
                dtype=torch.float8_e4m3fn,
                device=hidden_states.device,
            )
            x_scales = torch.empty(
                (num_tokens, self.moe_hidden_size // 128),
                dtype=torch.int32,
                device=hidden_states.device,
            )
            _record_cross_stream(x_q, overlap_stream)
            _record_cross_stream(x_scales, overlap_stream)
        _record_cross_stream(down_in, overlap_stream)

        routed_result: torch.Tensor | QuantizedActivation | None = None
        event0.record()
        try:
            with torch.cuda.stream(overlap_stream):
                event0.wait()
                try:
                    routed_out, _ = down_proj(down_in)
                    if (
                        prequantize_mxfp8
                        and x_q is not None
                        and x_scales is not None
                        and routed_out.dtype == torch.bfloat16
                        and routed_out.ndim == 2
                        and routed_out.shape == (num_tokens, self.moe_hidden_size)
                    ):
                        _quantize_mxfp8_packed_into(
                            routed_out.contiguous(), x_q, x_scales
                        )
                        routed_result = QuantizedActivation(
                            x_q,
                            x_scales,
                            routed_out.dtype,
                            routed_out.shape,
                            kMxfp8Dynamic,
                        )
                    else:
                        routed_result = routed_out
                finally:
                    event1.record()

            router_logits, _ = self.gate(hidden_states)
            if precompute_routing:
                precomputed_routing: tuple[torch.Tensor, torch.Tensor] | None = (
                    self.experts.router.select_experts(
                        hidden_states=hidden_states,
                        router_logits=router_logits,
                        topk_indices_dtype=self.experts._quant_method.topk_indices_dtype,
                        input_ids=None,
                    )
                )
            else:
                precomputed_routing = None
        finally:
            event1.wait()

        assert routed_result is not None
        if (
            not isinstance(routed_result, QuantizedActivation)
            and main_stream is not None
        ):
            _record_cross_stream(routed_result, main_stream)
        return routed_result, router_logits, precomputed_routing

    def _maybe_overlap_router_and_down_proj(
        self,
        hidden_states: torch.Tensor,
        *,
        down_proj_input: torch.Tensor | QuantizedActivation | None = None,
    ) -> tuple[
        torch.Tensor | QuantizedActivation,
        torch.Tensor,
        torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None,
    ]:
        """Compute the routed-expert down projection alongside the router,
        overlapping them on separate CUDA streams when latent MoE is enabled.

        The router gate and the down projection both read `hidden_states`, so
        the gate runs on the default stream and the down projection on the aux
        stream, joined via `maybe_execute_in_parallel`. For MegaMoE the
        grouped top-k selection consumes only the gate logits, so it also runs
        on the default stream and overlaps the down projection.

        When `VLLM_KIMI_K3_OVERLAP_TOPK_QUANT_WITH_DOWN_PROJ=1` is enabled on
        modular non-MegaMoE decode batches (`num_tokens <= 256`), grouped top-k
        also runs on the main stream right after the gate and—when raw MXFP8
        RDMA dispatch is active—packed MXFP8 activation quantization runs on
        the aux stream right after `routed_expert_down_proj`.

        Returns:
            `(routed_hidden_states, router_output, topk_ids)`.
            `routed_hidden_states` is the down-projected latent (a
            `QuantizedActivation` when pre-quantized for raw MXFP8 RDMA
            dispatch, or the original `hidden_states` when latent MoE is
            disabled). For MegaMoE `router_output` holds the grouped top-k
            weights and `topk_ids` the selected experts; otherwise
            `router_output` holds the raw gate logits and `topk_ids` is either
            a precomputed `(topk_weights, topk_ids)` tuple (when overlapped) or
            `None`.

        """

        def _router(
            hidden_states: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor | None]:
            router_logits, _ = self.gate(hidden_states)
            if not self.use_mega_moe:
                return router_logits, None
            return fused_grouped_topk(
                hidden_states=hidden_states,
                gating_output=router_logits,
                topk=self.experts.top_k,
                renormalize=self.moe_renormalize,
                e_score_correction_bias=self.gate.e_score_correction_bias.data,
                num_expert_group=self.num_expert_group,
                topk_group=self.topk_group,
                scoring_func=self.moe_router_activation_func,
                routed_scaling_factor=self.routed_scaling_factor,
            )

        down_proj = self.routed_expert_down_proj
        if down_proj is None:
            router_output, topk_ids = _router(hidden_states)
            return hidden_states, router_output, topk_ids
        down_in = hidden_states if down_proj_input is None else down_proj_input
        num_tokens = hidden_states.shape[0]
        overlap_stream = (
            self._down_proj_stream
            if num_tokens <= _ROUTED_DOWN_PROJ_STREAM_TOKEN_THRESHOLD
            else None
        )
        if (
            envs.VLLM_KIMI_K3_OVERLAP_TOPK_QUANT_WITH_DOWN_PROJ
            and not self.use_mega_moe
            and overlap_stream is not None
            and num_tokens > 0
            and hidden_states.is_cuda
            and not torch.compiler.is_compiling()
        ):
            from vllm.compilation.breakable_cudagraph import (
                BreakableCUDAGraphCapture,
            )

            if not BreakableCUDAGraphCapture.is_active():
                precompute_routing = self._can_precompute_modular_routing()
                prequantize_mxfp8 = self._can_prequantize_routed_mxfp8_on_down_proj(
                    hidden_states
                )
                if precompute_routing or prequantize_mxfp8:
                    return self._overlap_router_topk_and_down_proj_quant(
                        hidden_states=hidden_states,
                        down_proj=down_proj,
                        down_in=down_in,
                        overlap_stream=overlap_stream,
                        precompute_routing=precompute_routing,
                        prequantize_mxfp8=prequantize_mxfp8,
                    )
        (router_output, topk_ids), (routed_hidden_states, _) = (
            maybe_execute_in_parallel(
                lambda: _router(hidden_states),
                lambda: down_proj(down_in),
                self._down_proj_events[0],
                self._down_proj_events[1],
                overlap_stream,
            )
        )
        return routed_hidden_states, router_output, topk_ids

    def _hybrid_ep_layer(self):
        """The DEP MoE schedule (EpMoeLayer: one split-K GEMM over the packed [shared
        gate_up | latent down] weight, router and shared expert on a side stream beside
        it and MegaMoE) for a sequence-parallel MegaMoE layer with a replicated shared
        expert (hybrid decode: TP attention, a few tokens per rank, every rank streams
        the whole shared + latent weights). Built on first use; None if not eligible."""
        if self._hybrid_ep is not _HYBRID_EP_UNBUILT:
            return self._hybrid_ep
        from .specialized_decode.cutedsl.moe.ep.layer import FRONT_MAX
        from .specialized_decode.runtime.dep import DepMoe, dep_moe_supported

        se = self.shared_experts
        eligible = (
            envs.VLLM_KIMI_K3_HYBRID_EP_MOE
            and se is not None
            and self.use_sequence_parallel
            and self.tp_size > 1
            and dep_moe_supported(self)
            and not se.shard_sequence_parallel
            and se.gemm_rs_ar is None
            and self.routed_expert_down_proj is not None
            # Every weight DepMoe reads directly must be unquantized BF16.
            and all(
                isinstance(w := getattr(linear, "weight", None), torch.Tensor)
                and w.dtype == torch.bfloat16
                for linear in (
                    self.gate,
                    se.gate_up_proj,
                    se.down_proj,
                    self.routed_expert_down_proj,
                    self.routed_expert_up_proj,
                )
            )
        )
        ep = None
        if eligible:
            side = self._down_proj_stream or torch.cuda.Stream()
            ep = DepMoe(self, list(range(1, FRONT_MAX + 1)), side, front_gemm=True)
            logger.info_once(
                "Kimi K3 hybrid decode: MegaMoE layers run the DEP EpMoeLayer schedule"
            )
        self._hybrid_ep = ep
        return ep

    def can_consume_prequantized_mxfp8(self, hidden_states: torch.Tensor) -> bool:
        """Whether `_post_attn_norm` may fuse swizzled MXFP8 quantization into
        AttnRes and hand the resulting `QuantizedActivation` straight into this
        MoE layer (skipping standalone `_quantize_mxfp8_rows_swizzled`)."""
        can_share = getattr(self, "_can_share_mxfp8_input", False)
        can_down = getattr(self, "_can_down_proj_mxfp8_input", False)
        if not (
            (can_share or can_down)
            and not getattr(self, "use_mega_moe", False)
            and hidden_states.is_cuda
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.ndim == 2
            and hidden_states.is_contiguous()
            and current_platform.is_cuda()
            and current_platform.is_device_capability(120)
            and not torch.compiler.is_compiling()
            and not envs.VLLM_BATCH_INVARIANT
        ):
            return False
        num_tokens, hidden_size = hidden_states.shape
        if (
            (
                getattr(envs, "VLLM_KIMI_K3_SM120_DECODE_ATTN_RES_FUSE", False)
                or getattr(envs, "VLLM_KIMI_K3_SM120_IPC_ATTN_RES_FUSE", False)
            )
            and 0 < num_tokens <= 256
            and hidden_size == 7168
        ):
            from vllm.model_executor.kernels.linear.decode_gemv import (
                linear_uses_decode_gemv,
            )

            down_wants = can_down and not linear_uses_decode_gemv(
                getattr(self, "routed_expert_down_proj", None), num_tokens
            )
            shared_experts = getattr(self, "shared_experts", None)
            shared_gate_up = (
                getattr(shared_experts, "gate_up_proj", None)
                if shared_experts is not None
                else None
            )
            shared_wants = can_share and not linear_uses_decode_gemv(
                shared_gate_up, num_tokens
            )
            can_share_humming = getattr(self, "_can_share_humming_mxfp8_input", False)
            return down_wants or shared_wants or can_share_humming
        return (
            envs.VLLM_KIMI_K3_ATTN_RES_MXFP8_FUSE
            and envs.VLLM_PREFILL_QUANT_FUSION
            and num_tokens >= 256
            and hidden_size % 128 == 0
            and not in_cudagraph_capture_or_warmup()
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        prequantized_mxfp8: QuantizedActivation | None = None,
        prequantized_humming_mxfp8: QuantizedActivation | None = None,
        allow_defer_collective: bool = False,
    ) -> torch.Tensor | DeferredCollectiveDelta:
        num_tokens, hidden_size = hidden_states.shape
        hidden_states = hidden_states.view(-1, hidden_size)
        ep = self._hybrid_ep_layer() if self.use_mega_moe else None
        if ep is not None and ep.serves(num_tokens):
            return ep.run(hidden_states)
        # Overlap the gate with the routed down projection; the returned hidden
        # states are already down-projected. Keep the original ``hidden_states``
        # for the router, and share one swizzled MXFP8 quantization across
        # ``routed_expert_down_proj`` and ``shared_experts.gate_up_proj`` when
        # both consume ``b12x`` MXFP8 rows.
        shared_mxfp8: QuantizedActivation | None = prequantized_mxfp8
        can_share = getattr(self, "_can_share_mxfp8_input", False)
        if (
            shared_mxfp8 is None
            and can_share
            and envs.VLLM_PREFILL_QUANT_FUSION
            and hidden_states.is_cuda
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.is_contiguous()
            and hidden_size % 128 == 0
            and not torch.compiler.is_compiling()
            and not envs.VLLM_BATCH_INVARIANT
        ):
            from vllm.model_executor.kernels.linear.decode_gemv import (
                SM12X_DECODE_GEMV,
            )
            from vllm.model_executor.layers.quantization.utils.mxfp8_activation import (
                is_quantize_mxfp8_rows_swizzled_warmed,
                quantize_mxfp8_activation_swizzled,
            )

            allow_small_m = bool(
                getattr(envs, "VLLM_SM120_SITU_MXFP8_ALLOW_SMALL_M", False)
            )
            if allow_small_m:
                from vllm.model_executor.kernels.linear.decode_gemv import (
                    linear_uses_decode_gemv,
                )

                shared_experts = getattr(self, "shared_experts", None)
                shared_gate_up = (
                    getattr(shared_experts, "gate_up_proj", None)
                    if shared_experts is not None
                    else None
                )
                moe_rows_eligible = (
                    num_tokens > 0
                    and not linear_uses_decode_gemv(
                        getattr(self, "routed_expert_down_proj", None), num_tokens
                    )
                    and not linear_uses_decode_gemv(shared_gate_up, num_tokens)
                )
            else:
                moe_rows_eligible = num_tokens > SM12X_DECODE_GEMV.max_rows
            if moe_rows_eligible and (
                not in_cudagraph_capture_or_warmup()
                or is_quantize_mxfp8_rows_swizzled_warmed(
                    hidden_states.device, hidden_size
                )
            ):
                shared_mxfp8 = quantize_mxfp8_activation_swizzled(hidden_states)
        decode_mxfp8_fuse = bool(
            envs.VLLM_KIMI_K3_SM120_DECODE_ATTN_RES_FUSE
            or getattr(envs, "VLLM_KIMI_K3_SM120_IPC_ATTN_RES_FUSE", False)
        )
        down_proj_in: torch.Tensor | QuantizedActivation | None = shared_mxfp8
        if down_proj_in is not None and decode_mxfp8_fuse and num_tokens <= 256:
            from vllm.model_executor.kernels.linear.decode_gemv import (
                linear_uses_decode_gemv,
            )

            if linear_uses_decode_gemv(self.routed_expert_down_proj, num_tokens):
                down_proj_in = None
        routed_hidden_states, router_output, topk_ids = (
            self._maybe_overlap_router_and_down_proj(
                hidden_states, down_proj_input=down_proj_in
            )
        )
        if self.use_mega_moe:
            assert self.routed_output_transform is not None
            assert topk_ids is not None
            # The shared expert reads the un-projected hidden states, so it
            # stays outside the latent-space MegaMoE launch.
            final_hidden_states = self.experts(
                routed_hidden_states, router_output, topk_ids
            )
            # The shared output is folded into the up-projection GEMM's beta-add
            # epilogue, so combining the two branches costs no extra kernel.
            shared_output = (
                self.shared_experts(hidden_states)
                if self.shared_experts is not None
                else None
            )
            final_hidden_states = self.routed_output_transform(
                final_hidden_states, residual=shared_output
            )
        else:
            # Routed experts consume the down-projected latent; shared experts
            # (inside MoERunner) receive:
            #   - `shared_mxfp8` (F8_128x4 swizzled scales) when
            #     `shared_experts.gate_up_proj` is a b12x MXFP8 consumer
            #     (`can_share`), or
            #   - `prequantized_humming_mxfp8` (sharing the same FP8 codes with
            #     row-major packed int32 UE8M0 scales) when `gate_up_proj` is a
            #     Humming W4A8 consumer (`can_share_humming`), or
            #   - BF16 `hidden_states` otherwise.
            can_share_humming = getattr(self, "_can_share_humming_mxfp8_input", False)
            use_shared_mxfp8 = shared_mxfp8 is not None and can_share
            if (
                use_shared_mxfp8
                and decode_mxfp8_fuse
                and num_tokens <= 256
                and self.shared_experts is not None
            ):
                from vllm.model_executor.kernels.linear.decode_gemv import (
                    linear_uses_decode_gemv,
                )

                if linear_uses_decode_gemv(
                    self.shared_experts.gate_up_proj, num_tokens
                ):
                    use_shared_mxfp8 = False
            if use_shared_mxfp8:
                assert shared_mxfp8 is not None
                shared_experts_in: torch.Tensor | QuantizedActivation = shared_mxfp8
            elif prequantized_humming_mxfp8 is not None and can_share_humming:
                shared_experts_in = prequantized_humming_mxfp8
            else:
                shared_experts_in = hidden_states
            if (
                allow_defer_collective
                and getattr(envs, "VLLM_KIMI_K3_SM120_IPC_ATTN_RES_FUSE", False)
                and can_defer_moe_output_collective(self, num_tokens)
            ):
                assert self.shared_experts is not None
                with self.shared_experts._defer_output_collective():
                    if isinstance(topk_ids, tuple):
                        routing_front = self._ensure_overlap_routing_front()
                        with routing_front.given(*topk_ids):
                            unreduced_shared, routed_local = cast(
                                tuple[torch.Tensor, torch.Tensor | None],
                                self.experts(
                                    hidden_states=routed_hidden_states,
                                    router_logits=router_output,
                                    shared_experts_input=shared_experts_in,
                                    return_unreduced_shared_and_routed=True,
                                ),
                            )
                    else:
                        unreduced_shared, routed_local = cast(
                            tuple[torch.Tensor, torch.Tensor | None],
                            self.experts(
                                hidden_states=routed_hidden_states,
                                router_logits=router_output,
                                shared_experts_input=shared_experts_in,
                                return_unreduced_shared_and_routed=True,
                            ),
                        )
                return DeferredCollectiveDelta(
                    collective_input=unreduced_shared.view(-1, hidden_size),
                    rows=num_tokens,
                    delta_local=(
                        None
                        if routed_local is None
                        else routed_local.view(num_tokens, hidden_size)
                    ),
                    is_all_reduce=not self.use_sequence_parallel,
                )
            if isinstance(topk_ids, tuple):
                routing_front = self._ensure_overlap_routing_front()
                with routing_front.given(*topk_ids):
                    final_hidden_states = cast(
                        torch.Tensor,
                        self.experts(
                            hidden_states=routed_hidden_states,
                            router_logits=router_output,
                            shared_experts_input=shared_experts_in,
                        ),
                    )
            else:
                final_hidden_states = cast(
                    torch.Tensor,
                    self.experts(
                        hidden_states=routed_hidden_states,
                        router_logits=router_output,
                        shared_experts_input=shared_experts_in,
                    ),
                )
        return final_hidden_states.view(num_tokens, hidden_size)


class KimiDecoderLayer(nn.Module):
    def __init__(
        self,
        config: KimiLinearConfig,
        vllm_config: VllmConfig,
        prefix: str = "",
        aux_stream: torch.cuda.Stream | None = None,
        run_gemm_rs_ar: bool = False,
        topk_indices_buffer: torch.Tensor | None = None,
        register_with_eplb: bool = False,
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.layer_idx = int(prefix.rsplit(".", 1)[1])

        self.is_moe = config.is_moe
        layer_idx = self.layer_idx
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config
        self.is_moe_layer = (
            self.is_moe
            and config.num_experts is not None
            and layer_idx >= config.first_k_dense_replace
            and layer_idx % config.moe_layer_freq == 0
        )

        self.use_sequence_parallel = use_kimi_k3_sequence_parallel(vllm_config)
        self._defer_last_combine_mode: int = 0
        if config.is_kda_layer(layer_idx):
            kda_config = config.linear_attn_config
            assert kda_config is not None
            # This class also serves standalone Kimi-Linear through the model
            # registry. Only Kimi-K3's full-rank gate uses the private KDA path.
            if kda_config.get("use_full_rank_gate", False):
                self.self_attn = KimiK3DeltaAttention(
                    config,
                    vllm_config,
                    prefix=f"{prefix}.self_attn",
                    aux_stream=aux_stream,
                    run_gemm_rs_ar=run_gemm_rs_ar,
                )
            else:
                self.self_attn = KimiLinearGatedDeltaNetAttention(
                    config,
                    vllm_config,
                    prefix=f"{prefix}.self_attn",
                )
        else:
            qk_nope_head_dim = config.qk_nope_head_dim
            qk_rope_head_dim = config.qk_rope_head_dim
            v_head_dim = config.v_head_dim
            kv_lora_rank = config.kv_lora_rank
            mla_use_nope = config.mla_use_nope
            assert qk_nope_head_dim is not None
            assert qk_rope_head_dim is not None
            assert v_head_dim is not None
            assert kv_lora_rank is not None
            assert mla_use_nope, "Kimi-K3 MLA (MultiHeadLatentAttention) is NoPE-only"
            if config.is_dsa_layer(layer_idx):
                self.self_attn = KimiK3DSAAttention(
                    config=config,
                    hidden_size=self.hidden_size,
                    num_heads=config.num_attention_heads,
                    qk_nope_head_dim=qk_nope_head_dim,
                    qk_rope_head_dim=qk_rope_head_dim,
                    v_head_dim=v_head_dim,
                    q_lora_rank=config.q_lora_rank,
                    kv_lora_rank=kv_lora_rank,
                    cache_config=cache_config,
                    quant_config=quant_config,
                    prefix=f"{prefix}.self_attn",
                    topk_indices_buffer=topk_indices_buffer,
                    aux_stream=aux_stream,
                )
            # q_lora_rank may be None (Kimi-Linear): the MLA layer then uses an
            # uncompressed q_proj instead of the fused q-LoRA front-end.
            else:
                self.self_attn = MultiHeadLatentAttention(
                    config=config,
                    hidden_size=self.hidden_size,
                    num_heads=config.num_attention_heads,
                    qk_nope_head_dim=qk_nope_head_dim,
                    qk_rope_head_dim=qk_rope_head_dim,
                    v_head_dim=v_head_dim,
                    q_lora_rank=config.q_lora_rank,
                    kv_lora_rank=kv_lora_rank,
                    use_output_gate=bool(config.mla_use_output_gate),
                    cache_config=cache_config,
                    quant_config=quant_config,
                    prefix=f"{prefix}.self_attn",
                    aux_stream=aux_stream,
                    run_gemm_rs_ar=run_gemm_rs_ar,
                )

        if self.use_sequence_parallel:
            self.self_attn.o_proj.reduce_results = False

        if self.is_moe_layer:
            self.block_sparse_moe = KimiMoE(
                config=config,
                vllm_config=vllm_config,
                quant_config=quant_config,
                prefix=f"{prefix}.block_sparse_moe",
                layer_idx=layer_idx,
                use_sequence_parallel=self.use_sequence_parallel,
                run_gemm_rs_ar=run_gemm_rs_ar,
                register_with_eplb=register_with_eplb,
            )
            self.mlp = self.block_sparse_moe
        else:
            self.mlp = KimiMLP(
                hidden_size=self.hidden_size,
                intermediate_size=config.intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                prefix=f"{prefix}.mlp",
                use_sequence_parallel=self.use_sequence_parallel,
                can_shard_sequence_parallel=True,
                run_gemm_rs_ar=run_gemm_rs_ar,
                activation_situ_beta=config.activation_situ_beta,
                activation_situ_linear_beta=config.activation_situ_linear_beta,
            )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

        attn_res_block_size = config.attn_res_block_size
        self.use_attn_res = attn_res_block_size is not None
        if self.use_attn_res:
            assert attn_res_block_size is not None
            self.attn_res_block_size = attn_res_block_size
            self.is_block_write_layer = layer_idx % self.attn_res_block_size == 0
            self.block_write_idx = layer_idx // self.attn_res_block_size
            self.prev_valid_blocks = cdiv(layer_idx, self.attn_res_block_size)
            self.self_attention_res_norm = RMSNorm(
                config.hidden_size, eps=config.rms_norm_eps
            )
            self.mlp_res_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            self.self_attention_res_proj = ReplicatedLinear(
                config.hidden_size,
                1,
                bias=False,
                quant_config=None,
                prefix=f"{prefix}.self_attention_res_proj",
            )
            self.mlp_res_proj = ReplicatedLinear(
                config.hidden_size,
                1,
                bias=False,
                quant_config=None,
                prefix=f"{prefix}.mlp_res_proj",
            )

    def _run_self_attn(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        *,
        prequantized_mxfp8: QuantizedActivation | None = None,
    ) -> torch.Tensor:
        if prequantized_mxfp8 is not None:
            return self.self_attn(
                hidden_states=hidden_states,
                positions=positions,
                prequantized_mxfp8=prequantized_mxfp8,
            )
        return self.self_attn(
            hidden_states=hidden_states,
            positions=positions,
        )

    def _pre_attn_norm_mxfp8(
        self,
        hidden_states: torch.Tensor | DeferredCollectiveDelta | None,
        residual: torch.Tensor,
        prefix_sum: torch.Tensor,
    ) -> tuple[torch.Tensor, QuantizedActivation, torch.Tensor, torch.Tensor]:
        if isinstance(hidden_states, DeferredCollectiveDelta):
            if hidden_states.delta_local is not None:
                pending = pop_pending_chunk_combine(hidden_states.delta_local)
                if pending is not None:
                    wait_pending_chunk_combine(pending)
            else:
                flush_pending_chunk_combine()
            out_states, prequantized_mxfp8, prefix_sum = (
                fused_collective_attn_res_with_mxfp8(
                    prefix_sum,
                    hidden_states,
                    residual,
                    self.self_attention_res_norm.weight,
                    self.self_attention_res_proj.weight.squeeze(0),
                    self.input_layernorm.weight,
                    num_blocks=self.prev_valid_blocks,
                    block_write_idx=(
                        self.block_write_idx if self.is_block_write_layer else -1
                    ),
                    eps=self.self_attention_res_norm.variance_epsilon,
                    output_norm_eps=self.input_layernorm.variance_epsilon,
                )
            )
            return out_states, prequantized_mxfp8, prefix_sum, residual
        if hidden_states is None:
            flush_pending_chunk_combine()
        else:
            pending = pop_pending_chunk_combine(hidden_states)
            if pending is not None:
                wait_pending_chunk_combine(pending)
        hidden_states, prequantized_mxfp8 = attn_res_with_mxfp8(
            prefix_sum,
            hidden_states,
            residual,
            self.self_attention_res_norm.weight,
            self.self_attention_res_proj.weight.squeeze(0),
            self.input_layernorm.weight,
            num_blocks=self.prev_valid_blocks,
            block_write_idx=(self.block_write_idx if self.is_block_write_layer else -1),
            eps=self.self_attention_res_norm.variance_epsilon,
            output_norm_eps=self.input_layernorm.variance_epsilon,
        )
        return hidden_states, prequantized_mxfp8, prefix_sum, residual

    def _pre_attn_norm(
        self,
        hidden_states: torch.Tensor | DeferredCollectiveDelta | None,
        residual: torch.Tensor | None,
        prefix_sum: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        if not self.use_attn_res:
            flush_pending_chunk_combine()
            hidden_states = materialize_deferred_collective_delta(hidden_states)
            assert hidden_states is not None
            if residual is None:
                residual = hidden_states
                hidden_states = self.input_layernorm(hidden_states)
            else:
                hidden_states, residual = self.input_layernorm(hidden_states, residual)
            return hidden_states, prefix_sum, residual

        assert prefix_sum is not None
        assert residual is not None
        if isinstance(hidden_states, DeferredCollectiveDelta):
            if hidden_states.delta_local is not None:
                pending = pop_pending_chunk_combine(hidden_states.delta_local)
                if pending is not None:
                    wait_pending_chunk_combine(pending)
            else:
                flush_pending_chunk_combine()
            out_states, prefix_sum = fused_collective_attn_res(
                prefix_sum,
                hidden_states,
                residual,
                self.self_attention_res_norm.weight,
                self.self_attention_res_proj.weight.squeeze(0),
                self.input_layernorm.weight,
                num_blocks=self.prev_valid_blocks,
                block_write_idx=(
                    self.block_write_idx if self.is_block_write_layer else -1
                ),
                eps=self.self_attention_res_norm.variance_epsilon,
                output_norm_eps=self.input_layernorm.variance_epsilon,
            )
            return out_states, prefix_sum, residual
        hidden_states = _attn_res_with_pending_combine(
            prefix_sum,
            hidden_states,
            residual,
            self.self_attention_res_norm.weight,
            self.self_attention_res_proj.weight.squeeze(0),
            self.input_layernorm.weight,
            num_blocks=self.prev_valid_blocks,
            block_write_idx=(self.block_write_idx if self.is_block_write_layer else -1),
            eps=self.self_attention_res_norm.variance_epsilon,
            output_norm_eps=self.input_layernorm.variance_epsilon,
        )
        return hidden_states, prefix_sum, residual

    def _post_attn_norm(
        self,
        hidden_states: torch.Tensor | DeferredCollectiveDelta,
        residual: torch.Tensor,
        prefix_sum: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        hidden_states, _, prefix_sum, residual = self._post_attn_norm_impl(
            hidden_states, residual, prefix_sum, fuse_mxfp8=False
        )
        return hidden_states, prefix_sum, residual

    def _post_attn_norm_impl(
        self,
        hidden_states: torch.Tensor | DeferredCollectiveDelta,
        residual: torch.Tensor,
        prefix_sum: torch.Tensor | None,
        *,
        fuse_mxfp8: bool,
    ) -> tuple[
        torch.Tensor, QuantizedActivation | None, torch.Tensor | None, torch.Tensor
    ]:
        if not self.use_attn_res:
            mat_states = materialize_deferred_collective_delta(hidden_states)
            assert mat_states is not None
            mat_states, residual = self.post_attention_layernorm(mat_states, residual)
            return mat_states, None, prefix_sum, residual

        assert prefix_sum is not None
        mlp_valid_blocks = self.prev_valid_blocks + self.is_block_write_layer
        if isinstance(hidden_states, DeferredCollectiveDelta):
            if fuse_mxfp8:
                out_states, shared_mxfp8, prefix_sum = (
                    fused_collective_attn_res_with_mxfp8(
                        prefix_sum,
                        hidden_states,
                        residual,
                        self.mlp_res_norm.weight,
                        self.mlp_res_proj.weight.squeeze(0),
                        self.post_attention_layernorm.weight,
                        num_blocks=mlp_valid_blocks,
                        block_write_idx=-1,
                        eps=self.mlp_res_norm.variance_epsilon,
                        output_norm_eps=self.post_attention_layernorm.variance_epsilon,
                        replace_prefix=self.is_block_write_layer,
                    )
                )
                return out_states, shared_mxfp8, prefix_sum, residual
            out_states, prefix_sum = fused_collective_attn_res(
                prefix_sum,
                hidden_states,
                residual,
                self.mlp_res_norm.weight,
                self.mlp_res_proj.weight.squeeze(0),
                self.post_attention_layernorm.weight,
                num_blocks=mlp_valid_blocks,
                block_write_idx=-1,
                eps=self.mlp_res_norm.variance_epsilon,
                output_norm_eps=self.post_attention_layernorm.variance_epsilon,
                replace_prefix=self.is_block_write_layer,
            )
            return out_states, None, prefix_sum, residual
        if self.is_block_write_layer:
            prefix_sum = hidden_states
            prefix_delta = None
        else:
            prefix_delta = hidden_states
        if fuse_mxfp8:
            hidden_states, shared_mxfp8 = attn_res_with_mxfp8(
                prefix_sum,
                prefix_delta,
                residual,
                self.mlp_res_norm.weight,
                self.mlp_res_proj.weight.squeeze(0),
                self.post_attention_layernorm.weight,
                num_blocks=mlp_valid_blocks,
                block_write_idx=-1,
                eps=self.mlp_res_norm.variance_epsilon,
                output_norm_eps=self.post_attention_layernorm.variance_epsilon,
            )
            return hidden_states, shared_mxfp8, prefix_sum, residual
        hidden_states = attn_res(
            prefix_sum,
            prefix_delta,
            residual,
            self.mlp_res_norm.weight,
            self.mlp_res_proj.weight.squeeze(0),
            self.post_attention_layernorm.weight,
            num_blocks=mlp_valid_blocks,
            block_write_idx=-1,
            eps=self.mlp_res_norm.variance_epsilon,
            output_norm_eps=self.post_attention_layernorm.variance_epsilon,
        )
        return hidden_states, None, prefix_sum, residual

    def _post_attn_norm_dual_mxfp8(
        self,
        hidden_states: torch.Tensor | DeferredCollectiveDelta,
        residual: torch.Tensor,
        prefix_sum: torch.Tensor | None,
    ) -> tuple[
        torch.Tensor,
        QuantizedActivation | None,
        QuantizedActivation | None,
        torch.Tensor | None,
        torch.Tensor,
    ]:
        if not self.use_attn_res:
            mat_states = materialize_deferred_collective_delta(hidden_states)
            assert mat_states is not None
            mat_states, residual = self.post_attention_layernorm(mat_states, residual)
            return mat_states, None, None, prefix_sum, residual

        assert prefix_sum is not None
        mlp_valid_blocks = self.prev_valid_blocks + self.is_block_write_layer
        if isinstance(hidden_states, DeferredCollectiveDelta):
            out_states, shared_mxfp8, shared_humming_mxfp8, prefix_sum = (
                fused_collective_attn_res_with_mxfp8(
                    prefix_sum,
                    hidden_states,
                    residual,
                    self.mlp_res_norm.weight,
                    self.mlp_res_proj.weight.squeeze(0),
                    self.post_attention_layernorm.weight,
                    num_blocks=mlp_valid_blocks,
                    block_write_idx=-1,
                    eps=self.mlp_res_norm.variance_epsilon,
                    output_norm_eps=self.post_attention_layernorm.variance_epsilon,
                    replace_prefix=self.is_block_write_layer,
                    emit_humming_scales=True,
                )
            )
            return (
                out_states,
                shared_mxfp8,
                shared_humming_mxfp8,
                prefix_sum,
                residual,
            )
        if self.is_block_write_layer:
            prefix_sum = hidden_states
            prefix_delta = None
        else:
            prefix_delta = hidden_states
        mlp_valid_blocks = self.prev_valid_blocks + self.is_block_write_layer
        hidden_states, shared_mxfp8, shared_humming_mxfp8 = attn_res_with_mxfp8(
            prefix_sum,
            prefix_delta,
            residual,
            self.mlp_res_norm.weight,
            self.mlp_res_proj.weight.squeeze(0),
            self.post_attention_layernorm.weight,
            num_blocks=mlp_valid_blocks,
            block_write_idx=-1,
            eps=self.mlp_res_norm.variance_epsilon,
            output_norm_eps=self.post_attention_layernorm.variance_epsilon,
            emit_humming_scales=True,
        )
        return (
            hidden_states,
            shared_mxfp8,
            shared_humming_mxfp8,
            prefix_sum,
            residual,
        )

    def _try_pre_attn_and_attention_defer3(
        self,
        positions: torch.Tensor,
        delta: torch.Tensor,
        residual: torch.Tensor,
        prefix_sum: torch.Tensor,
    ) -> tuple[torch.Tensor, bool] | None:
        """Level-3 ``VLLM_KIMI_K3_DEFER_LAST_COMBINE``: keep ``C(last)``
        in-flight across ``attn_res[:ready_rows]`` AND next-layer KDA/DSA
        attention input projections on ``[:ready_rows]`` before calling
        ``wait_pending_chunk_combine(pending)``.

        Returns:
          - ``None`` when no pending combine targeting ``delta`` exists.
          - ``(attn_out, True)`` when BOTH pre-attn norm and attention ran.
          - ``(norm_out, False)`` when Level 3 fell back to Level 2 (pre-attn
            norm completed; caller runs standard attention on ``norm_out``).

        """
        if (
            getattr(self, "_defer_last_combine_mode", 0) < 3
            or not self.use_attn_res
            or not has_pending_chunk_combine()
            or in_piecewise_cudagraph()
            or in_cudagraph_capture_or_warmup()
            or torch.compiler.is_compiling()
            or envs.VLLM_BATCH_INVARIANT
        ):
            return None
        pending = pop_pending_chunk_combine(delta)
        if pending is None:
            return None

        waited = False
        block_write_idx = self.block_write_idx if self.is_block_write_layer else -1
        norm_w = self.self_attention_res_norm.weight
        qk_w = self.self_attention_res_proj.weight.squeeze(0)
        out_norm_w = self.input_layernorm.weight
        eps = self.self_attention_res_norm.variance_epsilon
        out_norm_eps = self.input_layernorm.variance_epsilon
        try:
            num_tokens = prefix_sum.shape[0]
            ready_rows = pending.ready_rows
            cand_delta2 = getattr(pending, "delta2", None)
            delta2_invalid = cand_delta2 is not None and not (
                isinstance(cand_delta2, torch.Tensor)
                and cand_delta2.shape == delta.shape
                and cand_delta2.dtype == delta.dtype == prefix_sum.dtype
                and cand_delta2.device == delta.device
                and cand_delta2.is_contiguous()
                and callable(getattr(pending.done_event, "claim_delta2", None))
            )
            min_split_rows = 256
            if (
                delta2_invalid
                or not (min_split_rows <= ready_rows <= num_tokens - min_split_rows)
                or not prefix_sum.is_contiguous()
                or not delta.is_contiguous()
                or delta.shape[0] != num_tokens
                or residual.ndim != 3
                or residual.shape[0] != num_tokens
                or uses_native_sm100_attn_res(
                    prefix_sum,
                    delta,
                    residual,
                    num_blocks=self.prev_valid_blocks,
                    block_write_idx=block_write_idx,
                )
            ):
                wait_pending_chunk_combine(pending)
                waited = True
                norm_out = attn_res(
                    prefix_sum,
                    delta,
                    residual,
                    norm_w,
                    qk_w,
                    out_norm_w,
                    num_blocks=self.prev_valid_blocks,
                    block_write_idx=block_write_idx,
                    eps=eps,
                    output_norm_eps=out_norm_eps,
                )
                return norm_out, False

            fused_delta2: torch.Tensor | None = None
            if cand_delta2 is not None:
                if not pending.done_event.claim_delta2():
                    wait_pending_chunk_combine(pending)
                    waited = True
                    norm_out = attn_res(
                        prefix_sum,
                        delta,
                        residual,
                        norm_w,
                        qk_w,
                        out_norm_w,
                        num_blocks=self.prev_valid_blocks,
                        block_write_idx=block_write_idx,
                        eps=eps,
                        output_norm_eps=out_norm_eps,
                    )
                    return norm_out, False
                fused_delta2 = cand_delta2

            hidden_size = int(prefix_sum.shape[1])

            def _run_slice_norm(
                start: int,
                end: int,
                out_slice: torch.Tensor,
                want_mxfp8: bool,
            ) -> QuantizedActivation | None:
                if (
                    want_mxfp8
                    and envs.VLLM_KIMI_K3_ATTN_RES_MXFP8_FUSE
                    and envs.VLLM_PREFILL_QUANT_FUSION
                    and hidden_size % 128 == 0
                ):
                    if fused_delta2 is not None:
                        _, q_act = attn_res_with_mxfp8(
                            prefix_sum[start:end],
                            delta[start:end],
                            residual[start:end],
                            norm_w,
                            qk_w,
                            out_norm_w,
                            num_blocks=self.prev_valid_blocks,
                            block_write_idx=block_write_idx,
                            eps=eps,
                            output_norm_eps=out_norm_eps,
                            delta2=fused_delta2[start:end],
                            out=out_slice,
                        )
                    else:
                        _, q_act = attn_res_with_mxfp8(
                            prefix_sum[start:end],
                            delta[start:end],
                            residual[start:end],
                            norm_w,
                            qk_w,
                            out_norm_w,
                            num_blocks=self.prev_valid_blocks,
                            block_write_idx=block_write_idx,
                            eps=eps,
                            output_norm_eps=out_norm_eps,
                            out=out_slice,
                        )
                    return q_act
                if fused_delta2 is not None:
                    attn_res(
                        prefix_sum[start:end],
                        delta[start:end],
                        residual[start:end],
                        norm_w,
                        qk_w,
                        out_norm_w,
                        num_blocks=self.prev_valid_blocks,
                        block_write_idx=block_write_idx,
                        eps=eps,
                        output_norm_eps=out_norm_eps,
                        delta2=fused_delta2[start:end],
                        out=out_slice,
                    )
                else:
                    attn_res(
                        prefix_sum[start:end],
                        delta[start:end],
                        residual[start:end],
                        norm_w,
                        qk_w,
                        out_norm_w,
                        num_blocks=self.prev_valid_blocks,
                        block_write_idx=block_write_idx,
                        eps=eps,
                        output_norm_eps=out_norm_eps,
                        out=out_slice,
                    )
                return None

            def _run_head_norm(
                out_slice: torch.Tensor, want_mxfp8: bool
            ) -> QuantizedActivation | None:
                return _run_slice_norm(0, ready_rows, out_slice, want_mxfp8)

            def _wait_combine() -> None:
                nonlocal waited
                wait_pending_chunk_combine(pending)
                waited = True

            def _run_tail_norm(
                out_slice: torch.Tensor, want_mxfp8: bool
            ) -> QuantizedActivation | None:
                return _run_slice_norm(ready_rows, num_tokens, out_slice, want_mxfp8)

            if self.use_sequence_parallel:
                ring_out = try_run_ring_hop_attention_with_deferred_combine(
                    self,
                    positions,
                    prefix_sum,
                    ready_rows=ready_rows,
                    run_head_norm=_run_head_norm,
                    wait_combine=_wait_combine,
                    run_tail_norm=_run_tail_norm,
                )
                if ring_out is not None:
                    return ring_out, True

            eager_out = try_run_eager_attention_with_deferred_combine(
                self,
                positions,
                prefix_sum,
                ready_rows=ready_rows,
                run_head_norm=_run_head_norm,
                wait_combine=_wait_combine,
                run_tail_norm=_run_tail_norm,
                sp_all_gather_fn=sp_all_gather,
                sp_reduce_scatter_fn=sp_reduce_scatter,
            )
            if eager_out is not None:
                return eager_out, True

            # Unsupported attention module: fall back identically to Level 2.
            norm_out = prefix_sum.new_empty(prefix_sum.shape)
            _run_head_norm(norm_out[:ready_rows], False)
            _wait_combine()
        except BaseException:
            if not waited:
                _abort_pending_combine_comm_only(pending)
            raise
        _run_tail_norm(norm_out[ready_rows:], False)
        return norm_out, False

    @property
    def tp_all_gather_widths(self) -> tuple[tuple[int, torch.dtype], ...]:
        """Packed int32 row width(s) for SM120 MXFP8 SP all-gather."""
        if not (
            self.use_sequence_parallel
            and self.use_attn_res
            and self.hidden_size == 7168
            and getattr(envs, "VLLM_KIMI_K3_SM120_SP_AG_MXFP8", False)
            and not getattr(envs, "VLLM_BATCH_INVARIANT", False)
        ):
            return ()
        from vllm.models.kimi_k3.nvidia.ops.sp_ag_mxfp8 import (
            packed_mxfp8_i32_cols,
        )

        if isinstance(self.self_attn, KimiK3DeltaAttention):
            if getattr(self.self_attn, "_can_fuse_in_proj_mxfp8", False):
                return ((packed_mxfp8_i32_cols(self.hidden_size), torch.int32),)
            return ()
        if isinstance(self.self_attn, KimiK3DSAAttention):
            mla = self.self_attn.mla_attn
            can_qkv = getattr(mla, "_can_fuse_qkv_a_mxfp8_input", False)
            can_share_g = getattr(mla, "_can_share_qkv_g_mxfp8_input", False)
            if (
                self.self_attn._packed is None
                and mla.q_lora_rank is not None
                and mla.fused_qkv_a_proj is not None
                and (can_qkv or can_share_g)
                and (mla.g_proj is None or can_share_g)
            ):
                if mla.is_sparse and not mla.skip_topk:
                    if self.self_attn.dsa_indexer.supports_precomputed_wkv:
                        wkv_weight = self.self_attn.dsa_indexer.wkv_index.weight
                        wkv_dim = int(wkv_weight.shape[0])
                        if wkv_dim > 0 and wkv_dim % 8 == 0:
                            return (
                                (
                                    packed_mxfp8_i32_cols(self.hidden_size, wkv_dim),
                                    torch.int32,
                                ),
                            )
                    return ()
                return ((packed_mxfp8_i32_cols(self.hidden_size), torch.int32),)
        return ()

    def _try_sp_ag_mxfp8_pre_attn_and_attention(
        self,
        positions: torch.Tensor,
        hidden_states: Any,
        residual: torch.Tensor,
        prefix_sum: torch.Tensor,
    ) -> tuple[Any, torch.Tensor, torch.Tensor] | None:
        """SM120 decode SP-AG-MXFP8 fast path: fuses local MXFP8 packing into
        sharded AttnRes, optionally projects exact BF16 DSA `wkv_index` into
        the packed tail, gathers int32 rows over PCIe IPC (-48.4% / -46.2%
        wire bytes), unpacks + F8_128x4 swizzles, and feeds `self_attn`."""
        if not getattr(envs, "VLLM_KIMI_K3_SM120_SP_AG_MXFP8", False):
            return None
        full_num_tokens = int(positions.shape[0])
        shard_rows = int(prefix_sum.shape[0])
        if full_num_tokens <= 0 or shard_rows <= 0:
            return None
        if getattr(envs, "VLLM_KIMI_K3_RING_HOP_OVERLAP", False):
            from vllm.models.kimi_k3.nvidia.ring_hop_overlap import (
                _min_streamed_shard_rows,
            )

            if shard_rows >= _min_streamed_shard_rows():
                return None

        extra_wkv_cols: int | None
        if callable(getattr(self.self_attn, "can_consume_sp_ag_mxfp8", None)):
            if not self.self_attn.can_consume_sp_ag_mxfp8(prefix_sum, full_num_tokens):
                return None
            extra_wkv_cols = 0
        elif callable(getattr(self.self_attn, "sp_ag_mxfp8_extra_wkv_cols", None)):
            extra_wkv_cols = self.self_attn.sp_ag_mxfp8_extra_wkv_cols(
                prefix_sum, full_num_tokens
            )
            if extra_wkv_cols is None:
                return None
        else:
            return None

        block_write_idx = self.block_write_idx if self.is_block_write_layer else -1
        ipc_fuse_enabled = bool(
            getattr(envs, "VLLM_KIMI_K3_SM120_IPC_ATTN_RES_FUSE", False)
        )
        is_deferred_delta = ipc_fuse_enabled and not (
            hidden_states is None or isinstance(hidden_states, torch.Tensor)
        )
        delta_probe = None if is_deferred_delta else hidden_states
        if not _sm120_sp_ag_mxfp8_eligible(
            prefix_sum,
            delta_probe,
            residual,
            self.prev_valid_blocks,
            block_write_idx,
        ):
            return None

        from vllm.models.kimi_k3.nvidia.ops.sp_ag_mxfp8 import (
            packed_mxfp8_row_bytes,
            sp_all_gather_packed_mxfp8,
        )

        if is_deferred_delta:
            from vllm.models.kimi_k3.nvidia.ops.sm120_pcie_ipc_ar_attn_res import (
                fused_collective_attn_res_packed_mxfp8,
            )

            deferred_in = hidden_states
            if deferred_in.delta_local is not None:
                pending = pop_pending_chunk_combine(deferred_in.delta_local)
                if pending is not None:
                    wait_pending_chunk_combine(pending)
            else:
                flush_pending_chunk_combine()
            packed_i32, bf16_shard = fused_collective_attn_res_packed_mxfp8(
                prefix_sum,
                deferred_in,
                residual,
                self.self_attention_res_norm.weight,
                self.self_attention_res_proj.weight.squeeze(0),
                self.input_layernorm.weight,
                num_blocks=self.prev_valid_blocks,
                block_write_idx=block_write_idx,
                eps=self.self_attention_res_norm.variance_epsilon,
                output_norm_eps=self.input_layernorm.variance_epsilon,
                extra_bf16_cols=extra_wkv_cols,
                emit_bf16_out=extra_wkv_cols > 0,
            )
        else:
            tensor_in = hidden_states
            if tensor_in is None:
                flush_pending_chunk_combine()
            else:
                pending = pop_pending_chunk_combine(tensor_in)
                if pending is not None:
                    wait_pending_chunk_combine(pending)

            packed_i32, bf16_shard = attn_res_packed_mxfp8(
                prefix_sum,
                tensor_in,
                residual,
                self.self_attention_res_norm.weight,
                self.self_attention_res_proj.weight.squeeze(0),
                self.input_layernorm.weight,
                num_blocks=self.prev_valid_blocks,
                block_write_idx=block_write_idx,
                eps=self.self_attention_res_norm.variance_epsilon,
                output_norm_eps=self.input_layernorm.variance_epsilon,
                extra_bf16_cols=extra_wkv_cols,
                emit_bf16_out=extra_wkv_cols > 0,
            )
        if extra_wkv_cols > 0:
            assert bf16_shard is not None
            mxfp8_bf16_cols = packed_mxfp8_row_bytes(prefix_sum.shape[1]) // 2
            wkv_dst = packed_i32.view(prefix_sum.dtype)[:, mxfp8_bf16_cols:]
            self.self_attn.project_local_wkv(bf16_shard, out=wkv_dst)

        pre_attn_mxfp8, precomputed_wkv = sp_all_gather_packed_mxfp8(
            packed_i32,
            full_num_tokens,
            prefix_sum.shape[1],
            prefix_sum.dtype,
            extra_bf16_cols=extra_wkv_cols,
        )
        if precomputed_wkv is not None:
            attn_out: torch.Tensor | DeferredCollectiveDelta = self.self_attn(
                hidden_states=pre_attn_mxfp8.data,
                positions=positions,
                prequantized_mxfp8=pre_attn_mxfp8,
                precomputed_wkv=precomputed_wkv,
            )
        else:
            attn_out = self.self_attn(
                hidden_states=pre_attn_mxfp8.data,
                positions=positions,
                prequantized_mxfp8=pre_attn_mxfp8,
            )
        assert isinstance(attn_out, torch.Tensor)
        if attn_out.shape[0] == full_num_tokens:
            if ipc_fuse_enabled and getattr(self, "use_attn_res", True):
                from vllm.models.kimi_k3.nvidia.ops import (
                    sm120_pcie_ipc_ar_attn_res as _ipc_ar,
                )

                if _ipc_ar.can_defer_collective_to_attn_res(
                    attn_out, shard_rows, is_all_reduce=False
                ):
                    attn_out = _ipc_ar.DeferredCollectiveDelta(
                        collective_input=_ipc_ar.sp_pad_for_reduce_scatter(attn_out),
                        rows=shard_rows,
                        delta_local=None,
                        is_all_reduce=False,
                    )
                else:
                    attn_out = sp_reduce_scatter(attn_out)
            else:
                attn_out = sp_reduce_scatter(attn_out)
        return attn_out, prefix_sum, residual

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor | DeferredCollectiveDelta | None,
        residual: torch.Tensor | None,
        prefix_sum: torch.Tensor | None = None,
        *,
        allow_defer_collective: bool = False,
        **kwargs,
    ) -> tuple[
        torch.Tensor | DeferredCollectiveDelta, torch.Tensor | None, torch.Tensor
    ]:
        pre_attn_mxfp8: QuantizedActivation | None = None
        ipc_fuse_enabled = bool(
            getattr(envs, "VLLM_KIMI_K3_SM120_IPC_ATTN_RES_FUSE", False)
        )
        can_pre_attn_fuse = (
            not self.use_sequence_parallel
            and self.use_attn_res
            and residual is not None
            and prefix_sum is not None
            and callable(
                getattr(self.self_attn, "can_consume_prequantized_mxfp8", None)
            )
            and self.self_attn.can_consume_prequantized_mxfp8(prefix_sum)
        )
        defer3_res: tuple[torch.Tensor, bool] | None = None
        if (
            not can_pre_attn_fuse
            and getattr(self, "_defer_last_combine_mode", 0) >= 3
            and self.use_attn_res
            and isinstance(hidden_states, torch.Tensor)
            and residual is not None
            and prefix_sum is not None
        ):
            defer3_res = self._try_pre_attn_and_attention_defer3(
                positions, hidden_states, residual, prefix_sum
            )
        if defer3_res is not None:
            hidden_states, attn_done = defer3_res
        elif (
            self.use_sequence_parallel
            and self.use_attn_res
            and residual is not None
            and prefix_sum is not None
            and (
                sp_ag_res := self._try_sp_ag_mxfp8_pre_attn_and_attention(
                    positions, hidden_states, residual, prefix_sum
                )
            )
            is not None
        ):
            hidden_states, prefix_sum, residual = sp_ag_res
            attn_done = True
        else:
            attn_done = False
            if can_pre_attn_fuse:
                assert residual is not None
                assert prefix_sum is not None
                hidden_states, pre_attn_mxfp8, prefix_sum, residual = (
                    self._pre_attn_norm_mxfp8(hidden_states, residual, prefix_sum)
                )
            else:
                hidden_states, prefix_sum, residual = self._pre_attn_norm(
                    hidden_states, residual, prefix_sum
                )
        assert hidden_states is not None

        if not attn_done:
            assert isinstance(hidden_states, torch.Tensor)
            if self.use_sequence_parallel:
                ring_hop_out = try_run_ring_hop_attention(
                    self, hidden_states, positions
                )
                if ring_hop_out is not None:
                    hidden_states = ring_hop_out
                else:
                    hidden_states = sp_all_gather(hidden_states)
                    # Remove SP padding before attention.
                    hidden_states = hidden_states[: positions.shape[0]]
                    M = hidden_states.shape[0]
                    # Attention.
                    attn_raw = self._run_self_attn(positions, hidden_states)
                    # GEMM-RS returns the local sequence shard; standard O-proj
                    # preserves M.
                    if attn_raw.shape[0] == M:
                        if (
                            ipc_fuse_enabled
                            and self.use_attn_res
                            and prefix_sum is not None
                            and can_defer_collective_to_attn_res(
                                attn_raw,
                                int(prefix_sum.shape[0]),
                                is_all_reduce=False,
                            )
                        ):
                            hidden_states = DeferredCollectiveDelta(
                                collective_input=sp_pad_for_reduce_scatter(attn_raw),
                                rows=int(prefix_sum.shape[0]),
                                delta_local=None,
                                is_all_reduce=False,
                            )
                        else:
                            # Add SP padding if needed, and perform reduce scatter.
                            hidden_states = sp_reduce_scatter(attn_raw)
                    else:
                        hidden_states = attn_raw
            else:
                # Attention.
                if (
                    ipc_fuse_enabled
                    and self.use_attn_res
                    and prefix_sum is not None
                    and can_defer_o_proj_all_reduce(self.self_attn, prefix_sum)
                ):
                    o_proj = self.self_attn.o_proj
                    orig_reduce = o_proj.reduce_results
                    o_proj.reduce_results = False
                    try:
                        attn_unreduced = self._run_self_attn(
                            positions,
                            hidden_states,
                            prequantized_mxfp8=pre_attn_mxfp8,
                        )
                    finally:
                        o_proj.reduce_results = orig_reduce
                    hidden_states = DeferredCollectiveDelta(
                        collective_input=attn_unreduced,
                        rows=int(prefix_sum.shape[0]),
                        delta_local=None,
                        is_all_reduce=True,
                    )
                else:
                    hidden_states = self._run_self_attn(
                        positions, hidden_states, prequantized_mxfp8=pre_attn_mxfp8
                    )

        post_attn_probe = (
            prefix_sum
            if isinstance(hidden_states, DeferredCollectiveDelta)
            and prefix_sum is not None
            else cast(torch.Tensor, hidden_states)
        )
        if (
            self.use_attn_res
            and residual is not None
            and prefix_sum is not None
            and isinstance(self.mlp, KimiMLP)
            and self.mlp.can_consume_prequantized_mxfp8(post_attn_probe)
        ):
            norm_states, shared_mxfp8, prefix_sum, residual = self._post_attn_norm_impl(
                hidden_states, residual, prefix_sum, fuse_mxfp8=True
            )
            assert shared_mxfp8 is not None
            rows = int(norm_states.shape[0])
            if (
                allow_defer_collective
                and ipc_fuse_enabled
                and can_defer_mlp_output_collective(
                    self.mlp, rows, use_sequence_parallel=self.use_sequence_parallel
                )
            ):
                with self.mlp._defer_output_collective():
                    mlp_unreduced = self.mlp(shared_mxfp8)
                coll_in = (
                    sp_pad_for_reduce_scatter(mlp_unreduced)
                    if self.use_sequence_parallel
                    else mlp_unreduced
                )
                return (
                    DeferredCollectiveDelta(
                        collective_input=coll_in,
                        rows=rows,
                        delta_local=None,
                        is_all_reduce=not self.use_sequence_parallel,
                    ),
                    prefix_sum,
                    residual,
                )
            hidden_states = self.mlp(shared_mxfp8)
            return hidden_states, prefix_sum, residual

        fuse_mxfp8 = (
            self.use_attn_res
            and residual is not None
            and prefix_sum is not None
            and isinstance(self.mlp, KimiMoE)
            and self.mlp.can_consume_prequantized_mxfp8(post_attn_probe)
        )
        if fuse_mxfp8:
            assert isinstance(self.mlp, KimiMoE)
            if getattr(self.mlp, "_can_share_humming_mxfp8_input", False):
                (
                    norm_states,
                    shared_mxfp8,
                    shared_humming_mxfp8,
                    prefix_sum,
                    residual,
                ) = self._post_attn_norm_dual_mxfp8(hidden_states, residual, prefix_sum)
                hidden_states = self.mlp(
                    norm_states,
                    prequantized_mxfp8=shared_mxfp8,
                    prequantized_humming_mxfp8=shared_humming_mxfp8,
                    allow_defer_collective=allow_defer_collective,
                )
            else:
                norm_states, shared_mxfp8, prefix_sum, residual = (
                    self._post_attn_norm_impl(
                        hidden_states, residual, prefix_sum, fuse_mxfp8=True
                    )
                )
                hidden_states = self.mlp(
                    norm_states,
                    prequantized_mxfp8=shared_mxfp8,
                    allow_defer_collective=allow_defer_collective,
                )
            return hidden_states, prefix_sum, residual

        norm_states, prefix_sum, residual = self._post_attn_norm(
            hidden_states, residual, prefix_sum
        )

        # MoE/MLP.
        if isinstance(self.mlp, KimiMoE):
            hidden_states = self.mlp(
                norm_states, allow_defer_collective=allow_defer_collective
            )
        elif (
            allow_defer_collective
            and ipc_fuse_enabled
            and isinstance(self.mlp, KimiMLP)
            and can_defer_mlp_output_collective(
                self.mlp,
                int(norm_states.shape[0]),
                use_sequence_parallel=self.use_sequence_parallel,
            )
        ):
            rows = int(norm_states.shape[0])
            with self.mlp._defer_output_collective():
                mlp_unreduced = self.mlp(norm_states)
            coll_in = (
                sp_pad_for_reduce_scatter(mlp_unreduced)
                if self.use_sequence_parallel
                else mlp_unreduced
            )
            hidden_states = DeferredCollectiveDelta(
                collective_input=coll_in,
                rows=rows,
                delta_local=None,
                is_all_reduce=not self.use_sequence_parallel,
            )
        else:
            hidden_states = self.mlp(norm_states)
        return hidden_states, prefix_sum, residual


# (param_name, shard_name, shard_id) for the merged DSA wkv_index.
_DSA_STACKED_PARAMS_MAPPING = [
    (".self_attn.dsa_indexer.wkv_index.", ".self_attn.indexer.wk.", 0),
    (".self_attn.dsa_indexer.wkv_index.", ".self_attn.indexer.weights_proj.", 1),
]

# DSA indexer weight rename mapping. Specific rules must come before the
# generic ".self_attn.indexer." rule: the loop breaks on the first match.
_DSA_RENAME_PARAMS_MAPPING = [
    (".self_attn.dsa_indexer.wq_index.", ".self_attn.indexer.wq_b."),
    (".self_attn.dsa_indexer.k_index_norm.", ".self_attn.indexer.k_norm."),
    # Generic fallback for already-nested indexer names
    (".self_attn.dsa_indexer.", ".self_attn.indexer."),
]


class KimiLinearModel(nn.Module, EagleModelMixin, SupportsQuant):
    packed_modules_mapping = {
        "gate_up_proj": ["gate_proj", "up_proj"],
        "in_proj_qkvgfab": ["q_proj", "k_proj", "v_proj", "b_proj", "f_a_proj"],
        "conv1d": ["q_conv1d", "k_conv1d", "v_conv1d"],
        "fused_qkv_a_proj": ["q_a_proj", "kv_a_proj_with_mqa"],
        "fused_qkv_a_g_proj": ["q_a_proj", "kv_a_proj_with_mqa", "g_proj"],
    }

    supports_aux_hidden_states_over_pp = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()

        config = vllm_config.model_config.hf_text_config
        self.config = config
        self.attn_res_block_size: int | None = config.attn_res_block_size
        self.use_attn_res = self.attn_res_block_size is not None
        parallel_config = vllm_config.parallel_config
        self.use_sequence_parallel = use_kimi_k3_sequence_parallel(vllm_config)
        if self.use_sequence_parallel:
            logger.info_once(
                "Kimi K3 model-level sequence parallelism is enabled.",
                scope="global",
            )

        self.vocab_size = config.vocab_size

        # GEMM-RS/AR uses NCCL symmetric-memory multicast, which requires all
        # TP ranks to belong to one NVLink domain.
        self.run_gemm_rs_ar = maybe_init_gemm_rs_ar(
            vllm_config, self.use_sequence_parallel
        )

        if get_pp_group().is_first_rank or spec_decode_needs_target_embed(vllm_config):
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                prefix=f"{prefix}.embed_tokens",
            )
        else:
            self.embed_tokens = PPMissingLayer()

        # Aux stream for overlapping the MLA g_proj output-gate GEMM with the
        # attention front-end; created at the model level and threaded into
        # each attention layer.
        aux_stream = torch.cuda.Stream()

        # Single model-level top-k buffer shared by all DSA layers.
        # [max_num_batched_tokens + dcp_kg_slack, index_topk] int32.
        self.topk_indices_buffer: torch.Tensor | None = None
        if config.dsa_config is not None and any(
            config.is_dsa_layer(layer_idx)
            for layer_idx in range(config.num_hidden_layers)
        ):
            topk_buffer_device = "cuda" if torch.cuda.is_available() else "cpu"
            # In allgather_k mode prefill rows are padded to ceil(P/W) per
            # rank, so the all-gathered output takes num_decode_tokens +
            # W*ceil(P/W) rows, at most W-1 more than num_actual_tokens.
            dcp_kg_slack = (
                parallel_config.decode_context_parallel_size - 1
                if parallel_config.decode_context_parallel_size > 1
                else 0
            )
            self.topk_indices_buffer = torch.empty(
                (
                    vllm_config.scheduler_config.max_num_batched_tokens + dcp_kg_slack,
                    config.dsa_config.index_topk,
                ),
                dtype=torch.int32,
                device=topk_buffer_device,
            )

        def get_layer(prefix: str):
            return KimiDecoderLayer(
                config,
                vllm_config,
                prefix,
                aux_stream=aux_stream,
                run_gemm_rs_ar=self.run_gemm_rs_ar,
                topk_indices_buffer=self.topk_indices_buffer,
                register_with_eplb=vllm_config.parallel_config.enable_eplb,
            )

        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            get_layer,
            prefix=f"{prefix}.layers",
        )

        if config.dsa_config is not None:
            # A DSA layer silently built as dense MLA would be invisible in
            # outputs; check the wiring matches dsa_config.
            n_dsa_built = sum(
                isinstance(layer.self_attn, KimiK3DSAAttention)
                for layer in self.layers[self.start_layer : self.end_layer]
            )
            n_dsa_expected = sum(
                config.is_dsa_layer(layer_idx)
                for layer_idx in range(self.start_layer, self.end_layer)
            )
            assert n_dsa_built == n_dsa_expected, (
                f"DSA wiring broken: built {n_dsa_built} DSA attention layers "
                f"but dsa_config expects {n_dsa_expected}."
            )

        self.num_attn_res_blocks = (
            cdiv(self.end_layer, self.attn_res_block_size)
            if self.attn_res_block_size is not None
            else 0
        )

        if get_pp_group().is_last_rank:
            self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            if self.use_attn_res:
                self.output_attn_res_norm = RMSNorm(
                    config.hidden_size, eps=config.rms_norm_eps
                )
                self.output_attn_res_proj = ReplicatedLinear(
                    config.hidden_size,
                    1,
                    bias=False,
                    quant_config=None,
                    prefix=f"{prefix}.output_attn_res_proj",
                )
        else:
            self.norm = PPMissingLayer()
            if self.use_attn_res:
                self.output_attn_res_norm = PPMissingLayer()
                self.output_attn_res_proj = PPMissingLayer()

        world_size = get_tensor_model_parallel_world_size()
        assert config.num_attention_heads % world_size == 0, (
            "num_attention_heads must be divisible by world_size"
        )
        _enable_kimi_defer_last_combine(
            self.layers[self.start_layer : self.end_layer],
            use_sequence_parallel=self.use_sequence_parallel,
            tp_size=world_size,
            compilation_mode=vllm_config.compilation_config.mode,
            cudagraph_mode=vllm_config.compilation_config.cudagraph_mode,
            fuse_moe_add=(
                self.use_attn_res
                and envs.VLLM_KIMI_K3_ATTN_RES_FUSE_MOE_ADD
                and not envs.VLLM_BATCH_INVARIANT
            ),
        )
        prefetch_next_attention(self.layers[self.start_layer : self.end_layer])
        spec_cfg = vllm_config.speculative_config
        draft_mc = getattr(spec_cfg, "draft_model_config", None)
        draft_archs = tuple(getattr(draft_mc, "architectures", None) or ())
        draft_hf = getattr(draft_mc, "hf_config", None)
        is_qwen3_dflash_draft = bool(
            any(
                arch in ("Qwen3DSparkModel", "Qwen3OmniDSparkModel", "DFlashDraftModel")
                for arch in draft_archs
            )
            or (
                "DSparkDraftModel" in draft_archs
                and getattr(draft_hf, "model_type", None) == "qwen3"
            )
        )
        self._keep_sp_sharded_aux = bool(
            envs.VLLM_KIMI_K3_DSPARK_TP_MXFP8
            and self.use_sequence_parallel
            and world_size > 1
            and get_pp_group().world_size == 1
            and parallel_config.prefill_context_parallel_size == 1
            and vllm_config.compilation_config.cudagraph_mode == CUDAGraphMode.NONE
            and spec_cfg is not None
            and getattr(spec_cfg, "prefill_context_kv_only", False)
            and is_qwen3_dflash_draft
        )

    def cudagraph_warmup_breakpoints(self) -> tuple[int, ...]:
        if not getattr(envs, "VLLM_KIMI_K3_SM120_IPC_ATTN_RES_FUSE", False):
            return ()
        tp_size = get_tensor_model_parallel_world_size()
        use_sp = bool(
            getattr(
                self,
                "use_sequence_parallel",
                getattr(getattr(self, "model", None), "use_sequence_parallel", False),
            )
        )
        if use_sp and tp_size > 1:
            return (
                SM120_IPC_ATTN_RES_MAX_ROWS,
                SM120_IPC_ATTN_RES_MAX_ROWS * tp_size,
            )
        return (SM120_IPC_ATTN_RES_MAX_ROWS,)

    def cudagraph_pre_capture_key(self) -> Hashable:
        return (type(self), id(self))

    def prepare_for_cudagraph_capture(
        self,
        num_tokens: int,
        attn_metadata: Any | None,
    ) -> None:
        del num_tokens, attn_metadata
        if getattr(envs, "VLLM_KIMI_K3_SM120_IPC_ATTN_RES_FUSE", False):
            warmup_sm120_pcie_ipc_attn_res(get_tp_group())

    def make_empty_intermediate_tensors(
        self,
        batch_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> IntermediateTensors:
        # With sequence parallelism, each TP rank receives its own rows.
        rows = batch_size
        if self.use_sequence_parallel:
            rows = cdiv(batch_size, get_tensor_model_parallel_world_size())
        residual_shape: tuple[int, ...] = (rows, self.config.hidden_size)
        if self.use_attn_res:
            assert self.attn_res_block_size is not None
            residual_shape = (
                rows,
                cdiv(self.start_layer, self.attn_res_block_size),
                self.config.hidden_size,
            )
        return IntermediateTensors(
            {
                "hidden_states": torch.zeros(
                    (rows, self.config.hidden_size), dtype=dtype, device=device
                ),
                "residual": torch.zeros(residual_shape, dtype=dtype, device=device),
            }
        )

    def _set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        super()._set_aux_hidden_state_layers(layers)
        if self.use_attn_res and self._aux_attn_res_stream:
            pp = get_pp_group()
            if not pp.is_last_rank and self.end_layer in self.aux_hidden_state_layers:
                raise ValueError(
                    f"Auxiliary layer {self.end_layer} cannot end a non-final PP "
                    "stage when VLLM_KIMI_K3_AUX_ATTN_RES_STREAM=1"
                )
        if self.use_attn_res:
            logger.info_once(
                "Kimi-K3 aux hidden capture: layers=%s mode=%s "
                "(VLLM_KIMI_K3_AUX_ATTN_RES_STREAM=%d)",
                self.aux_hidden_state_layers,
                "attn_res_stream" if self._aux_attn_res_stream else "prefix_only",
                int(self._aux_attn_res_stream),
            )

    @property
    def _aux_attn_res_stream(self) -> bool:
        return envs.VLLM_KIMI_K3_AUX_ATTN_RES_STREAM

    def _capture_aux_hidden_stream(
        self,
        layer_idx: int,
        prefix_sum: torch.Tensor,
        pending_mlp_out: torch.Tensor | None,
        block_residual: torch.Tensor,
    ) -> torch.Tensor:
        """Return the AttnRes stream after `layer_idx`."""
        flush_pending_chunk_combine()
        prefix = prefix_sum if pending_mlp_out is None else prefix_sum + pending_mlp_out
        if not (self._aux_attn_res_stream and self.use_attn_res):
            return prefix

        if layer_idx + 1 < self.end_layer:
            consumer = self.layers[layer_idx + 1]
            score_norm = consumer.self_attention_res_norm
            score_proj = consumer.self_attention_res_proj
            num_blocks = consumer.prev_valid_blocks
        elif get_pp_group().is_last_rank:
            score_norm = self.output_attn_res_norm
            score_proj = self.output_attn_res_proj
            num_blocks = self.num_attn_res_blocks
        else:
            raise RuntimeError("Auxiliary AttnRes capture crossed a PP boundary")

        return attn_res(
            prefix,
            None,
            block_residual,
            score_norm.weight,
            score_proj.weight.squeeze(0),
            None,
            num_blocks=num_blocks,
            block_write_idx=-1,
            eps=score_norm.variance_epsilon,
            output_norm_eps=0.0,
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
        already_sp_sharded = False
        if get_pp_group().is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            elif (
                input_ids is not None
                and self.use_sequence_parallel
                and type(self).embed_input_ids is KimiLinearModel.embed_input_ids
                and (
                    sharded := sp_embed_tokens_lossless_rs(self.embed_tokens, input_ids)
                )
                is not None
            ):
                hidden_states = sharded
                already_sp_sharded = True
            else:
                hidden_states = self.embed_input_ids(input_ids)
            residual = None
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
            residual = intermediate_tensors["residual"]
        assert hidden_states is not None

        full_num_tokens = positions.shape[0]
        if self.use_sequence_parallel:
            if envs.VLLM_MOE_SKIP_PADDING and is_forward_context_available():
                forward_context = get_forward_context()
                forward_context.is_padding = sp_padding_mask(
                    forward_context.is_padding, positions
                )
            if get_pp_group().is_first_rank:
                if not already_sp_sharded:
                    hidden_states = sp_shard(hidden_states)
                assert residual is None

        # sharded aux hidden states when sp is enabled
        aux_hidden_states: list[torch.Tensor] = []
        if (
            get_pp_group().is_first_rank
            and self.start_layer in self.aux_hidden_state_layers
        ):
            if self.use_attn_res or residual is None:
                aux_hidden_states.append(hidden_states)
            else:
                aux_hidden_states.append(hidden_states + residual)

        prefix_sum = None
        if self.use_attn_res:
            block_residual = hidden_states.new_empty(
                hidden_states.size(0),
                self.num_attn_res_blocks,
                hidden_states.size(1),
            )
            if residual is not None:
                block_residual[:, : residual.size(1), :].copy_(residual)
            prefix_sum = hidden_states
            hidden_states = None
            residual = block_residual

        is_last_pp_rank = get_pp_group().is_last_rank
        try:
            for layer_idx, layer in enumerate(
                self.layers[self.start_layer : self.end_layer],
                start=self.start_layer,
            ):
                can_defer_layer_out = (
                    self.use_attn_res
                    and ((layer_idx + 1) not in self.aux_hidden_state_layers)
                    and (is_last_pp_rank or (layer_idx + 1) < self.end_layer)
                )
                hidden_states, prefix_sum, residual = layer(
                    positions=positions,
                    hidden_states=hidden_states,
                    prefix_sum=prefix_sum,
                    residual=residual,
                    allow_defer_collective=can_defer_layer_out,
                )
                if (layer_idx + 1) in self.aux_hidden_state_layers:
                    if isinstance(hidden_states, DeferredCollectiveDelta):
                        hidden_states = materialize_deferred_collective_delta(
                            hidden_states
                        )
                    if self.use_attn_res:
                        assert prefix_sum is not None
                        assert residual is not None
                        aux_hidden_state = self._capture_aux_hidden_stream(
                            layer_idx, prefix_sum, hidden_states, residual
                        )
                    else:
                        flush_pending_chunk_combine()
                        assert hidden_states is not None
                        assert residual is not None
                        aux_hidden_state = hidden_states + residual

                    aux_hidden_states.append(aux_hidden_state)

            assert hidden_states is not None
            assert residual is not None
            if not is_last_pp_rank:
                flush_pending_chunk_combine()
                if isinstance(hidden_states, DeferredCollectiveDelta):
                    hidden_states = materialize_deferred_collective_delta(hidden_states)
                assert isinstance(hidden_states, torch.Tensor)
                if prefix_sum is not None:
                    hidden_states = hidden_states + prefix_sum
                if self.use_sequence_parallel and aux_hidden_states:
                    # The runner hands earlier stages' aux hidden states to the
                    # speculator as received, so they cross stages unsharded.
                    aux_hidden_states = _sp_all_gather_hidden_list(
                        aux_hidden_states, full_num_tokens
                    )
                return IntermediateTensors(
                    {
                        "hidden_states": hidden_states,
                        "residual": residual,
                        **self.pack_local_aux_hidden_states(aux_hidden_states),
                    }
                )

            if self.use_attn_res:
                assert prefix_sum is not None
                if isinstance(hidden_states, DeferredCollectiveDelta):
                    if hidden_states.delta_local is not None:
                        pending = pop_pending_chunk_combine(hidden_states.delta_local)
                        if pending is not None:
                            wait_pending_chunk_combine(pending)
                    else:
                        flush_pending_chunk_combine()
                    hidden_states, _ = fused_collective_attn_res(
                        prefix_sum,
                        hidden_states,
                        residual,
                        self.output_attn_res_norm.weight,
                        self.output_attn_res_proj.weight.squeeze(0),
                        None,
                        num_blocks=self.num_attn_res_blocks,
                        block_write_idx=-1,
                        eps=self.output_attn_res_norm.variance_epsilon,
                        output_norm_eps=0.0,
                    )
                else:
                    hidden_states = _attn_res_with_pending_combine(
                        prefix_sum,
                        hidden_states,
                        residual,
                        self.output_attn_res_norm.weight,
                        self.output_attn_res_proj.weight.squeeze(0),
                        None,
                        num_blocks=self.num_attn_res_blocks,
                        block_write_idx=-1,
                        eps=self.output_attn_res_norm.variance_epsilon,
                        output_norm_eps=0.0,
                    )
            else:
                flush_pending_chunk_combine()
                if isinstance(hidden_states, DeferredCollectiveDelta):
                    hidden_states = materialize_deferred_collective_delta(hidden_states)
                assert isinstance(hidden_states, torch.Tensor)
                hidden_states = hidden_states + residual
        except BaseException:
            abort_pending_chunk_combine()
            raise
        finally:
            flush_pending_chunk_combine()

        if self.use_sequence_parallel:
            if (
                aux_hidden_states
                and self._keep_sp_sharded_aux
                and full_num_tokens >= 2048
                and not torch.compiler.is_compiling()
                and not torch.cuda.is_current_stream_capturing()
            ):
                # Keep aux_hidden_states SP-sharded so Qwen3DSpark/DFlash
                # `store_context_kv` projects this rank's rows directly without
                # 5x all-gather + immediate re-sharding.
                hidden_states = sp_all_gather(hidden_states.contiguous())[
                    :full_num_tokens
                ]
            elif aux_hidden_states:
                hidden_states, *aux_hidden_states = _sp_all_gather_hidden_list(
                    [hidden_states, *aux_hidden_states], full_num_tokens
                )
            else:
                hidden_states = sp_all_gather(hidden_states)
                hidden_states = hidden_states[:full_num_tokens]

        # NOTE: the final norm is applied in compute_logits instead of here, so
        # the MTP draft model receives the pre-norm hidden states.
        if aux_hidden_states:
            return hidden_states, aux_hidden_states
        return hidden_states

    def load_weights(
        self,
        weights: Iterable[
            tuple[str, torch.Tensor] | tuple[str, torch.Tensor, dict[str, Any]]
        ],
    ) -> set[str]:
        kda_config = self.config.linear_attn_config
        use_full_rank_gate = bool(
            kda_config and kda_config.get("use_full_rank_gate", False)
        )
        beta_shard_id = 5 if use_full_rank_gate else 3
        stacked_params_mapping = [
            # (param_name, shard_name, shard_id)
            (".in_proj_qkvgfab", ".q_proj", 0),
            (".in_proj_qkvgfab", ".k_proj", 1),
            (".in_proj_qkvgfab", ".v_proj", 2),
            (".in_proj_qkvgfab", ".b_proj", beta_shard_id),
            (".in_proj_qkvgfab", ".f_a_proj", 4),
            (".conv1d", ".q_conv1d", 0),
            (".conv1d", ".k_conv1d", 1),
            (".conv1d", ".v_conv1d", 2),
            (".gate_up_proj", ".gate_proj", 0),
            (".gate_up_proj", ".up_proj", 1),
        ]
        if use_full_rank_gate:
            stacked_params_mapping.append((".in_proj_qkvgfab", ".g_proj", 3))
        if getattr(self.config, "q_lora_rank", None) is not None:
            if self.config.mla_use_output_gate:
                stacked_params_mapping += [
                    (".fused_qkv_a_g_proj", ".q_a_proj", 0),
                    (".fused_qkv_a_g_proj", ".kv_a_proj_with_mqa", 1),
                    (".fused_qkv_a_g_proj", ".g_proj", 2),
                ]
            else:
                stacked_params_mapping += [
                    (".fused_qkv_a_proj", ".q_a_proj", 0),
                    (".fused_qkv_a_proj", ".kv_a_proj_with_mqa", 1),
                ]
            if self.config.dsa_config is not None and self.config.mla_use_output_gate:
                # DSA layers have no fused_qkv_a_g_proj param; fall back to
                # the plain fused_qkv_a_proj mapping.
                stacked_params_mapping += [
                    (".fused_qkv_a_proj", ".q_a_proj", 0),
                    (".fused_qkv_a_proj", ".kv_a_proj_with_mqa", 1),
                ]
        if self.config.dsa_config is not None:
            stacked_params_mapping += _DSA_STACKED_PARAMS_MAPPING
        use_mega_moe = any(
            module.use_mega_moe
            for module in self.modules()
            if isinstance(module, KimiMoE)
        )
        if self.config.is_moe and use_mega_moe:
            expert_params_mapping = make_kimi_k3_mega_moe_expert_params_mapping(
                self.config.num_experts
            )
        elif self.config.is_moe:
            # Params for weights, fp8 weight scales, fp8 activation scales
            # (param_name, weight_name, expert_id, shard_id)
            num_redundant_experts = next(
                (
                    layer.mlp.n_redundant_experts
                    for layer in self.layers
                    if isinstance(layer, KimiDecoderLayer)
                    and isinstance(layer.mlp, KimiMoE)
                ),
                0,
            )
            expert_params_mapping = fused_moe_make_expert_params_mapping(
                self,
                ckpt_gate_proj_name="w1",
                ckpt_down_proj_name="w2",
                ckpt_up_proj_name="w3",
                num_experts=self.config.num_experts,
                num_redundant_experts=num_redundant_experts,
            )
        else:
            expert_params_mapping = []
        expert_params_for = expert_params_lookup(expert_params_mapping)
        params_dict = dict(self.named_parameters())

        # Under the MXFP4 quant interface the routed experts register unpacked
        # params (``w13_weight``), while the compressed-tensors checkpoint names
        # them ``.weight_packed``. Rebind so the expert mapping resolves; scales
        # already share the ``.weight_scale`` suffix.
        experts_unpacked = not use_mega_moe and not any(
            n.endswith("w13_weight_packed") for n in params_dict
        )
        loaded_params: set[str] = set()
        for args in weights:
            name, loaded_weight = args[0], args[1]
            kwargs: dict[str, Any] = args[2] if len(args) > 2 else {}
            if "rotary_emb.inv_freq" in name:
                continue
            if experts_unpacked and name.endswith(".weight_packed"):
                name = name.replace(".weight_packed", ".weight")

            spec_layer = get_spec_layer_idx_from_weight_name(self.config, name)
            if spec_layer is not None:
                continue  # skip spec decode layers for main model
            if "rotary_emb.cos_cached" in name or "rotary_emb.sin_cached" in name:
                # Models trained using ColossalAI may include these tensors in
                # the checkpoint. Skip them.
                continue
            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name:
                    continue
                # We have mlp.experts[0].gate_proj in the checkpoint.
                # Since we handle the experts below in expert_params_mapping,
                # we need to skip here BEFORE we update the name, otherwise
                # name will be updated to mlp.experts[0].gate_up_proj, which
                # will then be updated below in expert_params_mapping
                # for mlp.experts[0].gate_gate_up_proj, which breaks load.
                if ("mlp.experts." in name) and name not in params_dict:
                    continue
                name_mapped = name.replace(weight_name, param_name)
                # Packed projections are only present on compatible layers.
                if name_mapped not in params_dict:
                    continue
                name = name_mapped
                # Skip loading extra bias for GPTQ models.
                if name.endswith(".bias") and name not in params_dict:
                    continue
                if is_pp_missing_parameter(name, self):
                    continue
                param = params_dict[name]
                weight_loader = param.weight_loader
                weight_loader(param, loaded_weight, shard_id)
                break
            else:
                is_expert_weight = False
                for (
                    expert_param_name,
                    expert_weight_name,
                    expert_id,
                    expert_shard_id,
                ) in expert_params_for(name):
                    # A checkpoint expert may map to multiple physical replicas
                    # under EPLB; keep `name` intact and try every matching slot
                    # so local primary and redundant replicas are all loaded.
                    is_expert_weight = True
                    name_mapped = name.replace(expert_weight_name, expert_param_name)
                    if is_pp_missing_parameter(name_mapped, self):
                        continue
                    param = params_dict[name_mapped]
                    weight_loader = param.weight_loader
                    success = weight_loader(
                        param,
                        loaded_weight,
                        name_mapped,
                        expert_id=expert_id,
                        shard_id=expert_shard_id,
                        return_success=True,
                    )
                    if success:
                        loaded_params.add(name_mapped)
                if is_expert_weight:
                    continue
                else:
                    # Rename indexer checkpoint names into the module tree
                    # before the param lookup below.
                    if self.config.dsa_config is not None:
                        for param_name, weight_name in _DSA_RENAME_PARAMS_MAPPING:
                            if weight_name in name:
                                name = name.replace(weight_name, param_name)
                                break
                    # Skip loading extra bias for GPTQ models.
                    if (
                        name.endswith(".bias")
                        and name not in params_dict
                        and not self.config.is_linear_attn
                    ):  # noqa: E501
                        continue
                    # Remapping the name of FP8 kv-scale.
                    remapped_name = maybe_remap_kv_scale_name(name, params_dict)
                    if remapped_name is None:
                        continue
                    name = remapped_name
                    if is_pp_missing_parameter(name, self):
                        continue

                    param = params_dict[name]
                    weight_loader = getattr(
                        param, "weight_loader", default_weight_loader
                    )
                    weight_loader(param, loaded_weight, **kwargs)
            loaded_params.add(name)
        return loaded_params


class KimiLinearForCausalLM(
    nn.Module,
    HasInnerState,
    SupportsPP,
    MixtureOfExperts,
    IsHybrid,
    SupportsEagle3,
    SupportsReplaySSM,
):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        self.model_config = vllm_config.model_config
        self.vllm_config = vllm_config
        self.config = self.model_config.hf_config
        quant_config = vllm_config.quant_config
        self.quant_config = quant_config
        self.model = KimiLinearModel(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        if get_pp_group().is_last_rank:
            self.lm_head = ParallelLMHead(
                self.config.vocab_size,
                self.config.hidden_size,
                quant_config=quant_config,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
        else:
            self.lm_head = PPMissingLayer()
        enable_kimi_k3_low_latency_gemm(self, self.model_config.dtype)
        logit_scale = getattr(self.config, "logit_scale", 1.0)
        self.logits_processor = LogitsProcessor(
            self.config.vocab_size, scale=logit_scale
        )
        # decode_backend=latency_specialized: a specialized decode executor over
        # self.model, built by the model state once the weights are loaded.
        self.specialized_decode_config = specialized_decode_config(vllm_config)
        self.specialized_decode: SpecializedDecode | None = None
        # The final norm is applied in compute_logits unless the specialized decode
        # applies it in forward.
        self.needs_norm_in_logits = True
        self.set_moe_parameters(vllm_config)

    def set_moe_parameters(self, vllm_config: VllmConfig) -> None:
        """Register the MoE layers with EPLB (`MixtureOfExperts`).

        Only with `--enable-eplb`: without it the model reports no MoE layers,
        so nothing else treats it as an EPLB model.
        """
        parallel_config = vllm_config.parallel_config
        self.num_expert_groups = (
            getattr(getattr(self, "config", None), "num_expert_group", None) or 1
        )
        self.moe_layers = []
        self.moe_mlp_layers = []
        example: KimiMoE | None = None
        if parallel_config.enable_eplb:
            for layer in self.model.layers:
                mlp = getattr(layer, "mlp", None)
                if isinstance(mlp, KimiMoE) and (
                    mlp.registers_with_eplb
                    if mlp.use_mega_moe
                    else getattr(mlp, "registers_with_eplb", True)
                ):
                    example = mlp
                    self.moe_mlp_layers.append(mlp)
                    self.moe_layers.append(mlp.experts)
        self.num_moe_layers = len(self.moe_layers)
        if parallel_config.enable_eplb and example is None:
            logger.warning_once(
                "--enable-eplb has no effect on Kimi K3 without MegaMoE layers "
                "(--moe-backend deep_gemm_mega_moe)."
            )
        if (
            example is not None
            and example.use_mega_moe
            and parallel_config.enable_elastic_ep
        ):
            raise NotImplementedError(
                "Kimi K3 MegaMoE does not support elastic EP: a MegaMoE layer sizes "
                "its expert slots and symmetric buffer once, at construction."
            )
        if example is None:
            self.num_logical_experts = 0
            self.num_physical_experts = 0
            self.num_local_physical_experts = 0
            self.num_routed_experts = 0
            self.num_shared_experts = 0
            self.num_redundant_experts = 0
            return
        self.num_logical_experts = example.n_logical_experts
        self.num_physical_experts = example.n_physical_experts
        self.num_local_physical_experts = example.n_local_physical_experts
        self.num_routed_experts = example.n_routed_experts
        self.num_shared_experts = example.n_shared_experts
        self.num_redundant_experts = example.n_redundant_experts

    def update_physical_experts_metadata(
        self,
        num_physical_experts: int,
        num_local_physical_experts: int,
    ) -> None:
        if any(moe.use_mega_moe for moe in self.moe_mlp_layers):
            # Only elastic EP changes the physical expert count, and
            # set_moe_parameters rejects it for MegaMoE.
            raise NotImplementedError(
                "Kimi K3 MegaMoE layers cannot change their physical expert count."
            )
        if not self.num_moe_layers:
            return
        assert self.num_local_physical_experts == num_local_physical_experts
        self.num_physical_experts = num_physical_experts
        self.num_local_physical_experts = num_local_physical_experts
        self.num_redundant_experts = num_physical_experts - self.num_logical_experts
        for moe in self.moe_mlp_layers:
            moe.n_local_physical_experts = num_local_physical_experts
            moe.n_physical_experts = num_physical_experts
            moe.n_redundant_experts = self.num_redundant_experts
            moe.experts.update_expert_map()

    def build_specialized_decode(self) -> None:
        from .specialized_decode.runtime.decode import SpecializedDecode

        self.specialized_decode = SpecializedDecode(
            self.model, self.specialized_decode_config
        )
        # From here on forward() returns normalized hidden states on every step: the
        # specialized decode's last AttnRes applies the norm, and forward() applies it
        # to each step that falls back to the stock forward (prefills, larger batches,
        # PIECEWISE steps).
        self.needs_norm_in_logits = False

    def get_model_state_cls(self) -> "type[ModelState]":
        from .model_state import KimiK3ModelState

        return KimiK3ModelState

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        if self.specialized_decode is not None:
            return self.specialized_decode.embed_input_ids(input_ids)
        return self.model.embed_input_ids(input_ids)

    def cudagraph_warmup_breakpoints(self) -> tuple[int, ...]:
        if not getattr(envs, "VLLM_KIMI_K3_SM120_IPC_ATTN_RES_FUSE", False):
            return ()
        tp_size = get_tensor_model_parallel_world_size()
        use_sp = bool(
            getattr(
                self,
                "use_sequence_parallel",
                getattr(getattr(self, "model", None), "use_sequence_parallel", False),
            )
        )
        if use_sp and tp_size > 1:
            return (
                SM120_IPC_ATTN_RES_MAX_ROWS,
                SM120_IPC_ATTN_RES_MAX_ROWS * tp_size,
            )
        return (SM120_IPC_ATTN_RES_MAX_ROWS,)

    def cudagraph_pre_capture_key(self) -> Hashable:
        return (type(self), id(self))

    def prepare_for_cudagraph_capture(
        self,
        num_tokens: int,
        attn_metadata: Any | None,
    ) -> None:
        del num_tokens, attn_metadata
        if getattr(envs, "VLLM_KIMI_K3_SM120_IPC_ATTN_RES_FUSE", False):
            warmup_sm120_pcie_ipc_attn_res(get_tp_group())

    def make_empty_intermediate_tensors(
        self,
        batch_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> IntermediateTensors:
        return self.model.make_empty_intermediate_tensors(batch_size, dtype, device)

    def forward(  # type: ignore[override]
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
        decode = self.specialized_decode
        if decode is not None:
            step = decode.plan(positions, intermediate_tensors)
            if step is not None:
                return decode.run(step, input_ids, inputs_embeds)
        hidden_states = self.model(
            input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs
        )
        if not self.needs_norm_in_logits:
            assert decode is not None
            hidden_states = decode.normalize(hidden_states)
        return hidden_states

    @classmethod
    def get_mamba_state_dtype_from_config(
        cls,
        vllm_config: "VllmConfig",
    ) -> tuple[torch.dtype, ...]:
        return MambaStateDtypeCalculator.kda_state_dtype(
            vllm_config.model_config.dtype,
            vllm_config.cache_config.mamba_cache_dtype,
            vllm_config.cache_config.mamba_ssm_cache_dtype,
        )

    @classmethod
    def get_mamba_state_shape_from_config(
        cls, vllm_config: "VllmConfig"
    ) -> MambaStateShapes:
        parallel_config = vllm_config.parallel_config
        hf_config = vllm_config.model_config.hf_config
        tp_size = parallel_config.tensor_parallel_size
        num_spec = (
            vllm_config.speculative_config.num_speculative_tokens
            if vllm_config.speculative_config
            else 0
        )
        return MambaStateShapeCalculator.kda_state_shape(
            tp_size,
            hf_config.linear_attn_config["num_heads"],
            hf_config.linear_attn_config["head_dim"],
            conv_kernel_size=hf_config.linear_attn_config["short_conv_kernel_size"],
            num_spec=num_spec,
        )

    @classmethod
    def get_mamba_state_copy_func(
        cls,
    ) -> tuple[MambaStateCopyFunc, MambaStateCopyFunc]:
        return MambaStateCopyFuncCalculator.kda_state_copy_func()

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor | None:
        # The model's final norm is applied here (not at the end of forward) so
        # that the pre-norm hidden states can be fed to the MTP draft model.
        if self.needs_norm_in_logits:
            hidden_states = self.model.norm(hidden_states, None)
        return self.logits_processor(self.lm_head, hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights)

    def process_weights_after_loading(self) -> None:
        """The specialized decode is built after the first load and keeps copies
        derived from the weights; refresh them after a reload."""
        # The specialized decode packs the DSA projections its own way.
        if self.specialized_decode_config is None:
            for module in self.model.modules():
                if isinstance(module, KimiK3DSAAttention):
                    module.pack_projections()
        if self.specialized_decode is not None:
            self.specialized_decode.process_weights_after_loading()
        # Select again on the bound weights: under the weight-cache loader the
        # constructor saw meta placeholders.
        enable_kimi_k3_low_latency_gemm(self, self.model_config.dtype)


def get_spec_layer_idx_from_weight_name(
    config: KimiLinearConfig, weight_name: str
) -> int | None:
    if hasattr(config, "num_nextn_predict_layers") and (
        config.num_nextn_predict_layers > 0
    ):
        layer_idx = config.num_hidden_layers
        for i in range(config.num_nextn_predict_layers):
            # Match regardless of the surrounding prefix. The name may arrive as
            # ``model.layers.{i}.``, a bare ``layers.{i}.`` (after AutoWeightsLoader
            # has stripped the ``model.`` prefix in the main model), or with the
            # multimodal ``language_model.model.layers.{i}.`` prefix.
            if f"layers.{layer_idx + i}." in weight_name:
                return layer_idx + i
    return None


@MULTIMODAL_REGISTRY.register_processor(
    KimiK3MultiModalProcessor,
    info=KimiK3ProcessingInfo,
    dummy_inputs=KimiK3DummyInputsBuilder,
)
class KimiK3ForConditionalGeneration(
    nn.Module,
    SupportsMultiModal,
    SupportsEncoderCudaGraph,
    SupportsPP,
    SupportsQuant,
    SupportsEagle3,
    HasInnerState,
    IsHybrid,
    SupportsReplaySSM,
    GQADraftKVCacheGrouping,
):
    """Kimi-K3 model with Kimi-K2.5 vision and KimiLinear text."""

    supports_encoder_tp_data = True
    supports_mm_device_do_normalize = True

    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            "language_model.layers.": "language_model.model.layers.",
            "mm_projector.proj.0": "mm_projector.linear_1",
            "mm_projector.proj.2": "mm_projector.linear_2",
        }
    )

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        if modality in ("image", "image_embeds"):
            return "<|kimi_image_placeholder|>"
        raise ValueError(f"Unsupported modality: {modality}")

    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str = "",
    ) -> None:
        super().__init__()
        model_config = vllm_config.model_config
        config: KimiK3Config = model_config.hf_config
        self.config = config
        self.model_config = model_config
        quant_config = vllm_config.quant_config

        multimodal_config = model_config.multimodal_config
        assert multimodal_config is not None
        self.use_data_parallel = (
            False
            if multimodal_config.get_limit_per_prompt("image") == 0
            else is_vit_use_data_parallel(config.vision_config.num_attention_heads)
        )
        self.hidden_size = config.text_config.hidden_size
        self.device = current_platform.current_device()

        with self._mark_tower_model(vllm_config, "image"):
            self.vision_tower = MoonViT3dPretrainedModel(
                config.vision_config,
                quant_config=self._maybe_ignore_quant_config(quant_config),
                input_norm=build_mm_input_norm(vllm_config.model_config),
                prefix=maybe_prefix(prefix, "vision_tower"),
            )
            if is_meta_module(self.vision_tower):
                pass
            elif self._maybe_ignore_quant_config(quant_config) is not None:
                self.vision_tower = self.vision_tower.to(device=self.device)
            else:
                self.vision_tower = self.vision_tower.to(
                    device=self.device, dtype=model_config.dtype
                )

            if not isinstance(self.vision_tower, StageMissingLayer):
                vision_attn = self.vision_tower.encoder.blocks[0].attn
                if vision_attn.is_flash_attn_backend and vision_attn._fa_version == 4:
                    from vllm.models.kimi_k3.nvidia.ops.vision_fa4_warmup import (
                        KimiK3VisionFA4WarmupConfig,
                        register_kimi_k3_vision_fa4_warmup,
                    )

                    merge_height, merge_width = config.vision_config.merge_kernel_size
                    mm_config = model_config.get_multimodal_config()
                    assert mm_config is not None
                    register_kimi_k3_vision_fa4_warmup(
                        KimiK3VisionFA4WarmupConfig(
                            num_heads=vision_attn.num_heads,
                            head_dim=vision_attn.head_size,
                            dtype=vision_attn.dtype,
                            max_batch_size=(
                                vllm_config.scheduler_config.max_num_seqs
                                * mm_config.get_limit_per_prompt("image")
                            ),
                            max_seqlen=(
                                vllm_config.scheduler_config.max_num_encoder_input_tokens
                                * merge_height
                                * merge_width
                            ),
                        )
                    )

            self.mm_projector = KimiK25MultiModalProjector(
                config=config.vision_config,
                out_hidden_size=config.text_config.hidden_size,
                use_data_parallel=self.use_data_parallel,
                quant_config=self._maybe_ignore_quant_config(quant_config),
                prefix=maybe_prefix(prefix, "mm_projector"),
            )
            if not is_meta_module(self.mm_projector):
                self.mm_projector = self.mm_projector.to(
                    device=self.device, dtype=model_config.dtype
                )

        self.quant_config = quant_config
        with self._mark_language_model(vllm_config):
            self.language_model = init_vllm_registered_model(
                vllm_config=vllm_config,
                hf_config=config.text_config,
                prefix=maybe_prefix(prefix, "language_model"),
                architectures=["KimiLinearForCausalLM"],
            )
        self.make_empty_intermediate_tensors = (  # type: ignore[method-assign]
            self.language_model.make_empty_intermediate_tensors
        )

    def process_weights_after_loading(self) -> None:
        self.language_model.process_weights_after_loading()

    # -- SupportsEncoderCudaGraph protocol methods --

    def get_encoder_cudagraph_config(self):
        from vllm.v1.worker.encoder_cudagraph_defs import EncoderCudaGraphConfig

        return EncoderCudaGraphConfig(
            modalities=["image"],
            buffer_keys=[
                "pixel_values",
                "pos_embeds",
                "rope_freqs_cis",
                "cu_seqlens",
                "max_seqlen",
                "sequence_lengths",
                "merge_gather_idx",
            ],
            out_hidden_size=self.hidden_size,
        )

    @staticmethod
    def _get_grid_thws(mm_kwargs: dict[str, Any]) -> list[list[int]]:
        grid_thws = mm_kwargs["grid_thws"]
        if not isinstance(grid_thws, list):
            grid_thws = grid_thws.tolist()
        return grid_thws

    @staticmethod
    def _get_pixel_values(mm_kwargs: dict[str, Any]) -> torch.Tensor:
        pixel_values = mm_kwargs["pixel_values"]
        if isinstance(pixel_values, list):
            pixel_values = torch.cat(pixel_values)
        if pixel_values.ndim in (3, 5):
            pixel_values = pixel_values.reshape(
                pixel_values.shape[0] * pixel_values.shape[1],
                *pixel_values.shape[2:],
            )
        return pixel_values

    def get_encoder_cudagraph_item_specs(self, mm_kwargs: dict[str, Any]):
        from vllm.v1.worker.encoder_cudagraph_defs import EncoderItemSpec

        kh, kw = self.config.vision_config.merge_kernel_size
        return [
            EncoderItemSpec(
                input_size=t * h * w,
                output_tokens=(h // kh) * (w // kw),
            )
            for t, h, w in self._get_grid_thws(mm_kwargs)
        ]

    def select_encoder_cudagraph_items(
        self, mm_kwargs: dict[str, Any], indices: list[int]
    ) -> dict[str, Any]:
        grid_thws = self._get_grid_thws(mm_kwargs)
        pixel_values = self._get_pixel_values(mm_kwargs)
        source_grid = mm_kwargs["grid_thws"]

        if not indices:
            empty_grid = (
                source_grid[:0] if isinstance(source_grid, torch.Tensor) else []
            )
            return {"pixel_values": pixel_values[:0], "grid_thws": empty_grid}

        patch_counts = [t * h * w for t, h, w in grid_thws]
        offsets = [0]
        for count in patch_counts:
            offsets.append(offsets[-1] + count)
        selected_pixel_values = torch.cat(
            [pixel_values[offsets[i] : offsets[i + 1]] for i in indices]
        )
        grid_device = (
            source_grid.device if isinstance(source_grid, torch.Tensor) else None
        )
        selected_grid = torch.tensor(
            [grid_thws[i] for i in indices],
            dtype=torch.long,
            device=grid_device,
        )
        return {"pixel_values": selected_pixel_values, "grid_thws": selected_grid}

    def prepare_encoder_cudagraph_capture_inputs(
        self,
        token_budget: int,
        max_batch_size: int,
        max_frames_per_batch: int,
        device: torch.device,
        dtype: torch.dtype,
        path: str = "default",
        axis_keys: tuple[Hashable, ...] | None = None,
    ):
        from vllm.v1.worker.encoder_cudagraph_defs import (
            EncoderCudaGraphCaptureInputs,
        )

        kh, kw = self.config.vision_config.merge_kernel_size
        per_item_output = (token_budget + max_batch_size - 1) // max_batch_size
        rope = self.vision_tower.encoder.rope_2d
        max_output_width = rope.max_width // kw
        max_output_height = rope.max_height // kh
        output_width = min(math.ceil(math.sqrt(per_item_output)), max_output_width)
        output_height = (per_item_output + output_width - 1) // output_width
        if output_height > max_output_height:
            output_height = max_output_height
            output_width = (per_item_output + output_height - 1) // output_height
        if output_width > max_output_width:
            raise ValueError(
                f"Encoder CUDA graph budget {token_budget} exceeds K3 RoPE "
                f"capacity for max_batch_size={max_batch_size}"
            )
        grid_thws = [
            [1, output_height * kh, output_width * kw] for _ in range(max_batch_size)
        ]

        patch_size: int | tuple[int, int] = self.config.vision_config.patch_size
        if isinstance(patch_size, int):
            patch_size = (patch_size, patch_size)
        total_patches = sum(t * h * w for t, h, w in grid_thws)
        pixel_values = torch.zeros(
            total_patches,
            3,
            patch_size[0],
            patch_size[1],
            device=device,
            dtype=self.vision_tower.patch_embed.input_norm.input_dtype or dtype,
        )
        metadata = self.vision_tower.prepare_encoder_cudagraph_metadata(
            grid_thws,
            max_batch_size=max_batch_size,
            max_seqlen_override=max(
                token_budget * kh * kw,
                max(t * h * w for t, h, w in grid_thws),
            ),
            device=device,
        )
        return EncoderCudaGraphCaptureInputs(
            values=metadata | {"pixel_values": pixel_values}
        )

    def prepare_encoder_cudagraph_replay_buffers(
        self,
        mm_kwargs: dict[str, Any],
        max_batch_size: int,
        max_frames_per_batch: int,
        path: str = "default",
    ):
        from vllm.v1.worker.encoder_cudagraph_defs import (
            EncoderCudaGraphReplayBuffers,
        )

        pixel_values = self._get_pixel_values(mm_kwargs)
        metadata = self.vision_tower.prepare_encoder_cudagraph_metadata(
            self._get_grid_thws(mm_kwargs),
            max_batch_size=max_batch_size,
            device=pixel_values.device,
        )
        return EncoderCudaGraphReplayBuffers(
            values=metadata | {"pixel_values": pixel_values}
        )

    def _project_encoder_features(self, image_features: torch.Tensor) -> torch.Tensor:
        projector_dtype = next(self.mm_projector.parameters()).dtype
        if image_features.dtype != projector_dtype:
            image_features = image_features.to(projector_dtype)
        output = self.mm_projector(image_features)
        return output.reshape(-1, output.shape[-1])

    def encoder_cudagraph_forward(
        self,
        values: dict[str, torch.Tensor],
        path: str = "default",
    ) -> torch.Tensor:
        pixel_values = values.pop("pixel_values")
        image_features = self.vision_tower(pixel_values, None, encoder_metadata=values)
        return self._project_encoder_features(image_features)

    def encoder_eager_forward(
        self,
        mm_kwargs: dict[str, Any],
        path: str = "default",
    ) -> torch.Tensor:
        image_features = self.vision_tower(
            self._get_pixel_values(mm_kwargs),
            self._get_grid_thws(mm_kwargs),
        )
        return self._project_encoder_features(torch.cat(image_features))

    def _maybe_ignore_quant_config(
        self, quant_config: QuantizationConfig | None
    ) -> QuantizationConfig | None:
        if isinstance(quant_config, compressed_tensors.CompressedTensorsConfig):
            return None
        return quant_config

    def _parse_and_validate_media_input(
        self, **kwargs: object
    ) -> KimiK25MediaPixelInputs | None:
        pixel_values = kwargs.pop("pixel_values", None)
        grid_thws = kwargs.pop("grid_thws", None)
        if pixel_values is None:
            return None

        if isinstance(pixel_values, list):
            pixel_values = torch.cat(cast(list[torch.Tensor], pixel_values), dim=0)
        if not isinstance(pixel_values, torch.Tensor):
            raise TypeError(
                "pixel_values must be a tensor or a list of tensors, "
                f"got {type(pixel_values)}"
            )

        if len(pixel_values.shape) == 5 or len(pixel_values.shape) == 3:
            pixel_values = pixel_values.reshape(
                pixel_values.shape[0] * pixel_values.shape[1], *pixel_values.shape[2:]
            )

        assert isinstance(grid_thws, torch.Tensor), (
            f"expect grid_thws to be a tensor, got {type(grid_thws)}"
        )
        grid_thws = grid_thws.reshape(-1, grid_thws.shape[-1])
        assert grid_thws.ndim == 2 and grid_thws.size(1) == 3, (
            f"unexpected shape for grid_thws: {grid_thws.shape}"
        )

        return KimiK25MediaPixelInputs(
            type="pixel_values",
            pixel_values=pixel_values,
            grid_thws=grid_thws,
        )

    def _process_media_input(
        self, media_input: KimiK25MediaPixelInputs
    ) -> list[torch.Tensor]:
        media_features = vision_tower_forward(
            self.vision_tower,
            media_input["pixel_values"],
            media_input["grid_thws"],
            mm_projector=self.mm_projector,
            use_data_parallel=self.use_data_parallel,
        )
        return media_features

    def embed_multimodal(self, **kwargs: object) -> NestedTensors | None:
        if (image_embeds := kwargs.get("image_embeds")) is not None:
            assert isinstance(image_embeds, torch.Tensor)
            num_tokens = cast(torch.Tensor, kwargs["image_num_tokens"])
            return image_embeds.split(num_tokens.flatten().tolist())
        media_input = self._parse_and_validate_media_input(**kwargs)
        if media_input is None:
            return None
        return self._process_media_input(media_input)

    def forward(  # type: ignore[override]
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
        if intermediate_tensors is not None:
            inputs_embeds = None
        return self.language_model(
            input_ids=input_ids,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
        )

    def compute_logits(self, hidden_states: torch.Tensor, **kwargs) -> torch.Tensor:
        return self.language_model.compute_logits(hidden_states)

    def get_model_state_cls(self) -> "type[ModelState]":
        return self.language_model.get_model_state_cls()

    @classmethod
    def get_mamba_state_dtype_from_config(cls, vllm_config: VllmConfig):
        text_config = vllm_config.model_config.hf_config.text_config
        temp_vllm_config = vllm_config.with_hf_config(text_config)
        return KimiLinearForCausalLM.get_mamba_state_dtype_from_config(temp_vllm_config)

    @classmethod
    def get_mamba_state_shape_from_config(cls, vllm_config: VllmConfig):
        text_config = vllm_config.model_config.hf_config.text_config
        temp_vllm_config = vllm_config.with_hf_config(text_config)
        return KimiLinearForCausalLM.get_mamba_state_shape_from_config(temp_vllm_config)

    @classmethod
    def get_mamba_state_copy_func(cls):
        return KimiLinearForCausalLM.get_mamba_state_copy_func()

    @classmethod
    def get_packed_hybrid_block_size(
        cls,
        vllm_config: VllmConfig,
        attn_page_size_1_token: int,
        mamba_page_size: int,
        alignment: int,
    ) -> int | None:
        return packed_dsa_block_size(
            vllm_config, attn_page_size_1_token, mamba_page_size, alignment
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]):
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)
