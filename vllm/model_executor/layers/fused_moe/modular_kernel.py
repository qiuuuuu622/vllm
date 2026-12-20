# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from math import prod
from typing import TYPE_CHECKING, Any, ClassVar, final

import torch

if TYPE_CHECKING:
    from vllm.distributed.eplb.eplb_state import EplbLayerState

import vllm.envs as envs
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.kernels.l2_prefetch import L2Prefetch
from vllm.model_executor.layers.fused_moe.activation import (
    ApplyMoEActivationConfig,
    MoEActivation,
    apply_moe_activation,
)
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
    RoutingMethodType,
)
from vllm.model_executor.layers.fused_moe.l2_prefetch import get_l2_prefetcher
from vllm.model_executor.layers.fused_moe.moe_output import UnfinalizedMoEOutput
from vllm.model_executor.layers.fused_moe.routed_experts_capturer import (
    RoutedExpertsSink,
)
from vllm.model_executor.layers.fused_moe.runner.shared_experts import (
    SharedExperts,
    SharedExpertsInput,
    SharedExpertsOrder,
)
from vllm.model_executor.layers.fused_moe.utils import (
    _resize_cache,
)
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    check_activation_quant_fallback,
)
from vllm.model_executor.utils import refill_derived
from vllm.platforms import current_platform
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import PIN_MEMORY
from vllm.v1.worker.ubatching import (
    dbo_enabled,
    dbo_maybe_run_recv_hook,
    dbo_register_recv_hook,
    dbo_yield,
)
from vllm.v1.worker.workspace import current_workspace_manager

if TYPE_CHECKING:
    pass

#
# This file defines a set of base classes used to make MoE kernels more modular.
# The goal is to be able to utilize different communication mechanisms with
# any fused MoE kernel without needing to have combinatoric implementations.
#
# The fused moe kernels are broken down into the following components:
#
# [Router] → [Quantize-Dispatch] → [Permute-Experts-Unpermute] → [Combine]
#
# Each component will be independent of (but may inform) the others except for
# [Quantize-Dispatch] and `[Combine] (see below). The components can then be
# mixed and matched with so that DP+EP can be supported easily for multiple
# MoE kernel implementations.
#
# The following main classes are defined:
# * FusedMoEPrepareAndFinalizeModular - an abstract base class for preparation of MoE
#   inputs (e.g. quantization, distribution) and finalization of Moe outputs.
#   The prepare method must take care of any needed quantization and the
#   finalize method, informed by the FusedMoEExpertsModular method,
#   may apply weights and/or do the final reduction of the output.
# * FusedMoEExpertsModular - an abstract base class for the main fused
#   MoE operation, i.e matmul + act_mul + optionally quant + matmul.
#   Some FusedMoEExpertsModular implementations may choose to do
#   the weight application and/or reduction. The class communicates this
#   to [Finalize] via a TopKWeightAndReduce object.
# * FusedMoEModularKernel - an interface class that combines a
#   FusedMoEPrepareAndFinalizeModular and a FusedMoEExpertsModular to
#   provide the standard fused MoE kernel interface.
# * TopKWeightAndReduce - A TopKWeightAndReduce implementation chosen
#   by the FusedMoEExpertsModular implementation that is passed
#   on to [Finalize].
#
# [Quantize-Prepare] and [Finalize] functionality are bundled into a single
# class `FusedMoEPrepareAndFinalizeModular` since they could use collective
# communication mechanisms that need to be consistent.
#


class FusedMoEActivationFormat(Enum):
    """The standard activation format (num_tokens, hidden dim)."""

    Standard = ("standard",)
    """
    The batched experts format (num experts, max tokens per expert, hidden dim)
    """
    BatchedExperts = ("batched_experts",)
    """
    Like 'Standard' (num_tokens, hidden dim), but the row count is an upper
    bound rather than the exact token count, so some rows are inactive padding.

    Produced by all2all backends (DeepEP v2) that cannot report the received
    token count on the host without a device sync. Padding comes from the
    worst-case recv allocation (decode/cudagraph mode, where the tail rows are
    left uninitialized) and from per-expert block alignment (prefill mode,
    where the gaps are zeroed).

    Inactive rows are marked by setting all of their `topk_ids` slots to -1;
    when available, `ExpertTokensMetadata.psum_recv_per_rank` carries the
    real/padding boundary on device. Consuming kernels must therefore either
    skip such rows or produce results for them that are safe to discard --
    padding rows may hold uninitialized garbage, so an expert that derives
    routing by scanning every row will corrupt real tokens if it ignores the
    -1 markers. Only experts declaring this format are paired with such a
    prepare/finalize step; see `is_superset`.
    """
    PaddedStandard = ("padded_standard",)

    def is_superset(self, pf_format: "FusedMoEActivationFormat") -> bool:
        """Whether this (experts) format is a superset of `pf_format`, i.e.
        an experts kernel declaring `self` can consume activations produced
        by a prepare/finalize step in `pf_format`.

        The relation is directional: `self` is the experts format and
        `pf_format` is the prepare/finalize format. `PaddedStandard` is a
        superset of `Standard` (a padding-aware kernel treats unpadded input
        as the zero-padding case), but not vice versa. All other formats are
        only supersets of themselves.
        """
        if self == pf_format:
            return True
        return (
            self == FusedMoEActivationFormat.PaddedStandard
            and pf_format == FusedMoEActivationFormat.Standard
        )

    @property
    def is_batched(self) -> bool:
        """Whether this is the disjoint `BatchedExperts` format."""
        return self == FusedMoEActivationFormat.BatchedExperts


class RouterWeightApplication(Enum):
    """Stage applying per-token topk weights for input-side router weighting.

    RoutedScaleMode separately controls the layer's routed_scaling_factor.
    """

    PREPARE = "prepare"
    GEMM1 = "gemm1"


@dataclass(slots=True)
class ExpertTokensMetadata:
    """Metadata regarding expert-token routing."""

    expert_num_tokens: torch.Tensor | None
    expert_num_tokens_cpu: torch.Tensor | None
    psum_recv_per_rank: torch.Tensor | None = None
    # local->global expert-id offset, set when globalization is deferred to the
    # experts' fused align kernel.
    rank_expert_offset: int | None = None
    expert_input_alignment: int | None = None
    """Alignment of input rows already grouped by expert, including padding."""
    expert_offsets: torch.Tensor | None = None
    """Optional CSR exclusive prefix offsets `[num_local_experts + 1]` (int32)
    for compact 2D grouped-contiguous dispatch layouts."""

    @staticmethod
    def make_from_list(
        expert_num_tokens_list: list[int], device: str
    ) -> "ExpertTokensMetadata":
        expert_num_tokens_cpu = torch.tensor(
            expert_num_tokens_list,
            device="cpu",
            dtype=torch.int32,
            pin_memory=PIN_MEMORY,
        )
        return ExpertTokensMetadata(
            expert_num_tokens=expert_num_tokens_cpu.to(device, non_blocking=True),
            expert_num_tokens_cpu=expert_num_tokens_cpu,
        )


class TopKWeightAndReduce(ABC):
    """An abstract base class for weight application and reduction implementations."""

    def is_noop(self) -> bool:
        """Whether `apply()` leaves an already-finalized `output` untouched
        when `output is fused_expert_output`."""
        return False

    @abstractmethod
    def apply(
        self,
        output: torch.Tensor | None,
        fused_expert_output: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        apply_router_weight_on_input: bool,
    ) -> torch.Tensor:
        """Apply topk_weights to the fused_experts_outputs and/or reduce.
        If an output tensor is not passed, it will be created in the
        function.
        """
        raise NotImplementedError


#
# PrepareResultType is a tuple of:
# - quantized + dispatched a.
# - quantized + dispatched a1_scales.
# - Optional ExpertTokensMetadata containing gpu/cpu tensors
#   as big as the number of local experts with the information about the
#   number of tokens assigned to each local expert.
# - Optional dispatched expert topk IDs
# - Optional dispatched expert topk weight
#
# See `prepare` method below.
#
PrepareResultType = tuple[
    torch.Tensor,
    torch.Tensor | None,
    ExpertTokensMetadata | None,
    torch.Tensor | None,
    torch.Tensor | None,
]

#
# PrepareResultType is a tuple of:
# - quantized + dispatched a.
# - quantized + dispatched a1_scales.
# - dispatched router logits.
#
# See `prepare_monolithic` method below.
#
PrepareMonolithicResultType = tuple[
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor,
]

ReceiverType = Callable[[], PrepareResultType]

################################################################################
# Prepare/Finalize
################################################################################


class FusedMoEPrepareAndFinalize(ABC):
    """An abstract base class for the [Quantize-Prepare] and [Finalize] steps
    described above.

    There are two variants of this class:
    * FusedMoEPrepareAndFinalizeModular - this operates on topk ids and weights
    * FusedMoEPrepareAndFinalizeMonolithic - the operates on router_logits
    """

    # Prepare/finalize helpers hold only runtime all-to-all transport buffers,
    # scratch workspaces, CUDA streams/events, and constant scale buffers (e.g.
    # FlashInferRdmaPrepareAndFinalize._combine_global_scale) that are freshly
    # initialized on every load/restore — never checkpoint weights.
    _exclude_from_weight_snapshot: ClassVar[bool] = True

    def post_init_setup(self, fused_experts: "FusedMoEExperts"):
        """Initialize FusedMoEPrepareAndFinalizeModular settings that depend on
        FusedMoEExpertsModular experts object.
        The FusedMoEPrepareAndFinalizeModular implementations that have such
        dependencies may choose to override this function.
        """
        return

    def allocate_fused_expert_output(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
        weight_and_reduce_impl: TopKWeightAndReduce,
    ) -> torch.Tensor | None:
        """Optionally provide the exact output buffer for the expert kernel.

        Implementations returning a tensor must preserve its identity through
        finalize; replacing it may silently reintroduce a write-back copy.
        """
        return None

    @property
    @abstractmethod
    def activation_format(self) -> FusedMoEActivationFormat:
        """A property indicating the output format of the activations for the
        'prepare' method.
        """
        raise NotImplementedError

    @abstractmethod
    def topk_indices_dtype(self) -> torch.dtype | None:
        """The PrepareFinalize All2All implementations generally constrain the
        dtype of the topk_ids they support. This function returns the
        required topk indices dtype so it can be respected.
        Return None if there are no such restrictions.
        """
        raise NotImplementedError

    @abstractmethod
    def max_num_tokens_per_rank(self) -> int | None:
        """Some PrepareFinalize All2All implementations are batched. Meaning,
        they can process only as set of tokens at a time. This
        function returns the batch size i.e the maximum number of tokens
        the implementation can process at a time.
        Return None if there are no such restrictions.
        """
        raise NotImplementedError

    @abstractmethod
    def num_dispatchers(self) -> int:
        raise NotImplementedError

    @abstractmethod
    def output_is_reduced(self) -> bool:
        """Indicates whether or not the output of finalize is reduced across all
        ranks.
        """
        raise NotImplementedError

    def supports_async(self) -> bool:
        """Indicates whether or not this class implements prepare_async and
        finalize_async.
        """
        return False

    def prefers_multi_stream_shared_experts(self) -> bool:
        """Whether small-batch shared experts should prefer aux-stream overlap
        (`MULTI_STREAM_OVERLAPPED`) over `MK_INTERNAL_OVERLAPPED` even when
        `supports_async()` is True."""
        return False

    def supports_sync_single_launch(self) -> bool:
        """Whether synchronous `prepare()` / `finalize()` fuse send+recv into a
        single launch that should be preferred outside DBO whenever no
        `MK_INTERNAL_OVERLAPPED` work runs between send and recv."""
        return False

    def supports_token_chunking(self) -> bool:
        """Whether `FusedMoEKernelModularImpl.apply()` may split oversized
        batches along the token dimension in DP/DBO lockstep using
        `max_num_tokens_per_rank()` as the chunk capacity."""
        return False

    def supports_dbo(self) -> bool:
        """Indicates whether or not this class can run under the
        `dispatch-combine-overlap` DBO schedule.

        Defaults to supports_async(). A class whose synchronous prepare and
        finalize do their own DBO compute/comm handoff can return True here
        while keeping supports_async() False.
        """
        return self.supports_async()

    def supports_deferred_moe_finalize(self) -> bool:
        """Whether `finalize` can be skipped for a deferring consumer.

        An implementation opts in only if everything it does in `finalize`
        -- the top-k reduction, and any combine or reduce-scatter -- is work
        the consumer takes over.
        """
        return False

    def supports_fused_eplb(self) -> bool:
        """Whether `prepare` fuses EPLB replica mapping and load recording
        when passed an `EplbLayerState`."""
        return False

    def supports_prequantized_input(self) -> bool:
        """Whether `prepare` takes an input its caller quantized, passed with
        its scales as `a1_scale`, and hands both to the experts as they are."""
        return False

    def supports_accumulate_into_output(self) -> bool:
        """Whether `prepare` and `finalize` preserve a caller-provided `output`
        buffer in place (1:1 token mapping with no dispatch/combine overwrite)."""
        return False


# TODO: pass FusedMoEParallelConfig in as ctor parameter?
class FusedMoEPrepareAndFinalizeModular(FusedMoEPrepareAndFinalize):
    """An abstract base class for the [Quantize-Prepare] and [Finalize] steps
    described above for the Modular case.
    """

    @abstractmethod
    def prepare(
        self,
        a1: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        num_experts: int,
        expert_map: torch.Tensor | None,
        apply_router_weight_on_input: bool,
        quant_config: FusedMoEQuantConfig,
        defer_input_quant: bool,
    ) -> PrepareResultType:
        """Perform any quantization (and/or) dispatching needed for this kernel.
        - a1: The (unquantized) input to the MoE layer.
        - topk_ids: The topk ids.
        - topk_weights: The topk weights.
        - num_experts: The total number of experts in the global expert space.
        - expert_map: A tensor mapping expert indices from the global expert
          space to the local expert space of the expert parallel shard.
        - apply_router_weight_on_input: When True, apply the weights to the
          activations, before quantization + dispatching.
        - quant_config: Quantization info provided by the fused experts.
        - defer_input_quant: Runtime parameter indicating whether or not to
          defer input quantization to the FusedMoEExpertsModular
          in cases where the compute kernel expects unquantized inputs

        Returns a tuple of:
        - quantized + dispatched a.
        - Optional quantized + dispatched a1_scales.
        - Optional ExpertTokensMetadata containing gpu/cpu tensors
          as big as the number of local experts with the information about the
          number of tokens assigned to each local expert.
        - Optional dispatched expert topk IDs
        - Optional dispatched expert topk weight
        """
        raise NotImplementedError

    def prepare_async(
        self,
        a1: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        num_experts: int,
        expert_map: torch.Tensor | None,
        apply_router_weight_on_input: bool,
        quant_config: FusedMoEQuantConfig,
        defer_input_quant: bool,
    ) -> tuple[Callable, ReceiverType] | ReceiverType:
        """Perform any quantization (and/or) dispatching needed for this kernel
        but do not wait for results from other workers.
        - a1: The (unquantized) input to the MoE layer.
        - a1_scale: Optional scales for a1
        - a2_scale: Optional scales for the second MoE gemm.  Required to make
          sure the quantization is consistent for both gemms.
        - topk_ids: The topk ids.
        - topk_weights: The topk weights.
        - num_experts: The total number of experts in the global expert space.
        - expert_map: A tensor mapping expert indices from the global expert
          space to the local expert space of the expert parallel shard.
        - apply_router_weight_on_input: When True, apply the weights to the
          activations, before quantization + dispatching.
        - defer_input_quant: Runtime parameter indicating whether or not to
          defer input quantization to the FusedMoEExpertsModular
          in cases where the compute kernel expects unquantized inputs

        Returns a callback or a hook callback pair that when invoked waits for
        results from other workers and has the same return signature as
        `prepare`, if a hook is returned this is more lightweight check that
        the recv is complete without doing extra work (used by DBO, will be
        refactored in the very near future)

        e.g.

        ret = obj.prepare_async(...)

        if isinstance(ret, tuple):
            hook, receiver = ret
            hook()

        if hook is not None:
        a, a_scales, expert_meta, topk_ids, topk_weights = receiver()

        is equivalent to:

        a, a_scales, expert_meta, topk_ids, topk_weights = obj.prepare(...)
        """
        raise NotImplementedError

    @abstractmethod
    def finalize(
        self,
        output: torch.Tensor,
        fused_expert_output: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        apply_router_weight_on_input: bool,
        weight_and_reduce_impl: TopKWeightAndReduce,
    ) -> None:
        """Perform any combine plus apply weights and perform a reduction on the
        fused experts output.
        - output: The output tensor, written in place.  Must be (M, K) shape.
        - fused_expert_output: The unweighted, unreduced output of the fused
          experts, it will have (M, topk, K) shape.
        - topk_weights: The weights to be applied to the fused_experts_output.
        - topk_ids: The topk_ids.
        - apply_router_weight_on_input: When False, apply the weights to
          fused_expert_output.
        - weight_and_reduce_impl: An optional TopKWeightAndReduce
          implementation.
        """
        raise NotImplementedError

    def finalize_async(
        self,
        output: torch.Tensor,
        fused_expert_output: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        apply_router_weight_on_input: bool,
        weight_and_reduce_impl: TopKWeightAndReduce,
    ) -> tuple[Callable, Callable] | Callable:
        """Perform any combine plus apply weights and perform a reduction on the
        fused experts output but do not wait for results from other workers.
        - output: The output tensor, written in place.  Must be (M, K) shape.
        - fused_expert_output: The unweighted, unreduced output of the fused
          experts, it will have (M, topk, K) shape.
        - topk_weights: The weights to be applied to the fused_experts_output.
        - topk_ids: The topk_ids.
        - apply_router_weight_on_input: When False, apply the weights to
          fused_expert_output.
        - weight_and_reduce_impl: An optional TopKWeightAndReduce
          implementation.

        Returns a callback or a hook callback pair that when invoked waits for
        results from other workers and has the same return signature as
        `finalize`, if a hook is returned this is more lightweight check that
        the recv is complete without doing extra work (used by DBO, will be
        refactored in the very near future)

        ret = obj.finalize_async(output, ...)
        ... output not valid yet ...
        if isinstance(ret, tuple):
            hook, receiver = ret
            hook()
        receiver()
        ... output valid here ...

        is equivalent to:

        obj.finalize(output, ...)
        """
        raise NotImplementedError

    _expert_pipeline_accumulate_shared_output: bool = False
    _expert_pipeline_defer_last_combine: bool = False
    _expert_pipeline_defer_wave_add: bool = False

    def supports_expert_pipeline(self) -> bool:
        """Whether `run_expert_pipeline` can execute partitioned expert waves."""
        return False

    def supports_expert_pipeline_combine_accumulate(self) -> bool:
        """Whether `run_expert_pipeline` can accumulate routed outputs directly
        into `shared_experts` output inside the Wave 0 + Wave 1 combine kernels."""
        return False

    def run_expert_pipeline(
        self,
        *,
        output: torch.Tensor,
        a1: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        local_num_experts: int,
        expert_map: torch.Tensor | None,
        fused_experts: "FusedMoEExpertsModular",
        shared_experts: SharedExperts | None = None,
        shared_experts_input: SharedExpertsInput | None = None,
        l2_prefetcher: Any | None = None,
        accumulate_shared_output: bool | None = None,
        allow_split_shared_experts: bool = True,
        merge_shared_into_output: bool = False,
        defer_output: torch.Tensor | None = None,
        defer_ready_rows: int = 0,
        a1_scale: torch.Tensor | None = None,
        in_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        raise NotImplementedError

    _chunk_pipeline_accumulate_shared_output: bool = False
    _chunk_pipeline_defer_last_combine: bool = False
    _chunk_pipeline_defer_separate_shared: bool = False

    _agrs_pipeline_combine_shared: bool = False
    _agrs_pipeline_defer_last_combine: bool = False

    def supports_agrs_pipeline(self) -> bool:
        """Whether `run_agrs_pipeline` can run async comm-stream overlap and
        optional 2-chunk AG/MoE/RS pipelining."""
        return False

    def supports_single_wave_split_shared(self) -> bool:
        """Whether `run_single_wave_split_shared` can run 1-wave monolithic
        dispatch || shared_experts.w13, full-SM routed experts, and
        combine || shared_experts.w2 (or combine-only whole shared_experts)
        overlap."""
        return False

    def supports_sp_sharded_shared_overlap(self) -> bool:
        """Whether `MK_INTERNAL_OVERLAPPED` safely executes a
        `shard_sequence_parallel=True` shared expert on the primary compute
        stream while SM-capped RDMA combine (and optionally dispatch) runs on
        a disjoint high-priority comm stream."""
        return False

    def run_single_wave_split_shared(
        self,
        *,
        output: torch.Tensor,
        a1: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        local_num_experts: int,
        expert_map: torch.Tensor | None,
        fused_experts: "FusedMoEExpertsModular",
        run_fused_experts: Callable[
            [torch.Tensor, torch.Tensor | None, ExpertTokensMetadata | None],
            torch.Tensor | UnfinalizedMoEOutput,
        ],
        shared_experts: SharedExperts | None = None,
        shared_experts_input: SharedExpertsInput | None = None,
        l2_prefetcher: Any | None = None,
        a1_scale: torch.Tensor | None = None,
        in_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        raise NotImplementedError

    def run_agrs_pipeline(
        self,
        *,
        output: torch.Tensor,
        a1: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        local_num_experts: int,
        expert_map: torch.Tensor | None,
        fused_experts: "FusedMoEExpertsModular",
        shared_experts: SharedExperts | None = None,
        shared_experts_input: SharedExpertsInput | None = None,
        combine_shared_output: bool | None = None,
        defer_last_combine: bool | None = None,
        a1_scale: torch.Tensor | None = None,
        in_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        raise NotImplementedError

    def supports_chunk_pipeline(self) -> bool:
        """Whether `run_chunk_pipeline` can double-buffer multi-chunk batches."""
        return False

    def max_top_k(self) -> int | None:
        """Maximum top-k per dispatch/combine call supported by the backend,
        or None if unconstrained. Callers slice larger top-k into multiple
        passes and accumulate the results."""
        return None

    def supports_chunk_pipeline_capture(self) -> bool:
        """Whether multi-chunk prefill can replay the same pipeline as eager."""
        return False

    def supports_chunk_pipeline_combine_accumulate(self) -> bool:
        """Whether `run_chunk_pipeline` can accumulate routed outputs directly
        into `shared_experts` output inside the combine kernel."""
        return False

    def run_chunk_pipeline(
        self,
        *,
        output: torch.Tensor,
        a1: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        local_num_experts: int,
        expert_map: torch.Tensor | None,
        fused_experts: "FusedMoEExpertsModular",
        chunk_cap: int,
        num_chunks: int,
        chunk_sizes: tuple[int, ...] | None = None,
        shared_experts: SharedExperts | None = None,
        shared_experts_input: SharedExpertsInput | None = None,
        l2_prefetcher: Any | None = None,
        accumulate_shared_output: bool | None = None,
        defer_last_combine: bool | None = None,
        a1_scale: torch.Tensor | None = None,
        in_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        raise NotImplementedError


class FusedMoEPrepareAndFinalizeMonolithic(FusedMoEPrepareAndFinalize):
    """An abstract base class for the [Quantize-Prepare] and [Finalize] steps
    described above for the monolithic case.
    """

    @abstractmethod
    def prepare(
        self,
        a1: torch.Tensor,
        router_logits: torch.Tensor,
        quant_config: FusedMoEQuantConfig,
        defer_input_quant: bool = False,
        a1_scale: torch.Tensor | None = None,
    ) -> PrepareMonolithicResultType:
        """Optional method for subclasses compatible with monolithic
        FusedMoEExpertsModular kernels.

        Perform any quantization (and/or) dispatching needed for this kernel.
        - a1: The (unquantized) input to the MoE layer.
        - quant_config: Quantization info provided by the fused experts.
        - defer_input_quant: Runtime parameter indicating whether or not to
            defer input quantization to the FusedMoEExpertsModular
        - a1_scale: The scales of `a1` when the caller already quantized it.

        Returns a tuple of:
        - quantized + dispatched a.
        - Optional quantized + dispatched a1_scales.
        """
        raise NotImplementedError

    def supports_precomputed_routing(self) -> bool:
        """Whether `prepare_routed` is implemented."""
        return False

    def prepare_routed(
        self,
        a1: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        quant_config: FusedMoEQuantConfig,
        defer_input_quant: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor]:
        """Like `prepare`, but dispatch vLLM's routing instead of logits.

        Returns the quantized and dispatched (a1q, a1q_scale, topk_weights,
        topk_ids).
        """
        raise NotImplementedError

    @abstractmethod
    def finalize(self, fused_expert_output: torch.Tensor) -> torch.Tensor:
        """Optional method for subclasses compatible with monolithic
        FusedMoEExpertsModular kernels.

        Perform any combine plus apply weights and perform a reduction on the
        fused experts output.
        - fused_expert_output: The unweighted, unreduced output of the fused
          experts, it will have (M, topk, K) shape.
        """
        raise NotImplementedError


################################################################################
# Experts
################################################################################


# TODO: add supported activations method (return string)
class FusedMoEExperts(ABC):
    # ROCm AITER kernels consume a 0/1 local-expert mask (with a trailing
    # sentinel slot); every other backend consumes the canonical -1/local-slot
    # expert_map. RoutedExperts.expert_map reads this flag to pick which to hand
    # the active experts kernel.
    consumes_expert_mask: bool = False

    # Called with the unweighted GEMM2 rows and the output to weight and reduce
    # into, replacing the experts' own top-k reduction.
    post_gemm2_hook: Callable[[UnfinalizedMoEOutput, torch.Tensor], None] | None = None

    def __init__(
        self,
        moe_config: FusedMoEConfig,
        quant_config: FusedMoEQuantConfig,
        max_num_tokens: int | None = None,
        num_dispatchers: int | None = None,
    ):
        """moe_config: MoE layer configuration.
        quant_config: Quantization parameters for this experts instance.
        """
        is_batched = self.activation_format().is_batched
        if not is_batched and (
            max_num_tokens is not None or num_dispatchers is not None
        ):
            raise ValueError(
                "max_num_tokens and num_dispatchers should only be set for "
                "BatchedExperts activation format."
            )
        elif is_batched and (max_num_tokens is None or num_dispatchers is None):
            raise ValueError(
                "max_num_tokens and num_dispatchers must be set for "
                "BatchedExperts activation format."
            )

        self.moe_config = moe_config
        self.quant_config = quant_config
        self.activation_config = ApplyMoEActivationConfig.from_configs(
            moe_config, quant_config
        )
        self.max_num_tokens = max_num_tokens
        self.num_dispatchers = num_dispatchers

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:  # noqa: B027
        pass

    # Experts whose kernels need a load-time FP8 weight layout may define
    # `prepare_fp8_weights(layer, w13, w2, w13_scale, w2_scale, w13_input_scale,
    # w2_input_scale) -> (w13, w2, w13_scale, w2_scale)` as a static method.
    # It is optional: without it, the loaded weights are used as is.

    # Tensors this object allocates that its kernels read.
    kept_constants: tuple[str, ...] = ()

    def keep_constants(self, layer: torch.nn.Module, prefix: str = "_experts_") -> None:
        """Point `kept_constants` at tensors kept on `layer` (as `prefix +
        name.lstrip("_")`), refilled in place: every post-load rerun builds a
        new experts object, and captured CUDA graphs read the first one's."""
        for name in self.kept_constants:
            value = getattr(self, name, None)
            if isinstance(value, torch.Tensor):
                setattr(
                    self, name, refill_derived(layer, prefix + name.lstrip("_"), value)
                )

    def _uses_post_gemm2_hook(self, num_tokens: int) -> bool:
        return self.post_gemm2_hook is not None and num_tokens > 0

    def _run_post_gemm2_hook(
        self,
        unfinalized: torch.Tensor | UnfinalizedMoEOutput,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert self.post_gemm2_hook is not None
        assert isinstance(unfinalized, UnfinalizedMoEOutput)
        if output is None:
            rows = unfinalized.gemm2_permuted
            output = rows.new_empty(
                (unfinalized.expanded_idx_to_permuted_idx.shape[0], rows.shape[1])
            )
        self.post_gemm2_hook(unfinalized, output)
        return output

    @staticmethod
    def is_monolithic() -> bool:
        raise NotImplementedError("Implemented by subclasses.")

    @property
    def expects_unquantized_inputs(self) -> bool:
        """Whether or not the PrepareFinalize should defer input quantization
        in the prepare step. If True, then the Experts kernel will
        execute the input quantization itself.

        Sample subclasses that override are AITER and FlashInfer CUTLASS.
        """
        return False

    def input_quant_key(self) -> QuantKey | None:
        """The key of a pre-quantized input these experts take in place of
        quantizing their input, its scales arriving as `a1q_scale`; None when
        they take none."""
        return None

    def router_weight_application(self) -> RouterWeightApplication:
        return RouterWeightApplication.PREPARE

    @staticmethod
    @abstractmethod
    def activation_format() -> FusedMoEActivationFormat:
        """The activation format this experts kernel consumes. A kernel declaring
        `PaddedStandard` also accepts `Standard` input (see
        `FusedMoEActivationFormat.is_superset`).
        """
        raise NotImplementedError

    #
    # Various helpers for registering support for various features.
    # Used by the oracle to select a particular kernel for a deployment.
    #

    @staticmethod
    def is_supported_config(
        cls: type["FusedMoEExperts"],
        moe_config: FusedMoEConfig,
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
        activation_format: FusedMoEActivationFormat,
    ) -> tuple[bool, str | None]:
        def _make_reason(reason: str) -> str:
            return f"kernel does not support {reason}"

        executed_key = cls.executed_activation_key(weight_key, activation_key)
        if not cls._supports_current_device():
            return False, _make_reason(f"current device {current_platform.device_name}")
        elif not (moe_config.is_act_and_mul or cls._supports_no_act_and_mul()):
            return False, _make_reason("no act_and_mul MLP layer")
        elif not cls._supports_activation(moe_config.activation):
            return False, _make_reason(f"{moe_config.activation} activation")
        elif not cls._supports_quant_scheme(weight_key, executed_key):
            return False, _make_reason(
                f"quantization scheme {weight_key}x{executed_key}"
            )
        elif not cls._supports_parallel_config(moe_config.moe_parallel_config):
            return False, _make_reason(
                f"parallel config {moe_config.moe_parallel_config}"
            )
        elif (
            moe_config.has_hash_routing
            and cls.is_monolithic()
            and not cls._supports_hash_routing()
        ):
            return False, _make_reason("hash routing")
        elif moe_config.require_decomposed_backend and cls.is_monolithic():
            return False, _make_reason("routes adjusted after routing")
        elif not cls._supports_routing_method(
            moe_config.routing_method, weight_key, executed_key
        ):
            return False, _make_reason(f"routing method {moe_config.routing_method}")
        elif not cls._supports_router_logits_dtype(
            moe_config.router_logits_dtype,
            moe_config.routing_method,
        ):
            return False, _make_reason(
                f"router logits dtype {moe_config.router_logits_dtype}"
            )
        elif not cls._supports_shape(moe_config.hidden_dim):
            return False, _make_reason(
                f"{moe_config.hidden_dim} hidden dim is not supported"
            )
        elif not cls.activation_format().is_superset(activation_format):
            return False, _make_reason(f"{activation_format.value} activation format")
        elif envs.VLLM_BATCH_INVARIANT and not cls._supports_batch_invariance():
            return False, _make_reason("batch invariance")
        elif moe_config.is_lora_enabled and not cls.supports_lora():
            return False, _make_reason("LoRA")
        elif reason := check_activation_quant_fallback(
            cls.__name__, activation_key, executed_key
        ):
            return False, reason
        return True, None

    @staticmethod
    @abstractmethod
    def _supports_current_device() -> bool:
        """Whether the kernel supports the current device type
        (compute cability and current platform).
        """
        raise NotImplementedError

    @staticmethod
    @abstractmethod
    def _supports_no_act_and_mul() -> bool:
        """Whether the kernel supports act_and_mul=False, i.e.
        non-gated MoE models like Nemotron-Nano.
        """
        raise NotImplementedError

    @staticmethod
    def executed_activation_key(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> QuantKey | None:
        """The activation quantization the kernel runs for a layer requesting
        `activation_key`. Weight-only kernels return None; `is_supported_config`
        then warns about, or under VLLM_STRICT_QUANT_SCHEME forbids, the
        fallback."""
        return activation_key

    @staticmethod
    @abstractmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        raise NotImplementedError

    @staticmethod
    @abstractmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        """Whether the kernel supports a particular act function."""
        raise NotImplementedError

    @staticmethod
    @abstractmethod
    def _supports_parallel_config(moe_parallel_config: FusedMoEParallelConfig) -> bool:
        """Whether the kernel supports deployment in particular parallel config.

        Can be overridden if a kernel does not support EP, SP or some other
        configuration.
        """
        raise NotImplementedError

    @staticmethod
    def _supports_routing_method(
        routing_method: RoutingMethodType,
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        """Whether the kernel supports a routing method (e.g. GroupedTopK).

        Can be overridden by monolithic kernels that execute the router
        in addition to the experts if certain routers are not supported.
        """
        return True

    @staticmethod
    def _supports_hash_routing() -> bool:
        """Whether a monolithic kernel implements hash routing itself.

        Kernels that return True receive `input_ids` and `hash_indices_table`
        in `apply()` for layers with a hash-routing table.
        """
        return False

    @staticmethod
    def _supports_router_logits_dtype(
        router_logits_dtype: torch.dtype | None,
        routing_method: RoutingMethodType,
    ) -> bool:
        """Whether a kernel supports a particular dtype for router logits input.

        Can be overridden by monolithic kernels that execute the router
        in addition to the experts if certain dtypes are not supported.
        """
        return True

    @staticmethod
    def _supports_shape(hidden_dim: int) -> bool:
        """Whether a kernel supports a particular shape. Can be overridden if a kernel
        has specific shape requirements.
        """
        return True

    @staticmethod
    def _supports_batch_invariance() -> bool:
        """Whether the kernel supports batch invariance, i.e. the output does not
        depend on the order of the tokens in the input batch. This is useful
        for determining if the kernel can used with VLLM_BATCH_INVARIANT=1.
        """
        return False

    #
    # Various helpers for accessing quantization parameters from the
    # quant_config.
    #

    @property
    def quant_dtype(self) -> torch.dtype | str | None:
        return self.quant_config.quant_dtype

    @property
    def weight_quant_dtype(self) -> torch.dtype | str | None:
        return self.quant_config.weight_quant_dtype

    @property
    def block_shape(self) -> list[int] | None:
        return self.quant_config.block_shape

    @property
    def per_act_token_quant(self) -> bool:
        return self.quant_config.per_act_token_quant

    @property
    def per_out_ch_quant(self) -> bool:
        return self.quant_config.per_out_ch_quant

    @property
    def a1_scale(self) -> torch.Tensor | None:
        return self.quant_config.a1_scale

    @property
    def a2_scale(self) -> torch.Tensor | None:
        return self.quant_config.a2_scale

    @property
    def a1_gscale(self) -> torch.Tensor | None:
        return self.quant_config.a1_gscale

    @property
    def a2_gscale(self) -> torch.Tensor | None:
        return self.quant_config.a2_gscale

    @property
    def w1_scale(self) -> torch.Tensor | None:
        return self.quant_config.w1_scale

    @property
    def w2_scale(self) -> torch.Tensor | None:
        return self.quant_config.w2_scale

    @property
    def w1_zp(self) -> torch.Tensor | None:
        return self.quant_config.w1_zp

    @property
    def w2_zp(self) -> torch.Tensor | None:
        return self.quant_config.w2_zp

    @property
    def w1_bias(self) -> torch.Tensor | None:
        return self.quant_config.w1_bias

    @property
    def w2_bias(self) -> torch.Tensor | None:
        return self.quant_config.w2_bias

    @property
    def g1_alphas(self) -> torch.Tensor | None:
        return self.quant_config.g1_alphas

    @property
    def g2_alphas(self) -> torch.Tensor | None:
        return self.quant_config.g2_alphas

    @staticmethod
    def supports_lora() -> bool:
        """Return True if this expert impl natively handles LoRA.

        LoRA-aware experts should mix in LoRAExpertsMixin, which flips this
        to True and provides the per-forward LoRA state plumbing.
        """
        return False

    def supports_packed_ue8m0_act_scales(self) -> bool:
        """A flag indicating whether or not this class can process packed ue8m0
        activation scales.
        """
        return False

    def supports_accumulate_into_output(self) -> bool:
        """Whether `apply()` accepts `accumulate_output=True` to add routed
        outputs directly into a caller-provided `output` tensor without zeroing
        or overwriting its existing contents."""
        return False


class FusedMoEExpertsModular(FusedMoEExperts):
    """An abstract base class for the [Permute-Experts-Unpermute] step described
    above.
    """

    @staticmethod
    def is_monolithic() -> bool:
        return False

    def moe_problem_size(
        self,
        a1: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> tuple[int, int, int, int, int]:
        """Extract the MoE problem size from the given tensor arguments:
        - a: The hidden states, input to the MoE layer.
        - w1: The first set of expert weights.
        - w2: The second set of expert weights.
        - topk_ids: The topk ids.

        Note: extracting the problem shape from the weight and activation
        tensors is not obvious.  It needs to be done this way specifically
        due to subtle issues with particular kernels, e.g. the int4 kernels
        divide the trailing dimension by two, so it's not "correct" to
        extract N or K from the trailing dimension of w1 or w2.  Similarly,
        some kernels transpose the weights, so this needs to be kept in mind.

        Note: This implementation covers most cases. However, if experts
        require a specialized implementation, like MarlinExperts, they are free
        to override this function.
        """
        assert len(w1.shape) == 3 and len(w2.shape) == 3
        E, N, _ = w1.shape
        K = a1.size(-1)

        if a1.dim() == 2:
            # Make sure we are using the correct a1 (pre-permute).
            assert topk_ids.size(0) == a1.size(0), f"{topk_ids.size(0)} != {a1.size(0)}"
            M = a1.size(0)
        else:
            assert a1.dim() == 3
            assert a1.size(0) == E, f"{a1.size(0)} == {E}"
            M = a1.size(1)  # This is max_num_tokens

        assert topk_ids.dim() == 2
        topk = topk_ids.size(1)

        return E, M, N, K, topk

    def workspace_dtype(self, act_dtype: torch.dtype) -> torch.dtype:
        """Workspace type: The dtype to use for the workspace tensors."""
        return act_dtype

    def output_hidden_dim(self, hidden_dim: int) -> int:
        """Hidden size of the finalized output. Experts that drop the hidden
        padding return the unpadded size."""
        return hidden_dim

    @abstractmethod
    def workspace_shapes(
        self,
        M: int,
        N: int,
        K: int,
        topk: int,
        global_num_experts: int,
        local_num_experts: int,
        expert_tokens_meta: ExpertTokensMetadata | None,
        activation: MoEActivation,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        """Compute the shapes for the temporary and final outputs of the two gemms
        and activation in the fused expert function.  Since the gemms are
        independent, the workspace for the first gemm can be shared with the
        workspace for the last gemm.

        Inputs:
        - M: number of tokens.
        - N: Row (or column) dimension of expert weights.
        - K: hidden dimension
        - topk: The number of top-k experts to select.
        - global_num_experts: global number of experts.
        - local_num_experts: local number of experts due to DP/EP.
        - expert_tokens_meta: number of tokens per expert metadata for batched
                              format.

        Returns a tuple of:
        - workspace13 shape tuple: must be large enough to hold the
          result of either expert gemm.
        - workspace2 shape tuple: must be large enough to hold the
          result of the activation function.
        - output shape tuple: must be exact size of the final gemm output.
        - Note: workspace shapes can be 0 if the workspace is not needed.
          But in order for activation chunking to work, the first dimension
          of each tuple must be the number of tokens when the shape is
          not 0.
        """
        raise NotImplementedError

    @staticmethod
    def adjust_N_for_activation(N: int, activation: MoEActivation) -> int:
        """Calculate the output dimension for the activation function.

        For *_no_mul activations (e.g. relu2_no_mul),
        there's no gate/up split, so output size equals input size (N).

        For regular gated activations (e.g., silu, gelu, swigluoai),
        output size is N // 2 due to gate × activation(up) multiplication.

        Args:
            N: The intermediate size (width of w1/w3 weights).
            activation: The activation function enum.

        Returns:
            The output dimension after activation.

        """
        return N if not activation.is_gated else N // 2

    def activation(
        self,
        activation: MoEActivation,
        output: torch.Tensor,
        input: torch.Tensor,
        *,
        topk_ids: torch.Tensor | None = None,
        expert_map: torch.Tensor | None = None,
        valid_token_counts: torch.Tensor | None = None,
    ) -> None:
        apply_moe_activation(
            activation,
            output,
            input,
            activation_config=self.activation_config,
            topk_ids=topk_ids,
            expert_map=expert_map,
            valid_token_counts=valid_token_counts,
        )

    @abstractmethod
    def finalize_weight_and_reduce_impl(self) -> TopKWeightAndReduce:
        raise NotImplementedError

    @abstractmethod
    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ) -> UnfinalizedMoEOutput | None:
        """This function computes the intermediate result of a Mixture of Experts
        (MoE) layer using two sets of weights, w1 and w2.

        Writes into `output` and returns None, unless the implementation stopped
        after GEMM2 and left the top-k reduction to a fused consumer, in which
        case `output` is untouched and the unfinalized result is returned.

        Args:
            output: (torch.Tensor): The unweighted, unreduced output tensor.
            hidden_states: (torch.Tensor): The (quantized) input tensor to the MoE
                layer.
            w1 (torch.Tensor): The first set of expert weights.
            w2 (torch.Tensor): The second set of expert weights.
            topk_weights: A map of row to expert weights. Some implementations
                choose to do weight application.
            topk_ids (torch.Tensor): A map of row to expert id.
            activation (str): The activation function to apply after the first
                MoE layer.
            global_num_experts (int): The total number of experts in the global
                expert space.
            expert_map (Optional[torch.Tensor]): A tensor mapping expert indices
                from the global expert space to the local expert space of the
                expert parallel shard.
            a1q_scale (Optional[torch.Tensor]): Optional quantized scale to be
                used for a1. Result of quantization from prepare/finalize and not
                from the FusedMoEQuantConfig.
            a2_scale (Optional[torch.Tensor]): Optional quantized scale to be
                used for the second gemm's activations.
            workspace13 (torch.Tensor): A scratch tensor used for gemm outputs
                must be large enough to hold output of either MoE gemm.
            workspace2 (torch.Tensor): A scratch tensor used for the activation
                function.
            expert_tokens_meta (Optional[ExpertTokensMetadata]): An optional
                ExpertTokensMetadata object containing gpu/cpu tensors
                as big as the number of local experts with the information about
                the number of tokens assigned to each local expert.
            apply_router_weight_on_input: True if router weights are already
                applied on the input. This is relevant if the implementation
                chooses to do weight application.

        """
        raise NotImplementedError

    def supports_expert_slice(self) -> bool:
        """Whether this kernel can execute a contiguous `[start:end)` slice of
        its local experts for wave-pipelined all-to-all execution."""
        return False

    def workspace_shapes_for_expert_slice(
        self,
        M: int,
        topk: int,
        activation: MoEActivation,
        num_slice_experts: int,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        raise NotImplementedError

    def apply_expert_slice(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
        *,
        expert_start: int,
        expert_end: int,
        num_sms: int | None = None,
    ) -> None:
        raise NotImplementedError


class FusedMoEExpertsMonolithic(FusedMoEExperts):
    """An abstract base class for the [Permute-Experts-Unpermute] step described
    above, but with the monolithic interface (accepts router logits
    rather than topk ids and weights).
    """

    @staticmethod
    def _supports_routing_method(
        routing_method: RoutingMethodType,
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        """Whether the kernel supports a routing method (e.g. GroupedTopK).

        Monolithic kernels should explicitly opt-in to support.
        """
        raise NotImplementedError

    @staticmethod
    def _supports_router_logits_dtype(
        router_logits_dtype: torch.dtype | None,
        routing_method: RoutingMethodType,
    ) -> bool:
        """Whether the kernel supports a dtype for router logits.

        Modular kernels should opt-in to support.
        """
        raise NotImplementedError

    @staticmethod
    def is_monolithic() -> bool:
        return True

    def supports_routing_replay_capture(self) -> bool:
        """Whether this expert supports routing replay capture.

        Subclasses backed by a kernel that exposes routed expert IDs
        (e.g. FlashInfer's `routing_replay_out`) should override.
        """
        return False

    def supports_precomputed_routing(self) -> bool:
        """Whether `apply_precomputed_routing` is implemented."""
        return False

    def apply_precomputed_routing(
        self,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        a1q_scale: torch.Tensor | None,
    ) -> torch.Tensor | UnfinalizedMoEOutput:
        """Same as `apply`, but with routing computed by vLLM's router.

        Tokens whose `topk_ids` are -1 (padding) must not reach any expert.
        """
        raise NotImplementedError

    def apply(
        self,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        router_logits: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        apply_router_weight_on_input: bool,
        # grouped topk + fused topk bias parameters
        num_expert_group: int | None = None,
        e_score_correction_bias: torch.Tensor | None = None,
        routed_scaling_factor: float | None = None,
        topk_group: int | None = None,
        routing_replay_out: torch.Tensor | None = None,
    ) -> torch.Tensor | UnfinalizedMoEOutput:
        """Same as `FusedMoEExperts.apply`, except uses router_logits as opposed
        to the topk_ids and topk_weights. This is useful for kernels
        with fused router and fused_experts (e.g. FLASHINFER_TRTLLM).

        Kernels that `supports_routing_replay_capture` write each token's
        routed expert ids into the leading rows of `routing_replay_out`.
        """
        raise NotImplementedError


################################################################################
# Kernel
################################################################################


def _tensors_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Return True if two contiguous tensors on the same device share any bytes."""
    if a.numel() == 0 or b.numel() == 0 or a.device != b.device:
        return False
    a_start = a.data_ptr()
    b_start = b.data_ptr()
    a_end = a_start + a.numel() * a.element_size()
    b_end = b_start + b.numel() * b.element_size()
    return a_start < b_end and b_start < a_end


def _can_slice_shared_experts_input(
    se_input: torch.Tensor | QuantizedActivation | None,
    num_local_tokens: int,
    chunk_cap: int,
) -> bool:
    """Whether `se_input` can be sliced along row ranges `[start:end]` of size
    `chunk_cap` for per-chunk expert-pipeline shared_experts overlap."""
    if se_input is None:
        return True
    if isinstance(se_input, torch.Tensor):
        return se_input.ndim >= 1 and se_input.size(0) == num_local_tokens
    if not isinstance(se_input, QuantizedActivation):
        return False
    if (
        se_input.data.ndim != 2
        or se_input.data.size(0) != num_local_tokens
        or len(se_input.orig_shape) < 1
        or se_input.orig_shape[0] != num_local_tokens
    ):
        return False
    if chunk_cap <= 0 or chunk_cap % 128 != 0:
        return False
    if se_input.scale2 is not None and not (
        se_input.scale2.ndim == 0
        or (se_input.scale2.ndim >= 1 and se_input.scale2.size(0) == num_local_tokens)
    ):
        return False
    scale = se_input.scale
    m_tiles = cdiv(num_local_tokens, 128)
    m_padded = m_tiles * 128
    if scale.ndim == 2 and scale.size(0) in (num_local_tokens, m_padded):
        return True
    if scale.ndim == 1 and scale.numel() > 0 and scale.numel() % m_tiles == 0:
        return True
    return False


def _slice_shared_experts_input(
    se_input: torch.Tensor | QuantizedActivation | None,
    start: int,
    end: int,
    num_local_tokens: int,
) -> torch.Tensor | QuantizedActivation | None:
    """Slice a validated `shared_experts_input` onto `[start:end]`."""
    if se_input is None:
        return None
    if isinstance(se_input, torch.Tensor):
        return se_input[start:end]
    assert isinstance(se_input, QuantizedActivation)
    scale = se_input.scale
    m_tiles = cdiv(num_local_tokens, 128)
    if scale.ndim == 2:
        if scale.size(0) == num_local_tokens:
            sliced_scale = scale[start:end]
        else:
            sliced_scale = scale[start : cdiv(end, 128) * 128]
    else:
        tile_elems = scale.numel() // m_tiles
        sliced_scale = scale[(start // 128) * tile_elems : cdiv(end, 128) * tile_elems]
    scale2 = se_input.scale2
    if scale2 is not None and scale2.ndim >= 1 and scale2.size(0) == num_local_tokens:
        scale2 = scale2[start:end]
    return QuantizedActivation(
        data=se_input.data[start:end],
        scale=sliced_scale,
        orig_dtype=se_input.orig_dtype,
        orig_shape=torch.Size((end - start, *se_input.orig_shape[1:])),
        quant_key=se_input.quant_key,
        scale2=scale2,
    )


@final
class FusedMoEKernelModularImpl:
    def __init__(
        self,
        prepare_finalize: FusedMoEPrepareAndFinalizeModular,
        fused_experts: FusedMoEExpertsModular,
    ):
        self.prepare_finalize = prepare_finalize
        self.fused_experts = fused_experts
        self.router_weight_application = fused_experts.router_weight_application()

        # Experts that globalize recv_topk_idx themselves let a capable prepare
        # stage skip its standalone launch.
        from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
            HummingIndexedExperts,
        )

        if (
            current_platform.is_cuda()
            and isinstance(fused_experts, HummingIndexedExperts)
            and hasattr(prepare_finalize, "defer_globalize")
        ):
            prepare_finalize.defer_globalize = True

        self.shared_experts: SharedExperts | None = None
        moe_parallel_config = fused_experts.moe_config.moe_parallel_config
        self.moe_parallel_config = moe_parallel_config
        # Fill L2 with the next GEMM's weights while the EP all-to-all runs.
        self.l2_prefetcher = (
            get_l2_prefetcher()
            if envs.VLLM_MOE_L2_PREFETCH and prepare_finalize.num_dispatchers() > 1
            else None
        )
        self.is_dp_ep = (
            moe_parallel_config is not None
            and moe_parallel_config.dp_size > 1
            and moe_parallel_config.use_ep
        )

    def _allocate_buffers(
        self,
        out_dtype: torch.dtype,
        device: torch.device,
        M_chunk: int,
        M_full: int,
        N: int,
        K: int,
        top_k: int,
        global_num_experts: int,
        local_num_experts: int,
        expert_tokens_meta: ExpertTokensMetadata | None,
        activation: MoEActivation,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool]:
        """Allocate temporary and output buffers for the fused experts op.
        Inputs:
        - out_dtype: output type of workspace and output tensors.
        - device: the device of the workspace and output tensors.
        See `workspace_shapes` for a description of the remainder of arguments.
        Returns the workspace tensors, output tensor, and whether the output
        uses a prepare/finalize-provided allocation.
        """
        assert M_full >= 0 and M_chunk >= 0

        workspace_dtype = self.fused_experts.workspace_dtype(out_dtype)

        # Get intermediate workspace shapes based off the chunked M size.
        workspace13_shape, workspace2_shape, _ = self.fused_experts.workspace_shapes(
            M_chunk,
            N,
            K,
            top_k,
            global_num_experts,
            local_num_experts,
            expert_tokens_meta,
            activation,
        )

        # Get final output shape based on the full M size.
        _, _, fused_out_shape = self.fused_experts.workspace_shapes(
            M_full,
            N,
            K,
            top_k,
            global_num_experts,
            local_num_experts,
            expert_tokens_meta,
            activation,
        )

        fused_out_alias = self.prepare_finalize.allocate_fused_expert_output(
            fused_out_shape,
            workspace_dtype,
            device,
            self.fused_experts.finalize_weight_and_reduce_impl(),
        )

        # We can reuse the memory between cache1 and cache3 because by the
        # time we need cache3, we're done with cache1.
        # Reuse workspace13 for the output since there is only one chunk.
        # Keep the original fused-output reservation even when the output is
        # externally aliased. The workspace manager profiles and locks a
        # process-wide high-water mark; later graph shapes may need this
        # storage for workspace13.
        # Idle collective ranks still need the workspace manager initialized.
        max_shape_size = max(1, prod(workspace13_shape), prod(fused_out_shape))

        if current_platform.is_cpu() or device.type == "cpu":
            # Every CPU FusedMoEExpertsModular kernel reports zero-sized
            # workspace13/workspace2 (it manages its own scratch space
            # internally) and just needs the output buffer, so skip the
            # workspace manager entirely here -- it's the one part of this
            # call graph Dynamo can't trace (ContextVar-based lane lookup),
            # and CPU never actually needs its cross-chunk memory reuse.
            common_workspace = torch.empty(
                (max_shape_size,), dtype=workspace_dtype, device=device
            )
            workspace2 = torch.empty(
                workspace2_shape, dtype=workspace_dtype, device=device
            )
            workspace13 = _resize_cache(common_workspace, workspace13_shape)
            fused_out = _resize_cache(common_workspace, fused_out_shape)
            return workspace13, workspace2, fused_out, False

        common_workspace, workspace2 = current_workspace_manager().get_simultaneous(
            ((max_shape_size,), workspace_dtype),
            (workspace2_shape, workspace_dtype),
        )
        workspace13 = _resize_cache(common_workspace, workspace13_shape)
        if fused_out_alias is None:
            fused_out = _resize_cache(common_workspace, fused_out_shape)
        else:
            assert fused_out_alias.shape == fused_out_shape
            assert fused_out_alias.dtype == workspace_dtype
            assert fused_out_alias.device == device
            assert fused_out_alias.is_contiguous()
            fused_out = fused_out_alias

        return workspace13, workspace2, fused_out, fused_out_alias is not None

    def _maybe_apply_shared_experts(
        self,
        shared_experts: SharedExperts | None,
        shared_experts_input: SharedExpertsInput | None,
    ):
        if shared_experts is not None:
            assert self.prepare_finalize.supports_async()
            assert shared_experts_input is not None
            shared_experts(
                shared_experts_input,
                SharedExpertsOrder.MK_INTERNAL_OVERLAPPED,
            )

    def _prepare(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        apply_router_weight_on_input: bool,
        eplb_state: "EplbLayerState | None" = None,
        a1_scale: torch.Tensor | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | None,
        ExpertTokensMetadata | None,
        torch.Tensor,
        torch.Tensor,
    ]:
        """The _prepare method is a wrapper around self.prepare_finalize.prepare
        that handles DBO and async. `a1_scale` holds the scales of an input the
        caller quantized.
        """
        extra: dict[str, Any] = {}
        if eplb_state is not None:
            assert self.prepare_finalize.supports_fused_eplb(), (
                f"{type(self.prepare_finalize).__name__} does not support fused EPLB."
            )
            extra["eplb_state"] = eplb_state
        if a1_scale is not None:
            assert self.prepare_finalize.supports_prequantized_input(), (
                f"{type(self.prepare_finalize).__name__} takes no quantized input."
            )
            extra["a1_scale"] = a1_scale

        use_sync_prepare = not self.prepare_finalize.supports_async() or (
            not dbo_enabled() and self.prepare_finalize.supports_sync_single_launch()
        )
        if use_sync_prepare:
            # We shouldn't be running an a2a kernel that doesn't
            # support async prepare/finalize
            # TODO(lucas): enable in follow-up
            assert (
                not dbo_enabled("dispatch-combine-overlap")
                or self.prepare_finalize.supports_dbo()
            )

            (
                a1q,
                a1q_scale,
                expert_tokens_meta,
                _expert_topk_ids,
                _expert_topk_weights,
            ) = self.prepare_finalize.prepare(
                hidden_states,
                topk_weights,
                topk_ids,
                global_num_experts,
                expert_map,
                apply_router_weight_on_input,
                self.fused_experts.quant_config,
                defer_input_quant=self.fused_experts.expects_unquantized_inputs,
                **extra,
            )
        else:
            # Overlap shared expert compute with all2all dispatch.
            dbo_maybe_run_recv_hook()
            prepare_ret = self.prepare_finalize.prepare_async(
                hidden_states,
                topk_weights,
                topk_ids,
                global_num_experts,
                expert_map,
                apply_router_weight_on_input,
                self.fused_experts.quant_config,
                defer_input_quant=self.fused_experts.expects_unquantized_inputs,
                **extra,
            )

            # TODO(lucas): refactor this in the alternative schedules followup
            # currently unpack if we have hook + receiver pair or just
            # receiver (see finalize_async docstring)
            hook, receiver = (
                prepare_ret if isinstance(prepare_ret, tuple) else (None, prepare_ret)
            )

            if hook is not None:
                if dbo_enabled():
                    # If DBO is being used, register the hook with the ubatch
                    # context and call it in dbo_maybe_run_recv_hook instead of
                    #  passing it to the receiver.
                    dbo_register_recv_hook(hook)
                    dbo_yield()
                else:
                    hook()

            (
                a1q,
                a1q_scale,
                expert_tokens_meta,
                _expert_topk_ids,
                _expert_topk_weights,
            ) = receiver()

        # Maybe prepare gathered topk_ids and topk_weights from other EP ranks.
        topk_ids = topk_ids if _expert_topk_ids is None else _expert_topk_ids
        topk_weights = (
            topk_weights if _expert_topk_weights is None else _expert_topk_weights
        )

        return a1q, a1q_scale, expert_tokens_meta, topk_ids, topk_weights

    def _fused_experts(
        self,
        in_dtype: torch.dtype,
        a1q: torch.Tensor,
        a1q_scale: torch.Tensor | None,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        local_num_experts: int,
        expert_map: torch.Tensor | None,
        apply_router_weight_on_input: bool,
        expert_tokens_meta: ExpertTokensMetadata | None,
        output_alias: torch.Tensor | None = None,
        a1q_scale2: torch.Tensor | None = None,
        accumulate_output: bool = False,
    ) -> torch.Tensor | UnfinalizedMoEOutput:
        _, M_full, N, K, top_k = self.fused_experts.moe_problem_size(
            a1q, w1, w2, topk_ids
        )

        # After dispatch, an EP rank may have no work. With passthrough,
        # dispatch happens inside the experts, so idle ranks must participate.
        if M_full == 0 and not self.moe_parallel_config.use_passthrough_all2all:
            out_dim = (
                output_alias.size(-1)
                if output_alias is not None
                else self.fused_experts.output_hidden_dim(a1q.size(-1))
            )
            expected_empty_shape = (*a1q.shape[:-1], out_dim)
            if (
                output_alias is not None
                and output_alias.shape == expected_empty_shape
                and output_alias.dtype == in_dtype
                and output_alias.device == a1q.device
            ):
                return output_alias
            return a1q.new_empty(expected_empty_shape, dtype=in_dtype)

        compact_rows_cm = None
        compact_cap_active_fn = getattr(
            self.fused_experts, "compact_row_cap_is_active", None
        )
        resolve_compact_rows_fn = getattr(
            self.fused_experts, "resolve_compact_exec_rows", None
        )
        alloc_compact_fallback_fn = getattr(
            self.fused_experts, "allocate_compact_fallback_buffers", None
        )
        compact_rows_override_fn = getattr(
            self.fused_experts, "_compact_exec_rows_override", None
        )
        use_compact_fallback = False
        compact_active_rows: int | None = None
        if (
            expert_tokens_meta is not None
            and expert_tokens_meta.expert_offsets is not None
            and callable(compact_cap_active_fn)
            and callable(resolve_compact_rows_fn)
            and callable(alloc_compact_fallback_fn)
            and compact_cap_active_fn()
        ):
            compact_active_rows = resolve_compact_rows_fn(
                expert_offsets=expert_tokens_meta.expert_offsets,
                topk_ids=topk_ids,
                full_input_rows=a1q.size(0),
            )
            cur_compact_cap = getattr(self.fused_experts, "_compact_max_rows", None)
            if cur_compact_cap is not None and compact_active_rows > cur_compact_cap:
                workspace13, workspace2, fused_out = alloc_compact_fallback_fn(
                    compact_rows=compact_active_rows,
                    in_dtype=in_dtype,
                    device=a1q.device,
                    M=topk_ids.size(0),
                    topk=top_k,
                    activation=activation,
                )
                fused_out_is_specialized = False
                use_compact_fallback = True
            if callable(compact_rows_override_fn):
                compact_rows_cm = compact_rows_override_fn(compact_active_rows)

        if not use_compact_fallback:
            workspace13, workspace2, fused_out, fused_out_is_specialized = (
                self._allocate_buffers(
                    in_dtype,
                    a1q.device,
                    M_full,
                    M_full,
                    N,
                    K,
                    top_k,
                    global_num_experts,
                    local_num_experts,
                    expert_tokens_meta,
                    activation,
                )
            )

        use_output_alias = (
            not fused_out_is_specialized
            and output_alias is not None
            and output_alias.shape == fused_out.shape
            and output_alias.dtype == fused_out.dtype
            and output_alias.device == fused_out.device
            and output_alias.is_contiguous()
        )

        if accumulate_output:
            if not self.fused_experts.supports_accumulate_into_output():
                raise ValueError(
                    f"{type(self.fused_experts).__name__} does not support "
                    "accumulate_output=True."
                )
            if not use_output_alias or output_alias is None:
                raise ValueError(
                    "accumulate_output=True requires a contiguous output "
                    "buffer matching fused_out shape/dtype/device."
                )
            if _tensors_overlap(output_alias, workspace13) or _tensors_overlap(
                output_alias, workspace2
            ):
                raise ValueError(
                    "accumulate_output=True requires output storage disjoint "
                    "from workspace13 and workspace2."
                )
            fused_out = output_alias
        elif current_platform.is_rocm():
            # If caller's output buffer already matches fused_out shape/dtype,
            # alias to skip the redundant copy in TopKWeightAndReduceNoOP.apply
            # downstream. This eliminates ~94% of __amd_rocclr_copyBuffer events
            # (Copy 2 of the double-copy MoE write-back path).
            from vllm._aiter_ops import rocm_aiter_ops

            if use_output_alias and rocm_aiter_ops.is_fused_moe_enabled():
                fused_out = output_alias
        elif use_output_alias:
            fused_out = output_alias

        extra_kwargs: dict[str, Any] = {}
        if a1q_scale2 is not None:
            extra_kwargs["a1q_scale2"] = a1q_scale2
        if accumulate_output:
            extra_kwargs["accumulate_output"] = True
        if compact_rows_cm is not None:
            compact_rows_cm.__enter__()
        try:
            unfinalized = self.fused_experts.apply(
                output=fused_out,
                hidden_states=a1q,
                w1=w1,
                w2=w2,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                activation=activation,
                global_num_experts=global_num_experts,
                expert_map=expert_map,
                a1q_scale=a1q_scale,
                a2_scale=self.fused_experts.a2_scale,
                workspace13=workspace13,
                workspace2=workspace2,
                expert_tokens_meta=expert_tokens_meta,
                apply_router_weight_on_input=apply_router_weight_on_input,
                **extra_kwargs,
            )
        finally:
            if compact_rows_cm is not None:
                compact_rows_cm.__exit__(None, None, None)

        # Experts that stopped after GEMM2 wrote nothing into `fused_out`; the
        # top-k reduction they left open belongs to whoever takes this.
        if isinstance(unfinalized, UnfinalizedMoEOutput):
            return unfinalized

        return fused_out

    def _finalize(
        self,
        output: torch.Tensor,
        fused_out: torch.Tensor,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        apply_router_weight_on_input: bool,
        shared_experts: SharedExperts | None,
        shared_experts_input: SharedExpertsInput | None,
    ) -> torch.Tensor:
        """The _finalize method is a wrapper around self.prepare_finalize.finalize
        that handles DBO, async and shared expert overlap.

        Args:
            output: Tensor the finalized result is written into.
            fused_out: The unweighted, unreduced output of the fused experts.
            hidden_states: The input tensor to the MoE layer.
            topk_weights: A map of row to expert weights.
            topk_ids: A map of row to expert id.
            apply_router_weight_on_input: True if the router weights were
                already applied on the input.
            shared_experts: SharedExperts | None. The shared experts if any.
            shared_experts_input: Optional separate input for shared experts.
                When latent MoE is used, hidden_states is the latent-projected
                tensor (smaller dimension) used by routed experts, while
                shared_experts_input is the original hidden_states (full
                dimension) needed by the shared expert MLP.

        """
        run_mk_shared_experts = (
            shared_experts is not None
            and shared_experts_input is not None
            and shared_experts.uses_mk_internal_overlap(shared_experts_input)
        )
        use_sync_finalize = not self.prepare_finalize.supports_async() or (
            not dbo_enabled()
            and self.prepare_finalize.supports_sync_single_launch()
            and not run_mk_shared_experts
        )
        if use_sync_finalize:
            assert (
                not dbo_enabled("dispatch-combine-overlap")
                or self.prepare_finalize.supports_dbo()
            )
            table = (
                shared_experts.prefetch_after_table()
                if shared_experts is not None and self._l2_prefetch_enabled()
                else None
            )
            prefetching = table is not None and self._l2_prefetch((), table)

            self.prepare_finalize.finalize(
                output,
                fused_out,
                topk_weights,
                topk_ids,
                apply_router_weight_on_input,
                self.fused_experts.finalize_weight_and_reduce_impl(),
            )
            if run_mk_shared_experts:
                assert shared_experts is not None and shared_experts_input is not None
                shared_experts(
                    shared_experts_input,
                    SharedExpertsOrder.MK_INTERNAL_OVERLAPPED,
                )
            if prefetching:
                self._l2_prefetch_join()
        else:
            prefetching = (
                shared_experts is not None
                and self._l2_prefetch_enabled()
                and self._l2_prefetch(
                    shared_experts.weights(), shared_experts.prefetch_after_table()
                )
            )
            finalize_ret = self.prepare_finalize.finalize_async(
                output,
                fused_out,
                topk_weights,
                topk_ids,
                apply_router_weight_on_input,
                self.fused_experts.finalize_weight_and_reduce_impl(),
            )
            self._maybe_apply_shared_experts(shared_experts, shared_experts_input)

            # TODO(lucas): refactor this in the alternative schedules followup
            # currently unpack if we have hook + receiver pair or just
            # receiver (see finalize_async docstring)
            hook, receiver = (
                finalize_ret
                if isinstance(finalize_ret, tuple)
                else (None, finalize_ret)
            )

            if hook is not None:
                if dbo_enabled():
                    # If DBO is being used, register the hook with the ubatch
                    # context and call it in dbo_maybe_run_recv_hook instead of
                    #  passing it to the receiver.
                    dbo_register_recv_hook(hook)
                    dbo_yield()
                else:
                    hook()

            receiver()
            if prefetching:
                self._l2_prefetch_join()

        return output

    def _l2_prefetch_enabled(self) -> bool:
        return self.l2_prefetcher is not None and not dbo_enabled()

    def _l2_prefetch(self, tensors, table: L2Prefetch | None = None) -> bool:
        """Start prefetching `tensors` (and `table`) into L2 on a side stream;
        DBO uses its own stream schedule."""
        if not self._l2_prefetch_enabled():
            return False
        assert self.l2_prefetcher is not None
        return self.l2_prefetcher.fork(tensors, table)

    def _l2_prefetch_join(self) -> None:
        assert self.l2_prefetcher is not None
        self.l2_prefetcher.join()

    def input_quant_key(self) -> QuantKey | None:
        """The key of a pre-quantized input `apply` takes (see
        `FusedMoEExperts.input_quant_key`)."""
        if not self.prepare_finalize.supports_prequantized_input():
            return None
        return self.fused_experts.input_quant_key()

    def supports_accumulate_into_output(self) -> bool:
        """Whether this modular kernel can accumulate routed outputs directly
        into a caller-provided `output` tensor in place."""
        return (
            self.fused_experts.supports_accumulate_into_output()
            and self.prepare_finalize.supports_accumulate_into_output()
            and not self.prepare_finalize.output_is_reduced()
            and not self.prepare_finalize.supports_async()
            and self.fused_experts.finalize_weight_and_reduce_impl().is_noop()
        )

    def _max_token_count_across_dp(self, local_num_tokens: int) -> int:
        max_tokens = local_num_tokens
        if is_forward_context_available():
            ctx = get_forward_context()
            if ctx.dp_metadata is not None:
                if ctx.dp_metadata.local_sizes is not None:
                    # Sequence-parallel / chunked per-EP-rank sizes derived
                    # identically on every rank from num_tokens_across_dp_cpu.
                    dp_max = max(ctx.dp_metadata.local_sizes, default=0)
                else:
                    dp_max = int(ctx.dp_metadata.num_tokens_across_dp_cpu.max().item())
                if dp_max > max_tokens:
                    max_tokens = dp_max
            if dbo_enabled() and ctx.ubatch_slices is not None:
                ubatch_max = max((s.num_tokens for s in ctx.ubatch_slices), default=0)
                if ubatch_max > max_tokens:
                    max_tokens = ubatch_max
        return max_tokens

    def _num_token_chunks(self, local_num_tokens: int, chunk_cap: int) -> int:
        max_tokens = self._max_token_count_across_dp(local_num_tokens)
        if max_tokens <= chunk_cap:
            return 1
        return cdiv(max_tokens, chunk_cap)

    def _plan_chunk_pipeline_split(
        self,
        local_num_tokens: int,
        num_chunks: int,
        chunk_cap: int,
    ) -> tuple[int, int, tuple[int, ...] | None]:
        """Resolve DP-lockstep ``(num_chunks, chunk_cap, chunk_sizes)`` for
        `run_chunk_pipeline` honoring adaptive and asymmetric chunk-0 envs."""
        first_chunk_ratio = envs.VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_FIRST_CHUNK_RATIO
        first_chunk_max_tokens = (
            envs.VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_FIRST_CHUNK_MAX_TOKENS
        )
        want_asym_chunk0 = first_chunk_ratio != 0.0 or first_chunk_max_tokens != 0
        if not (
            envs.VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_ADAPTIVE_CHUNKS or want_asym_chunk0
        ):
            return num_chunks, chunk_cap, None

        from .prepare_finalize.flashinfer_rdma import (
            plan_adaptive_rdma_chunks,
            plan_rdma_chunk_sizes,
        )

        dp_max_tokens = self._max_token_count_across_dp(local_num_tokens)
        target_chunks = envs.VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_TARGET_CHUNKS
        min_split = envs.VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_MIN_SPLIT_TOKENS
        min_chunk = envs.VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_MIN_CHUNK_TOKENS
        if want_asym_chunk0:
            chunk_sizes = plan_rdma_chunk_sizes(
                dp_max_tokens,
                chunk_cap,
                adaptive=envs.VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_ADAPTIVE_CHUNKS,
                target_chunks=target_chunks,
                min_split_tokens=min_split,
                min_chunk_tokens=min_chunk,
                first_chunk_ratio=first_chunk_ratio,
                first_chunk_max_tokens=first_chunk_max_tokens,
            )
            return len(chunk_sizes), max(chunk_sizes), chunk_sizes
        planned_num_chunks, planned_chunk_cap = plan_adaptive_rdma_chunks(
            dp_max_tokens,
            chunk_cap,
            adaptive=True,
            target_chunks=target_chunks,
            min_split_tokens=min_split,
            min_chunk_tokens=min_chunk,
        )
        return planned_num_chunks, planned_chunk_cap, None

    def _run_chunk(
        self,
        *,
        a1: torch.Tensor,
        a1_scale: torch.Tensor | None,
        a1_scale2: torch.Tensor | None,
        in_dtype: torch.dtype,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        local_num_experts: int,
        expert_map: torch.Tensor | None,
        apply_router_weight_on_input: bool,
        apply_router_weight_in_prepare: bool,
        shared_experts: SharedExperts | None,
        shared_experts_input: SharedExpertsInput | None,
        eplb_state: "EplbLayerState | None",
        output: torch.Tensor,
        accumulate_output: bool,
    ) -> torch.Tensor | UnfinalizedMoEOutput:
        pf_max_top_k = self.prepare_finalize.max_top_k()
        if pf_max_top_k is not None and topk_ids.size(1) > pf_max_top_k:
            assert not apply_router_weight_on_input, (
                "top_k slicing is not supported with apply_router_weight_on_input=True."
            )
            num_top_k = topk_ids.size(1)
            k_ranges = [
                (k, min(k + pf_max_top_k, num_top_k))
                for k in range(0, num_top_k, pf_max_top_k)
            ]
            slice_tmp: torch.Tensor | None = None
            for idx, (k_start, k_end) in enumerate(k_ranges):
                is_first = idx == 0
                is_last = idx == len(k_ranges) - 1
                ids_slice = topk_ids[:, k_start:k_end].contiguous()
                weights_slice = topk_weights[:, k_start:k_end].contiguous()
                if is_first:
                    slice_out = output
                    slice_accum = accumulate_output
                else:
                    if slice_tmp is None:
                        slice_tmp = torch.empty_like(output)
                    slice_out = slice_tmp
                    slice_accum = False
                res = self._run_chunk(
                    a1=a1,
                    a1_scale=a1_scale,
                    a1_scale2=a1_scale2,
                    in_dtype=in_dtype,
                    w1=w1,
                    w2=w2,
                    topk_ids=ids_slice,
                    topk_weights=weights_slice,
                    activation=activation,
                    global_num_experts=global_num_experts,
                    local_num_experts=local_num_experts,
                    expert_map=expert_map,
                    apply_router_weight_on_input=False,
                    apply_router_weight_in_prepare=False,
                    shared_experts=shared_experts if is_last else None,
                    shared_experts_input=shared_experts_input if is_last else None,
                    eplb_state=eplb_state if is_first else None,
                    output=slice_out,
                    accumulate_output=slice_accum,
                )
                assert not isinstance(res, UnfinalizedMoEOutput), (
                    "top_k-sliced modular MoE cannot return UnfinalizedMoEOutput."
                )
                if dbo_enabled():
                    dbo_maybe_run_recv_hook()
                if not is_first:
                    output.add_(res)
            return output

        if a1_scale2 is not None:
            assert self.prepare_finalize.num_dispatchers() == 1, (
                f"{type(self.prepare_finalize).__name__} does not dispatch "
                "secondary activation scales (a1_scale2)."
            )
        # The experts read w1 first: fetch its leading bytes during dispatch.
        quant_config = self.fused_experts.quant_config
        prefetching = self._l2_prefetch(
            (w1, quant_config.w1_scale if quant_config is not None else None)
        )
        a1q, a1q_scale, expert_tokens_meta, topk_ids, topk_weights = self._prepare(
            a1,
            topk_weights,
            topk_ids,
            global_num_experts,
            expert_map,
            apply_router_weight_in_prepare,
            eplb_state=eplb_state,
            a1_scale=a1_scale,
        )
        if a1_scale2 is not None and (
            a1_scale2.ndim > 1 or (a1_scale2.ndim == 1 and a1_scale2.numel() != 1)
        ):
            assert a1q.shape[0] == a1_scale2.shape[0], (
                f"{type(self.prepare_finalize).__name__} does not dispatch "
                "secondary activation scales (a1_scale2)."
            )

        # Stash the original unquantized hidden states on the LoRA context
        # so apply_w13_lora sees correct-magnitude activations instead of
        # the potentially quantized values produced by _prepare().
        lora_ctx = getattr(self.fused_experts, "_lora_context", None)
        if lora_ctx is not None:
            assert a1_scale is None, "LoRA experts take unquantized input"
            lora_ctx.original_hidden_states = a1

        fused_out = self._fused_experts(
            in_dtype=in_dtype,
            a1q=a1q,
            a1q_scale=a1q_scale,
            w1=w1,
            w2=w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=activation,
            global_num_experts=global_num_experts,
            local_num_experts=local_num_experts,
            expert_map=expert_map,
            apply_router_weight_on_input=apply_router_weight_on_input,
            expert_tokens_meta=expert_tokens_meta,
            output_alias=output,
            a1q_scale2=a1_scale2,
            accumulate_output=accumulate_output,
        )

        if lora_ctx is not None:
            lora_ctx.original_hidden_states = None
        if prefetching:
            self._l2_prefetch_join()

        if isinstance(fused_out, UnfinalizedMoEOutput):
            assert not accumulate_output, (
                "Deferred MoE output cannot accumulate into caller output."
            )
            # Nothing below can run on an unfinalized output: finalize is the
            # local top-k reduction (and, for DP/EP, the combine) that the
            # consumer takes over.
            if not self.prepare_finalize.supports_deferred_moe_finalize():
                raise RuntimeError(
                    f"{type(self.prepare_finalize).__name__} cannot pass through "
                    "a deferred MoE output."
                )
            return fused_out

        return self._finalize(
            output,
            fused_out,
            a1,
            topk_weights,
            topk_ids,
            apply_router_weight_on_input,
            shared_experts=shared_experts,
            shared_experts_input=shared_experts_input,
        )

    def apply(
        self,
        hidden_states: torch.Tensor | QuantizedActivation,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        activation: MoEActivation = MoEActivation.SILU,
        global_num_experts: int = -1,
        expert_map: torch.Tensor | None = None,
        apply_router_weight_on_input: bool = False,
        shared_experts: SharedExperts | None = None,
        shared_experts_input: SharedExpertsInput | None = None,
        eplb_state: "EplbLayerState | None" = None,
        output: torch.Tensor | None = None,
        accumulate_output: bool = False,
    ) -> torch.Tensor | UnfinalizedMoEOutput:
        """This function computes a Mixture of Experts (MoE) layer using two sets
        of weights, w1 and w2, and top-k gating mechanism.

        Args:
            hidden_states: (torch.Tensor | QuantizedActivation): The input to
                the MoE layer, or that input quantized by the caller with the
                key of `input_quant_key`.
            w1 (torch.Tensor): The first set of expert weights.
            w2 (torch.Tensor): The second set of expert weights.
            topk_ids (torch.Tensor): A map of row to expert id.
            topk_weights (torch.Tensor): The topk weights applied at the end of
                the layer.
            activation (MoEActivation): The activation function to apply after
                the first MoE layer.
            global_num_experts (int): The total number of experts in the global
                expert space.
            expert_map (Optional[torch.Tensor]): A tensor mapping expert indices
                from the global expert space to the local expert space of the
                expert parallel shard.
            apply_router_weight_on_input (bool): Apply router weights before
                activation. The expert selects whether prepare or GEMM1 applies
                them; GEMM2 and finalize must not apply them again.
            shared_experts: SharedExperts | None. The shared experts if any.
            shared_experts_input (Optional[SharedExpertsInput]): Optional separate
                input for shared experts. For latent MoE, this is the original
                hidden_states before latent projection; for fused norm-quant, a
                pre-quantized activation.
            eplb_state (Optional[EplbLayerState]): Layer EPLB state forwarded
                to prepare when the backend supports fused EPLB mapping.
            output (Optional[torch.Tensor]): Optional pre-allocated contiguous
                output buffer written in place instead of allocating a new one.
            accumulate_output (bool): When True, accumulate routed outputs
                directly into `output` without zeroing it first.

        Returns:
            torch.Tensor: The output tensor after applying the MoE layer, or
            the unfinalized output when the experts left the top-k reduction to
            a fused consumer.

        """
        a1_scale = None
        a1_scale2 = None
        if isinstance(hidden_states, QuantizedActivation):
            assert hidden_states.quant_key == self.input_quant_key(), (
                f"{type(self.fused_experts).__name__} takes no "
                f"{hidden_states.quant_key} input"
            )
            a1, a1_scale, a1_scale2 = (
                hidden_states.data,
                hidden_states.scale,
                hidden_states.scale2,
            )
            in_dtype = hidden_states.orig_dtype
            in_hidden_dim = hidden_states.orig_shape[-1]
        else:
            a1, in_dtype = hidden_states, hidden_states.dtype
            in_hidden_dim = a1.size(-1)
        expected_out_shape = (
            *a1.shape[:-1],
            self.fused_experts.output_hidden_dim(in_hidden_dim),
        )
        if accumulate_output:
            if not self.supports_accumulate_into_output():
                raise ValueError(
                    f"{type(self.fused_experts).__name__} with "
                    f"{type(self.prepare_finalize).__name__} does not support "
                    "accumulate_output=True."
                )
            if output is None:
                raise ValueError("accumulate_output=True requires an output tensor.")
        if output is None:
            output = a1.new_empty(expected_out_shape, dtype=in_dtype)
        elif (
            output.shape != expected_out_shape
            or output.dtype != in_dtype
            or output.device != a1.device
            or not output.is_contiguous()
        ):
            raise ValueError(
                "Caller-provided output buffer must be contiguous with shape "
                f"{expected_out_shape}, dtype {in_dtype}, device {a1.device}; "
                f"got shape {tuple(output.shape)}, dtype {output.dtype}, "
                f"device {output.device}, contiguous={output.is_contiguous()}."
            )

        local_num_experts = w1.shape[0]
        if global_num_experts == -1:
            global_num_experts = local_num_experts

        apply_router_weight_in_prepare = (
            apply_router_weight_on_input
            and self.router_weight_application == RouterWeightApplication.PREPARE
        )
        chunk_cap = (
            self.prepare_finalize.max_num_tokens_per_rank()
            if self.prepare_finalize.supports_token_chunking()
            else None
        )
        num_chunks = (
            self._num_token_chunks(a1.size(0), chunk_cap)
            if chunk_cap is not None and chunk_cap > 0
            else 1
        )
        pf_max_top_k = self.prepare_finalize.max_top_k()
        needs_topk_split = (
            pf_max_top_k is not None and topk_ids.size(1) > pf_max_top_k
        )
        if self.prepare_finalize.supports_expert_pipeline():
            unsupported_reasons: list[str] = []
            if needs_topk_split:
                unsupported_reasons.append(
                    f"top_k={topk_ids.size(1)} exceeds max_top_k={pf_max_top_k}"
                )
            if not self.fused_experts.supports_expert_slice():
                unsupported_reasons.append(
                    f"{type(self.fused_experts).__name__} does not support "
                    "expert slicing"
                )
            if dbo_enabled():
                unsupported_reasons.append("DBO is enabled")
            if accumulate_output:
                unsupported_reasons.append("accumulate_output=True")
            if apply_router_weight_on_input:
                unsupported_reasons.append("apply_router_weight_on_input=True")
            if getattr(self.fused_experts, "_lora_context", None) is not None:
                unsupported_reasons.append("LoRA is active")
            if eplb_state is not None:
                unsupported_reasons.append("fused EPLB state was passed")
            if a1_scale is not None and (
                not self.prepare_finalize.supports_prequantized_input()
                or a1_scale2 is not None
            ):
                unsupported_reasons.append("pre-quantized a1_scale was passed")
            # --- D17_UNEVEN_WAVE_GUARD_FIX ---
            _pf_waves = getattr(
                self.prepare_finalize, "_pipeline_wave_local_counts", None
            )
            if _pf_waves is not None:
                if len(_pf_waves) < 2 or sum(_pf_waves) != local_num_experts:
                    unsupported_reasons.append(
                        f"local_num_experts={local_num_experts} != sum(wave_local_counts={_pf_waves})"
                    )
            elif local_num_experts < 2 or local_num_experts % 2 != 0:
                unsupported_reasons.append(
                    f"local_num_experts={local_num_experts} is not even >= 2"
                )
            if unsupported_reasons:
                raise NotImplementedError(
                    "2-wave expert-partitioned RDMA pipeline cannot fall back "
                    "to monolithic execution (buffers are sized for E/2 "
                    "experts): " + ", ".join(unsupported_reasons)
                )
            pipeline_l2_prefetcher = (
                self.l2_prefetcher if self._l2_prefetch_enabled() else None
            )
            if (
                self.prepare_finalize.supports_chunk_pipeline()
                and chunk_cap is not None
                and chunk_cap > 0
                and (
                    not a1.is_cuda
                    or not torch.cuda.is_current_stream_capturing()
                    or (
                        num_chunks > 1
                        and self.prepare_finalize.supports_chunk_pipeline_capture()
                    )
                )
            ):
                hybrid_num_chunks, hybrid_chunk_cap, hybrid_chunk_sizes = (
                    self._plan_chunk_pipeline_split(a1.size(0), num_chunks, chunk_cap)
                )
                if hybrid_num_chunks > 1:
                    hybrid_chunk_kwargs: dict[str, Any] = {}
                    if hybrid_chunk_sizes is not None:
                        hybrid_chunk_kwargs["chunk_sizes"] = hybrid_chunk_sizes
                    if pipeline_l2_prefetcher is not None:
                        hybrid_chunk_kwargs["l2_prefetcher"] = pipeline_l2_prefetcher
                    return self.prepare_finalize.run_chunk_pipeline(
                        output=output,
                        a1=a1,
                        w1=w1,
                        w2=w2,
                        topk_weights=topk_weights,
                        topk_ids=topk_ids,
                        activation=activation,
                        global_num_experts=global_num_experts,
                        local_num_experts=local_num_experts,
                        expert_map=expert_map,
                        fused_experts=self.fused_experts,
                        chunk_cap=hybrid_chunk_cap,
                        num_chunks=hybrid_num_chunks,
                        shared_experts=shared_experts,
                        shared_experts_input=shared_experts_input,
                        a1_scale=a1_scale,
                        in_dtype=in_dtype,
                        **hybrid_chunk_kwargs,
                    )
            if num_chunks > 1:
                assert chunk_cap is not None
                num_local_tokens = a1.size(0)
                se_probe_input = (
                    shared_experts_input if shared_experts_input is not None else a1
                )
                split_per_chunk_shared = (
                    shared_experts is not None
                    and bool(
                        getattr(
                            self.prepare_finalize,
                            "_expert_pipeline_accumulate_shared_output",
                            False,
                        )
                    )
                    and _can_slice_shared_experts_input(
                        shared_experts_input, num_local_tokens, chunk_cap
                    )
                    and shared_experts.uses_mk_internal_overlap(se_probe_input)
                )
                for chunk_idx in range(num_chunks):
                    start = min(chunk_idx * chunk_cap, num_local_tokens)
                    end = min((chunk_idx + 1) * chunk_cap, num_local_tokens)
                    is_last_chunk = chunk_idx == num_chunks - 1
                    has_tokens = end > start
                    chunk_se_input: torch.Tensor | QuantizedActivation | None
                    if split_per_chunk_shared:
                        chunk_se = shared_experts if has_tokens else None
                        chunk_se_input = (
                            _slice_shared_experts_input(
                                shared_experts_input, start, end, num_local_tokens
                            )
                            if has_tokens
                            else None
                        )
                        chunk_allow_split = has_tokens
                        chunk_merge_shared = has_tokens
                    else:
                        chunk_se = shared_experts if is_last_chunk else None
                        chunk_se_input = (
                            shared_experts_input if is_last_chunk else None
                        )
                        chunk_allow_split = False
                        chunk_merge_shared = False
                    can_defer_last = (
                        is_last_chunk
                        and start > 0
                        and has_tokens
                        and (split_per_chunk_shared or shared_experts is None)
                    )
                    self.prepare_finalize.run_expert_pipeline(
                        output=output[start:end],
                        a1=a1[start:end],
                        w1=w1,
                        w2=w2,
                        topk_weights=topk_weights[start:end],
                        topk_ids=topk_ids[start:end],
                        activation=activation,
                        global_num_experts=global_num_experts,
                        local_num_experts=local_num_experts,
                        expert_map=expert_map,
                        fused_experts=self.fused_experts,
                        shared_experts=chunk_se,
                        shared_experts_input=chunk_se_input,
                        l2_prefetcher=pipeline_l2_prefetcher,
                        accumulate_shared_output=False,
                        allow_split_shared_experts=chunk_allow_split,
                        merge_shared_into_output=chunk_merge_shared,
                        defer_output=output if can_defer_last else None,
                        defer_ready_rows=start if can_defer_last else 0,
                        a1_scale=None if a1_scale is None else a1_scale[start:end],
                        in_dtype=in_dtype,
                    )
                return output
            return self.prepare_finalize.run_expert_pipeline(
                output=output,
                a1=a1,
                w1=w1,
                w2=w2,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                activation=activation,
                global_num_experts=global_num_experts,
                local_num_experts=local_num_experts,
                expert_map=expert_map,
                fused_experts=self.fused_experts,
                shared_experts=shared_experts,
                shared_experts_input=shared_experts_input,
                l2_prefetcher=pipeline_l2_prefetcher,
                a1_scale=a1_scale,
                in_dtype=in_dtype,
            )
        pipeline_num_chunks = num_chunks
        pipeline_chunk_cap = chunk_cap
        pipeline_chunk_sizes: tuple[int, ...] | None = None
        if (
            chunk_cap is not None
            and chunk_cap > 0
            and not accumulate_output
            and self.prepare_finalize.supports_chunk_pipeline()
            and not dbo_enabled()
            and not apply_router_weight_on_input
            and (
                a1_scale is None or self.prepare_finalize.supports_prequantized_input()
            )
            and a1_scale2 is None
            and eplb_state is None
            and getattr(self.fused_experts, "_lora_context", None) is None
            and not (a1.is_cuda and torch.cuda.is_current_stream_capturing())
        ):
            pipeline_num_chunks, pipeline_chunk_cap, pipeline_chunk_sizes = (
                self._plan_chunk_pipeline_split(a1.size(0), num_chunks, chunk_cap)
            )

        use_single_chunk_pipeline = (
            pipeline_num_chunks == 1
            and pipeline_chunk_cap is not None
            and pipeline_chunk_cap > 0
            and not accumulate_output
            and (
                envs.VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_SINGLE_CHUNK
                or needs_topk_split
            )
        )
        if pipeline_num_chunks > 1 or use_single_chunk_pipeline:
            assert chunk_cap is not None and pipeline_chunk_cap is not None
            if pipeline_num_chunks > 1:
                assert not accumulate_output, (
                    "Token-chunked modular MoE does not support accumulate_output=True."
                )
            # VLLM_PREFILL_QUANT_FUSION: allow pre-quantized MXFP8 input in chunk_pipeline
            if (
                self.prepare_finalize.supports_chunk_pipeline()
                and not dbo_enabled()
                and not apply_router_weight_on_input
                and (
                    a1_scale is None
                    or self.prepare_finalize.supports_prequantized_input()
                )
                and a1_scale2 is None
                and eplb_state is None
                and getattr(self.fused_experts, "_lora_context", None) is None
                and not (a1.is_cuda and torch.cuda.is_current_stream_capturing())
            ):
                chunk_pipeline_kwargs: dict[str, Any] = {}
                if pipeline_chunk_sizes is not None:
                    chunk_pipeline_kwargs["chunk_sizes"] = pipeline_chunk_sizes
                if self._l2_prefetch_enabled():
                    chunk_pipeline_kwargs["l2_prefetcher"] = self.l2_prefetcher
                return self.prepare_finalize.run_chunk_pipeline(
                    output=output,
                    a1=a1,
                    w1=w1,
                    w2=w2,
                    topk_weights=topk_weights,
                    topk_ids=topk_ids,
                    activation=activation,
                    global_num_experts=global_num_experts,
                    local_num_experts=local_num_experts,
                    expert_map=expert_map,
                    fused_experts=self.fused_experts,
                    chunk_cap=pipeline_chunk_cap,
                    num_chunks=pipeline_num_chunks,
                    shared_experts=shared_experts,
                    shared_experts_input=shared_experts_input,
                    a1_scale=a1_scale,
                    in_dtype=in_dtype,
                    **chunk_pipeline_kwargs,
                )
            if num_chunks > 1:
                num_local_tokens = a1.size(0)
                for chunk_idx in range(num_chunks):
                    start = min(chunk_idx * chunk_cap, num_local_tokens)
                    end = min((chunk_idx + 1) * chunk_cap, num_local_tokens)
                    is_last_chunk = chunk_idx == num_chunks - 1
                    chunk_out = self._run_chunk(
                        a1=a1[start:end],
                        a1_scale=None if a1_scale is None else a1_scale[start:end],
                        a1_scale2=None if a1_scale2 is None else a1_scale2[start:end],
                        in_dtype=in_dtype,
                        w1=w1,
                        w2=w2,
                        topk_ids=topk_ids[start:end],
                        topk_weights=topk_weights[start:end],
                        activation=activation,
                        global_num_experts=global_num_experts,
                        local_num_experts=local_num_experts,
                        expert_map=expert_map,
                        apply_router_weight_on_input=apply_router_weight_on_input,
                        apply_router_weight_in_prepare=apply_router_weight_in_prepare,
                        shared_experts=shared_experts if is_last_chunk else None,
                        shared_experts_input=(
                            shared_experts_input if is_last_chunk else None
                        ),
                        eplb_state=eplb_state,
                        output=output[start:end],
                        accumulate_output=False,
                    )
                    assert not isinstance(chunk_out, UnfinalizedMoEOutput), (
                        "Token-chunked modular MoE cannot return UnfinalizedMoEOutput."
                    )
                return output

        if (
            self.prepare_finalize.supports_agrs_pipeline()
            and not dbo_enabled()
            and not accumulate_output
            and not apply_router_weight_on_input
            and a1_scale2 is None
            and eplb_state is None
            and getattr(self.fused_experts, "_lora_context", None) is None
        ):
            return self.prepare_finalize.run_agrs_pipeline(
                output=output,
                a1=a1,
                w1=w1,
                w2=w2,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                activation=activation,
                global_num_experts=global_num_experts,
                local_num_experts=local_num_experts,
                expert_map=expert_map,
                fused_experts=self.fused_experts,
                shared_experts=shared_experts,
                shared_experts_input=shared_experts_input,
                a1_scale=a1_scale,
                in_dtype=in_dtype,
            )

        if (
            self.prepare_finalize.supports_single_wave_split_shared()
            and num_chunks == 1
            and not needs_topk_split
            and not dbo_enabled()
            and not accumulate_output
            and not apply_router_weight_on_input
            and (
                a1_scale is None or self.prepare_finalize.supports_prequantized_input()
            )
            and a1_scale2 is None
            and eplb_state is None
            and getattr(self.fused_experts, "_lora_context", None) is None
            and shared_experts is not None
            and shared_experts_input is not None
        ):
            return self.prepare_finalize.run_single_wave_split_shared(
                output=output,
                a1=a1,
                w1=w1,
                w2=w2,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                activation=activation,
                global_num_experts=global_num_experts,
                local_num_experts=local_num_experts,
                expert_map=expert_map,
                fused_experts=self.fused_experts,
                run_fused_experts=lambda a1q, a1q_scale, meta: self._fused_experts(
                    in_dtype=in_dtype,
                    a1q=a1q,
                    a1q_scale=a1q_scale,
                    w1=w1,
                    w2=w2,
                    topk_weights=topk_weights,
                    topk_ids=topk_ids,
                    activation=activation,
                    global_num_experts=global_num_experts,
                    local_num_experts=local_num_experts,
                    expert_map=expert_map,
                    apply_router_weight_on_input=False,
                    expert_tokens_meta=meta,
                    output_alias=output,
                    a1q_scale2=None,
                    accumulate_output=False,
                ),
                shared_experts=shared_experts,
                shared_experts_input=shared_experts_input,
                l2_prefetcher=(
                    self.l2_prefetcher if self._l2_prefetch_enabled() else None
                ),
                a1_scale=a1_scale,
                in_dtype=in_dtype,
            )

        return self._run_chunk(
            a1=a1,
            a1_scale=a1_scale,
            a1_scale2=a1_scale2,
            in_dtype=in_dtype,
            w1=w1,
            w2=w2,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            activation=activation,
            global_num_experts=global_num_experts,
            local_num_experts=local_num_experts,
            expert_map=expert_map,
            apply_router_weight_on_input=apply_router_weight_on_input,
            apply_router_weight_in_prepare=apply_router_weight_in_prepare,
            shared_experts=shared_experts,
            shared_experts_input=shared_experts_input,
            eplb_state=eplb_state,
            output=output,
            accumulate_output=accumulate_output,
        )


@final
class FusedMoEKernelMonolithicImpl:
    def __init__(
        self,
        prepare_finalize: FusedMoEPrepareAndFinalizeMonolithic,
        fused_experts: FusedMoEExpertsMonolithic,
    ):
        self.prepare_finalize = prepare_finalize
        self.fused_experts = fused_experts

    def apply(
        self,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        router_logits: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        apply_router_weight_on_input: bool,
        # grouped topk + fused topk bias parameters
        num_expert_group: int | None = None,
        e_score_correction_bias: torch.Tensor | None = None,
        routed_scaling_factor: float | None = None,
        topk_group: int | None = None,
        *,
        routing_sink: RoutedExpertsSink | None,
        input_ids: torch.Tensor | None = None,
        hash_indices_table: torch.Tensor | None = None,
        a1q_scale: torch.Tensor | None = None,
    ) -> torch.Tensor | UnfinalizedMoEOutput:
        """Same as forward(), except uses router_logits as opposed
        to the topk_ids and topk_weights. This is used for kernels
        that have fused router + experts (e.g. FLASHINFER_TRTLLM).
        `a1q_scale` is given when the caller already quantized `hidden_states`.
        """
        # Only experts with _supports_hash_routing() accept these.
        hash_kwargs: dict[str, Any] = {}
        if hash_indices_table is not None:
            hash_kwargs = {
                "input_ids": input_ids,
                "hash_indices_table": hash_indices_table,
            }
        a1q, a1q_scale, router_logits = self.prepare_finalize.prepare(
            hidden_states,
            router_logits=router_logits,
            quant_config=self.fused_experts.quant_config,
            defer_input_quant=self.fused_experts.expects_unquantized_inputs,
            a1_scale=a1q_scale,
        )

        routing_replay_out = None
        if routing_sink is not None:
            # Checked per call: a weight reload may rebuild a different kernel.
            if not self.fused_experts.supports_routing_replay_capture():
                raise ValueError(
                    "Routed-experts capture is not supported with monolithic MoE "
                    f"kernel {type(self.fused_experts).__name__}."
                )
            routing_replay_out = routing_sink.buffer[: len(a1q)]
        fused_out = self.fused_experts.apply(
            hidden_states=a1q,
            w1=w1,
            w2=w2,
            router_logits=router_logits,
            activation=activation,
            global_num_experts=global_num_experts,
            expert_map=expert_map,
            apply_router_weight_on_input=apply_router_weight_on_input,
            a1q_scale=a1q_scale,
            # grouped topk + fused topk bias parameters
            num_expert_group=num_expert_group,
            e_score_correction_bias=e_score_correction_bias,
            routed_scaling_factor=routed_scaling_factor,
            topk_group=topk_group,
            routing_replay_out=routing_replay_out,
            **hash_kwargs,
        )
        if routing_sink is not None:
            routing_sink.capture_fn(routing_replay_out)
        return self._finalize(fused_out)

    def supports_precomputed_routing(self) -> bool:
        return (
            self.fused_experts.supports_precomputed_routing()
            and self.prepare_finalize.supports_precomputed_routing()
        )

    def apply_routed(
        self,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        *,
        routing_sink: RoutedExpertsSink | None,
    ) -> torch.Tensor | UnfinalizedMoEOutput:
        """Like `apply`, but with routing from vLLM's top-k."""
        a1q, a1q_scale, topk_weights, topk_ids = self.prepare_finalize.prepare_routed(
            hidden_states,
            topk_weights,
            topk_ids,
            quant_config=self.fused_experts.quant_config,
            defer_input_quant=self.fused_experts.expects_unquantized_inputs,
        )
        fused_out = self.fused_experts.apply_precomputed_routing(
            hidden_states=a1q,
            w1=w1,
            w2=w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=activation,
            global_num_experts=global_num_experts,
            a1q_scale=a1q_scale,
        )
        if routing_sink is not None:
            routing_sink.capture_fn(topk_ids)
        return self._finalize(fused_out)

    def _finalize(
        self, fused_out: torch.Tensor | UnfinalizedMoEOutput
    ) -> torch.Tensor | UnfinalizedMoEOutput:
        if isinstance(fused_out, UnfinalizedMoEOutput):
            if not self.prepare_finalize.supports_deferred_moe_finalize():
                raise RuntimeError(
                    f"{type(self.prepare_finalize).__name__} cannot pass through "
                    "a deferred MoE output."
                )
            return fused_out
        return self.prepare_finalize.finalize(fused_out)


@final
class FusedMoEKernel:
    def __init__(
        self,
        prepare_finalize: FusedMoEPrepareAndFinalize,
        fused_experts: FusedMoEExperts,
    ):
        super().__init__()

        # Initialize the implementation (monolithic or modular).
        self.impl: FusedMoEKernelModularImpl | FusedMoEKernelMonolithicImpl
        if isinstance(
            prepare_finalize, FusedMoEPrepareAndFinalizeModular
        ) and isinstance(fused_experts, FusedMoEExpertsModular):
            self.impl = FusedMoEKernelModularImpl(
                prepare_finalize,
                fused_experts,
            )

        elif isinstance(
            prepare_finalize, FusedMoEPrepareAndFinalizeMonolithic
        ) and isinstance(fused_experts, FusedMoEExpertsMonolithic):
            self.impl = FusedMoEKernelMonolithicImpl(
                prepare_finalize,
                fused_experts,
            )

        else:
            raise ValueError(
                "prepare_finalize and fused_experts must both be either monolithic "
                f"or non-monolithic but got {prepare_finalize.__class__.__name__} "
                f"and {fused_experts.__class__.__name__}"
            )

        self._post_init_setup()

    @property
    def can_overlap_shared_experts(self) -> bool:
        if isinstance(self.impl, FusedMoEKernelModularImpl):
            return (
                self.impl.prepare_finalize.supports_async()
                or self.impl.prepare_finalize.supports_agrs_pipeline()
            )
        else:
            return False

    @property
    def prefers_multi_stream_shared_experts(self) -> bool:
        if isinstance(self.impl, FusedMoEKernelModularImpl):
            return self.impl.prepare_finalize.prefers_multi_stream_shared_experts()
        return False

    @property
    def supports_sp_sharded_shared_overlap(self) -> bool:
        if isinstance(self.impl, FusedMoEKernelModularImpl):
            return self.impl.prepare_finalize.supports_sp_sharded_shared_overlap()
        return False

    @property
    def is_monolithic(self) -> bool:
        return isinstance(self.impl, FusedMoEKernelMonolithicImpl)

    @property
    def prepare_finalize(self) -> FusedMoEPrepareAndFinalize:
        return self.impl.prepare_finalize

    @property
    def fused_experts(self) -> FusedMoEExperts:
        return self.impl.fused_experts

    @property
    def moe_config(self) -> FusedMoEConfig:
        return self.fused_experts.moe_config

    def supports_lora(self) -> bool:
        return self.fused_experts.supports_lora()

    def _post_init_setup(self):
        """Resolve any leftover setup dependencies between self.prepare_finalize
        and self.fused_experts here.
        """
        self.prepare_finalize.post_init_setup(self.impl.fused_experts)
        assert self.fused_experts.activation_format().is_superset(
            self.prepare_finalize.activation_format
        )

    def output_is_reduced(self) -> bool:
        """Indicates whether or not the output of fused MoE kernel
        is reduced across all ranks.
        """
        return self.prepare_finalize.output_is_reduced()

    def supports_deferred_moe_finalize(self) -> bool:
        return self.prepare_finalize.supports_deferred_moe_finalize()

    def supports_accumulate_into_output(self) -> bool:
        return (
            isinstance(self.impl, FusedMoEKernelModularImpl)
            and self.impl.supports_accumulate_into_output()
        )

    def input_quant_key(self) -> QuantKey | None:
        """The key of a pre-quantized input `apply` takes, if any."""
        if isinstance(self.impl, FusedMoEKernelModularImpl):
            return self.impl.input_quant_key()
        return None

    def apply_monolithic(
        self,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        router_logits: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        apply_router_weight_on_input: bool,
        # grouped topk + fused topk bias parameters
        num_expert_group: int | None = None,
        e_score_correction_bias: torch.Tensor | None = None,
        routed_scaling_factor: float | None = None,
        topk_group: int | None = None,
        *,
        routing_sink: RoutedExpertsSink | None,
        input_ids: torch.Tensor | None = None,
        hash_indices_table: torch.Tensor | None = None,
        a1q_scale: torch.Tensor | None = None,
    ) -> torch.Tensor | UnfinalizedMoEOutput:
        assert isinstance(self.impl, FusedMoEKernelMonolithicImpl)
        return self.impl.apply(
            hidden_states=hidden_states,
            w1=w1,
            w2=w2,
            router_logits=router_logits,
            activation=activation,
            global_num_experts=global_num_experts,
            expert_map=expert_map,
            apply_router_weight_on_input=apply_router_weight_on_input,
            num_expert_group=num_expert_group,
            e_score_correction_bias=e_score_correction_bias,
            routed_scaling_factor=routed_scaling_factor,
            topk_group=topk_group,
            routing_sink=routing_sink,
            input_ids=input_ids,
            hash_indices_table=hash_indices_table,
            a1q_scale=a1q_scale,
        )

    def supports_precomputed_routing(self) -> bool:
        """Whether `apply_monolithic_routed` can replace `apply_monolithic`."""
        return (
            isinstance(self.impl, FusedMoEKernelMonolithicImpl)
            and self.impl.supports_precomputed_routing()
        )

    def apply_monolithic_routed(
        self,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        *,
        routing_sink: RoutedExpertsSink | None,
    ) -> torch.Tensor | UnfinalizedMoEOutput:
        assert isinstance(self.impl, FusedMoEKernelMonolithicImpl)
        return self.impl.apply_routed(
            hidden_states=hidden_states,
            w1=w1,
            w2=w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=activation,
            global_num_experts=global_num_experts,
            routing_sink=routing_sink,
        )

    def apply(
        self,
        hidden_states: torch.Tensor | QuantizedActivation,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        apply_router_weight_on_input: bool,
        shared_experts: SharedExperts | None = None,
        shared_experts_input: SharedExpertsInput | None = None,
        eplb_state: "EplbLayerState | None" = None,
        output: torch.Tensor | None = None,
        accumulate_output: bool = False,
    ) -> torch.Tensor | UnfinalizedMoEOutput:
        assert isinstance(self.impl, FusedMoEKernelModularImpl)
        return self.impl.apply(
            hidden_states=hidden_states,
            w1=w1,
            w2=w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=activation,
            global_num_experts=global_num_experts,
            expert_map=expert_map,
            apply_router_weight_on_input=apply_router_weight_on_input,
            shared_experts=shared_experts,
            shared_experts_input=shared_experts_input,
            eplb_state=eplb_state,
            output=output,
            accumulate_output=accumulate_output,
        )
