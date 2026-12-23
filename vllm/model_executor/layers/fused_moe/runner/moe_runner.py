# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Callable, Iterable
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.nn.functional as F

import vllm.envs as envs
import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.config import VllmConfig, get_current_vllm_config
from vllm.config.parallel import ExpertPlacementStrategy
from vllm.distributed import (
    get_ep_group,
    get_pcp_group,
    tensor_model_parallel_all_reduce,
)
from vllm.distributed.eplb.eplb_state import EplbLayerState
from vllm.forward_context import (
    ForwardContext,
    get_forward_context,
    in_cudagraph_capture_or_warmup,
    in_piecewise_cudagraph,
    is_forward_context_available,
)
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    RoutedScaleMode,
)
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
    FusedMoEMethodBase,
)
from vllm.model_executor.layers.fused_moe.moe_output import UnfinalizedMoEOutput
from vllm.model_executor.layers.fused_moe.prepare_finalize.flashinfer_rdma import (
    PendingChunkCombine,
    flush_pending_chunk_combine,
    has_pending_chunk_combine,
    pop_pending_chunk_combine,
    register_pending_chunk_combine,
    wait_pending_chunk_combine,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize.no_dp_ep import (
    MoEPrepareAndFinalizeNoDPEPMonolithic,
    _quantize_input,
)
from vllm.model_executor.layers.fused_moe.routed_experts import (
    RoutedExperts,
)
from vllm.model_executor.layers.fused_moe.router.base_router import (
    BaseRouter,
    get_moe_padding_mask,
)
from vllm.model_executor.layers.fused_moe.router.fused_moe_router import (
    FusedMoERouter,
)
from vllm.model_executor.layers.fused_moe.router.routing_simulator_router import (
    RoutingSimulatorRouter,
)
from vllm.model_executor.layers.fused_moe.router.zero_expert_router import (
    ZeroExpertRouter,
)
from vllm.model_executor.layers.fused_moe.runner.moe_runner_interface import (
    MoERunnerInterface,
)
from vllm.model_executor.layers.fused_moe.runner.shared_experts import (
    SharedExperts,
    SharedExpertsInput,
    SharedExpertsOrder,
)
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.quantization.utils.quant_utils import QuantKey
from vllm.model_executor.layers.utils import dispatch_unquantized_gemm
from vllm.model_executor.utils import refill_derived
from vllm.platforms import current_platform
from vllm.utils.math_utils import round_up
from vllm.utils.torch_utils import (
    _USE_LAYERNAME,
    LayerName,
    direct_register_custom_op,
)

# See `MoERunner.routing_front`.
RoutingFront = Callable[
    ["MoERunner", torch.Tensor, torch.Tensor, torch.Tensor | None],
    tuple[torch.Tensor, torch.Tensor] | None,
]


def register_layer_for_moe_forward_op(
    vllm_config: VllmConfig,
    layer: "MoERunner",
):
    # For smuggling this layer into the fused moe custom op
    prefix = layer.layer_name
    compilation_config = vllm_config.compilation_config
    if prefix in compilation_config.static_forward_context:
        raise ValueError(f"Duplicate layer name: {prefix}")
    compilation_config.static_forward_context[prefix] = layer
    compilation_config.static_all_moe_layers.append(prefix)


def get_layer_from_name(layer_name: str) -> MoERunnerInterface:
    forward_context: ForwardContext = get_forward_context()
    if not _USE_LAYERNAME and layer_name == "from_forward_context":
        all_moe_layers = forward_context.all_moe_layers
        assert all_moe_layers is not None
        moe_layer_index = forward_context.moe_layer_index
        if moe_layer_index >= len(all_moe_layers):
            raise AssertionError(
                "We expected the number of MOE layers in `all_moe_layers` "
                "to be equal to the number of "
                "{vllm.moe_forward, vllm.moe_forward_shared} calls."
            )
        layer_name = all_moe_layers[moe_layer_index]
        forward_context.moe_layer_index += 1
    layer = forward_context.no_compile_layers[layer_name]
    assert isinstance(layer, MoERunnerInterface)
    return layer


# On torch >= 2.11, layer_name is a hoisted LayerName opaque object;
# on older versions it remains a plain str.
if TYPE_CHECKING:
    from typing import TypeAlias

    _layer_name_type: TypeAlias = str | LayerName
else:
    _layer_name_type = LayerName if _USE_LAYERNAME else str


@torch.compiler.assume_constant_result
def _resolve_layer_name(layer_name: str | LayerName) -> str:
    from torch._library.fake_class_registry import FakeScriptObject

    if isinstance(layer_name, LayerName):
        return layer_name.value
    elif isinstance(layer_name, FakeScriptObject):
        return layer_name.real_obj.value
    return layer_name


# Note: _moe_forward and _moe_forward_shared should not contain any
# implementation details, They should merely pass along control to
# the runner's '_forward_impl' method.
# These functions should never be called directly since they do not
# include all the functionality of the MoE layer.
def _moe_forward(
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    shared_experts_input: torch.Tensor | None,
    input_ids: torch.Tensor | None,
    layer_name: _layer_name_type,
    hidden_dim_unpadded: int,
) -> torch.Tensor:
    layer = get_layer_from_name(_resolve_layer_name(layer_name))
    if getattr(layer, "shared_experts", None) is not None:
        return cast(
            torch.Tensor,
            layer._forward_impl(
                hidden_states,
                router_logits,
                shared_experts_input,
                input_ids,
                combine_shared_output=True,
            ),
        )
    return cast(
        torch.Tensor,
        layer._forward_impl(
            hidden_states,
            router_logits,
            shared_experts_input,
            input_ids,
        ),
    )


def _moe_forward_fake(
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    shared_experts_input: torch.Tensor | None,
    input_ids: torch.Tensor | None,
    layer_name: _layer_name_type,
    hidden_dim_unpadded: int,
) -> torch.Tensor:
    # `hidden_dim_unpadded > 0` only on the TRT-LLM MXFP4 path, where the
    # real kernel writes narrower than `hidden_states.shape[-1]`. Plumbed
    # as an op arg (not peeked from the layer registry) to keep the fake
    # a pure shape function of its inputs and preserve subgraph dedup.
    if hidden_dim_unpadded > 0:
        return hidden_states.new_empty((*hidden_states.shape[:-1], hidden_dim_unpadded))
    return torch.empty_like(hidden_states)


def _moe_forward_shared(
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    shared_experts_input: torch.Tensor | None,
    input_ids: torch.Tensor | None,
    layer_name: _layer_name_type,
    hidden_dim_unpadded: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    layer = get_layer_from_name(_resolve_layer_name(layer_name))
    return cast(
        tuple[torch.Tensor, torch.Tensor],
        layer._forward_impl(
            hidden_states,
            router_logits,
            shared_experts_input,
            input_ids,
        ),
    )


def _moe_forward_shared_fake(
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    shared_experts_input: torch.Tensor | None,
    input_ids: torch.Tensor | None,
    layer_name: _layer_name_type,
    hidden_dim_unpadded: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    # `fused_out`: see `_moe_forward_fake` for hidden_dim_unpadded semantics.
    # `shared_out`: matches `shared_experts_input` if provided (latent MoE),
    # else `hidden_states`.
    if hidden_dim_unpadded > 0:
        fused_out = hidden_states.new_empty(
            (*hidden_states.shape[:-1], hidden_dim_unpadded)
        )
    else:
        fused_out = torch.empty_like(hidden_states)
    if shared_experts_input is not None:
        shared_out = torch.empty_like(shared_experts_input)
    else:
        shared_out = torch.empty_like(hidden_states)
    return shared_out, fused_out


# NOTE: `moe_forward` and `moe_forward_shared` being opaque custom ops is a
# load-bearing assumption for the MoE-LoRA dual-stream path.
direct_register_custom_op(
    op_name="moe_forward",
    op_func=_moe_forward,
    mutates_args=["hidden_states"],
    fake_impl=_moe_forward_fake,
    tags=(torch.Tag.needs_exact_strides,),
)


direct_register_custom_op(
    op_name="moe_forward_shared",
    op_func=_moe_forward_shared,
    fake_impl=_moe_forward_shared_fake,
    tags=(torch.Tag.needs_exact_strides,),
)


def _unpack(
    result: torch.Tensor
    | UnfinalizedMoEOutput
    | tuple[torch.Tensor, torch.Tensor | UnfinalizedMoEOutput],
) -> tuple[torch.Tensor | None, torch.Tensor | UnfinalizedMoEOutput]:
    if isinstance(result, tuple):
        return result
    else:
        return (None, result)


class _DeferredRoutedTailEvent:
    """Completes ``result[ready_rows:]`` after an in-flight ``C(last)`` combine.

    When ``VLLM_KIMI_K3_ATTN_RES_FUSE_MOE_ADD=1`` defers the BF16 addition of
    ``shared_output`` (``PendingChunkCombine.delta2``) into the next AttnRes
    kernel, a fused consumer calls ``claim_delta2()`` before ``wait()``. Any
    non-fused consumer calling ``wait()`` directly automatically runs
    ``materialize_delta2()`` so ``result`` holds the exact ``shared + routed``
    sum without silent corruption.
    """

    __slots__ = (
        "_pending",
        "_finish_tail",
        "_materialize_delta2",
        "_comm_done",
        "_tail_done",
        "_delta2_claimed",
    )

    def __init__(
        self,
        pending: PendingChunkCombine,
        finish_tail: Callable[[], None],
        materialize_delta2: Callable[[], None] | None = None,
    ) -> None:
        self._pending: PendingChunkCombine | None = pending
        self._finish_tail: Callable[[], None] | None = finish_tail
        self._materialize_delta2: Callable[[], None] | None = materialize_delta2
        self._comm_done = False
        self._tail_done = False
        self._delta2_claimed = False

    def claim_delta2(self) -> bool:
        """Claim ownership of deferred ``delta2`` addition for fused
        consumption by downstream AttnRes (must be called before ``wait()``)."""
        if (
            self._tail_done
            or self._delta2_claimed
            or self._materialize_delta2 is None
        ):
            return False
        self._delta2_claimed = True
        self._materialize_delta2 = None
        return True

    def _wait_comm(self) -> None:
        if self._comm_done:
            return
        pending = self._pending
        if pending is not None:
            wait_pending_chunk_combine(pending)
        self._comm_done = True
        self._pending = None

    def wait(self) -> None:
        if self._tail_done:
            return
        self._wait_comm()
        self._tail_done = True
        finish_tail = self._finish_tail
        self._finish_tail = None
        if finish_tail is not None:
            finish_tail()
        materialize = self._materialize_delta2
        self._materialize_delta2 = None
        if materialize is not None and not self._delta2_claimed:
            materialize()

    def abort_wait(self) -> None:
        """Exception-path cleanup: order stream after the underlying RDMA
        ``C(last)`` event without launching tail GEMMs that could mask OOM."""
        self._tail_done = True
        self._finish_tail = None
        self._materialize_delta2 = None
        self._wait_comm()


class MoERunner(MoERunnerInterface):
    """Standard MoE runner implementation for executing Mixture of Experts layers.

    This is the primary concrete implementation of MoE execution logic, providing
    comprehensive support for standard MoE operations. It handles:
    - Expert routing and token dispatching using various routing strategies
    - Shared experts computation with optional parallel execution using CUDA streams
    - Tensor model parallel and expert parallel operations
    - Multiple quantization methods and optimized kernel selection
    - Both monolithic and decomposed expert execution paths
    - Integration with various parallel execution modes (TP, EP, DP)

    The runner orchestrates the complete MoE forward pass including routing tokens
    to experts, executing expert computations in parallel, and combining results.
    It supports advanced features like overlapped execution of shared experts,
    optimized kernels for different parallel configurations, and seamless
    integration with vLLM's distributed execution framework.

    Eventually, this class may be split into more specialized implementations
    for different configurations (e.g., with/without shared experts, gates, etc.).
    """

    def __init__(
        self,
        layer_name: str,
        moe_config: FusedMoEConfig,
        router: FusedMoERouter,
        routed_experts: RoutedExperts,
        enable_dbo: bool = False,
        gate: torch.nn.Module | None = None,
        shared_experts: torch.nn.Module | None = None,
        shared_expert_gate: torch.nn.Module | None = None,
        routed_input_transform: torch.nn.Module | None = None,
        routed_output_transform: torch.nn.Module | None = None,
        routed_scaling_factor: float = 1.0,
        routed_scale_mode: RoutedScaleMode = RoutedScaleMode.ROUTER,
    ):
        super().__init__()
        self.moe_config = moe_config
        self.router = router
        self.routed_input_transform = routed_input_transform
        self.routed_output_transform = routed_output_transform
        self.routed_scaling_factor = routed_scaling_factor
        self.routed_scale_mode = routed_scale_mode
        self.gate = gate
        self.shared_expert_gate = shared_expert_gate
        self.routed_experts = routed_experts
        self.enable_dbo = enable_dbo
        # A model's fused replacement of the router's top-k for the modular
        # experts: `(runner, hidden_states, router_logits, input_ids)` ->
        # `(topk_weights, topk_ids)`, or None where it does not apply.
        self.routing_front: RoutingFront | None = None
        # Opt-in flag set by models whose immediately following mHC boundary
        # consumes chunked rows incrementally and waits on the deferred final
        # RDMA chunk combine before touching trailing rows.
        self._defer_last_combine_to_next_mhc: bool = False
        self._defer_wave_add_to_next_mhc: bool = False
        # Opt-in mode for models with separate shared_experts / latent
        # routed_output_transform (e.g. Kimi-K3.1 SP) that split post-combine
        # work across ready_rows to overlap C(last) without touching
        # DeepSeek-V4.1's expert_pipeline / AGRS / mHC defer flags:
        # 0 = off, 1 = Phase 1 only (join in MoERunner), 2 = Phase 1 + Phase 2.
        self._defer_chunk_combine_separate_shared_mode: int = 0
        self._defer_chunk_combine_fuse_moe_add: bool = False
        # Set by models on layers immediately preceding an Engram layer
        # (e.g. DeepSeek-V4.1 L0/L13) so expert pipeline can isolate C(last)
        # onto the hardware-disjoint comm GreenCtx stream.
        self._is_pre_engram_layer: bool = False

        # When both gates are present and FSE is enabled, fuse their
        # weight matrices into [num_experts + num_shared, hidden] so one
        # GEMM produces combined logits. The topk kernel can then
        # apply routing softmax and shared expert activation (sigmoid)
        # in a single launch.
        self._fse_fuse_gate = gate is not None and shared_expert_gate is not None
        self._combined_gate_weight: torch.Tensor | None = None

        self._shared_experts: SharedExperts | None = None
        if shared_experts is not None:
            can_overlap = lambda: self._quant_method.mk_can_overlap_shared_experts
            prefers_multi_stream = lambda: (
                self._quant_method.mk_prefers_multi_stream_shared_experts
            )
            supports_sp_sharded = lambda: (
                self._quant_method.mk_supports_sp_sharded_shared_overlap
            )
            self._shared_experts = SharedExperts(
                shared_experts,
                moe_config=moe_config,
                enable_dbo=enable_dbo,
                mk_can_overlap_shared_experts=can_overlap,
                mk_prefers_multi_stream_shared_experts=prefers_multi_stream,
                mk_supports_sp_sharded_shared_overlap=supports_sp_sharded,
            )

        # Needed for string -> MoERunner layer lookup in custom ops.
        self.layer_name = layer_name

        self._forward_entry = self._select_forward()
        self._single_output_forward_entry = self._select_forward(single_output=True)

        # For smuggling this layer into the fused moe custom op
        register_layer_for_moe_forward_op(get_current_vllm_config(), self)

    def load_weights(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> Iterable[str]:
        # routed_experts reports names relative to itself, but callers such as
        # AutoWeightsLoader qualify what this returns with the runner's prefix.
        for name in self.routed_experts.load_weights(weights):
            yield f"routed_experts.{name}"

    def _select_forward(self, *, single_output: bool | None = None) -> Callable:
        use_single = (
            self._shared_experts is None if single_output is None else single_output
        )
        if current_platform.is_tpu():
            # TODO: Once the OOM issue for the TPU backend is resolved, we
            # will switch to using the moe_forward custom op.
            return _moe_forward if use_single else _moe_forward_shared

        if (
            current_platform.is_cpu()
            or torch.device(self.moe_config.device).type == "cpu"
        ):
            # CPU never touches the workspace manager (Monolithic experts
            # skip it entirely; Modular experts' _allocate_buffers bypasses
            # it too, see modular_kernel.py) -- the ContextVar-based lane
            # lookup was the only part of this call graph Dynamo can't
            # trace, so CPU can always call the fused-MoE op directly.
            return _moe_forward if use_single else _moe_forward_shared

        return (
            torch.ops.vllm.moe_forward
            if use_single
            else torch.ops.vllm.moe_forward_shared
        )

    @property
    def shared_experts(self) -> SharedExperts | None:
        return self._shared_experts

    # TODO(bnell): Temporary hack. Get rid of this.
    def _replace_quant_method(self, quant_method: FusedMoEMethodBase):
        self.routed_experts._replace_quant_method(quant_method)

    # TODO(bnell): Hack for elastic_ep. Get rid of this
    def _set_moe_config(self, new_moe_config: FusedMoEConfig):
        self.moe_config = new_moe_config
        self.routed_experts._set_moe_config(new_moe_config)
        if self._shared_experts is not None:
            self._shared_experts._set_moe_config(new_moe_config)

    def process_weights_after_loading(self) -> None:
        """Fuse router and shared expert gate weights.

        Cannot be done at __init__ because gate weights are loaded after
        module construction (via weight_loader). The loader runs this after
        every load or reload, refilling the fused tensor in place so captured
        CUDA graphs see updated gates.
        """
        if not self._fse_fuse_gate:
            return
        assert self.gate is not None and self.shared_expert_gate is not None
        refill_derived(
            self,
            "_combined_gate_weight",
            torch.cat([self.gate.weight, self.shared_expert_gate.weight], dim=0),
        )

    @property
    def _quant_method(self) -> FusedMoEMethodBase:
        return self.routed_experts.quant_method

    @property
    def routed_input_quant_key(self) -> QuantKey | None:
        """The key of a pre-quantized input `forward` takes for the routed
        experts (a `QuantizedActivation`), if any: its modular kernel's,
        without a routed input transform or dispatch. When the runner holds
        `self.gate`, callers pass the unquantized tensor as `router_logits`."""
        kernel = self._quant_method.moe_kernel
        if (
            kernel is None
            or self.routed_input_transform is not None
            or self.do_naive_dispatch_combine
            or self.moe_config.pcp_size > 1
        ):
            return None
        return kernel.input_quant_key()

    @property
    def _expected_routed_input_quant_key(self) -> QuantKey | None:
        """QuantKey accepted by `_forward_impl` for `hidden_states` after any
        `routed_input_transform` has already run."""
        return self.routed_input_quant_key

    def apply_routed_input_transform(
        self,
        hidden_states: torch.Tensor | QuantizedActivation,
    ) -> tuple[torch.Tensor | QuantizedActivation, SharedExpertsInput | None]:
        """Apply transform for routed experts (e.g., latent projection).

        This is called by MoERunner.forward_native. The original hidden_states
        is saved separately so shared experts get [S, hidden_size] while
        routed experts get the transformed [S, moe_latent_size].

        Returns (possibly transformed) hidden states and the input for shared
        experts (or None if there are no shared experts).
        """
        if self.routed_input_transform is not None:
            assert isinstance(hidden_states, torch.Tensor)
            result = self.routed_input_transform(hidden_states)
            # ReplicatedLinear returns (output, extra_bias) tuple.
            # We only need the output tensor; extra_bias is not used here.
            if isinstance(result, tuple):
                return result[0], hidden_states
            return result, hidden_states

        return (
            hidden_states,
            hidden_states if self._shared_experts is not None else None,
        )

    def apply_routed_output_transform(
        self,
        fused_output: torch.Tensor,
        residual: torch.Tensor | None = None,
        *,
        out: torch.Tensor | None = None,
        prefer_cublas_mxfp8: bool = False,
    ) -> torch.Tensor:
        """Apply transform to routed expert output (e.g., latent to full dim).

        Used by latent MoE models (e.g., NemotronH) where routed experts
        operate in a compressed latent space and need projection back to
        the full hidden dimension before combining with shared expert output.
        `residual` is passed only to transforms that set `accumulates_residual`.
        When `out` is provided (and `residual is None`), transforms declaring
        `supports_direct_out` write directly into `out` without an extra copy.
        When `prefer_cublas_mxfp8` is True (during deferred `C(last)` overlap),
        transforms declaring `supports_cublas_overlap_out` may route MXFP8
        GEMMs through non-persistent cuBLASLt.
        """
        if self.routed_output_transform is not None:
            cublas_kw: dict[str, Any] = (
                {"prefer_cublas_mxfp8": True}
                if (
                    prefer_cublas_mxfp8
                    and residual is None
                    and getattr(
                        self.routed_output_transform,
                        "supports_cublas_overlap_out",
                        False,
                    )
                )
                else {}
            )
            if (
                out is not None
                and residual is None
                and getattr(self.routed_output_transform, "supports_direct_out", False)
            ):
                r = self.routed_output_transform(fused_output, out=out, **cublas_kw)
            else:
                r = (
                    self.routed_output_transform(fused_output, **cublas_kw)
                    if residual is None
                    else self.routed_output_transform(fused_output, residual=residual)
                )
            fused_output = r[0] if isinstance(r, tuple) else r
            if out is not None and fused_output is not out:
                out.copy_(fused_output)
                return out
        elif out is not None:
            out.copy_(fused_output)
            return out
        return fused_output

    def _maybe_apply_routed_scale_to_output(
        self,
        shared_output: torch.Tensor | None,
        fused_output: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        """Apply routed_scaling_factor to the output.

        Scale the fused expert output by routed_scaling_factor. With
        RoutedScaleMode.OUTPUT_FP16_GUARD, FP16 outputs with shared experts
        avoid overflow by dividing shared_output by the scale instead; the
        model's decoder layer must compensate with matching divisions.
        """
        if self.routed_scaling_factor != 1.0:
            if (
                self.routed_scale_mode is RoutedScaleMode.OUTPUT_FP16_GUARD
                and shared_output is not None
                and fused_output.dtype == torch.float16
            ):
                shared_output *= 1.0 / self.routed_scaling_factor
            else:
                fused_output *= self.routed_scaling_factor
        return shared_output, fused_output

    @property
    def _fused_output_is_reduced(self) -> bool:
        return (
            self._quant_method.moe_kernel is not None
            and self._quant_method.moe_kernel.output_is_reduced()
        )

    def _maybe_reduce_shared_expert_output(
        self,
        shared_output: torch.Tensor | None,
        fused_output_is_reduced: bool | None = None,
    ) -> torch.Tensor | None:
        """All-reduce shared expert output when the combine kernel already
        reduced fused output.

        * If the combine kernel does the reduction for fused_output, reduce
          shared_output separately. O.w, reduce fused_output+shared_output later.
        * If we have SP (TP=N, DP=M, EP), there is a separate AG step handled
          in the model.
        """
        if fused_output_is_reduced is None:
            fused_output_is_reduced = self._fused_output_is_reduced

        if (
            shared_output is not None
            and not self.moe_config.is_sequence_parallel
            and fused_output_is_reduced
        ):
            shared_output = tensor_model_parallel_all_reduce(shared_output)
        return shared_output

    def _maybe_reduce_routed_output_before_transform(
        self,
        fused_output: torch.Tensor,
        fused_output_is_reduced: bool,
    ) -> tuple[torch.Tensor, bool]:
        """All-reduce latent routed output before its output transform.

        Latent MoE output transforms may contain non-linear ops, e.g. RMSNorm.
        TP partial routed outputs must be summed in latent space before such
        transforms are applied.

        A transform that commutes with the TP sum is exempt: if
        `sum_r T(x_r) == T(sum_r x_r)`, applying the transform to the local
        partial output and letting the existing late all-reduce sum the
        combined result is equivalent, and costs one collective instead of two.
        Such a transform opts out by setting `reduce_commutative = True`.
        The default is False, so transforms that do not declare themselves
        keep being reduced early.
        """
        if (
            self.routed_output_transform is not None
            and not getattr(self.routed_output_transform, "reduce_commutative", False)
            and not self.moe_config.is_sequence_parallel
            and (self.moe_config.tp_size > 1 or self.moe_config.ep_size > 1)
            and not fused_output_is_reduced
        ):
            fused_output = tensor_model_parallel_all_reduce(fused_output)
            fused_output_is_reduced = True
        return fused_output, fused_output_is_reduced

    def _maybe_reduce_final_output(
        self,
        states: torch.Tensor,
        trunc_size: int | None,
        output_is_reduced: bool | None = None,
    ) -> torch.Tensor:
        """All-reduce the combined output if needed.

        This is the "late" all-reduce path. When neither fused nor shared
        output was individually reduced, the combined sum is all-reduced
        here. Skipped when sequence-parallel is active (SP handles its
        own reduction) or when the early path already reduced both outputs.
        """
        # skip_final_all_reduce must not coexist with a pre-reduced fused
        # output. This should be enforced by MoE config initialization.
        if self.moe_config.skip_final_all_reduce:
            assert not self._fused_output_is_reduced, (
                "skip_final_all_reduce requires an un-reduced fused output"
            )

        # We don't need to reduce the final output if:
        # - We are not running with TP or DP
        # - The MK already reduced the fused output itself.
        if output_is_reduced is None:
            output_is_reduced = self._fused_output_is_reduced

        if (
            not self.moe_config.is_sequence_parallel
            and not self.moe_config.skip_final_all_reduce
            and (self.moe_config.tp_size > 1 or self.moe_config.ep_size > 1)
            and not output_is_reduced
        ):
            states = tensor_model_parallel_all_reduce(states)

        return states[..., :trunc_size] if trunc_size is not None else states

    def _encode_layer_name(self) -> str | LayerName:
        if _USE_LAYERNAME:
            return LayerName(self.layer_name)
        # Can be unavailable or None in unittests
        if (
            is_forward_context_available()
            and get_forward_context().all_moe_layers is not None
        ):
            return "from_forward_context"
        return self.layer_name

    def _maybe_pad_hidden_states(
        self,
        shared_experts_input: SharedExpertsInput | None,
        hidden_states: torch.Tensor | QuantizedActivation,
    ) -> tuple[torch.Tensor | QuantizedActivation, int | None, int | None]:
        """Pad hidden_states to moe_config.hidden_dim and compute the
        original dimension for later truncation.

        For latent MoE, the routed hidden_states may be smaller than
        hidden_dim. Padding ensures uniform tensor sizes through the
        fused MoE kernel. The returned trunc_size is used by
        _maybe_reduce_final_output to strip the padding from the result.
        """
        if isinstance(hidden_states, QuantizedActivation):
            # Pre-quantized rows come at the experts' width.
            assert hidden_states.orig_shape[-1] == self.moe_config.hidden_dim
            return hidden_states, None, None
        shared_experts_hidden_dim = (
            shared_experts_input.orig_shape[-1]
            if isinstance(shared_experts_input, QuantizedActivation)
            else shared_experts_input.shape[-1]
            if shared_experts_input is not None
            else 0
        )
        transformed_hidden_dim: int | None = hidden_states.shape[-1]
        if (
            not self._quant_method.skip_forward_padding
            and self.moe_config.hidden_dim != transformed_hidden_dim
        ):
            assert transformed_hidden_dim is not None
            hidden_states = F.pad(
                hidden_states,
                (0, self.moe_config.hidden_dim - transformed_hidden_dim),
                mode="constant",
                value=0.0,
            )

        # Truncation sizes for stripping kernel padding from the output.
        # None means no truncation needed (no padding was applied).
        #
        # Two truncation points exist in forward():
        #   pre_xform:  applied to fused_output BEFORE routed_output_transform
        #   post_xform: applied to the final result AFTER all-reduce
        #
        # MoE with routed output transform or shared experts:
        #   - pre_xform applies if the transform needs unpadded routed output
        #     or shared+routed add needs matching hidden dims. For Nemotron-3
        #     Nano, TRTLLM NVFP4 pads routed MoE hidden dim 2688->2816, while
        #     shared output stays 2688.
        #   - post_xform uses shared_experts_hidden_dim when transform and shared
        #     experts make the final output full hidden dim.
        #
        # Standard MoE / MoE without transforms (GPT-OSS, Mixtral):
        #   - pre_xform is None (no early truncation)
        #   - post_xform strips padding after all-reduce (or None if unpadded)
        if transformed_hidden_dim == hidden_states.shape[-1]:
            transformed_hidden_dim = None

        pre_xform_trunc_size = None
        if self.routed_output_transform is not None or shared_experts_hidden_dim > 0:
            pre_xform_trunc_size = transformed_hidden_dim
        post_xform_trunc_size = transformed_hidden_dim
        if self.routed_output_transform is not None and shared_experts_hidden_dim > 0:
            post_xform_trunc_size = shared_experts_hidden_dim

        return hidden_states, pre_xform_trunc_size, post_xform_trunc_size

    def _maybe_apply_shared_experts(
        self,
        shared_experts_input: SharedExpertsInput | None,
        order: SharedExpertsOrder,
    ):
        if self._shared_experts is not None:
            assert shared_experts_input is not None
            self._shared_experts(shared_experts_input, order)

    def supports_accumulate_into_shared_output(self) -> bool:
        """Whether routed experts can accumulate directly into `shared_output`
        in place, skipping `output.zero_()` and the separate `shared + routed`
        addition."""
        return (
            self._shared_experts is not None
            and not self.routed_experts.quant_method.is_monolithic
            and self._quant_method.supports_accumulate_into_output()
            and self.routed_scaling_factor == 1.0
            and self.routed_output_transform is None
            and not self._fused_output_is_reduced
            and not self.do_naive_dispatch_combine
            and self.moe_config.pcp_size == 1
            and not self.moe_config.is_lora_enabled
        )

    def _can_defer_chunk_combine_separate_shared(
        self,
        *,
        accumulated_shared: bool,
    ) -> bool:
        """Whether chunk-pipeline ``C(last)`` may be deferred when
        ``routed_output_transform`` and/or separate ``shared_experts`` run in
        ``MoERunner.forward`` (e.g. Kimi-K3.1 SP latent MoE)."""
        return (
            self._defer_chunk_combine_separate_shared_mode > 0
            and not accumulated_shared
            and not self.do_naive_dispatch_combine
            and self.moe_config.pcp_size == 1
            and not self.moe_config.is_lora_enabled
            and not isinstance(self.router, ZeroExpertRouter)
            and (
                self.moe_config.is_sequence_parallel
                or (self.moe_config.tp_size == 1 and self._fused_output_is_reduced)
            )
            and not in_piecewise_cudagraph()
            and not in_cudagraph_capture_or_warmup()
            and not torch.compiler.is_compiling()
        )

    def _try_apply_deferred_post_combine(
        self,
        fused_output: torch.Tensor,
        shared_output: torch.Tensor | None,
        *,
        og_hidden_dim_pre_xform: int | None,
        og_hidden_dim_post_xform: int | None,
        fused_output_is_reduced: bool,
    ) -> torch.Tensor | None:
        """Split post-combine scaling/transform/shared-add across ``ready_rows``
        so rows ``[:ready_rows]`` overlap ``C(last)``. Mode 1 waits ``C(last)``
        and finishes ``[ready_rows:]`` inside ``MoERunner``; mode 2 defers
        ``[ready_rows:]`` to the next consumer (e.g. next-layer ``attn_res``)."""
        mode = self._defer_chunk_combine_separate_shared_mode
        if mode <= 0 or not has_pending_chunk_combine():
            return None
        need_early_reduce = (
            self.routed_output_transform is not None
            and not getattr(self.routed_output_transform, "reduce_commutative", False)
            and not self.moe_config.is_sequence_parallel
            and (self.moe_config.tp_size > 1 or self.moe_config.ep_size > 1)
            and not fused_output_is_reduced
        )
        need_final_reduce = (
            not self.moe_config.is_sequence_parallel
            and not self.moe_config.skip_final_all_reduce
            and (self.moe_config.tp_size > 1 or self.moe_config.ep_size > 1)
            and not fused_output_is_reduced
        )
        # `_maybe_pad_hidden_states` sets `og_hidden_dim_post_xform` to
        # `shared_experts_hidden_dim` whenever a routed transform + shared
        # expert coexist, even with zero padding. Only flush when actual
        # post-transform truncation is needed.
        post_truncation_required = og_hidden_dim_post_xform is not None and (
            shared_output is None or og_hidden_dim_post_xform != shared_output.shape[-1]
        )
        if (
            og_hidden_dim_pre_xform is not None
            or post_truncation_required
            or isinstance(self.router, ZeroExpertRouter)
            or need_early_reduce
            or need_final_reduce
        ):
            flush_pending_chunk_combine()
            return None

        has_post_combine_work = (
            self.routed_output_transform is not None
            or shared_output is not None
            or self.routed_scaling_factor != 1.0
        )
        if not has_post_combine_work:
            return None

        pending = pop_pending_chunk_combine(fused_output)
        if pending is None:
            return None

        # Avoid splitting tiny <256-row tails (both GEMM occupancy & Triton
        # `attn_res` reduction regime stay consistent at >=256 rows).
        min_split_rows = 256
        try:
            num_tokens = fused_output.shape[0]
            ready_rows = pending.ready_rows
            if (
                fused_output.ndim != 2
                or not fused_output.is_contiguous()
                or not (min_split_rows <= ready_rows <= num_tokens - min_split_rows)
                or (
                    shared_output is not None
                    and (
                        shared_output.ndim != 2 or shared_output.shape[0] != num_tokens
                    )
                )
                or in_piecewise_cudagraph()
                or in_cudagraph_capture_or_warmup()
                or torch.compiler.is_compiling()
            ):
                wait_pending_chunk_combine(pending)
                return None

            shared_output = self._maybe_reduce_shared_expert_output(
                shared_output, fused_output_is_reduced
            )
            accumulates_residual = bool(
                shared_output is not None
                and getattr(self.routed_output_transform, "accumulates_residual", False)
            )
            fuse_moe_add = bool(
                getattr(self, "_defer_chunk_combine_fuse_moe_add", False)
                and mode >= 2
                and shared_output is not None
                and not accumulates_residual
                and shared_output.dtype == torch.bfloat16
                and fused_output.dtype == torch.bfloat16
                and shared_output.is_contiguous()
            )

            use_cublas_overlap_head = bool(
                getattr(
                    self.routed_output_transform,
                    "supports_cublas_overlap_out",
                    False,
                )
            )

            def _apply_slice(
                start: int,
                end: int,
                out_slice: torch.Tensor | None,
                *,
                prefer_cublas: bool = False,
            ) -> torch.Tensor:
                fused_slice = fused_output[start:end]
                shared_slice = (
                    None if shared_output is None else shared_output[start:end]
                )
                shared_slice, fused_slice = self._maybe_apply_routed_scale_to_output(
                    shared_slice, fused_slice
                )
                if accumulates_residual:
                    assert shared_slice is not None
                    if out_slice is not None:
                        out_slice.copy_(shared_slice)
                        return self.apply_routed_output_transform(
                            fused_slice, residual=out_slice
                        )
                    return self.apply_routed_output_transform(
                        fused_slice, residual=shared_slice.clone()
                    )
                if fuse_moe_add:
                    assert out_slice is not None
                    if getattr(
                        self.routed_output_transform, "supports_direct_out", False
                    ):
                        if prefer_cublas:
                            return self.apply_routed_output_transform(
                                fused_slice,
                                out=out_slice,
                                prefer_cublas_mxfp8=True,
                            )
                        return self.apply_routed_output_transform(
                            fused_slice, out=out_slice
                        )
                    transformed = (
                        self.apply_routed_output_transform(
                            fused_slice, prefer_cublas_mxfp8=True
                        )
                        if prefer_cublas
                        else self.apply_routed_output_transform(fused_slice)
                    )
                    if transformed is not out_slice:
                        out_slice.copy_(transformed)
                    return out_slice
                transformed = (
                    self.apply_routed_output_transform(
                        fused_slice, prefer_cublas_mxfp8=True
                    )
                    if prefer_cublas
                    else self.apply_routed_output_transform(fused_slice)
                )
                if shared_slice is None:
                    if out_slice is not None:
                        out_slice.copy_(transformed)
                        return out_slice
                    return transformed
                if out_slice is not None:
                    return torch.add(shared_slice, transformed, out=out_slice)
                return shared_slice + transformed

            if shared_output is not None:
                out = torch.empty_like(shared_output)
                _apply_slice(
                    0,
                    ready_rows,
                    out[:ready_rows],
                    prefer_cublas=use_cublas_overlap_head,
                )
            else:
                head_out = _apply_slice(
                    0, ready_rows, None, prefer_cublas=use_cublas_overlap_head
                )
                out = head_out.new_empty((num_tokens, head_out.shape[1]))
                out[:ready_rows].copy_(head_out)

            if mode == 1:
                wait_pending_chunk_combine(pending)
                _apply_slice(ready_rows, num_tokens, out[ready_rows:])
                return out

            if fuse_moe_add:
                assert shared_output is not None
                tail_event = _DeferredRoutedTailEvent(
                    pending,
                    lambda: _apply_slice(ready_rows, num_tokens, out[ready_rows:]),
                    materialize_delta2=lambda: torch.add(shared_output, out, out=out),
                )
                register_pending_chunk_combine(
                    PendingChunkCombine(
                        tensor_data_ptr=out.data_ptr(),
                        ready_rows=ready_rows,
                        done_event=tail_event,
                        keepalive=(out, fused_output, shared_output, pending),
                        delta2=shared_output,
                    )
                )
            else:
                tail_event = _DeferredRoutedTailEvent(
                    pending,
                    lambda: _apply_slice(ready_rows, num_tokens, out[ready_rows:]),
                )
                register_pending_chunk_combine(
                    PendingChunkCombine(
                        tensor_data_ptr=out.data_ptr(),
                        ready_rows=ready_rows,
                        done_event=tail_event,
                        keepalive=(out, fused_output, shared_output, pending),
                    )
                )
            return out
        except BaseException:
            wait_pending_chunk_combine(pending)
            raise

    def _supports_chunk_pipeline_accumulate_shared_output(self) -> bool:
        """Whether the cross-chunk RDMA pipeline can accumulate routed outputs
        directly into `shared_output` inside `combine(..., accumulate=True)`."""
        moe_kernel = self._quant_method.moe_kernel
        if (
            self._shared_experts is None
            or self.routed_experts.quant_method.is_monolithic
            or moe_kernel is None
            or not isinstance(moe_kernel.impl, mk.FusedMoEKernelModularImpl)
            or self.moe_config.tp_size != 1
            or self.moe_config.is_sequence_parallel
            or self.routed_scaling_factor != 1.0
            or self.routed_output_transform is not None
            or self.do_naive_dispatch_combine
            or self.moe_config.pcp_size != 1
            or self.moe_config.is_lora_enabled
            or isinstance(self.router, ZeroExpertRouter)
        ):
            return False
        pf = moe_kernel.impl.prepare_finalize
        return (
            pf.supports_chunk_pipeline()
            and pf.supports_chunk_pipeline_combine_accumulate()
        )

    def _supports_expert_pipeline_accumulate_shared_output(self) -> bool:
        """Whether the 2-wave expert RDMA pipeline can accumulate routed outputs
        directly into `shared_output` inside `combine(..., accumulate=True)`."""
        if not envs.VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_ACCUMULATE_SHARED:
            return False
        moe_kernel = self._quant_method.moe_kernel
        if (
            self._shared_experts is None
            or self.routed_experts.quant_method.is_monolithic
            or moe_kernel is None
            or not isinstance(moe_kernel.impl, mk.FusedMoEKernelModularImpl)
            or self.moe_config.tp_size != 1
            or self.moe_config.is_sequence_parallel
            or self.routed_scaling_factor != 1.0
            or self.routed_output_transform is not None
            or self.do_naive_dispatch_combine
            or self.moe_config.pcp_size != 1
            or self.moe_config.is_lora_enabled
            or isinstance(self.router, ZeroExpertRouter)
        ):
            return False
        pf = moe_kernel.impl.prepare_finalize
        return (
            pf.supports_expert_pipeline()
            and pf.supports_expert_pipeline_combine_accumulate()
        )

    def _supports_agrs_pipeline_combine_shared(self) -> bool:
        """Whether the AG/RS async pipeline can merge ``shared_experts`` output
        in place after ``RS`` (unlocking deferred ``RS(last)`` overlap)."""
        moe_kernel = self._quant_method.moe_kernel
        if (
            self._shared_experts is None
            or self.routed_experts.quant_method.is_monolithic
            or moe_kernel is None
            or not isinstance(moe_kernel.impl, mk.FusedMoEKernelModularImpl)
            or self.moe_config.tp_size != 1
            or self.moe_config.is_sequence_parallel
            or self.routed_scaling_factor != 1.0
            or self.routed_output_transform is not None
            or self.do_naive_dispatch_combine
            or self.moe_config.pcp_size != 1
            or self.moe_config.is_lora_enabled
            or isinstance(self.router, ZeroExpertRouter)
        ):
            return False
        return moe_kernel.impl.prepare_finalize.supports_agrs_pipeline()

    def supports_padded_output_rows(self) -> bool:
        """Whether `forward(..., output_row_multiple=...)` can emit a
        zero-padded `[round_up(m, row_multiple), H]` buffer in place."""
        moe_kernel = self._quant_method.moe_kernel
        return (
            not self.routed_experts.quant_method.is_monolithic
            and moe_kernel is not None
            and isinstance(moe_kernel.impl, mk.FusedMoEKernelModularImpl)
            and moe_kernel.prepare_finalize.supports_accumulate_into_output()
            and self._quant_method.supports_accumulate_into_output()
            and self.routed_scaling_factor == 1.0
            and self.routed_output_transform is None
            and not self._fused_output_is_reduced
            and not self.do_naive_dispatch_combine
            and self.moe_config.pcp_size == 1
            and not self.moe_config.is_lora_enabled
            and not isinstance(self.router, ZeroExpertRouter)
            and (
                self._shared_experts is None
                or self.supports_accumulate_into_shared_output()
            )
        )

    def _apply_quant_method(
        self,
        hidden_states: torch.Tensor | QuantizedActivation,
        router_logits: torch.Tensor,
        shared_experts_input: SharedExpertsInput | None,
        input_ids: torch.Tensor | None = None,
        shared_experts_overlapping: bool = False,
        hidden_states_scale: torch.Tensor | None = None,
        combine_shared_output: bool = False,
        output_row_multiple: int = 1,
    ) -> tuple[torch.Tensor | None, torch.Tensor | UnfinalizedMoEOutput]:
        """Run expert routing and the fused MoE kernel via the quant method.

        Orchestrates shared expert execution (before/after), expert selection
        via the router, and the actual fused MoE computation. Returns
        (shared_expert_output, fused_expert_output).

        `shared_experts_overlapping` should be True only if using multi-stream
        overlap. Then the shared expert was already launched in a separate
        stream, so the results only have to be awaited here.

        `hidden_states_scale` is set when `hidden_states` were quantized before
        the PCP all-gather. A caller's pre-quantized input arrives as a
        `QuantizedActivation` (`routed_input_quant_key`) for the modular kernel.
        """
        self._maybe_apply_shared_experts(
            shared_experts_input, SharedExpertsOrder.NO_OVERLAP
        )

        # The routers read the rows' count and device; only the modular
        # kernels take a caller's quantized rows.
        rows = (
            hidden_states.data
            if isinstance(hidden_states, QuantizedActivation)
            else hidden_states
        )
        quantized = rows is not hidden_states
        accumulated_shared = False
        if (
            self.routed_experts.quant_method.is_monolithic
            and self.moe_config.dp_size > 1
            and self.routed_experts.supports_precomputed_routing
            # The simulator feeds the kernel random logits to route itself.
            and not isinstance(self.router, RoutingSimulatorRouter)
            and (is_padding := get_moe_padding_mask(rows.shape[0])) is not None
        ):
            assert not quantized
            # The kernel's own routing would send padding rows to experts; use
            # vLLM's top-k, which marks them -1.
            topk_weights, topk_ids = self.router.select_experts(
                hidden_states=rows,
                router_logits=router_logits,
                topk_indices_dtype=torch.int32,
                input_ids=input_ids,
            )
            if not self.router.masks_padding:
                topk_ids = topk_ids.masked_fill(is_padding.unsqueeze(1), -1)
            fused_out = self.routed_experts.forward_monolithic_routed(
                rows, topk_weights, topk_ids
            )
        elif self.routed_experts.quant_method.is_monolithic:
            assert not quantized
            # Monolithic kernels: pass router_logits to routed_experts
            router_logits = self.router.prepare_monolithic_logits(router_logits)
            fused_out = self.routed_experts.forward_monolithic(
                x=rows,
                router_logits=router_logits,
                input_ids=input_ids,
                x_scale=hidden_states_scale,
            )
        else:
            assert hidden_states_scale is None
            # Modular kernels: select experts first, then call routed_experts
            moe_kernel = self._quant_method.moe_kernel
            prepare_finalize = (
                moe_kernel.prepare_finalize if moe_kernel is not None else None
            )
            eplb_state = self.router.eplb_state
            routed = (
                self.routing_front(self, rows, router_logits, input_ids)
                if self.routing_front is not None
                else None
            )
            fuse_eplb = (
                routed is None
                and eplb_state is not None
                and isinstance(self.router, BaseRouter)
                and self.router._routing_replay_out is None
                and getattr(self.routed_experts, "expert_substitution", None) is None
                and prepare_finalize is not None
                and prepare_finalize.supports_fused_eplb()
            )
            wave_pf: Any = None
            waves_buf = None
            if routed is None:
                # VLLM_DSV4_FUSED_TOPK_EPLB_SPLIT: fuse dsv4_topk + EPLB + N-wave split
                from vllm.model_executor.layers.fused_moe.router.base_router import (
                    get_moe_padding_mask,
                )
                from vllm.model_executor.layers.fused_moe.router.dsv4_topk import (
                    can_use_dsv4_topk,
                    fused_topk_eplb_split_enabled,
                    dsv4_topk_eplb_split,
                )
                from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import (  # noqa: E501
                    FusedTopKBiasRouter,
                )

                out_idx_dtype = (
                    torch.int32
                    if self._quant_method.topk_indices_dtype is None
                    else self._quant_method.topk_indices_dtype
                )
                if (
                    fused_topk_eplb_split_enabled()
                    and not fuse_eplb
                    and isinstance(self.router, FusedTopKBiasRouter)
                    and self.router.capture_fn is None
                    and self.router._routing_replay_out is None
                    and getattr(self.routed_experts, "expert_substitution", None)
                    is None
                    and self.router.scoring_func == "sqrtsoftplus"
                    and getattr(self.router, "hash_indices_table", None) is None
                    and can_use_dsv4_topk(
                        router_logits,
                        self.router.e_score_correction_bias,
                        self.router.top_k,
                        self.router.renormalize,
                        out_idx_dtype,
                    )
                ):
                    self.router._validate_eplb_state()
                    pf_waves = 0
                    pf_local_e = int(self.moe_config.num_local_experts)
                    pf_g2p = None
                    pf_buffers = getattr(prepare_finalize, "buffers", None)
                    pf_wave_counts = getattr(
                        prepare_finalize, "_pipeline_wave_local_counts", None
                    )
                    if (
                        prepare_finalize is not None
                        and getattr(prepare_finalize, "expert_pipeline", False)
                        and not getattr(prepare_finalize, "chunk_pipeline", False)
                        and isinstance(pf_buffers, tuple)
                        and len(pf_buffers) >= 2
                        and pf_local_e % len(pf_buffers) == 0
                        and int(self.moe_config.num_experts) % len(pf_buffers) == 0
                        and (pf_wave_counts is None or len(set(pf_wave_counts)) == 1)
                    ):
                        pf_waves = len(pf_buffers)
                        pf_g2p = getattr(prepare_finalize, "global_to_physical", None)
                        wave_pf = prepare_finalize
                    if eplb_state is not None or pf_waves >= 2:
                        from vllm.v1.worker.ubatching import dbo_current_ubatch_id

                        assert self.router.e_score_correction_bias is not None
                        tw, ti, waves_buf = dsv4_topk_eplb_split(
                            router_logits,
                            self.router.e_score_correction_bias,
                            out_idx_dtype,
                            self.router.routed_scaling_factor,
                            is_padding=get_moe_padding_mask(router_logits.shape[0]),
                            input_ids=input_ids,
                            bias_vl=getattr(self.router, "bias_vl", None),
                            image_sentinel_lo=getattr(
                                self.router, "image_sentinel_lo", 0
                            ),
                            logical_to_physical_map=(
                                eplb_state.logical_to_physical_map
                                if eplb_state is not None
                                else None
                            ),
                            logical_replica_count=(
                                eplb_state.logical_replica_count
                                if eplb_state is not None
                                else None
                            ),
                            local_logical_to_physical_map=(
                                eplb_state.local_logical_to_physical_map
                                if eplb_state is not None
                                else None
                            ),
                            local_replica_count=(
                                eplb_state.local_replica_count
                                if eplb_state is not None
                                else None
                            ),
                            local_spillover_pct=(
                                eplb_state.local_spillover_pct
                                if eplb_state is not None
                                else 0
                            ),
                            ep_rank=(
                                eplb_state.ep_rank if eplb_state is not None else 0
                            ),
                            replica_routing_mode=(
                                eplb_state.replica_routing_mode
                                if eplb_state is not None
                                else 0
                            ),
                            replica_rr_cursor=(
                                eplb_state.replica_rr_cursor
                                if eplb_state is not None
                                else None
                            ),
                            expert_load_view=(
                                eplb_state.expert_load_view
                                if eplb_state is not None
                                else None
                            ),
                            record_enabled=(
                                eplb_state.should_record_tensor
                                if eplb_state is not None
                                else None
                            ),
                            num_unpadded_tokens=(
                                eplb_state.num_unpadded_tokens_tensors[
                                    dbo_current_ubatch_id()
                                ]
                                if eplb_state is not None
                                and eplb_state.num_unpadded_tokens_tensors is not None
                                else None
                            ),
                            num_waves=pf_waves,
                            num_local_experts=pf_local_e,
                            global_to_physical=pf_g2p,
                        )
                        routed = (tw, ti)
            if routed is None:
                if fuse_eplb:
                    routed = self.router.select_experts(
                        hidden_states=rows,
                        router_logits=router_logits,
                        topk_indices_dtype=self._quant_method.topk_indices_dtype,
                        input_ids=input_ids,
                        skip_eplb=True,
                    )
                else:
                    routed = self.router.select_experts(
                        hidden_states=rows,
                        router_logits=router_logits,
                        topk_indices_dtype=self._quant_method.topk_indices_dtype,
                        input_ids=input_ids,
                    )
            topk_weights, topk_ids = routed

            in_dtype = (
                hidden_states.orig_dtype
                if isinstance(hidden_states, QuantizedActivation)
                else hidden_states.dtype
            )
            in_hidden_dim = (
                hidden_states.orig_shape[-1]
                if isinstance(hidden_states, QuantizedActivation)
                else rows.shape[-1]
            )
            m = rows.shape[0]
            padded_m = (
                round_up(m, output_row_multiple) if output_row_multiple > 1 else m
            )

            output_container: torch.Tensor | None = None
            routed_output_buf: torch.Tensor | None = None
            accumulate_output = False
            modular_impl = (
                moe_kernel.impl
                if moe_kernel is not None
                and isinstance(moe_kernel.impl, mk.FusedMoEKernelModularImpl)
                else None
            )

            if (
                combine_shared_output
                and not shared_experts_overlapping
                and self._shared_experts is not None
                and modular_impl is not None
                and self.supports_accumulate_into_shared_output()
            ):
                ready_shared = self._shared_experts.pop_ready_output()
                if ready_shared is not None:
                    out_hidden_dim = modular_impl.fused_experts.output_hidden_dim(
                        in_hidden_dim
                    )
                    valid_rows = ready_shared.ndim == 2 and (
                        ready_shared.shape[0] == m
                        or (
                            padded_m > m
                            and ready_shared.shape[0] == padded_m
                            and self.supports_padded_output_rows()
                        )
                    )
                    if (
                        valid_rows
                        and ready_shared.shape[1] == out_hidden_dim
                        and ready_shared.dtype == in_dtype
                        and ready_shared.device == rows.device
                        and ready_shared.is_contiguous()
                    ):
                        if ready_shared.shape[0] > m:
                            # Zero only the trailing TP-alignment padding rows.
                            ready_shared[m:].zero_()
                            routed_output_buf = ready_shared[:m]
                        else:
                            routed_output_buf = ready_shared
                        output_container = ready_shared
                        accumulate_output = True
                        accumulated_shared = True
                    else:
                        self._shared_experts.restore_output(ready_shared)
            elif (
                self._shared_experts is None
                and padded_m > m
                and modular_impl is not None
                and self.supports_padded_output_rows()
            ):
                out_hidden_dim = modular_impl.fused_experts.output_hidden_dim(
                    in_hidden_dim
                )
                output_container = torch.empty(
                    (padded_m, out_hidden_dim),
                    dtype=in_dtype,
                    device=rows.device,
                )
                output_container[m:].zero_()
                routed_output_buf = output_container[:m]

            chunk_pipe_pf = (
                modular_impl.prepare_finalize
                if modular_impl is not None
                and combine_shared_output
                and not accumulated_shared
                and self._supports_chunk_pipeline_accumulate_shared_output()
                else None
            )
            chunk_defer_pf = (
                modular_impl.prepare_finalize
                if modular_impl is not None
                and modular_impl.prepare_finalize.supports_chunk_pipeline()
                else None
            )
            expert_pipe_pf = (
                modular_impl.prepare_finalize
                if modular_impl is not None
                and combine_shared_output
                and not accumulated_shared
                and self._supports_expert_pipeline_accumulate_shared_output()
                else None
            )
            expert_defer_pf = (
                modular_impl.prepare_finalize
                if modular_impl is not None
                and modular_impl.prepare_finalize.supports_expert_pipeline()
                else None
            )
            agrs_pipe_pf = (
                modular_impl.prepare_finalize
                if modular_impl is not None
                and modular_impl.prepare_finalize.supports_agrs_pipeline()
                else None
            )
            if chunk_pipe_pf is not None:
                chunk_pipe_pf._chunk_pipeline_accumulate_shared_output = True
            if chunk_defer_pf is not None:
                if chunk_pipe_pf is not None:
                    chunk_defer_pf._chunk_pipeline_defer_last_combine = (
                        self._defer_last_combine_to_next_mhc
                    )
                elif self._can_defer_chunk_combine_separate_shared(
                    accumulated_shared=accumulated_shared
                ):
                    chunk_defer_pf._chunk_pipeline_defer_last_combine = True
                    chunk_defer_pf._chunk_pipeline_defer_separate_shared = True
            if expert_defer_pf is not None:
                expert_defer_pf._expert_pipeline_defer_last_combine = (
                    self._defer_last_combine_to_next_mhc
                )
                expert_defer_pf._expert_pipeline_defer_wave_add = (
                    self._defer_wave_add_to_next_mhc
                )
                expert_defer_pf._expert_pipeline_pre_engram_layer = (
                    self._is_pre_engram_layer
                )
            if expert_pipe_pf is not None:
                expert_pipe_pf._expert_pipeline_accumulate_shared_output = True
            if agrs_pipe_pf is not None:
                can_combine_shared = (
                    combine_shared_output
                    and not accumulated_shared
                    and self._supports_agrs_pipeline_combine_shared()
                )
                agrs_pipe_pf._agrs_pipeline_combine_shared = can_combine_shared
                agrs_pipe_pf._agrs_pipeline_defer_last_combine = (
                    self._defer_last_combine_to_next_mhc
                    and (can_combine_shared or self._shared_experts is None)
                    and not accumulated_shared
                    and self.moe_config.tp_size == 1
                    and not self.moe_config.is_sequence_parallel
                    and self.moe_config.pcp_size == 1
                    and self.routed_scaling_factor == 1.0
                    and self.routed_output_transform is None
                    and not self.do_naive_dispatch_combine
                    and not isinstance(self.router, ZeroExpertRouter)
                )
            if wave_pf is not None and waves_buf is not None:
                wave_pf._precomputed_wave_ids = (topk_ids, waves_buf)
            try:
                fused_out = self.routed_experts.forward_modular(
                    x=hidden_states,
                    topk_weights=topk_weights,
                    topk_ids=topk_ids,
                    shared_experts=None if accumulated_shared else self._shared_experts,
                    shared_experts_input=(
                        None if accumulated_shared else shared_experts_input
                    ),
                    eplb_state=eplb_state if fuse_eplb else None,
                    output=routed_output_buf,
                    accumulate_output=accumulate_output,
                )
            finally:
                if chunk_pipe_pf is not None:
                    chunk_pipe_pf._chunk_pipeline_accumulate_shared_output = False
                if chunk_defer_pf is not None:
                    chunk_defer_pf._chunk_pipeline_defer_last_combine = False
                    chunk_defer_pf._chunk_pipeline_defer_separate_shared = False
                if expert_defer_pf is not None:
                    expert_defer_pf._expert_pipeline_defer_last_combine = False
                    expert_defer_pf._expert_pipeline_defer_wave_add = False
                    expert_defer_pf._expert_pipeline_pre_engram_layer = False
                if expert_pipe_pf is not None:
                    expert_pipe_pf._expert_pipeline_accumulate_shared_output = False
                if agrs_pipe_pf is not None:
                    agrs_pipe_pf._agrs_pipeline_combine_shared = False
                    agrs_pipe_pf._agrs_pipeline_defer_last_combine = False
                if wave_pf is not None:
                    wave_pf._precomputed_wave_ids = None
            if output_container is not None:
                assert isinstance(fused_out, torch.Tensor)
                assert routed_output_buf is not None
                assert fused_out is routed_output_buf
                fused_out = output_container

        if shared_experts_overlapping:
            assert self._shared_experts is not None
            self._shared_experts.wait()

        if accumulated_shared:
            return None, fused_out

        if self._shared_experts is not None:
            if combine_shared_output:
                return self._shared_experts.pop_ready_output(), fused_out
            return self._shared_experts.output, fused_out

        return None, fused_out

    def _sequence_parallel_context(self):
        """Return a context manager for sequence-parallel token
        redistribution.

        When sequence parallelism is active, returns a context that handles
        local size tracking for proper token scatter/gather. Otherwise
        returns a no-op context.
        """
        ctx = get_forward_context()
        return (
            ctx.dp_metadata.sp_local_sizes(
                self.moe_config.sp_size,
                pcp_size=self.moe_config.pcp_size,
                use_ep=self.moe_config.use_ep,
            )
            if ctx.dp_metadata
            else nullcontext()
        )

    def _maybe_add_zero_expert_output(
        self,
        result: torch.Tensor,
    ) -> torch.Tensor:
        """Add the zero expert's contribution to the final result.

        When a ZeroExpertRouter is used, it computes a bias-like output
        from the "zero expert" that is added to the combined routed+shared
        expert output.
        """
        if isinstance(self.router, ZeroExpertRouter):
            zero_expert_output = self.router.zero_expert_output
            assert zero_expert_output is not None
            result = result + zero_expert_output
        return result

    def forward(
        self,
        hidden_states: torch.Tensor | QuantizedActivation,
        router_logits: torch.Tensor,
        input_ids: torch.Tensor | None = None,
        shared_experts_input: SharedExpertsInput | None = None,
        output_row_multiple: int = 1,
        *,
        return_unreduced_shared_and_routed: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
        """Invoke the fused moe layer.

        Input:
        - hidden_states, or the input quantized by the caller with the key of
          `routed_input_quant_key`
        - router_logits

        Output:
        - The new hidden_states.

        Calling sequence
        - forward
          - self._forward_entry (_moe_forward or _moe_forward_shared custom op)
            - _forward_impl

        Note: The existence of _moe_forward and _moe_forward_shared custom ops are due
        to the following reason:
        1. pytorch cannot handle union types in custom op signatures so
           _moe_forward and _moe_forward_shared must be split.
        """
        # Apply transform for routed experts (e.g., latent projection for
        # latent MoE). When the caller pre-applies the routed input transform
        # outside the runner (e.g. to overlap it on a separate stream), it
        # passes the already-transformed routed input as ``hidden_states`` and
        # the original hidden states as ``shared_experts_input``; skip the
        # transform in that case so shared experts still see the original input.
        if shared_experts_input is None:
            hidden_states, shared_experts_input = self.apply_routed_input_transform(
                hidden_states
            )

        # Record before `_maybe_pad_hidden_states` pads activations to match
        # `moe_config.hidden_dim`, e.g. after `align_fp4_moe_hidden_dim_for_fi`
        # so routed output can be trimmed before
        # shared+routed add / latent up proj if needed.

        hidden_states, og_hidden_dim_pre_xform, og_hidden_dim_post_xform = (
            self._maybe_pad_hidden_states(
                shared_experts_input,
                hidden_states,
            )
        )

        combine_shared_in_impl = (
            not return_unreduced_shared_and_routed
            and og_hidden_dim_pre_xform is None
            and (
                self.supports_accumulate_into_shared_output()
                or self._supports_chunk_pipeline_accumulate_shared_output()
                or self._supports_expert_pipeline_accumulate_shared_output()
                or self._supports_agrs_pipeline_combine_shared()
            )
        )
        effective_row_multiple = (
            output_row_multiple
            if (
                not return_unreduced_shared_and_routed
                and output_row_multiple > 1
                and og_hidden_dim_pre_xform is None
                and not torch.compiler.is_compiling()
                and self.supports_padded_output_rows()
            )
            else 1
        )

        if (
            return_unreduced_shared_and_routed
            or isinstance(hidden_states, QuantizedActivation)
            or isinstance(shared_experts_input, QuantizedActivation)
            or effective_row_multiple > 1
        ):
            # Custom ops only accept Tensor args and preserve `hidden_states`
            # row count; QuantizedActivation or row-padded outputs run directly
            # via _forward_impl outside torch.compile.
            assert not torch.compiler.is_compiling(), (
                "A QuantizedActivation or row-padded input requires eager or "
                "CUDA-graph execution."
            )
            result = self._forward_impl(
                hidden_states,
                router_logits,
                shared_experts_input,
                input_ids,
                combine_shared_output=combine_shared_in_impl,
                output_row_multiple=effective_row_multiple,
            )
        else:
            forward_entry = (
                self._single_output_forward_entry
                if combine_shared_in_impl
                else self._forward_entry
            )
            result = forward_entry(
                hidden_states,
                router_logits,
                shared_experts_input,
                input_ids,
                self._encode_layer_name(),
                self.moe_config.hidden_dim_unpadded
                if self._quant_method.has_unpadded_output
                else 0,
            )

        #
        # Note: there are two all-reduce points below. They are mutually
        # exclusive, controlled by _fused_output_is_reduced
        #  - When True: the combine kernel already reduced fused_output,
        #    so we reduce shared_output here to match, then skip the
        #    all-reduce in _maybe_reduce_final_output.
        #  - When False: neither output is reduced yet, so we combine
        #    them first and all-reduce the sum in _maybe_reduce_final_output.

        # Extract outputs from result
        shared_output, fused_output = _unpack(result)
        fused_output = cast(torch.Tensor, fused_output)

        fused_output_is_reduced = self._fused_output_is_reduced
        if return_unreduced_shared_and_routed:
            if has_pending_chunk_combine():
                flush_pending_chunk_combine()
            if og_hidden_dim_pre_xform is not None:
                fused_output = fused_output[..., :og_hidden_dim_pre_xform]
            fused_output, fused_output_is_reduced = (
                self._maybe_reduce_routed_output_before_transform(
                    fused_output,
                    fused_output_is_reduced,
                )
            )
            shared_output, fused_output = self._maybe_apply_routed_scale_to_output(
                shared_output, fused_output
            )
            routed_out = self.apply_routed_output_transform(fused_output)
            if og_hidden_dim_post_xform is not None:
                routed_out = routed_out[..., :og_hidden_dim_post_xform]
                if shared_output is not None:
                    shared_output = shared_output[..., :og_hidden_dim_post_xform]
            routed_out = self._maybe_add_zero_expert_output(routed_out)
            if shared_output is None:
                return routed_out, None
            if self.moe_config.is_sequence_parallel or fused_output_is_reduced:
                return shared_output, routed_out
            return shared_output + routed_out, None

        deferred_result = self._try_apply_deferred_post_combine(
            fused_output,
            shared_output,
            og_hidden_dim_pre_xform=og_hidden_dim_pre_xform,
            og_hidden_dim_post_xform=og_hidden_dim_post_xform,
            fused_output_is_reduced=fused_output_is_reduced,
        )
        if deferred_result is not None:
            return deferred_result

        if og_hidden_dim_pre_xform is not None:
            fused_output = fused_output[..., :og_hidden_dim_pre_xform]

        # Latent routed output has to be reduced before output transform,
        # because the transform may include non-linear normalization.
        fused_output, fused_output_is_reduced = (
            self._maybe_reduce_routed_output_before_transform(
                fused_output,
                fused_output_is_reduced,
            )
        )

        # If routed output is already reduced, reduce shared to match.
        # See note above re: the two all-reduce points.
        shared_output = self._maybe_reduce_shared_expert_output(
            shared_output, fused_output_is_reduced
        )

        shared_output, fused_output = self._maybe_apply_routed_scale_to_output(
            shared_output, fused_output
        )

        # Apply output transform (e.g. latent -> full dim). A transform that
        # sets `accumulates_residual` adds the shared output itself, e.g. in
        # its GEMM epilogue.
        if shared_output is not None and getattr(
            self.routed_output_transform, "accumulates_residual", False
        ):
            result = self.apply_routed_output_transform(
                fused_output, residual=shared_output
            )
        else:
            fused_output = self.apply_routed_output_transform(fused_output)
            result = (
                fused_output if shared_output is None else shared_output + fused_output
            )

        result = self._maybe_reduce_final_output(
            result, og_hidden_dim_post_xform, fused_output_is_reduced
        )

        return self._maybe_add_zero_expert_output(result)

    @property
    def do_naive_dispatch_combine(self) -> bool:
        return (
            self.moe_config.dp_size > 1 or self.moe_config.is_sequence_parallel
        ) and not self._quant_method.supports_internal_mk

    def _quantizes_before_pcp_gather(self) -> bool:
        """Whether the routed experts take input quantized row by row by a plain
        monolithic prepare: dynamic per-token-group fp8, or NVFP4 with a static
        global scale and unswizzled block scales."""
        kernel = self._quant_method.moe_kernel
        qc = self._quant_method.moe_quant_config
        if (
            not self._quant_method.accepts_quantized_input
            or kernel is None
            or not isinstance(
                kernel.prepare_finalize, MoEPrepareAndFinalizeNoDPEPMonolithic
            )
            or kernel.fused_experts.expects_unquantized_inputs
            or qc is None
        ):
            return False
        if qc.use_nvfp4_w4a4:
            return qc.a1_gscale is not None and not qc.is_scale_swizzled
        return (
            qc.quant_dtype == current_platform.fp8_dtype()
            and qc.block_shape is not None
            and qc.a1_scale is None
        )

    def _maybe_dispatch(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        # For naive dispatch/combine Dp/Ep, dispatch the hidden states and
        # router logits to all experts.
        # NOTE: this will be removed once all kernels are migrated into the
        # MoEKernel framework.
        if self.do_naive_dispatch_combine:
            result = get_ep_group().dispatch_router_logits(
                hidden_states,
                router_logits,
                self.moe_config.is_sequence_parallel,
            )
            assert len(result) == 2
            hidden_states, router_logits = result

        hidden_states_scale = None
        if (
            self.moe_config.pcp_size > 1
            and not self.moe_config.moe_parallel_config.use_all2all_kernels
        ):
            pcp_group = get_pcp_group()
            if self._quantizes_before_pcp_gather():
                qc = self._quant_method.moe_quant_config
                assert qc is not None
                # The same quantization the prepare step would apply.
                hidden_states, hidden_states_scale = _quantize_input(hidden_states, qc)
            hidden_states = pcp_group.all_gather(hidden_states, dim=0)
            if hidden_states_scale is not None:
                hidden_states_scale = pcp_group.all_gather(hidden_states_scale, dim=0)
            router_logits = pcp_group.all_gather(router_logits, dim=0)

        return hidden_states, router_logits, hidden_states_scale

    def _maybe_combine(
        self,
        shared_output: torch.Tensor | None,
        hidden_states: torch.Tensor | UnfinalizedMoEOutput,
        *,
        combine_shared_output: bool = False,
    ) -> (
        torch.Tensor
        | UnfinalizedMoEOutput
        | tuple[torch.Tensor | None, torch.Tensor | UnfinalizedMoEOutput]
    ):
        if self.do_naive_dispatch_combine:
            if isinstance(hidden_states, UnfinalizedMoEOutput):
                raise RuntimeError(
                    "Naive expert-parallel combine cannot consume a deferred "
                    "MoE output."
                )
            hidden_states = get_ep_group().combine(
                hidden_states,
                self.moe_config.is_sequence_parallel,
            )

        if (
            self.moe_config.pcp_size > 1
            and not self.moe_config.moe_parallel_config.use_all2all_kernels
        ):
            if isinstance(hidden_states, UnfinalizedMoEOutput):
                raise RuntimeError(
                    "PCP reduce-scatter cannot consume a deferred MoE output."
                )
            hidden_states = get_pcp_group().reduce_scatter(hidden_states, dim=0)

        if combine_shared_output:
            if shared_output is None:
                return hidden_states
            assert isinstance(hidden_states, torch.Tensor)
            if (
                shared_output.ndim == 2
                and hidden_states.ndim == 2
                and shared_output.shape[0] > hidden_states.shape[0]
            ):
                m_routed = hidden_states.shape[0]
                shared_output[:m_routed].add_(hidden_states)
                shared_output[m_routed:].zero_()
                return shared_output
            return shared_output + hidden_states

        if self.shared_experts is not None:
            assert shared_output is not None
            return shared_output, hidden_states
        else:
            return hidden_states

    def _forward_impl(
        self,
        hidden_states: torch.Tensor | QuantizedActivation,
        router_logits: torch.Tensor,
        shared_experts_input: SharedExpertsInput | None,
        input_ids: torch.Tensor | None = None,
        *,
        combine_shared_output: bool = False,
        output_row_multiple: int = 1,
    ) -> (
        torch.Tensor
        | UnfinalizedMoEOutput
        | tuple[torch.Tensor, torch.Tensor | UnfinalizedMoEOutput]
    ):
        """Entry point called by the custom op to run the MoE computation.

        Handles pre-dispatch setup (gate application, external shared expert
        triggering, quant config init) then performs the following steps
        within the sequence-parallel context.

        - Performs expert routing
        - fused MoE kernel execution
        - shared expert computation.

        Returns routed output, optionally paired with shared-expert output. A
        fused consumer may request the routed output in deferred-finalize form.
        """
        # TODO(bnell): this can be removed after MK migration is complete.
        self.routed_experts._ensure_moe_quant_config_init()
        if isinstance(hidden_states, QuantizedActivation):
            assert hidden_states.quant_key == self._expected_routed_input_quant_key, (
                f"The routed experts take no {hidden_states.quant_key} input."
            )

        # If using multi-stream overlap for shared experts, we must launch it
        # before routed expert dispatch.
        shared_experts_overlapping = False
        if self._shared_experts is not None:
            assert shared_experts_input is not None
            shared_experts_overlapping = self._shared_experts.maybe_forward_async(
                shared_experts_input
            )

        # If the Runner holds the gate, apply it after the stream sync,
        # so it can run overlapped with the
        # NOTE: in future PR, MoE runner will always hold the gate.
        if self.gate is not None:
            gate_input = (
                router_logits
                if isinstance(hidden_states, QuantizedActivation)
                else hidden_states
            )
            if self._fse_fuse_gate:
                router_logits = dispatch_unquantized_gemm()(
                    self, gate_input, self._combined_gate_weight, None
                )
            else:
                router_logits, _ = self.gate(gate_input)

        with self._sequence_parallel_context():
            # TODO(bnell): parts of the dispatch/combine steps will go away once
            # #32567 lands and the remaining kernels are made MKs.  The PCP
            # code will probably remain
            hidden_states, router_logits, hidden_states_scale = self._maybe_dispatch(
                hidden_states,
                router_logits,
            )

            shared_output, hidden_states = self._apply_quant_method(
                hidden_states=hidden_states,
                router_logits=router_logits,
                shared_experts_input=shared_experts_input,
                input_ids=input_ids,
                shared_experts_overlapping=shared_experts_overlapping,
                hidden_states_scale=hidden_states_scale,
                combine_shared_output=combine_shared_output,
                output_row_multiple=output_row_multiple,
            )

            return self._maybe_combine(
                shared_output,
                hidden_states,
                combine_shared_output=combine_shared_output,
            )

    #########################################################
    #
    # Old methods from FusedMoE layer. Remove when possible.
    #
    #########################################################

    #
    # Properties
    #

    @property
    def layer_id(self):
        # Delayed import to avoid circular dependency
        from vllm.model_executor.models.utils import extract_layer_index

        return extract_layer_index(self.layer_name)

    #
    # Attributes still needed by models
    #

    @property
    def is_monolithic(self) -> bool:
        return self.routed_experts.quant_method.is_monolithic

    @property
    def activation(self) -> MoEActivation:
        return self.routed_experts.activation

    #
    # Expert maps
    #

    @property
    def expert_map_manager(self):
        """Forward to routed_experts.expert_map_manager for backward compatibility."""
        return self.routed_experts.expert_map_manager

    @property
    def expert_placement_strategy(self) -> ExpertPlacementStrategy:
        return self.expert_map_manager.placement_strategy

    @property
    def expert_global_to_physical(self) -> torch.Tensor | None:
        tables = self.expert_map_manager.routing_tables
        return tables[0] if tables else None

    @property
    def expert_physical_to_global(self) -> torch.Tensor | None:
        """Routing table: physical expert ID to global expert ID."""
        tables = self.expert_map_manager.routing_tables
        return tables[1] if tables else None

    @property
    def expert_local_to_global(self) -> torch.Tensor | None:
        """Routing table: local expert ID to global expert ID."""
        tables = self.expert_map_manager.routing_tables
        return tables[2] if tables else None

    @property
    def expert_map(self) -> torch.Tensor | None:
        return self.routed_experts.expert_map

    def _expert_routing_tables(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        return self.routed_experts._expert_routing_tables()

    def update_expert_map(self):
        self.routed_experts.update_expert_map()

    def _map_global_expert_id_to_local_expert_id(self, expert_id: int) -> int:
        """Map global expert ID to local expert ID."""
        return self.routed_experts._map_global_expert_id_to_local_expert_id(expert_id)

    def get_expert_weights(self) -> Iterable[torch.Tensor]:
        return self.routed_experts.get_expert_weights()

    #
    # EPLB
    #

    @property
    def eplb_state(self) -> EplbLayerState | None:
        return self.router.eplb_state

    def set_eplb_state(
        self,
        moe_layer_idx: int,
        expert_load_view: torch.Tensor,
        logical_to_physical_map: torch.Tensor,
        logical_replica_count: torch.Tensor,
    ) -> None:
        """Register the EPLB state in this layer.

        This is used later in forward pass, where we get the expert mapping
        and record the load metrics in `expert_load_view`.
        """
        if self.router.eplb_state is not None:
            self.router.eplb_state.set_layer_state(
                moe_layer_idx,
                expert_load_view,
                logical_to_physical_map,
                logical_replica_count,
            )
