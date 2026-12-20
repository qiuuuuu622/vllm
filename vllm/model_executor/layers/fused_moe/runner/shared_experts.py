# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Callable
from enum import IntEnum
from typing import Any, TypeAlias

import torch

import vllm.envs as envs
from vllm.config import get_current_vllm_config_or_none
from vllm.logger import init_logger
from vllm.model_executor.kernels.l2_prefetch import L2Prefetch
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
)
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.platforms import current_platform
from vllm.utils.torch_utils import (
    aux_stream,
    current_stream,
)
from vllm.v1.worker.ubatching import (
    dbo_current_ubatch_id,
)

logger = init_logger(__name__)

SharedExpertsInput: TypeAlias = torch.Tensor | QuantizedActivation


class SharedExpertsOrder(IntEnum):
    # No shared experts.
    NONE = (0,)

    # No overlap - defensively called before MK.
    NO_OVERLAP = (1,)

    # Overlapped with dispatch/combine in DP/EP - called by the MK.
    MK_INTERNAL_OVERLAPPED = (2,)

    # Overlapped with the gate, router, experts in aux stream.
    MULTI_STREAM_OVERLAPPED = (3,)


class SharedExperts(torch.nn.Module):
    def __init__(
        self,
        layer: torch.nn.Module,
        moe_config: FusedMoEConfig,
        enable_dbo: bool,
        mk_can_overlap_shared_experts: Callable[[], bool],
        mk_prefers_multi_stream_shared_experts: Callable[[], bool] | None = None,
        mk_supports_sp_sharded_shared_overlap: Callable[[], bool] | None = None,
    ):
        super().__init__()

        # The SharedExperts need to handle DBO since they can be called from
        # an MK's finalize method.  We keep a list of outputs indexed by current
        # DBO ubatch id to handle this case.  If DBO is not enabled, the
        # index is always 0 and the second output list element is ignored.
        self.enable_dbo = enable_dbo
        self._output: list[torch.Tensor | None] = [None, None]
        self._layer = layer
        self._moe_config = moe_config

        self._mk_can_overlap_shared_experts = mk_can_overlap_shared_experts
        self._mk_prefers_multi_stream_shared_experts = (
            mk_prefers_multi_stream_shared_experts
            if mk_prefers_multi_stream_shared_experts is not None
            else (lambda: False)
        )
        self._mk_supports_sp_sharded_shared_overlap = (
            mk_supports_sp_sharded_shared_overlap
            if mk_supports_sp_sharded_shared_overlap is not None
            else (lambda: False)
        )
        # Modules executed right after this MoE layer (e.g. next layer's
        # attention); their weights are staged in L2 during EP combine.
        self.prefetch_after: tuple[torch.nn.Module, ...] = ()
        # Optional next-layer EPLB state whose lookup tables are staged
        # alongside `prefetch_after` so routing staging hits L2.
        self.prefetch_after_eplb: Any = None
        self._prefetch_after_table: L2Prefetch | None = None

        # With fully-sharded LoRA the shared experts' LoRA layers issue TP
        # collectives themselves, so they must not run on the aux stream
        # (see _disable_shared_experts_overlap).
        vllm_config = get_current_vllm_config_or_none()
        lora_config = vllm_config.lora_config if vllm_config is not None else None
        self._lora_fully_sharded = (
            lora_config is not None and lora_config.fully_sharded_loras
        )

        # Allow disabling of the separate shared experts stream for
        # debug purposes.
        # TODO: Remove this after more extensive testings with TP/DP
        # and other execution modes
        if envs.VLLM_DISABLE_SHARED_EXPERTS_STREAM:
            logger.debug_once("Disabling MoE shared_experts cuda stream")
            self._stream = None
        else:
            self._stream = aux_stream()
            if self._stream is not None:
                logger.debug_once("Enabled separate cuda stream for MoE shared_experts")
                # One pair per DBO ubatch id to sync aux and main stream.
                self._input_ready_event = [torch.cuda.Event(), torch.cuda.Event()]
                self._output_ready_event = [torch.cuda.Event(), torch.cuda.Event()]

    def weights(self) -> list[torch.Tensor]:
        """The shared experts' parameters, in the order their GEMMs read them."""
        return list(self._layer.parameters())

    def prefetch_after_table(self) -> L2Prefetch | None:
        """One-launch L2 prefetch table for `prefetch_after` weights.

        Built lazily on the first eager call once weights are finalized.
        """
        if self._prefetch_after_table is None:
            eplb_state = getattr(self, "prefetch_after_eplb", None)
            if not self.prefetch_after and eplb_state is None:
                return None
            params = [
                p for m in self.prefetch_after for p in m.parameters() if p.is_cuda
            ]
            if eplb_state is not None:
                for attr in (
                    "logical_to_physical_map",
                    "logical_replica_count",
                    "expert_load_view",
                    "should_record_tensor",
                ):
                    t = getattr(eplb_state, attr, None)
                    if isinstance(t, torch.Tensor) and t.is_cuda:
                        params.append(t)
            if not params or torch.cuda.is_current_stream_capturing():
                return None
            self._prefetch_after_table = L2Prefetch(params, params[0].device)
        return self._prefetch_after_table

    # TODO(bnell): Hack for elastic_ep. Get rid of this
    def _set_moe_config(self, new_moe_config: FusedMoEConfig):
        self.moe_config = new_moe_config

    @property
    def _disable_shared_experts_overlap(self) -> bool:
        # Disable shared expert overlap if:
        #   - we are using eplb with non-safe backend, because of correctness issues
        #   - we are using flashinfer with DP, since there nothing to gain
        #   - we are using fully-sharded LoRA: the shared experts' LoRA layers
        #     all-gather / all-reduce across TP, and so does the routed
        #     experts' fused MoE LoRA kernel on the main stream. Two
        #     collectives in flight on the same communicator from different
        #     streams become independent branches under CUDA graph capture,
        #     and replay order is not guaranteed to match across ranks, which
        #     deadlocks NCCL (https://github.com/vllm-project/vllm/issues/60845).
        if self._lora_fully_sharded:
            return True

        # These comm backends have been shown to be safe for shared expert overlap.
        _EPLB_OVERLAP_SAFE_BACKENDS = (
            "allgather_reducescatter",
            "deepep_v2",
            "flashinfer_nvlink_one_sided",
            "flashinfer_ep_low_latency",
            "flashinfer_rdma",
        )

        parallel_config = self._moe_config.moe_parallel_config
        if getattr(self._layer, "shard_sequence_parallel", False) and not (
            self._mk_supports_sp_sharded_shared_overlap()
            and parallel_config.all2all_backend == "flashinfer_rdma"
        ):
            return True
        return (
            parallel_config.enable_eplb
            and parallel_config.all2all_backend not in _EPLB_OVERLAP_SAFE_BACKENDS
        ) or parallel_config.use_fi_nvl_two_sided_kernels

    def _determine_shared_experts_order(
        self,
        hidden_states: SharedExpertsInput,
    ) -> SharedExpertsOrder:
        if self._disable_shared_experts_overlap:
            return SharedExpertsOrder.NO_OVERLAP

        # TP-sharded SP shared experts (`sp_all_gather` / `sp_reduce_scatter`)
        # MUST run on the primary compute stream (never `aux_stream()`), so
        # only `MK_INTERNAL_OVERLAPPED` is allowed when explicitly opted in.
        if getattr(self._layer, "shard_sequence_parallel", False):
            return (
                SharedExpertsOrder.MK_INTERNAL_OVERLAPPED
                if self._mk_supports_sp_sharded_shared_overlap()
                and self._mk_can_overlap_shared_experts()
                else SharedExpertsOrder.NO_OVERLAP
            )

        num_tokens = (
            hidden_states.orig_shape[0]
            if isinstance(hidden_states, QuantizedActivation)
            else hidden_states.shape[0]
        )
        should_run_shared_in_aux_stream = (
            current_platform.is_cuda_alike()
            and self._stream is not None
            and num_tokens <= envs.VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD
        )

        if (
            self._mk_prefers_multi_stream_shared_experts()
            and should_run_shared_in_aux_stream
        ):
            return SharedExpertsOrder.MULTI_STREAM_OVERLAPPED

        if self._mk_can_overlap_shared_experts():
            return SharedExpertsOrder.MK_INTERNAL_OVERLAPPED

        if should_run_shared_in_aux_stream:
            return SharedExpertsOrder.MULTI_STREAM_OVERLAPPED
        else:
            return SharedExpertsOrder.NO_OVERLAP

    def uses_mk_internal_overlap(
        self, shared_experts_input: SharedExpertsInput
    ) -> bool:
        return (
            self._determine_shared_experts_order(shared_experts_input)
            == SharedExpertsOrder.MK_INTERNAL_OVERLAPPED
        )

    def maybe_forward_async(self, shared_experts_input: SharedExpertsInput) -> bool:
        """Enqueue shared experts on the aux stream without waiting for them.

        Returns true if the shared experts were enqueued, false otherwise. Call
        `wait` to wait for the shared experts to finish if this returns true.
        """
        if (
            self._determine_shared_experts_order(shared_experts_input)
            != SharedExpertsOrder.MULTI_STREAM_OVERLAPPED
        ):
            return False
        assert self._stream is not None
        idx = self._output_idx
        assert self._output[idx] is None
        self._input_ready_event[idx].record(current_stream())
        with torch.cuda.stream(self._stream):
            self._input_ready_event[idx].wait(self._stream)
            self._output[idx] = self._layer(shared_experts_input)
            self._output_ready_event[idx].record(self._stream)
        return True

    def wait(self) -> None:
        """Block the main stream until `maybe_forward_async` output is ready."""
        assert self._stream is not None
        self._output_ready_event[self._output_idx].wait(current_stream())

    @property
    def _output_idx(self) -> int:
        return dbo_current_ubatch_id() if self.enable_dbo else 0

    @property
    def output(self) -> torch.Tensor:
        assert self._output[self._output_idx] is not None
        output = self._output[self._output_idx]
        self._output[self._output_idx] = None
        return output

    def pop_ready_output(self) -> torch.Tensor | None:
        """Consume and return the already-computed output if present, else None."""
        idx = self._output_idx
        output = self._output[idx]
        if output is not None:
            self._output[idx] = None
        return output

    def restore_output(self, output: torch.Tensor) -> None:
        """Restore a popped output when an in-place consumer declines it."""
        idx = self._output_idx
        assert self._output[idx] is None
        self._output[idx] = output

    def supports_split_forward(
        self,
        shared_experts_input: SharedExpertsInput,
        *,
        allow_sp_sharded: bool = False,
    ) -> bool:
        """Whether this wrapper can split `MK_INTERNAL_OVERLAPPED` execution
        into Phase 1 (`forward_gate_up_act`) and Phase 2 (`forward_down_proj`)."""
        if not self.uses_mk_internal_overlap(shared_experts_input):
            return False
        if self._output[self._output_idx] is not None:
            return False
        layer = self._layer
        if not (
            callable(getattr(layer, "forward_gate_up_act", None))
            and callable(getattr(layer, "forward_down_proj", None))
        ):
            return False
        is_sp_sharded = bool(getattr(layer, "shard_sequence_parallel", False))
        supports_fn = getattr(layer, "supports_split_forward", None)
        if not callable(supports_fn):
            return not is_sp_sharded
        if allow_sp_sharded and is_sp_sharded:
            try:
                return bool(supports_fn(allow_sp_sharded=True))
            except TypeError:
                return False
        return bool(supports_fn())

    def forward_gate_up_act(
        self,
        shared_experts_input: SharedExpertsInput,
        order: SharedExpertsOrder,
        *,
        allow_sp_sharded: bool = False,
    ) -> SharedExpertsInput | None:
        """Phase 1 of split shared-expert overlap (`w13 + act`)."""
        experts_order = self._determine_shared_experts_order(shared_experts_input)
        if order != experts_order:
            return None
        assert self._output[self._output_idx] is None
        layer: Any = self._layer
        if allow_sp_sharded and getattr(layer, "shard_sequence_parallel", False):
            return layer.forward_gate_up_act(
                shared_experts_input, allow_sp_sharded=True
            )
        return layer.forward_gate_up_act(shared_experts_input)

    def forward_down_proj(
        self,
        intermediate: SharedExpertsInput,
        *,
        store_output: bool = True,
        allow_sp_sharded: bool = False,
    ) -> torch.Tensor:
        """Phase 2 of split shared-expert overlap (`w2`)."""
        layer: Any = self._layer
        if allow_sp_sharded and getattr(layer, "shard_sequence_parallel", False):
            out = layer.forward_down_proj(intermediate, allow_sp_sharded=True)
        else:
            out = layer.forward_down_proj(intermediate)
        if store_output:
            idx = self._output_idx
            assert self._output[idx] is None
            self._output[idx] = out
        return out

    def forward(
        self,
        shared_experts_input: SharedExpertsInput,
        order: SharedExpertsOrder,
    ):
        experts_order = self._determine_shared_experts_order(shared_experts_input)

        if order != experts_order:
            return None

        assert self._output[self._output_idx] is None

        self._output[self._output_idx] = self._layer(shared_experts_input)

        assert self._output[self._output_idx] is not None
