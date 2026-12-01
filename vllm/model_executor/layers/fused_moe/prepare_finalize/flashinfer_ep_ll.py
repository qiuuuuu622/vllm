# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prepare/Finalize over FlashInfer `moe_ep` NCCL-EP low-latency dispatch.

The low-latency EXPERT_MAJOR layout hands each local expert a padded block of
`max_tokens_per_rank * world_size` rows, which is the `BatchedExperts` format.

A NCCL-EP handle fixes its token count, top-k and topk-weights address at
creation, and only `Handle.update` (the routing values) can be recorded in a
CUDA graph. The handles therefore persist and are shared by every MoE layer of
a Fleet, which run in stream order and each rebind the routing before their
own dispatch. A token count seen outside capture gets a handle of exactly its
size, so dispatch reads the layer's tokens and combine writes its output in
place; vLLM warms each CUDA graph size up eagerly before capturing it. Other
sizes use the capacity handle, padded with rows of expert -1, which dispatch
skips.

Creating a handle may reallocate the group's transport buffers collectively.
The capacity handle is created first, by the first forward that every rank
runs, so later handles (same layout and top-k, fewer tokens) never do and ranks
may create them independently.

Outside capture a handle issues its transport work on the stream it was
created on, while vLLM warms up and captures on another one; every eager call
therefore orders the two streams around the transport.
"""

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.distributed.eplb.eplb_state import EplbLayerState
from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig
from vllm.model_executor.layers.fused_moe.prepare_finalize.flashinfer_ep_ll_kernels import (  # noqa: E501
    _STAGE_EP_LL_ROUTING_KERNEL,
    stage_ep_ll_routing,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceDelegate,
)
from vllm.platforms import current_platform


@dataclass
class _BoundHandle:
    handle: Any
    # Buffers bound at creation; each forward overwrites their contents.
    topk_ids: torch.Tensor
    topk_weights: torch.Tensor
    stream: torch.cuda.Stream


class _HandlePool:
    """Persistent handles of one Fleet, keyed by token count."""

    def __init__(
        self,
        fleet: Any,
        capacity: int,
        top_k: int,
        hidden: int,
        device: torch.device,
    ):
        self.fleet = fleet
        self.capacity = capacity
        self.top_k = top_k
        self.handles: dict[int, _BoundHandle] = {}
        self.padded_hidden_states = torch.zeros(
            (capacity, hidden), dtype=torch.bfloat16, device=device
        )
        self.padded_out = torch.empty_like(self.padded_hidden_states)
        self.device = device

    def get(self, num_tokens: int) -> _BoundHandle:
        """The handle for `num_tokens` rows, created (with the first update
        NCCL-EP requires outside capture) on first use."""
        bound = self.handles.get(num_tokens)
        if bound is not None:
            return bound
        from flashinfer.moe_ep import (
            HandleAlgoKnobTopKWeights,
            HandleAlgoKnobUserStream,
            HandleParams,
        )

        assert not torch.cuda.is_current_stream_capturing(), (
            "NCCL-EP handles must be created by an eager forward before CUDA "
            "graph capture."
        )
        topk_ids = torch.full(
            (num_tokens, self.top_k), -1, dtype=torch.int64, device=self.device
        )
        topk_weights = torch.zeros(
            (num_tokens, self.top_k), dtype=torch.float32, device=self.device
        )
        stream = torch.cuda.current_stream()
        handle = self.fleet.create_handle(
            HandleParams(topk_ids=topk_ids),
            algo_knobs=[
                HandleAlgoKnobUserStream(stream=stream.cuda_stream),
                HandleAlgoKnobTopKWeights(weights=topk_weights),
            ],
        )
        handle.update(HandleParams(topk_ids=topk_ids))
        bound = _BoundHandle(handle, topk_ids, topk_weights, stream)
        self.handles[num_tokens] = bound
        return bound


# One pool per Fleet, shared by all layers that dispatch over it.
_POOLS: dict[int, _HandlePool] = {}
# Distinct token counts that get a handle of their own size.
MAX_EXACT_HANDLES = 64


class FlashInferEPLLPrepareAndFinalize(mk.FusedMoEPrepareAndFinalizeModular):
    """BF16 dispatch and combine over persistent NCCL-EP LL handles."""

    # Hidden sizes NCCL-EP instantiates its low-latency kernels for.
    SUPPORTED_HIDDEN_SIZES = (2048, 2560, 4096, 5120, 6144, 7168, 8192)

    @staticmethod
    def maybe_roundup_layer_hidden_size(hidden_size: int) -> int:
        for supported in FlashInferEPLLPrepareAndFinalize.SUPPORTED_HIDDEN_SIZES:
            if supported >= hidden_size:
                return supported
        raise ValueError(
            f"Hidden size {hidden_size} exceeds the NCCL-EP low-latency maximum "
            f"{FlashInferEPLLPrepareAndFinalize.SUPPORTED_HIDDEN_SIZES[-1]}."
        )

    def __init__(
        self,
        fleet: Any,
        max_tokens_per_rank: int,
        num_dispatchers: int,
        top_k: int,
        hidden: int,
        device: torch.device,
        enable_eplb: bool = False,
    ):
        super().__init__()
        pool = _POOLS.get(id(fleet))
        if pool is None:
            pool = _HandlePool(fleet, max_tokens_per_rank, top_k, hidden, device)
            _POOLS[id(fleet)] = pool
        assert pool.capacity == max_tokens_per_rank and pool.top_k == top_k
        self.pool = pool
        self.max_tokens_per_rank = max_tokens_per_rank
        self.num_dispatchers_ = num_dispatchers
        self._step: tuple[_BoundHandle, int, bool] | None = None
        self._eplb_tls = threading.local()
        self._launch_pdl = current_platform.is_arch_support_pdl()
        if current_platform.is_cuda():
            _STAGE_EP_LL_ROUTING_KERNEL.register_warmup(
                top_k=top_k, enable_eplb=enable_eplb
            )

    def num_dispatchers(self) -> int:
        return self.num_dispatchers_

    def output_is_reduced(self) -> bool:
        return True

    @property
    def activation_format(self) -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.BatchedExperts

    def max_num_tokens_per_rank(self) -> int | None:
        return self.max_tokens_per_rank

    def topk_indices_dtype(self) -> torch.dtype | None:
        # The router produces int32 ids; stage_ep_ll_routing converts them into
        # the handle's int64 buffer and fuses EPLB mapping when enabled.
        return torch.int32

    def supports_async(self) -> bool:
        return False

    def supports_fused_eplb(self) -> bool:
        return True

    @contextmanager
    def bind_eplb_state(self, eplb_state: EplbLayerState) -> Iterator[None]:
        prev = getattr(self._eplb_tls, "state", None)
        self._eplb_tls.state = eplb_state
        try:
            yield
        finally:
            self._eplb_tls.state = prev

    @staticmethod
    def _enter_transport(bound: _BoundHandle) -> torch.cuda.Stream | None:
        """Order the handle's eager transport work after this stream's work;
        returns the stream to resume on, or None when they are the same."""
        if torch.cuda.is_current_stream_capturing():
            return None
        current = torch.cuda.current_stream()
        if current == bound.stream:
            return None
        bound.stream.wait_stream(current)
        return current

    @staticmethod
    def _exit_transport(bound: _BoundHandle, current: torch.cuda.Stream | None) -> None:
        if current is not None:
            current.wait_stream(bound.stream)

    def prepare(
        self,
        a1: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        num_experts: int,
        expert_map: torch.Tensor | None,
        apply_router_weight_on_input: bool,
        quant_config: FusedMoEQuantConfig,
        defer_input_quant: bool = False,
    ) -> mk.PrepareResultType:
        from flashinfer.moe_ep import DispatchInputParams, HandleParams

        if quant_config.quant_dtype is not None and not defer_input_quant:
            raise NotImplementedError(
                "flashinfer_ep_low_latency dispatches BF16 activations only."
            )
        if a1.dtype != torch.bfloat16:
            raise ValueError(
                f"flashinfer_ep_low_latency requires bfloat16 activations, "
                f"got {a1.dtype}."
            )
        num_tokens = a1.size(0)
        if num_tokens > self.max_tokens_per_rank:
            raise ValueError(
                f"{num_tokens} tokens exceed the NCCL-EP handle capacity "
                f"{self.max_tokens_per_rank} per rank."
            )
        if apply_router_weight_on_input:
            assert topk_ids.size(1) == 1, (
                "apply_router_weight_on_input is only implemented for topk=1"
            )
            a1 = a1 * topk_weights.to(a1.dtype)
            topk_weights = torch.ones_like(topk_weights)

        pool = self.pool
        capturing = torch.cuda.is_current_stream_capturing()
        if not capturing:
            pool.get(pool.capacity)
        exact = num_tokens in pool.handles or (
            not capturing and len(pool.handles) < MAX_EXACT_HANDLES
        )
        if exact:
            bound = pool.get(num_tokens)
            hidden_states = a1.contiguous()
        else:
            bound = pool.get(pool.capacity)
            pool.padded_hidden_states[:num_tokens].copy_(a1)
            hidden_states = pool.padded_hidden_states
        stage_ep_ll_routing(
            topk_ids,
            topk_weights,
            bound.topk_ids,
            bound.topk_weights,
            eplb_state=getattr(self._eplb_tls, "state", None),
            launch_pdl=self._launch_pdl,
        )
        self._step = (bound, num_tokens, exact)

        current = self._enter_transport(bound)
        bound.handle.update(HandleParams(topk_ids=bound.topk_ids))
        dispatched = bound.handle.dispatch(DispatchInputParams(x=[hidden_states]))
        self._exit_transport(bound, current)
        expert_tokens_meta = mk.ExpertTokensMetadata(
            expert_num_tokens=dispatched.expert_counts, expert_num_tokens_cpu=None
        )
        return dispatched.expert_tensors, None, expert_tokens_meta, None, None

    def finalize(
        self,
        output: torch.Tensor,
        fused_expert_output: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        apply_router_weight_on_input: bool,
        weight_and_reduce_impl: mk.TopKWeightAndReduce,
    ) -> None:
        from flashinfer.moe_ep import CombineInputParams

        assert isinstance(weight_and_reduce_impl, TopKWeightAndReduceDelegate), (
            "NCCL-EP low-latency combine applies the router weights and reduces."
        )
        assert self._step is not None, "finalize() called before prepare()"
        bound, num_tokens, exact = self._step
        self._step = None
        exact = exact and output.is_contiguous()
        out = output if exact else self.pool.padded_out[: bound.topk_ids.size(0)]
        current = self._enter_transport(bound)
        bound.handle.combine(
            CombineInputParams(
                x=[fused_expert_output],
                out=out,
                # A graph replays one address; eager outputs are fresh tensors.
                out_is_stable=not exact or torch.cuda.is_current_stream_capturing(),
            )
        )
        bound.handle.complete()
        self._exit_transport(bound, current)
        if not exact:
            output.copy_(out[:num_tokens])
