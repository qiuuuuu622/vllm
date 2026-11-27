# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prepare/Finalize over FlashInfer `moe_ep` NCCL-EP low-latency dispatch.

The low-latency EXPERT_MAJOR layout hands each local expert a padded block of
`max_tokens_per_rank * world_size` rows, which is the `BatchedExperts` format.

A NCCL-EP handle fixes its token count, top-k and topk-weights address at
creation, and only `Handle.update` (the routing values) can be recorded in a
CUDA graph. One handle sized for `max_tokens_per_rank` rows therefore serves
every layer and batch size: each forward copies its tokens and routing into
the handle's static buffers and marks the rows past the batch with expert -1,
which dispatch skips.

Outside capture the handle issues its transport work on the stream it was
created on, while vLLM warms up and captures on another one; every eager call
therefore orders the two streams around the transport.
"""

from typing import Any

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceDelegate,
)


class FlashInferEPLLPrepareAndFinalize(mk.FusedMoEPrepareAndFinalizeModular):
    """BF16 dispatch and combine over one persistent NCCL-EP LL handle."""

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
    ):
        super().__init__()
        self.fleet = fleet
        self.max_tokens_per_rank = max_tokens_per_rank
        self.num_dispatchers_ = num_dispatchers
        # Static buffers the handle binds; contents change per forward.
        self.topk_ids = torch.full(
            (max_tokens_per_rank, top_k), -1, dtype=torch.int64, device=device
        )
        self.topk_weights = torch.zeros(
            (max_tokens_per_rank, top_k), dtype=torch.float32, device=device
        )
        self.hidden_states = torch.zeros(
            (max_tokens_per_rank, hidden), dtype=torch.bfloat16, device=device
        )
        self.out = torch.empty_like(self.hidden_states)
        self.handle: Any | None = None
        self.handle_stream: torch.cuda.Stream | None = None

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
        return torch.int64

    def supports_async(self) -> bool:
        return False

    def _handle(self) -> Any:
        """Create the handle on the first (eager) forward, outside any capture,
        and run its first update there as NCCL-EP requires."""
        if self.handle is None:
            from flashinfer.moe_ep import (
                HandleAlgoKnobTopKWeights,
                HandleAlgoKnobUserStream,
                HandleParams,
            )

            assert not torch.cuda.is_current_stream_capturing(), (
                "The NCCL-EP handle must be created by an eager forward before "
                "CUDA graph capture."
            )
            self.handle_stream = torch.cuda.current_stream()
            handle = self.fleet.create_handle(
                HandleParams(topk_ids=self.topk_ids),
                algo_knobs=[
                    HandleAlgoKnobUserStream(stream=self.handle_stream.cuda_stream),
                    HandleAlgoKnobTopKWeights(weights=self.topk_weights),
                ],
            )
            handle.update(HandleParams(topk_ids=self.topk_ids))
            self.handle = handle
        return self.handle

    def _enter_transport(self) -> torch.cuda.Stream | None:
        """Order the handle's eager transport work after this stream's work;
        returns the stream to resume on, or None when they are the same."""
        if torch.cuda.is_current_stream_capturing():
            return None
        current = torch.cuda.current_stream()
        assert self.handle_stream is not None
        if current == self.handle_stream:
            return None
        self.handle_stream.wait_stream(current)
        return current

    def _exit_transport(self, current: torch.cuda.Stream | None) -> None:
        if current is not None:
            assert self.handle_stream is not None
            current.wait_stream(self.handle_stream)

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

        self.hidden_states[:num_tokens].copy_(a1)
        self.topk_ids[:num_tokens].copy_(topk_ids)
        self.topk_ids[num_tokens:].fill_(-1)
        self.topk_weights[:num_tokens].copy_(topk_weights)

        handle = self._handle()
        current = self._enter_transport()
        handle.update(HandleParams(topk_ids=self.topk_ids))
        dispatched = handle.dispatch(DispatchInputParams(x=[self.hidden_states]))
        self._exit_transport(current)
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
        assert self.handle is not None, "finalize() called before prepare()"
        current = self._enter_transport()
        self.handle.combine(
            CombineInputParams(
                x=[fused_expert_output], out=self.out, out_is_stable=True
            )
        )
        self.handle.complete()
        self._exit_transport(current)
        output.copy_(self.out[: output.size(0)])
