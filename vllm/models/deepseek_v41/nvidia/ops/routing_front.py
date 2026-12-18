# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The DSv4 top-k and the routed experts' alignment in one kernel
(`topk_align.py`) as the MoE runner's routing front on SM12x.

The runner asks the front for a call's routing (`MoERunner.routing_front`);
it applies to calls of up to `topk_align.MAX_ROWS` rows whose router is the
plain DSv4 top-k (`_front_config`; any expert count and top-k that
`topk_align` builds, e.g. the DSpark draft's top-3 of 128) and whose experts
take a precomputed alignment (the Humming experts'
`routing_alignment_block_size`). It hands the experts the alignment of the
ids it returns, which they use instead of `moe_align_block_size`.

A caller that routed the rows itself (`given`) has the runner calls inside the
block take that top-k.
"""

import threading
from collections.abc import Iterator
from contextlib import contextmanager

import torch

import vllm.envs as envs
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    RoutingAlignment,
)

from ..specialized_decode.moe.routed_expert_gemm import (
    FrontConfig,
    _front_config,
    padding_mask,
)
from .fast_routing import (
    ALIGN_THREADS,
    FAST_ROUTING_MAX_ROWS,
    FUSED_FAST_ROUTING_MAX_ROWS,
    fast_topk_align,
    fused_topk_align,
)
from .topk_align import MAX_ROWS, topk_align


class RoutingFront:
    """One MoE runner's routing front (module docstring)."""

    def __init__(self) -> None:
        # The router's top-k parameters, or why it is not the DSv4 top-k.
        self.config: FrontConfig | str | None = None
        # Per thread: dual-batch-overlap microbatches run on their own threads.
        self._given = threading.local()

    @staticmethod
    def takes_given(runner: torch.nn.Module) -> bool:
        """Whether `runner` routes the rows it is called with through the front
        (modular experts taking int32 ids, no dispatch) with a router whose
        top-k a caller may compute: no capture or replay hook records it."""
        router = runner.router
        quant_method = runner.routed_experts.quant_method
        return (
            not quant_method.is_monolithic
            and quant_method.topk_indices_dtype in (None, torch.int32)
            and not runner.do_naive_dispatch_combine
            and runner.moe_config.pcp_size == 1
            and router.capture_fn is None
            and router._routing_replay_out is None
        )

    @contextmanager
    def given(
        self, topk_weights: torch.Tensor, topk_ids: torch.Tensor
    ) -> Iterator[None]:
        """Route the runner call inside the block with this top-k (computed
        by the router's `select_experts`), for a runner `takes_given`."""
        self._given.routing = (topk_weights, topk_ids)
        try:
            yield
        finally:
            self._given.routing = None

    def _router_config(self, runner: torch.nn.Module) -> FrontConfig | None:
        """The router's parameters if this call may replace its top-k: the
        biases are still the tensors read at the first call (a reload copies
        into them) and no routed-expert capture hook is set."""
        if self.config is None:
            self.config = _front_config(runner)
        config = self.config
        router = runner.router
        if (
            isinstance(config, str)
            or router.capture_fn is not None
            or router._routing_replay_out is not None
            or router.e_score_correction_bias.data_ptr() != config.bias.data_ptr()
            or (
                config.bias_vl is not None
                and router.bias_vl.data_ptr() != config.bias_vl.data_ptr()
            )
        ):
            return None
        return config

    def __call__(
        self,
        runner: torch.nn.Module,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        input_ids: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        given = getattr(self._given, "routing", None)
        if given is not None:
            self._given.routing = None
            return given
        rows = router_logits.shape[0]
        fast_opt = envs.VLLM_DSV41_TP_FAST_ROUTING
        fused_opt = envs.VLLM_DSV41_TP_FAST_ROUTING_FUSED
        fused_max_rows = min(
            FUSED_FAST_ROUTING_MAX_ROWS,
            max(0, envs.VLLM_DSV41_TP_FAST_ROUTING_FUSED_MAX_ROWS),
        )
        max_rows = (
            FAST_ROUTING_MAX_ROWS
            if fast_opt
            else (max(MAX_ROWS, fused_max_rows) if fused_opt else MAX_ROWS)
        )
        if not 1 <= rows <= max_rows or router_logits.dtype != torch.float32:
            return None
        kernel = getattr(runner.routed_experts.quant_method, "moe_kernel", None)
        experts = getattr(kernel, "fused_experts", None)
        block_size = getattr(experts, "routing_alignment_block_size", None)
        config = self._router_config(runner)
        if experts is None or block_size is None or config is None:
            return None
        block = block_size(rows, config.top_k)
        if block is None or (config.bias_vl is not None and input_ids is None):
            return None
        use_fused = (
            fused_opt
            and 32 <= rows <= fused_max_rows
            and router_logits.shape[1] <= ALIGN_THREADS
            and router_logits.shape[1] % 32 == 0
            and 1 <= config.top_k <= 32
        )
        use_fast = (
            fast_opt
            and rows >= 32
            and router_logits.shape[1] <= ALIGN_THREADS
            and router_logits.shape[1] % 128 == 0
            and rows * config.top_k <= 2 * ALIGN_THREADS
        )
        if not use_fused and not use_fast and rows > MAX_ROWS:
            return None
        is_padding = padding_mask(rows)
        if (
            config.bias_vl is not None
            and (
                input_ids is None
                or input_ids.numel() < rows
                or input_ids.dtype not in (torch.int32, torch.int64)
            )
        ) or (is_padding is not None and is_padding.numel() < rows):
            return None
        contiguous_logits = router_logits.contiguous()
        result: (
            tuple[
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
            ]
            | None
        ) = None
        if use_fused:
            result = fused_topk_align(
                contiguous_logits,
                config,
                block,
                input_ids=input_ids,
                is_padding=is_padding,
            )
        if result is None:
            if use_fast:
                result = fast_topk_align(
                    contiguous_logits,
                    config,
                    block,
                    input_ids=input_ids,
                    is_padding=is_padding,
                )
            elif rows <= MAX_ROWS:
                result = topk_align(
                    contiguous_logits,
                    config,
                    block,
                    input_ids=input_ids,
                    is_padding=is_padding,
                )
            else:
                return None
        weights, ids, sorted_ids, expert_ids, total = result
        experts.routing_alignment = RoutingAlignment(
            ids, block, sorted_ids, expert_ids, total
        )
        return weights, ids
