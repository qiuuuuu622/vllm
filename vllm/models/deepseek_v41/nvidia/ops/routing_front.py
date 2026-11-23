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
"""

import torch

from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    RoutingAlignment,
)

from ..specialized_decode.moe.routed_expert_gemm import (
    FrontConfig,
    _front_config,
    padding_mask,
)
from .topk_align import MAX_ROWS, topk_align


class RoutingFront:
    """One MoE runner's routing front (module docstring)."""

    def __init__(self) -> None:
        # The router's top-k parameters, or why it is not the DSv4 top-k.
        self.config: FrontConfig | str | None = None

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
        rows = router_logits.shape[0]
        if not 1 <= rows <= MAX_ROWS or router_logits.dtype != torch.float32:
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
        weights, ids, sorted_ids, expert_ids, total = topk_align(
            router_logits.contiguous(),
            config,
            block,
            input_ids=input_ids,
            is_padding=padding_mask(rows),
        )
        experts.routing_alignment = RoutingAlignment(
            ids, block, sorted_ids, expert_ids, total
        )
        return weights, ids
