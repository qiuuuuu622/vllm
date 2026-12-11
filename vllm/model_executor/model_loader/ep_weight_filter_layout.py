# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""EP weight filter ids from the expert layout a model allocated.

`ModelConfig.get_num_experts()` can disagree with the instantiated MoE layers:
a DeepSeek-V4.1 DSpark draft shares its target's HF config
(`n_routed_experts=384`) but allocates 128-expert draft layers.
"""

from typing import NamedTuple

import torch.nn as nn

from vllm.config import ParallelConfig
from vllm.logger import init_logger
from vllm.model_executor.model_loader.ep_weight_filter import (
    compute_eplb_local_expert_ids,
    compute_local_expert_ids,
)

logger = init_logger(__name__)


class ExpertLayout(NamedTuple):
    num_logical: int
    num_physical: int
    ep_size: int
    ep_rank: int
    placement: str


def _allocated_layouts(
    model: nn.Module,
    parallel_config: ParallelConfig,
    num_experts: int,
    ep_size: int,
    ep_rank: int,
) -> set[ExpertLayout]:
    """Layouts of the `RoutedExperts` in `model`, else of its `MixtureOfExperts`
    counts, else of the config's `num_experts`; empty when EPLB slots cannot
    be checked."""
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
    from vllm.model_executor.models.interfaces import get_mixture_of_experts_model

    layouts: set[ExpertLayout] = set()
    for module in model.modules():
        if isinstance(module, RoutedExperts):
            moe = module.moe_config
            layouts.add(
                ExpertLayout(
                    moe.num_logical_experts,
                    moe.num_experts,
                    moe.ep_size if moe.use_ep else 1,
                    moe.ep_rank,
                    module.expert_placement_strategy,
                )
            )
    if layouts:
        return layouts

    eplb = parallel_config.enable_eplb
    placement = parallel_config.expert_placement_strategy
    moe_model = get_mixture_of_experts_model(model)
    logical = getattr(moe_model, "num_logical_experts", None) or 0
    physical = getattr(moe_model, "num_physical_experts", None) or 0
    if logical > 0 and (physical > 0 or not eplb):
        return {ExpertLayout(logical, physical or logical, ep_size, ep_rank, placement)}
    if eplb:
        return set()
    return {ExpertLayout(num_experts, num_experts, ep_size, ep_rank, placement)}


def allocated_local_expert_ids(
    model: nn.Module,
    parallel_config: ParallelConfig,
    num_experts: int,
    ep_size: int,
    ep_rank: int,
) -> set[int] | None:
    """Expert ids this EP rank loads for the MoE layers `model` allocated, or
    `None` to load all experts when the layout does not fit the EP config."""
    eplb = parallel_config.enable_eplb
    redundant = parallel_config.eplb_config.num_redundant_experts if eplb else 0
    layouts = _allocated_layouts(model, parallel_config, num_experts, ep_size, ep_rank)
    if not layouts or any(
        layout.ep_size <= 1
        or layout.num_logical <= 0
        or layout.num_physical != layout.num_logical + redundant
        for layout in layouts
    ):
        logger.warning(
            "EP weight filter disabled for %s: expert layouts %s (logical, "
            "physical, ep_size, ep_rank, placement) do not fit EP with %d "
            "redundant experts.",
            type(model).__name__,
            sorted(layouts),
            redundant,
        )
        return None

    local_ids: set[int] = set()
    for layout in layouts:
        ids = (
            compute_eplb_local_expert_ids(
                layout.num_logical, redundant, layout.ep_size, layout.ep_rank
            )
            if eplb
            else compute_local_expert_ids(
                layout.num_logical,
                layout.ep_size,
                layout.ep_rank,
                placement=layout.placement,
            )
        )
        if ids is None:
            return None
        local_ids |= ids
    logger.info(
        "EP weight filter: ep_size=%d, ep_rank=%d, loading %d/%s experts (%s)",
        ep_size,
        ep_rank,
        len(local_ids),
        "/".join(str(n) for n in sorted({layout.num_logical for layout in layouts})),
        type(model).__name__,
    )
    return local_ids
