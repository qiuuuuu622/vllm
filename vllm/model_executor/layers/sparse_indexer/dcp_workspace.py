# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DCP aggregation workspace preparation and lookup."""

from typing import TYPE_CHECKING

import torch

import vllm.envs as envs
from vllm.distributed import (
    get_dcp_group,
)
from vllm.platforms import current_platform
from vllm.utils.import_utils import has_cutedsl
from vllm.v1.worker.ubatching import (
    dbo_current_ubatch_id,
)

if TYPE_CHECKING:
    from vllm.model_executor.kernels.attention.dsa.dcp_topk_direct import (
        DirectDCPTopKWorkspace,
    )

from vllm.model_executor.kernels.attention.dsa.dcp_topk_plan import (
    _SHARDED_DCP_TOPK_MIN_ROWS,
)


def _get_direct_dcp_topk_workspace(
    device: torch.device, max_rows: int, topk_tokens: int, dcp_group=None
) -> "DirectDCPTopKWorkspace | None":
    from vllm.model_executor.kernels.attention.dsa.dcp_topk_direct import (
        get_direct_dcp_topk_workspace,
    )

    # Follows the direct A2A combine it is paired with.
    return get_direct_dcp_topk_workspace(
        get_dcp_group() if dcp_group is None else dcp_group,
        device,
        max_rows,
        topk_tokens,
        envs.VLLM_USE_DIRECT_DCP_A2A,
    )


def _maybe_init_dcp_pairwise_exchanges(
    vllm_config, device: torch.device, dcp_world_size: int
) -> None:
    """Pre-initialize PCIe DMA pairwise channels before KV cache profiling."""
    if (
        vllm_config is None
        or dcp_world_size < 4
        or (dcp_world_size & (dcp_world_size - 1)) != 0
        or not current_platform.is_cuda()
        or not has_cutedsl()
        or device.type != "cuda"
    ):
        return
    scheduler_cfg = getattr(vllm_config, "scheduler_config", None)
    max_batched = (
        getattr(scheduler_cfg, "max_num_batched_tokens", 0)
        if scheduler_cfg is not None
        else 0
    )
    if max_batched < _SHARDED_DCP_TOPK_MIN_ROWS:
        return
    from vllm.distributed.device_communicators.pcie_dma_pairwise import (
        get_pcie_dma_pairwise_exchange,
    )

    num_channels = 2 if vllm_config.parallel_config.use_ubatching else 1
    dcp_group = get_dcp_group()
    for ch in range(num_channels):
        get_pcie_dma_pairwise_exchange(dcp_group, device, channel_id=ch)


def _maybe_init_dcp_pcie_sharded_workspace(
    vllm_config,
    device: torch.device,
    dcp_world_size: int,
    topk_tokens: int,
    compact: bool,
) -> None:
    """Pre-initialize PCIe IPC sharded DCP top-k workspace before KV profiling."""
    if (
        vllm_config is None
        or dcp_world_size < 2
        or topk_tokens not in (512, 1024, 2048)
        or not current_platform.is_cuda()
        or not has_cutedsl()
        or device.type != "cuda"
        or getattr(vllm_config, "scheduler_config", None) is None
    ):
        return
    from vllm.model_executor.kernels.attention.dsa.dcp_topk_pcie_sharded import (
        MAX_PCIE_SHARDED_DCP_TOPK_ROWS,
        get_pcie_sharded_dcp_topk_workspace,
    )
    from vllm.v1.attention.ops.dcp import get_dcp_workspace_max_num_tokens

    max_rows = min(
        get_dcp_workspace_max_num_tokens(vllm_config),
        MAX_PCIE_SHARDED_DCP_TOPK_ROWS,
    )
    if max_rows <= 0:
        return
    num_channels = 2 if vllm_config.parallel_config.use_ubatching else 1
    dcp_group = get_dcp_group()
    for ch in range(num_channels):
        get_pcie_sharded_dcp_topk_workspace(
            dcp_group, device, max_rows, topk_tokens, compact, channel_id=ch
        )


def _lookup_pcie_sharded_dcp_topk_workspace(
    topk_tokens: int, compact: bool, dcp_group=None
):
    from vllm.model_executor.kernels.attention.dsa.dcp_topk_pcie_sharded import (
        lookup_pcie_sharded_dcp_topk_workspace,
    )

    return lookup_pcie_sharded_dcp_topk_workspace(
        get_dcp_group() if dcp_group is None else dcp_group,
        topk_tokens,
        compact,
        channel_id=dbo_current_ubatch_id(),
    )
