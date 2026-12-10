# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DCP aggregation workspace lookup."""

from typing import TYPE_CHECKING

import torch

import vllm.envs as envs
from vllm.distributed import (
    get_dcp_group,
)

if TYPE_CHECKING:
    from vllm.model_executor.kernels.attention.dsa.dcp_topk_direct import (
        DirectDCPTopKWorkspace,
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
