# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Import path of the MLA BMM for `vllm/v1/attention/ops/dcp.py`.

The b12x MXFP8 `kv_b_proj` BMM is gone and `mla_bmm` lives in
`mla_projection`; this module goes once 0rz/vllm!431 moves dcp.py there.
"""

import torch

from vllm.model_executor.layers.attention.mla_projection import mla_bmm

# dcp.py annotates its W_UV arguments with this name; they are all tensors.
B12xMxfp8BmmWeight = torch.Tensor


def slice_mla_bmm_weight(weight: torch.Tensor, start: int, end: int) -> torch.Tensor:
    """Heads [start, end) of a (N, K, V) BMM weight."""
    return weight[start:end]


__all__ = ["B12xMxfp8BmmWeight", "mla_bmm", "slice_mla_bmm_weight"]
