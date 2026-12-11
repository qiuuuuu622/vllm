# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Runtime strategy policy and analytical defaults for MLA DCP collectives."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import torch

from vllm.distributed.device_communicators.pcie_ipc_envelope import StrategyCurve

A2AVUpProjStrategy = Literal["v_first", "latent_first"]
_VALID_A2A = frozenset({"v_first", "latent_first"})

# Analytical roofline/byte fallback used only when startup calibration has not
# run (e.g. CPU unit tests or ROCm). Never a raw token count ignoring H / L / V /
# dtype: v_first saves (N-1)*H_local*B*(L-V)*itemsize collective bytes while
# reading (N-1)*H_local*L*V*itemsize extra W_UV HBM bytes:
#   B * (L - V) * (HBM_BW / COMM_BW) >= L * V.
_DEFAULT_HBM_TO_COMM_BW_RATIO = 32


def default_v_first_preferred(
    *, num_tokens: int, head_dim_l: int, v_head_dim: int
) -> bool:
    """Roofline analytical fallback for up-projecting W_UV before collective."""
    return (
        num_tokens > 0
        and 0 < v_head_dim < head_dim_l
        and num_tokens * (head_dim_l - v_head_dim) * _DEFAULT_HBM_TO_COMM_BW_RATIO
        >= head_dim_l * v_head_dim
    )


def default_a2a_v_up_proj_strategy(
    *, num_tokens: int, head_dim_l: int, v_head_dim: int
) -> A2AVUpProjStrategy:
    """Uncalibrated physics-based strategy for `dcp_a2a_v_up_proj_lse_reduce`."""
    return (
        "v_first"
        if default_v_first_preferred(
            num_tokens=num_tokens, head_dim_l=head_dim_l, v_head_dim=v_head_dim
        )
        else "latent_first"
    )


@dataclass
class DCPCombinePolicy:
    """Runtime routing policy for the MLA DCP All-to-All combine."""

    group: Any
    total_heads: int
    head_dim_l: int
    v_head_dim: int | None
    query_head_dim: int
    output_dtype: torch.dtype
    query_dtype: torch.dtype
    a2a_v_up_proj: StrategyCurve[A2AVUpProjStrategy] | None = None

    @property
    def calibrated(self) -> bool:
        return self.a2a_v_up_proj is not None

    def select_a2a_v_up_proj(self, num_tokens: int) -> A2AVUpProjStrategy:
        if self.a2a_v_up_proj is not None:
            return self.a2a_v_up_proj.lookup(num_tokens)
        return default_a2a_v_up_proj_strategy(
            num_tokens=num_tokens,
            head_dim_l=self.head_dim_l,
            v_head_dim=self.v_head_dim or 0,
        )

    def apply_calibrated(self, payload: dict[str, Any]) -> bool:
        a2a = StrategyCurve.from_list(
            payload.get("a2a_v_up_proj"), lambda v: v in _VALID_A2A
        )
        if a2a is None:
            return False
        self.a2a_v_up_proj = a2a
        return True

    def to_cache_payload(self) -> dict[str, Any]:
        if self.a2a_v_up_proj is None:
            return {}
        return {"a2a_v_up_proj": self.a2a_v_up_proj.to_list()}
