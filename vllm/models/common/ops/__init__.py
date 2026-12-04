# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ops shared across model implementations."""

from .fused_qk_rmsnorm import (
    _FUSED_Q_KV_RMSNORM_KERNEL,
    fused_q_kv_rmsnorm,
    fused_q_kv_rmsnorm_fp8_quant,
)
from .fused_rms_norm_quant import (
    can_fused_rms_norm_fp8_quant,
    fused_add_rms_norm_fp8_quant,
    fused_allreduce_rms_norm_fp8_quant,
)

__all__ = [
    "_FUSED_Q_KV_RMSNORM_KERNEL",
    "can_fused_rms_norm_fp8_quant",
    "fused_add_rms_norm_fp8_quant",
    "fused_allreduce_rms_norm_fp8_quant",
    "fused_q_kv_rmsnorm",
    "fused_q_kv_rmsnorm_fp8_quant",
]
