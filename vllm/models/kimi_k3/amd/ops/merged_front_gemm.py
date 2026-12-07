# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tuned FlyDSL FP32 GEMM dispatch for Kimi-K3 merged MoE front projection.

`KimiMoE._merged_front_core` computes `[M, 7168] @ [6016, 7168]^T -> FP32`
(concatenating shared `gate_up_proj` [1536], router `gate` [896], and
`routed_expert_down_proj` [3584]) before `aiter.ops.triton.moe.moe_situ_epilogue`.

On 256-CU gfx950 (MI350X/MI355X), `torch.mm(..., out_dtype=torch.float32)`
dispatches to hipBLASLt kernels that under-utilize HBM bandwidth at decode
batch sizes `M <= 160`. FlyDSL's `flydsl_hgemm` supports direct FP32 output
accumulation (`out_dtype=torch.float32`) with `b_non_temporal=True`, keeping
exact FP32 router logits while reading the 86 MB weight matrix once per call
(`num_pid_m == 1`, `ceil(6016 / 96) * 4 == 252` CTAs across 256 CUs).
"""

import functools
import inspect
from collections.abc import Callable
from typing import NamedTuple

import torch

from vllm import envs
from vllm._aiter_ops import rocm_aiter_ops

MERGED_FRONT_N = 6016
MERGED_FRONT_K = 7168
MERGED_FRONT_FLYDSL_MAX_TOKENS = 160
_EXPECTED_CU_COUNT = 256
_DMA_ALIGNMENT_BYTES = 16


class _FlyDSLFp32Config(NamedTuple):
    max_tokens: int
    block_m: int
    block_n: int
    block_k: int
    stages: int
    split_k: int
    m_waves: int
    n_waves: int
    k_waves: int


# Tuned on 256-CU gfx950 for [M, 7168] x [6016, 7168]^T -> FP32 under cold-MALL
# CUDA Graph replay. Above 160 tokens hipBLASLt (torch.mm out_dtype=float32) wins.
_FLYDSL_FP32_CONFIGS: tuple[_FlyDSLFp32Config, ...] = (
    _FlyDSLFp32Config(16, 16, 96, 128, 4, 4, 1, 2, 1),
    _FlyDSLFp32Config(32, 32, 96, 64, 6, 4, 2, 2, 1),
    _FlyDSLFp32Config(48, 48, 96, 128, 4, 4, 1, 2, 1),
    _FlyDSLFp32Config(64, 64, 96, 128, 4, 4, 2, 2, 1),
    _FlyDSLFp32Config(96, 96, 96, 64, 4, 4, 2, 2, 1),
    _FlyDSLFp32Config(128, 128, 96, 64, 4, 4, 2, 2, 1),
    _FlyDSLFp32Config(160, 160, 96, 64, 4, 4, 2, 2, 1),
)


def select_merged_front_flydsl_config(
    num_tokens: int,
) -> _FlyDSLFp32Config | None:
    """Return the tuned FlyDSL FP32 tile config for `num_tokens`, or None."""
    if num_tokens <= 0 or num_tokens > MERGED_FRONT_FLYDSL_MAX_TOKENS:
        return None
    for cfg in _FLYDSL_FP32_CONFIGS:
        if num_tokens <= cfg.max_tokens:
            return cfg
    return None


@functools.cache
def _get_flydsl_hgemm() -> Callable[..., torch.Tensor] | None:
    """Return AITER's `flydsl_hgemm` if it supports FP32 output and BNT loads."""
    try:
        from aiter.ops.flydsl.gemm_kernels import flydsl_hgemm
    except ImportError:
        return None
    params = inspect.signature(flydsl_hgemm).parameters
    if "out_dtype" not in params or "b_non_temporal" not in params:
        return None
    return flydsl_hgemm


@functools.cache
def _is_256cu_gfx950(device_index: int) -> bool:
    """Whether `device_index` is a 256-CU gfx950 GPU."""
    from vllm.platforms.rocm import on_gfx950

    if not on_gfx950():
        return False
    props = torch.cuda.get_device_properties(device_index)
    return int(props.multi_processor_count) == _EXPECTED_CU_COUNT


def can_use_flydsl_fp32_merged_front(
    hidden_states: torch.Tensor,
    merged_front_weight: torch.Tensor,
) -> bool:
    """Whether `[M, 7168] @ [6016, 7168]^T -> FP32` should run on FlyDSL."""
    if (
        envs.VLLM_BATCH_INVARIANT
        or not rocm_aiter_ops.is_linear_enabled()
        or _get_flydsl_hgemm() is None
    ):
        return False
    if hidden_states.dim() != 2 or merged_front_weight.dim() != 2:
        return False
    if (
        hidden_states.dtype != torch.bfloat16
        or merged_front_weight.dtype != torch.bfloat16
    ):
        return False
    if (
        hidden_states.device.type != "cuda"
        or merged_front_weight.device != hidden_states.device
    ):
        return False
    num_tokens, hidden_size = hidden_states.shape
    if (
        not (0 < num_tokens <= MERGED_FRONT_FLYDSL_MAX_TOKENS)
        or hidden_size != MERGED_FRONT_K
        or tuple(merged_front_weight.shape) != (MERGED_FRONT_N, MERGED_FRONT_K)
    ):
        return False
    if (
        not hidden_states.is_contiguous()
        or not merged_front_weight.is_contiguous()
        or hidden_states.data_ptr() % _DMA_ALIGNMENT_BYTES != 0
        or merged_front_weight.data_ptr() % _DMA_ALIGNMENT_BYTES != 0
    ):
        return False
    device_index = hidden_states.device.index
    if device_index is None:
        return False
    return _is_256cu_gfx950(device_index)


def merged_front_fp32_gemm(
    hidden_states: torch.Tensor,
    merged_front_weight: torch.Tensor,
) -> torch.Tensor:
    """Compute `hidden_states @ merged_front_weight.T` with FP32 output.

    Uses tuned FlyDSL FP32 kernels with non-temporal weight loads for
    `1 <= M <= 160` on 256-CU gfx950, and falls back to `torch.mm` elsewhere.
    """
    if can_use_flydsl_fp32_merged_front(hidden_states, merged_front_weight):
        cfg = select_merged_front_flydsl_config(hidden_states.shape[0])
        flydsl_hgemm = _get_flydsl_hgemm()
        if cfg is not None and flydsl_hgemm is not None:
            return flydsl_hgemm(
                hidden_states,
                merged_front_weight,
                block_m=cfg.block_m,
                block_n=cfg.block_n,
                block_k=cfg.block_k,
                stages=cfg.stages,
                split_k=cfg.split_k,
                m_waves=cfg.m_waves,
                n_waves=cfg.n_waves,
                k_waves=cfg.k_waves,
                group_m=0,
                b_non_temporal=True,
                policy="ft",
                out_dtype=torch.float32,
            )
    return torch.mm(
        hidden_states, merged_front_weight.t(), out_dtype=torch.float32
    )
