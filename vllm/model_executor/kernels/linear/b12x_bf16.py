# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM120 native BF16 prefill GEMM via `b12x.gemm.bf16_gemv` (`Bf16PrefillKernel`).

Routes unquantized BF16 projections with compensated FP32 Tensor Core
accumulation (router gates, compressor KV/score projections) off cuBLAS's
SM80 `cutlass_80_tensorop_bf16_s16816gemm` fallback during SM120 prefill.
"""

from __future__ import annotations

import functools
from typing import Any

import torch

import vllm.envs as envs
from vllm.platforms import current_platform
from vllm.utils.b12x import B12xWarmupUnit, get_b12x_bf16_gemv

# (out_features, in_features) -> minimum M where b12x's Bf16PrefillKernel
# is selected by `b12x.gemm.bf16_gemv._tuning.default_config`.
# Note: (384, 5120) is intentionally omitted — on SM120 CUDA 13.2,
# `torch.mm(..., out_dtype=torch.float32)` beats b12x by 1.5x-2.7x across
# M=256..2048.
SM12X_BF16_PREFILL_MIN_ROWS: dict[tuple[int, int], int] = {
    (512, 5120): 256,
    (1024, 5120): 128,
}

_PREFILL_PLAN_CACHE: dict[tuple[object, ...], Any] = {}


def _next_power_of_two(n: int) -> int:
    return 1 << max(0, (max(1, int(n)) - 1).bit_length())


@functools.cache
def is_b12x_bf16_prefill_supported() -> bool:
    """Whether `b12x.gemm.bf16_gemv` is available for SM120 prefill GEMM."""
    if (
        envs.VLLM_BATCH_INVARIANT
        or not current_platform.is_cuda()
        or not current_platform.is_device_capability_family(120)
    ):
        return False
    mod = get_b12x_bf16_gemv()
    if mod is None or not hasattr(mod, "is_supported"):
        return False
    return bool(mod.is_supported())


def supports_b12x_bf16_prefill_shape(in_features: int, out_features: int) -> bool:
    return (out_features, in_features) in SM12X_BF16_PREFILL_MIN_ROWS


def _get_bf16_prefill_plan(
    x: torch.Tensor,
    weight: torch.Tensor,
    output_dtype: torch.dtype,
    bucket_m: int,
) -> Any:
    device = x.device
    device_index = (
        device.index
        if device.index is not None
        else (torch.accelerator.current_device_index() if device.type == "cuda" else 0)
    )
    out_features, in_features = int(weight.shape[0]), int(weight.shape[1])
    out_dtype_str = str(output_dtype).removeprefix("torch.")
    key = (device_index, bucket_m, out_features, in_features, out_dtype_str)
    plan = _PREFILL_PLAN_CACHE.get(key)
    if plan is not None:
        return plan

    mod = get_b12x_bf16_gemv()
    assert mod is not None
    query = mod.GemvQuery(
        source_dtype="bfloat16",
        weight_dtype="bfloat16",
        max_rows=bucket_m,
        in_features=in_features,
        out_features=out_features,
        source_contiguous=True,
        source_aligned=True,
        weight_contiguous=True,
        weight_aligned=True,
        output_dtype=out_dtype_str,
        output_contiguous=True,
        output_aligned=True,
        bias_dtype=None,
    )
    plan = mod.plan(query)
    _PREFILL_PLAN_CACHE[key] = plan
    return plan


def b12x_bf16_prefill_gemm(
    x: torch.Tensor,
    weight: torch.Tensor,
    output_dtype: torch.dtype,
) -> torch.Tensor | None:
    """`x @ weight.T` via SM120 `b12x.gemm.bf16_gemv` prefill Tensor Core
    kernel with compensated FP32 accumulation; None when ineligible."""
    if (
        x.ndim != 2
        or weight.ndim != 2
        or x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or output_dtype not in (torch.float32, torch.bfloat16)
        or not x.is_contiguous()
        or not weight.is_contiguous()
        or x.data_ptr() % 16 != 0
        or weight.data_ptr() % 16 != 0
    ):
        return None
    m, k = int(x.shape[0]), int(x.shape[1])
    n = int(weight.shape[0])
    if int(weight.shape[1]) != k:
        return None
    min_rows = SM12X_BF16_PREFILL_MIN_ROWS.get((n, k))
    if min_rows is None or m < min_rows or not is_b12x_bf16_prefill_supported():
        return None
    mod = get_b12x_bf16_gemv()
    assert mod is not None
    plan = _get_bf16_prefill_plan(x, weight, output_dtype, _next_power_of_two(m))
    return mod.mm(x, weight, plan=plan, output_dtype=output_dtype)


class B12xBf16PrefillWarmupProvider:
    """Warmup provider for unquantized BF16 layers routed to
    `b12x_bf16_prefill_gemm`."""

    def __init__(self, output_dtype: torch.dtype) -> None:
        self.output_dtype = output_dtype

    def get_b12x_warmup_unit(
        self,
        layer: torch.nn.Module,
        token_counts: tuple[int, ...],
        output_dtype: torch.dtype,
    ) -> B12xWarmupUnit:
        del output_dtype
        weight = layer.weight
        n, k = int(weight.shape[0]), int(weight.shape[1])
        device = torch.device(weight.device)
        min_rows = SM12X_BF16_PREFILL_MIN_ROWS.get((n, k), 1 << 30)
        target_dtype = self.output_dtype

        def compile() -> None:
            if not is_b12x_bf16_prefill_supported():
                return
            buckets = sorted(
                {_next_power_of_two(t) for t in token_counts if t >= min_rows}
            )
            for tokens in buckets:
                source = torch.zeros((tokens, k), dtype=torch.bfloat16, device=device)
                b12x_bf16_prefill_gemm(source, weight, target_dtype)

        return B12xWarmupUnit(
            name="BF16-Prefill",
            key=(type(self), device, k, n, target_dtype),
            compile=compile,
        )
