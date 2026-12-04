# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import functools
import logging
import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Literal

import torch

from ._ll_router_common import (
    current_cuda_stream,
    cute_context,
    is_cutedsl_available,
    make_fake_gemm_tensors,
    use_pdl,
    validate_common_gemm_inputs,
)

logger = logging.getLogger(__name__)


def is_available() -> bool:
    return is_cutedsl_available("ll_bf16_gemm")


# Default configs
_DEFAULT_DOTPROD_BS = 128
_DEFAULT_DOTPROD_MAX_M = 4
_DEFAULT_SPLITK_CONFIG = (6, 4)

# ll_bf16 router shapes covered by warmup/tuning:
# (4096, 256)  # DSV4-Flash
# (6144, 256)  # GLM5.2
# (7168, 256)  # DSV3.2
# (7168, 384)  # DSV4-Pro
# (4096, 288)  # GLM5.3-Flash

# SM100f-specific tuned configs
_SM100F_TUNED_DOTPROD_BS: dict[tuple[int, int], dict[int, int]] = {
    (6144, 256): {M: 256 for M in (1, 3, 4)},
}
_SM100F_TUNED_SPLITK_CONFIGS: dict[tuple[int, int], dict[int, tuple[int, int]]] = {
    (4096, 256): {
        **{M: (8, 5) for M in (5, 8)},
        9: (8, 2),
    },
    (5120, 1792): {M: (2, 4) for M in range(5, 17)},
    (5120, 3584): {M: (2, 4) for M in range(5, 17)},
    (7168, 256): {14: (8, 2)},
    (6144, 256): {M: (8, 2) for M in (9, 12, 16)},
    (7168, 384): {M: (7, 5) for M in (13, 16)},
}

# SM12x tuned configs (RTX PRO 6000). Six-stage split-K exceeds the SM12x
# shared memory, and splits that overflow the SM count lose to two.
_SM120F_DEFAULT_SPLITK_CONFIG = (2, 4)
# Wide-N BF16 LM head projections (vocab shards N >= 8192) already launch
# 512+ N-tiles across SM120's 188 SMs, so split_k=1 avoids cluster reduction
# overhead while num_stages=2 keeps 2 CTAs/SM (~37 KiB SMEM). Capped at
# 2 <= M <= 16 (single tile_m=16; cuBLAS is faster at M=1) so the weight
# matrix is never streamed twice.
SM12X_LM_HEAD_MAX_M = 16
SM12X_LM_HEAD_MIN_N = 8192
SM12X_LM_HEAD_MIN_K = 2048
_SM120F_LM_HEAD_SPLITK_CONFIG = (1, 2)
_SM120F_TUNED_DOTPROD_BS: dict[tuple[int, int], dict[int, int]] = {
    (5120, 32): {M: 128 for M in range(5, 9)},
}
_SM120F_TUNED_SPLITK_CONFIGS: dict[tuple[int, int], dict[int, tuple[int, int]]] = {
    # DSv4.1-Flash router: without a K split from 81 rows, with two stages
    # (three CTAs an SM) from 177; 13-33% faster than (2, 4) there.
    (5120, 256): {
        **{M: (4, 4) for M in range(9, 17)},
        **{M: (1, 5) for M in range(81, 177)},
        **{M: (1, 2) for M in range(177, 369)},
    },
    (5120, 32): {M: (4, 4) for M in range(9, 65)},
    (5120, 384): {
        **{M: (4, 4) for M in range(9, 17)},
        **{M: (1, 5) for M in range(81, 177)},
        **{M: (1, 2) for M in range(177, 257)},
    },
    # GLM-5.3-Flash router (RTX 6000D): one K split above 64 rows (7.1 vs 9.6 us
    # for (2, 4) at 96); cuBLAS wins from 128 rows, so the table stops at 96.
    (4096, 288): {M: (1, 4) for M in range(65, 97)},
    (512, 128): {M: (1, 4) for M in range(9, 65)},
}

# SM90-specific tuned configs
_SM90_TUNED_DOTPROD_BS: dict[tuple[int, int], dict[int, int]] = {
    (4096, 256): {M: 256 for M in (1, 3)},
    (7168, 384): {M: 256 for M in (1, 2)},
}
_SM90_TUNED_SPLITK_CONFIGS: dict[tuple[int, int], dict[int, tuple[int, int]]] = {
    (4096, 256): {
        **{M: (8, 2) for M in range(5, 8)},
        **{M: (8, 5) for M in range(10, 12)},
        **{M: (8, 2) for M in (13, 16)},
        **{M: (8, 5) for M in (14, 15)},
    },
    (7168, 256): {8: (6, 5)},
    (6144, 256): {M: (8, 2) for M in (9, 11)},
    (7168, 384): {
        **{M: (8, 2) for M in (6, 8, 12)},
        **{M: (7, 5) for M in (7, 9, 10, 11, 13, 14, 15, 16)},
    },
}


def _arch_tuned_configs() -> tuple[
    dict[tuple[int, int], dict[int, int]],
    dict[tuple[int, int], dict[int, tuple[int, int]]],
    tuple[int, int],
]:
    """Tuned dot-product block sizes, tuned split-K configs and the default
    split-K config of the current GPU."""
    from vllm.platforms import current_platform

    if current_platform.is_device_capability_family(100):
        return (
            _SM100F_TUNED_DOTPROD_BS,
            _SM100F_TUNED_SPLITK_CONFIGS,
            _DEFAULT_SPLITK_CONFIG,
        )
    if current_platform.is_device_capability(90):
        return (
            _SM90_TUNED_DOTPROD_BS,
            _SM90_TUNED_SPLITK_CONFIGS,
            _DEFAULT_SPLITK_CONFIG,
        )
    if current_platform.is_device_capability_family(120):
        return (
            _SM120F_TUNED_DOTPROD_BS,
            _SM120F_TUNED_SPLITK_CONFIGS,
            _SM120F_DEFAULT_SPLITK_CONFIG,
        )
    return {}, {}, _DEFAULT_SPLITK_CONFIG


class LLBf16Gemm:
    @dataclass(frozen=True, slots=True)
    class CompileKey:
        backend: Literal["dotprod", "splitk"]
        M: int = 0
        K: int = 0
        bs: int = 0
        split_k: int = 0
        num_stages: int = 0
        output_dtype: torch.dtype = torch.float32

    def __init__(self, *, prefetch_pdl_weights: bool = False) -> None:
        self._prefetch_pdl_weights = prefetch_pdl_weights
        # M and K are compile-time constants for dot-product.
        self._compiled_cache: dict[tuple[int, int, int, torch.dtype], Any] = {}
        # Split-K is shape-dynamic; both caches distinguish output dtype.
        self._splitk_cache: dict[tuple[int, int, torch.dtype], Any] = {}

    def dispatch(
        self, *, M: int, K: int, N: int, output_dtype: torch.dtype = torch.float32
    ) -> CompileKey:
        from vllm.platforms import current_platform

        tuned_bs, tuned_splitk, default_splitk = _arch_tuned_configs()
        splitk = tuned_splitk.get((K, N), {}).get(M)
        bs = tuned_bs.get((K, N), {}).get(M)
        # A tuned config of either kernel takes precedence over the defaults.
        if splitk is None and (
            bs is not None or M <= _DEFAULT_DOTPROD_MAX_M or K < 2048
        ):
            return self.CompileKey(
                backend="dotprod",
                M=M,
                K=K,
                bs=bs or _DEFAULT_DOTPROD_BS,
                output_dtype=output_dtype,
            )

        if (
            splitk is None
            and current_platform.is_device_capability_family(120)
            and N >= SM12X_LM_HEAD_MIN_N
            and K >= SM12X_LM_HEAD_MIN_K
            and M <= SM12X_LM_HEAD_MAX_M
        ):
            split_k, num_stages = _SM120F_LM_HEAD_SPLITK_CONFIG
        else:
            split_k, num_stages = splitk or default_splitk
        return self.CompileKey(
            backend="splitk",
            split_k=split_k,
            num_stages=num_stages,
            output_dtype=output_dtype,
        )

    def get_warmup_keys(
        self,
        *,
        shapes: Iterable[tuple[int, int]],
        m_values: Iterable[int],
        output_dtype: torch.dtype = torch.float32,
    ) -> list[CompileKey]:
        return list(
            dict.fromkeys(
                self.dispatch(M=M, K=K, N=N, output_dtype=output_dtype)
                for K, N in shapes
                for M in m_values
            )
        )

    @staticmethod
    def _fake_gemm_tensors(*, M, K, N, divisibility: int, output_dtype: torch.dtype):
        return make_fake_gemm_tensors(
            M=M,
            K=K,
            N=N,
            a_dtype=torch.bfloat16,
            b_dtype=torch.bfloat16,
            divisibility=divisibility,
            output_dtype=output_dtype,
        )

    def _compile_splitk(self, compile_key: CompileKey) -> None:
        cute, _ = cute_context()
        from cutlass import BFloat16, Float32

        from ._ll_bf16_splitk import LLBf16SplitK

        hidden_states, router_weight, output = self._fake_gemm_tensors(
            M=cute.sym_int(),
            K=cute.sym_int(),
            N=cute.sym_int(),
            divisibility=8,
            output_dtype=compile_key.output_dtype,
        )
        gemm = LLBf16SplitK(
            out_dtype=BFloat16
            if compile_key.output_dtype == torch.bfloat16
            else Float32,
            tile_n=16,
            tile_k=256,
            num_stages=compile_key.num_stages,
            num_dma_warps=4,
            split_k=compile_key.split_k,
            use_pdl=use_pdl(),
        )
        compiled = cute.compile(
            gemm,
            hidden_states,
            router_weight,
            output,
            current_cuda_stream(),
            options="--enable-tvm-ffi",
        )
        self._splitk_cache[
            (compile_key.split_k, compile_key.num_stages, compile_key.output_dtype)
        ] = compiled
        logger.debug(
            "Compiled ll_bf16_splitk: sk=%d ns=%d",
            compile_key.split_k,
            compile_key.num_stages,
        )

    def _compile_dotprod(self, compile_key: CompileKey) -> None:
        cute, _ = cute_context()
        from ._ll_bf16_dotprod import LLBf16Dotprod

        N = cute.sym_int()
        stride_divisibility = math.gcd(8, compile_key.K)
        hidden_states, router_weight, output = self._fake_gemm_tensors(
            M=compile_key.M,
            K=compile_key.K,
            N=N,
            divisibility=stride_divisibility,
            output_dtype=compile_key.output_dtype,
        )
        gemm = LLBf16Dotprod(
            k=compile_key.K,
            bs=compile_key.bs,
            use_pdl=use_pdl(),
            prefetch_pdl_weights=self._prefetch_pdl_weights,
        )
        compiled = cute.compile(
            gemm,
            hidden_states,
            router_weight,
            output,
            compile_key.M,
            compile_key.K,
            1,  # runtime N placeholder for fake-tensor compile
            current_cuda_stream(),
            options="--enable-tvm-ffi --ptxas-options -maxrregcount=64",
        )
        self._compiled_cache[
            (compile_key.M, compile_key.K, compile_key.bs, compile_key.output_dtype)
        ] = compiled
        logger.debug(
            "Compiled ll_bf16_dotprod: M=%d, K=%d, bs=%d",
            compile_key.M,
            compile_key.K,
            compile_key.bs,
        )

    def compile(self, compile_key: CompileKey) -> None:
        if compile_key.backend == "splitk":
            splitk_cache_key = (
                compile_key.split_k,
                compile_key.num_stages,
                compile_key.output_dtype,
            )
            if splitk_cache_key not in self._splitk_cache:
                self._compile_splitk(compile_key)
            return

        dotprod_cache_key = (
            compile_key.M,
            compile_key.K,
            compile_key.bs,
            compile_key.output_dtype,
        )
        if dotprod_cache_key not in self._compiled_cache:
            self._compile_dotprod(compile_key)

    def warmup(
        self,
        *,
        shapes: Iterable[tuple[int, int]],
        m_values: Iterable[int],
        output_dtype: torch.dtype = torch.float32,
    ) -> None:
        from vllm.model_executor.warmup.scheduler import (
            estimate_shape_compile_weight,
            schedule_warmup_items_for_rank,
        )

        compile_keys = self.get_warmup_keys(
            shapes=shapes, m_values=m_values, output_dtype=output_dtype
        )
        for compile_key in schedule_warmup_items_for_rank(
            compile_keys,
            weight_fn=estimate_shape_compile_weight,
        ):
            self.compile(compile_key)

    @staticmethod
    def _validate_inputs(
        hidden_states: torch.Tensor,
        router_weight: torch.Tensor,
        output_dtype: torch.dtype,
    ) -> None:
        if (
            hidden_states.dtype != torch.bfloat16
            or router_weight.dtype != torch.bfloat16
        ):
            raise ValueError("hidden_states and router_weight must have dtype=bfloat16")
        # Kernels use vectorized bf16 loads and require 16-byte row alignment.
        validate_common_gemm_inputs(
            hidden_states,
            router_weight,
            output_dtype,
            op_name="ll_bf16_gemm",
            k_multiple=8,
            output_dtypes=(torch.float32, torch.bfloat16),
        )

    def __call__(
        self,
        hidden_states: torch.Tensor,  # [M, K] bf16
        router_weight: torch.Tensor,  # [N, K] bf16
        output_dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:  # [M, N]
        self._validate_inputs(hidden_states, router_weight, output_dtype)

        M, K = hidden_states.shape
        N = router_weight.shape[0]
        compile_key = self.dispatch(M=M, K=K, N=N, output_dtype=output_dtype)
        if compile_key.backend == "splitk":
            splitk_cache_key = (
                compile_key.split_k,
                compile_key.num_stages,
                compile_key.output_dtype,
            )
            if splitk_cache_key not in self._splitk_cache:
                self.compile(compile_key)
            kernel = self._splitk_cache[splitk_cache_key]
        else:
            dotprod_cache_key = (
                compile_key.M,
                compile_key.K,
                compile_key.bs,
                compile_key.output_dtype,
            )
            if dotprod_cache_key not in self._compiled_cache:
                self.compile(compile_key)
            kernel = self._compiled_cache[dotprod_cache_key]

        stream = current_cuda_stream()
        output = torch.empty(M, N, dtype=output_dtype, device=hidden_states.device)
        if compile_key.backend == "splitk":
            kernel(hidden_states, router_weight, output, stream, 1.0)
        else:
            kernel(hidden_states, router_weight, output, N, stream)
        return output


ll_bf16_gemm_kernel = LLBf16Gemm()
ll_bf16_gemm_c1_pdl_kernel = LLBf16Gemm(prefetch_pdl_weights=True)


def ll_bf16_gemm(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
    output_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    kernel = (
        ll_bf16_gemm_c1_pdl_kernel
        if hidden_states.shape[0] == 1
        else ll_bf16_gemm_kernel
    )
    return kernel(hidden_states, router_weight, output_dtype)


# Largest `M * N` (and M) of a decode GEMM that `low_batch_bf16_gemm` takes;
# above it cuBLAS catches up on SM12x.
_LOW_BATCH_MAX_MN = 16 * 1024
_LOW_BATCH_MAX_M = 64
# `(K, N)` of the layers that call `low_batch_bf16_gemm`, compiled at warmup.
_low_batch_shapes: set[tuple[int, int]] = set()
_low_batch_shape_dtypes: dict[tuple[int, int], set[torch.dtype]] = {}


def register_low_batch_shape(
    k: int,
    n: int,
    output_dtype: torch.dtype | None = None,
) -> None:
    """Have the kernel warmup compile `low_batch_bf16_gemm` for `(K, N)`.

    When `output_dtype` is omitted, both FP32 and BF16 output variants are
    queued for warmup so callers using either dtype avoid first-call JIT.
    """
    shape = (k, n)
    _low_batch_shapes.add(shape)
    dtypes = _low_batch_shape_dtypes.setdefault(shape, set())
    if output_dtype is None:
        dtypes.update((torch.float32, torch.bfloat16))
    else:
        dtypes.add(output_dtype)


def low_batch_shapes() -> tuple[tuple[int, int], ...]:
    return tuple(sorted(_low_batch_shapes)) if _low_batch_supported() else ()


def low_batch_warmup_shapes_by_dtype() -> dict[
    torch.dtype, tuple[tuple[int, int], ...]
]:
    """Registered low-batch `(K, N)` shapes grouped by requested output dtype."""
    if not _low_batch_supported():
        return {}
    by_dtype: dict[torch.dtype, set[tuple[int, int]]] = {}
    for shape in _low_batch_shapes:
        dtypes = _low_batch_shape_dtypes.get(shape) or (
            torch.float32,
            torch.bfloat16,
        )
        for dtype in dtypes:
            by_dtype.setdefault(dtype, set()).add(shape)
    return {dtype: tuple(sorted(shapes)) for dtype, shapes in by_dtype.items()}


@functools.cache
def _low_batch_supported() -> bool:
    import vllm.envs as envs
    from vllm.platforms import current_platform

    return (
        current_platform.is_cuda()
        and current_platform.is_device_capability_family(120)
        and not envs.VLLM_BATCH_INVARIANT
        and is_available()
    )


def low_batch_bf16_gemm(
    x: torch.Tensor,
    weight: torch.Tensor,
    output_dtype: torch.dtype,
) -> torch.Tensor | None:
    """`x @ weight.T` with FP32 accumulation for decode-sized BF16 projections
    on SM12x, where cuBLAS runs SM80 WMMA split-K kernels several times slower;
    None when the shape or the inputs do not fit the ll_bf16 kernels."""
    M, K = x.shape if x.dim() == 2 else (0, 0)
    N = weight.shape[0]
    if (
        not 0 < M <= _LOW_BATCH_MAX_M
        or M * N > _LOW_BATCH_MAX_MN
        or K % 8
        or x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or not x.is_contiguous()
        or not weight.is_contiguous()
        or not _low_batch_supported()
    ):
        return None
    return ll_bf16_gemm(x, weight, output_dtype)


def supports_sm12x_ll_bf16_lm_head(k: int, n: int) -> bool:
    """Whether `(K, N)` is eligible for SM12x low-batch `ll_bf16` LM head."""
    return (
        _low_batch_supported()
        and n >= SM12X_LM_HEAD_MIN_N
        and n % 16 == 0
        and k >= SM12X_LM_HEAD_MIN_K
        and k % 256 == 0
    )


def low_batch_bf16_lm_head(
    x: torch.Tensor,
    weight: torch.Tensor,
    output_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor | None:
    """SM12x low-batch unquantized BF16 LM head (`2 <= M <= 16`) via `ll_bf16`,
    preserving cuBLAS at `M=1` while avoiding cuBLAS's SM80
    `cutlass_80_wmma_tensorop_bf16` 32x32_64x1 fallback."""
    M, K = x.shape if x.dim() == 2 else (0, 0)
    N = weight.shape[0]
    if (
        not 2 <= M <= SM12X_LM_HEAD_MAX_M
        or x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or not x.is_cuda
        or not weight.is_cuda
        or not x.is_contiguous()
        or not weight.is_contiguous()
        or x.data_ptr() % 16 != 0
        or weight.data_ptr() % 16 != 0
        or not supports_sm12x_ll_bf16_lm_head(K, N)
    ):
        return None
    return ll_bf16_gemm(x, weight, output_dtype)
