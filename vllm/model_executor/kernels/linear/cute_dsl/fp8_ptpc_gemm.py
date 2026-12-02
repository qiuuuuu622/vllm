# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host dispatch and registered warmup for SM120 FP8 PTPC GEMM."""

import functools
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

import vllm.envs as envs
from vllm.model_executor.warmup.jit_warmup import VllmJitKernel
from vllm.platforms import current_platform

from ._fp8_ptpc_config import default_config, max_rows_for_shape
from ._fp8_ptpc_layout import K_TILE, TILE_M, TILE_N, PtpcConfig


@functools.cache
def is_fp8_ptpc_gemm_supported() -> bool:
    return current_platform.is_cuda() and current_platform.is_device_capability_family(
        120
    )


@functools.cache
def _is_pdl_supported() -> bool:
    return current_platform.is_arch_support_pdl()


def can_use_fp8_ptpc_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    out_dtype: torch.dtype,
    bias: torch.Tensor | None = None,
) -> bool:
    if not is_fp8_ptpc_gemm_supported() or envs.VLLM_BATCH_INVARIANT:
        return False
    if (
        a.dtype != torch.float8_e4m3fn
        or b.dtype != torch.float8_e4m3fn
        or scale_a.dtype != torch.float32
        or scale_b.dtype != torch.float32
        or out_dtype not in (torch.bfloat16, torch.float16)
    ):
        return False
    m, k = a.shape
    bk, n = b.shape
    if bk != k or m <= 0 or m > max_rows_for_shape(n, k):
        return False
    if n % TILE_N != 0 or k % (2 * K_TILE) != 0:
        return False
    if (
        a.stride(1) != 1
        or a.stride(0) % 16 != 0
        or a.data_ptr() % 16 != 0
        or b.stride(0) != 1
        or b.stride(1) != k
        or b.data_ptr() % 16 != 0
        or not scale_a.is_contiguous()
        or not scale_b.is_contiguous()
        or (scale_b.numel() > 1 and scale_b.data_ptr() % 16 != 0)
    ):
        return False
    if bias is not None and (
        bias.dtype != out_dtype
        or bias.numel() != n
        or not bias.is_contiguous()
        or bias.data_ptr() % 8 != 0
    ):
        return False
    x_tiles = (m + TILE_M - 1) // TILE_M
    return default_config(n, k, x_tiles, a.device.index) is not None


@dataclass(frozen=True, slots=True)
class PtpcCompileKey:
    device_index: int
    n: int
    k: int
    x_tiles: int
    config: PtpcConfig
    is_bf16: bool
    has_bias: bool
    pdl: bool


class Fp8PtpcKernel(VllmJitKernel[PtpcCompileKey]):
    CompileKey = PtpcCompileKey

    def __init__(self) -> None:
        super().__init__()
        self._launch: Callable[..., torch.Tensor] | None = None
        self._dispatch_cache: dict[
            tuple[int, int, int, int, bool, bool],
            tuple[Any, PtpcConfig],
        ] = {}

    def dispatch(
        self,
        *,
        device_index: int,
        n: int,
        k: int,
        x_tiles: int,
        config: PtpcConfig,
        out_dtype: torch.dtype,
        has_bias: bool,
        pdl: bool,
    ) -> PtpcCompileKey:
        return self.CompileKey(
            device_index=device_index,
            n=n,
            k=k,
            x_tiles=x_tiles,
            config=config,
            is_bf16=out_dtype == torch.bfloat16,
            has_bias=has_bias,
            pdl=pdl,
        )

    def get_warmup_keys(
        self,
        *,
        device_index: int,
        n: int,
        k: int,
        out_dtype: torch.dtype,
        has_bias: bool,
    ) -> list[PtpcCompileKey]:
        if envs.VLLM_BATCH_INVARIANT or not is_fp8_ptpc_gemm_supported():
            return []
        pdl = _is_pdl_supported()
        keys = []
        for x_tiles in range(1, max_rows_for_shape(n, k) // TILE_M + 1):
            cfg = default_config(n, k, x_tiles, device_index)
            if cfg is not None:
                keys.append(
                    self.dispatch(
                        device_index=device_index,
                        n=n,
                        k=k,
                        x_tiles=x_tiles,
                        config=cfg,
                        out_dtype=out_dtype,
                        has_bias=has_bias,
                        pdl=pdl,
                    )
                )
        return keys

    def compile(self, compile_key: PtpcCompileKey) -> None:
        if compile_key not in self._compiled_cache:
            from ._fp8_ptpc_runtime import compile_kernel

            self._compiled_cache[compile_key] = compile_kernel(compile_key)

    def run(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        scale_a: torch.Tensor,
        scale_b: torch.Tensor,
        out_dtype: torch.dtype,
        bias: torch.Tensor | None,
        counters: torch.Tensor | None,
    ) -> torch.Tensor:
        launch = self._launch
        if launch is None:
            from ._fp8_ptpc_runtime import launch as runtime_launch

            self._launch = launch = runtime_launch

        m, k = a.shape
        n = b.shape[1]
        dev_idx = a.device.index
        x_tiles = (m + TILE_M - 1) // TILE_M
        dispatch_key = (
            dev_idx,
            n,
            k,
            x_tiles,
            out_dtype == torch.bfloat16,
            bias is not None,
        )
        entry = self._dispatch_cache.get(dispatch_key)
        if entry is None:
            cfg = default_config(n, k, x_tiles, dev_idx)
            assert cfg is not None
            key = self.dispatch(
                device_index=dev_idx,
                n=n,
                k=k,
                x_tiles=x_tiles,
                config=cfg,
                out_dtype=out_dtype,
                has_bias=bias is not None,
                pdl=_is_pdl_supported(),
            )
            entry = (self._get_or_compile(key), cfg)
            self._dispatch_cache[dispatch_key] = entry
        compiled, cfg = entry
        return launch(
            compiled,
            dev_idx,
            n,
            x_tiles,
            cfg,
            a,
            b,
            scale_a,
            scale_b,
            out_dtype,
            bias,
            counters,
        )


fp8_ptpc_kernel = Fp8PtpcKernel()


def fp8_ptpc_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    out_dtype: torch.dtype,
    bias: torch.Tensor | None = None,
    counters: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run small-M W8A8 FP8 GEMM on column-major `b [K, N]`."""
    return fp8_ptpc_kernel.run(a, b, scale_a, scale_b, out_dtype, bias, counters)
