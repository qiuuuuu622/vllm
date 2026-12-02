# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CuTe compilation and tensor launch ABI for FP8 PTPC GEMM."""

from functools import cache
from typing import TYPE_CHECKING

import cuda.bindings.driver as cuda
import cutlass.cute as cute
import torch
from cutlass import Int32, Int64
from cutlass.cute.runtime import make_fake_stream

from vllm.utils.torch_utils import current_stream

from ._fp8_ptpc_kernel import Fp8PtpcGemm
from ._fp8_ptpc_layout import TILE_M, TILE_N

if TYPE_CHECKING:
    from .fp8_ptpc_gemm import PtpcCompileKey

DEFAULT_COUNTERS = 4096


def compile_kernel(key: "PtpcCompileKey"):
    with torch.accelerator.device_index(key.device_index):
        return cute.compile(
            Fp8PtpcGemm(
                key.n,
                key.k,
                key.x_tiles,
                key.config,
                is_bf16=key.is_bf16,
                has_bias=key.has_bias,
                pdl=key.pdl,
            ),
            *(Int64(0),) * 8,
            *(Int32(1),) * 5,
            make_fake_stream(),
        )


@cache
def _default_counters(device_index: int) -> torch.Tensor:
    return torch.zeros(
        DEFAULT_COUNTERS, dtype=torch.int32, device=f"cuda:{device_index}"
    )


def launch(
    kernel,
    key: "PtpcCompileKey",
    a: torch.Tensor,
    b: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    out_dtype: torch.dtype,
    bias: torch.Tensor | None,
    counters: torch.Tensor | None,
) -> torch.Tensor:
    m, n = a.shape[0], key.n
    dev_idx, cfg, x_tiles = key.device_index, key.config, key.x_tiles
    out = torch.empty((m, n), dtype=out_dtype, device=a.device)
    if counters is None:
        n_blocks = n // (cfg.warps_n * cfg.b_tiles_n * TILE_N)
        counters = (
            _default_counters(dev_idx)
            if n_blocks <= DEFAULT_COUNTERS
            else torch.zeros(n_blocks, dtype=torch.int32, device=a.device)
        )
    partials_elems = cfg.splits * x_tiles * TILE_M * n if cfg.splits > 1 else 0
    partials = torch.empty(partials_elems, dtype=torch.float32, device=a.device)

    kernel(
        Int64(a.data_ptr()),
        Int64(b.data_ptr()),
        Int64(scale_a.data_ptr()),
        Int64(scale_b.data_ptr()),
        Int64(bias.data_ptr() if bias is not None else 0),
        Int64(out.data_ptr()),
        Int64(partials.data_ptr()),
        Int64(counters.data_ptr()),
        Int32(m),
        Int32(a.stride(0)),
        Int32(out.stride(0)),
        Int32(1 if scale_a.numel() > 1 else 0),
        Int32(1 if scale_b.numel() > 1 else 0),
        cuda.CUstream(current_stream().cuda_stream),
    )
    return out
