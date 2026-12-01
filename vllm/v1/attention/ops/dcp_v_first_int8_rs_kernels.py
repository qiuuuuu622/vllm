# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Coalesced multi-head Stage-1 Triton scatter kernels for INT8 DCP ReduceScatter."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

import torch

from vllm.model_executor.warmup.jit_warmup import kernel_launcher
from vllm.model_executor.warmup.jit_warmup_triton_helper import (
    LaunchSpec,
    TritonWarmupTensor,
    VllmTritonJitKernel,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.v1.attention.ops.dcp_v_first_int8_rs_barrier import _resolve_mla_warmup_dims
from vllm.v1.attention.ops.dcp_v_first_int8_rs_lse import (
    _current_dcp_rank,
    _lse_weight_tile,
    _next_power_of_2,
    _quantize_rows_int8,
)


def _scatter_h_tile(h_local: int) -> int:
    return min(_next_power_of_2(h_local), 8)


@triton.jit(
    do_not_specialize=[
        "v_stride_h",
        "v_stride_b",
        "lse_stride_w",
        "lse_stride_b",
        "lse_stride_h",
        "max_tokens",
    ]
)
def _fused_lse_int8_scatter_kernel(
    v_ptr,
    lses_ptr,
    peer_data_ptrs,
    peer_scale_ptrs,
    write_seq,
    lse_write_seq,
    v_stride_h,
    v_stride_b,
    lse_stride_w,
    lse_stride_b,
    lse_stride_h,
    max_tokens,
    MY_RANK: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
    W_POW2: tl.constexpr,
    H_LOCAL: tl.constexpr,
    H_TILE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    IS_BASE_E: tl.constexpr,
    HIERARCHICAL: tl.constexpr,
    USE_IPC_LSE: tl.constexpr,
    launch_pdl: tl.constexpr,
):
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    h_tile_id = tl.program_id(0).to(tl.int64)
    owner = tl.program_id(1).to(tl.int64)
    b = tl.program_id(2).to(tl.int64)
    hl = h_tile_id * H_TILE + tl.arange(0, H_TILE)
    h_mask = hl < H_LOCAL
    h = owner * H_LOCAL + hl.to(tl.int64)
    d = tl.arange(0, HEAD_DIM)
    max_t = max_tokens.to(tl.int64)
    slot = (tl.load(write_seq) & 1).to(tl.int64)
    factor = _lse_weight_tile(
        lses_ptr,
        lse_write_seq,
        lse_stride_w,
        lse_stride_b,
        lse_stride_h,
        max_t,
        b,
        h,
        h_mask,
        MY_RANK,
        WORLD_SIZE,
        W_POW2,
        H_LOCAL,
        USE_IPC_LSE,
        IS_BASE_E,
    )
    v_ptrs = tl.multiple_of(
        v_ptr
        + h[:, None] * v_stride_h.to(tl.int64)
        + b * v_stride_b.to(tl.int64)
        + d[None, :],
        [1, 4],
    )
    if H_LOCAL % H_TILE == 0:
        v = tl.load(v_ptrs).to(tl.float32)
    else:
        v = tl.load(v_ptrs, mask=h_mask[:, None], other=0.0).to(tl.float32)
    q, scale = _quantize_rows_int8(
        tl.where(factor[:, None] == 0.0, 0.0, v * factor[:, None])
    )
    if HIERARCHICAL:
        p_target = (MY_RANK & 4) + (owner & 3)
        half = ((owner >> 2) != (MY_RANK >> 2)).to(tl.int64)
        row_base = (((slot * 4 + (MY_RANK & 3)) * 2 + half) * max_t + b) * H_LOCAL
    else:
        p_target = owner
        row_base = ((slot * WORLD_SIZE + MY_RANK) * max_t + b) * H_LOCAL
    rows = row_base + hl.to(tl.int64)
    u64p = tl.pointer_type(tl.uint64)
    d_base = tl.load(peer_data_ptrs.to(u64p) + p_target).to(tl.pointer_type(tl.int8))
    s_base = tl.load(peer_scale_ptrs.to(u64p) + p_target).to(
        tl.pointer_type(tl.float32)
    )
    d_ptrs = tl.multiple_of(d_base + rows[:, None] * HEAD_DIM + d[None, :], [1, 16])
    if H_LOCAL % H_TILE == 0:
        tl.store(d_ptrs, q)
        tl.store(s_base + rows, scale)
    else:
        tl.store(d_ptrs, q, mask=h_mask[:, None])
        tl.store(s_base + rows, scale, mask=h_mask)
    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()


class _BaseLseInt8ScatterKernel(
    VllmTritonJitKernel["_BaseLseInt8ScatterKernel.CompileKey"]
):
    _HIERARCHICAL: ClassVar[bool]
    kernel = staticmethod(_fused_lse_int8_scatter_kernel)

    @dataclass(frozen=True, slots=True)
    class CompileKey:
        dtype: torch.dtype
        my_rank: int
        world_size: int
        h_local: int
        head_dim: int
        is_base_e: bool
        use_ipc_lse: bool
        launch_pdl: bool

    def dispatch(
        self,
        *,
        dtype: torch.dtype,
        is_base_e: bool,
        use_ipc_lse: bool,
        launch_pdl: bool,
        **fields: int,
    ) -> CompileKey:
        return self.CompileKey(
            dtype=dtype,
            **fields,
            is_base_e=is_base_e,
            use_ipc_lse=use_ipc_lse,
            launch_pdl=launch_pdl,
        )

    def get_warmup_keys(
        self,
        vllm_config: Any,
        *,
        output_dtype: torch.dtype | None = None,
        heads_per_rank: int | None = None,
        head_dim: int | None = None,
        is_base_e: bool | tuple[bool, ...] = (False, True),
        use_ipc_lse: bool | tuple[bool, ...] = True,
        my_rank: int | None = None,
        world_size: int | None = None,
    ) -> list[CompileKey]:
        dims = _resolve_mla_warmup_dims(
            vllm_config,
            output_dtype=output_dtype,
            heads_per_rank=heads_per_rank,
            head_dim=head_dim,
            world_size=world_size,
        )
        if dims is None or (self._HIERARCHICAL and dims[0] != 8):
            return []
        w, h_local, v_dim, dt = dims
        return self._trace_dispatch(self.dispatch)(
            dtype=dt,
            my_rank=_current_dcp_rank() if my_rank is None else int(my_rank),
            world_size=w,
            h_local=h_local,
            head_dim=v_dim,
            is_base_e=is_base_e,
            use_ipc_lse=use_ipc_lse,
            launch_pdl=current_platform.is_arch_support_pdl(),
        )

    def warmup_inputs(self, key: CompileKey) -> dict[str, Any]:
        total_h = key.world_size * key.h_local
        lses = (
            TritonWarmupTensor(torch.float32)
            if key.use_ipc_lse
            else TritonWarmupTensor(torch.float32, shape=(key.world_size, 1, total_h))
        )
        return dict(
            v=TritonWarmupTensor(key.dtype, shape=(total_h, 1, key.head_dim)),
            lses=lses,
            peer_data_ptrs=TritonWarmupTensor(torch.int64, shape=(key.world_size,)),
            peer_scale_ptrs=TritonWarmupTensor(torch.int64, shape=(key.world_size,)),
            write_seq=TritonWarmupTensor(torch.int64),
            lse_write_seq=TritonWarmupTensor(torch.int64),
            max_tokens=1,
            my_rank=key.my_rank,
            world_size=key.world_size,
            h_local=key.h_local,
            head_dim=key.head_dim,
            is_base_e=key.is_base_e,
            use_ipc_lse=key.use_ipc_lse,
            launch_pdl=key.launch_pdl,
        )

    @kernel_launcher
    def __call__(
        self,
        v: torch.Tensor,
        lses: torch.Tensor,
        peer_data_ptrs: torch.Tensor,
        peer_scale_ptrs: torch.Tensor,
        write_seq: torch.Tensor,
        lse_write_seq: torch.Tensor,
        *,
        max_tokens: int,
        my_rank: int,
        world_size: int,
        h_local: int,
        head_dim: int,
        is_base_e: bool,
        use_ipc_lse: bool = False,
        launch_pdl: bool = False,
    ) -> LaunchSpec:
        h_tile = _scatter_h_tile(h_local)
        return (triton.cdiv(h_local, h_tile), world_size, v.shape[1]), dict(
            v_stride_h=v.stride(0),
            v_stride_b=v.stride(1),
            lse_stride_w=0 if use_ipc_lse else lses.stride(0),
            lse_stride_b=0 if use_ipc_lse else lses.stride(1),
            lse_stride_h=1 if use_ipc_lse else lses.stride(2),
            MY_RANK=my_rank,
            WORLD_SIZE=world_size,
            W_POW2=_next_power_of_2(world_size),
            H_LOCAL=h_local,
            H_TILE=h_tile,
            HEAD_DIM=head_dim,
            IS_BASE_E=is_base_e,
            HIERARCHICAL=self._HIERARCHICAL,
            USE_IPC_LSE=use_ipc_lse,
            launch_pdl=launch_pdl,
            num_warps=8 if h_tile >= 4 else 4,
        )


class FusedLseInt8ScatterStage1Kernel(_BaseLseInt8ScatterKernel):
    """4+4 Stage-1 fused LSE weighting + INT8 quant + intra-socket scatter."""

    _HIERARCHICAL = True


class FusedLseInt8DirectScatterKernel(_BaseLseInt8ScatterKernel):
    """Direct 1-stage fused LSE weighting + INT8 quant + owner scatter."""

    _HIERARCHICAL = False


_FUSED_LSE_INT8_SCATTER_STAGE1_KERNEL = FusedLseInt8ScatterStage1Kernel()
_FUSED_LSE_INT8_DIRECT_SCATTER_KERNEL = FusedLseInt8DirectScatterKernel()
