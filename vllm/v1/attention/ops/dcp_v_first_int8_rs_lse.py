# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""1-shot posted PCIe IPC LSE AllGather kernel and shared Triton LSE helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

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


def _next_power_of_2(n: int) -> int:
    return 1 << (max(n, 1) - 1).bit_length()


def _current_dcp_rank() -> int:
    try:
        from vllm.distributed.parallel_state import get_dcp_group

        return int(get_dcp_group().rank_in_group)
    except Exception:
        return 0


def _lse_ag_num_warps(total_h: int) -> int:
    return min(max(_next_power_of_2(total_h) // 32, 1), 4)


@triton.jit
def _quantize_rows_int8(val):
    absmax = tl.max(tl.abs(val), axis=1)
    has_nz = (absmax > 1e-35) & (absmax < float("inf"))
    scale = tl.where(has_nz, absmax / 127.0, 0.0)
    inv_scale = tl.where(has_nz, 127.0 / absmax, 0.0)
    q = tl.clamp(
        tl.extra.cuda.libdevice.rint(
            tl.where(has_nz[:, None], val * inv_scale[:, None], 0.0)
        ),
        -127.0,
        127.0,
    )
    return q.to(tl.int8), scale


@triton.jit
def _lse_weight_tile(
    lses_ptr,
    lse_write_seq,
    lse_stride_w,
    lse_stride_b,
    lse_stride_h,
    max_t,
    b_i64,
    h_i64,
    h_mask,
    MY_RANK: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
    W_POW2: tl.constexpr,
    H_LOCAL: tl.constexpr,
    USE_IPC_LSE: tl.constexpr,
    IS_BASE_E: tl.constexpr,
):
    w_offs = tl.arange(0, W_POW2)
    mask_2d = (w_offs[:, None] < WORLD_SIZE) & h_mask[None, :]
    if USE_IPC_LSE:
        total_h: tl.constexpr = WORLD_SIZE * H_LOCAL
        lse_slot = ((tl.load(lse_write_seq) - 1) & 1).to(tl.int64)
        slot_w = lse_slot * WORLD_SIZE + w_offs.to(tl.int64)
        off_2d = (slot_w[:, None] * max_t + b_i64) * total_h + h_i64[None, :]
    else:
        off_2d = (
            w_offs.to(tl.int64)[:, None] * lse_stride_w.to(tl.int64)
            + b_i64 * lse_stride_b.to(tl.int64)
            + h_i64[None, :] * lse_stride_h.to(tl.int64)
        )
    lse_w = tl.load(lses_ptr + off_2d, mask=mask_2d, other=-float("inf")).to(tl.float32)
    lse_w = tl.where((lse_w != lse_w) | (lse_w == float("inf")), -float("inf"), lse_w)
    raw_max = tl.max(lse_w, axis=0)
    lse_max = tl.where(raw_max == -float("inf"), 0.0, raw_max)
    shifted = lse_w - lse_max[None, :]
    if IS_BASE_E:
        global_lse = tl.log(tl.sum(tl.exp(shifted), axis=0)) + lse_max
    else:
        global_lse = tl.log2(tl.sum(tl.exp2(shifted), axis=0)) + lse_max
    lse_my = tl.max(tl.where(w_offs[:, None] == MY_RANK, lse_w, -float("inf")), axis=0)
    diff = lse_my - global_lse
    diff = tl.where((diff != diff) | (diff == float("inf")), -float("inf"), diff)
    factor = tl.exp(diff) if IS_BASE_E else tl.exp2(diff)
    return tl.where(lse_my == -float("inf"), 0.0, factor)


@triton.jit(do_not_specialize=["lse_stride_b", "max_tokens"])
def _lse_direct_ag_scatter_kernel(
    lse_ptr,
    peer_lse_data_ptrs,
    lse_write_seq,
    lse_stride_b,
    max_tokens,
    MY_RANK: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
    TOTAL_H: tl.constexpr,
    H_POW2: tl.constexpr,
    launch_pdl: tl.constexpr,
):
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    b = tl.program_id(0).to(tl.int64)
    h = tl.arange(0, H_POW2)
    mask = h < TOTAL_H
    if TOTAL_H == H_POW2:
        val = tl.load(lse_ptr + b * lse_stride_b.to(tl.int64) + h).to(tl.float32)
    else:
        val = tl.load(
            lse_ptr + b * lse_stride_b.to(tl.int64) + h, mask=mask, other=0.0
        ).to(tl.float32)
    lse_slot = (tl.load(lse_write_seq) & 1).to(tl.int64)
    max_t = max_tokens.to(tl.int64)
    dst_row = ((lse_slot * WORLD_SIZE + MY_RANK) * max_t + b) * TOTAL_H
    u64p = tl.pointer_type(tl.uint64)
    f32p = tl.pointer_type(tl.float32)
    # Rotate peer order per rank to avoid N-to-1 PCIe ingress incast and
    # issue remote posted writes before the local VRAM copy.
    for step in tl.static_range(WORLD_SIZE):
        peer = (MY_RANK + 1 + step) % WORLD_SIZE
        p_base = tl.load(peer_lse_data_ptrs.to(u64p) + peer).to(f32p)
        if TOTAL_H == H_POW2 and TOTAL_H % 4 == 0:
            tl.store(tl.multiple_of(p_base + dst_row + h, 4), val)
        elif TOTAL_H == H_POW2:
            tl.store(p_base + dst_row + h, val)
        else:
            tl.store(p_base + dst_row + h, val, mask=mask)
    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()


class LseDirectAllGatherScatterKernel(
    VllmTritonJitKernel["LseDirectAllGatherScatterKernel.CompileKey"]
):
    """1-shot posted PCIe IPC broadcast of `[B, total_h]` FP32 LSE to all peers."""

    kernel = staticmethod(_lse_direct_ag_scatter_kernel)

    @dataclass(frozen=True, slots=True)
    class CompileKey:
        my_rank: int
        world_size: int
        total_h: int
        launch_pdl: bool

    def dispatch(self, *, launch_pdl: bool, **fields: int) -> CompileKey:
        return self.CompileKey(**fields, launch_pdl=launch_pdl)

    def get_warmup_keys(
        self,
        vllm_config: Any,
        *,
        heads_per_rank: int | None = None,
        head_dim: int | None = None,
        my_rank: int | None = None,
        world_size: int | None = None,
    ) -> list[CompileKey]:
        dims = _resolve_mla_warmup_dims(
            vllm_config,
            heads_per_rank=heads_per_rank,
            head_dim=head_dim,
            world_size=world_size,
        )
        if dims is None:
            return []
        w, h_local, _, _ = dims
        return self._trace_dispatch(self.dispatch)(
            my_rank=_current_dcp_rank() if my_rank is None else int(my_rank),
            world_size=w,
            total_h=w * h_local,
            launch_pdl=current_platform.is_arch_support_pdl(),
        )

    def warmup_inputs(self, key: CompileKey) -> dict[str, Any]:
        return dict(
            lse=TritonWarmupTensor(torch.float32, shape=(1, key.total_h)),
            peer_lse_data_ptrs=TritonWarmupTensor(torch.int64, shape=(key.world_size,)),
            lse_write_seq=TritonWarmupTensor(torch.int64),
            max_tokens=1,
            my_rank=key.my_rank,
            world_size=key.world_size,
            total_h=key.total_h,
            launch_pdl=key.launch_pdl,
        )

    @kernel_launcher
    def __call__(
        self,
        lse: torch.Tensor,
        peer_lse_data_ptrs: torch.Tensor,
        lse_write_seq: torch.Tensor,
        *,
        max_tokens: int,
        my_rank: int,
        world_size: int,
        total_h: int,
        launch_pdl: bool = False,
    ) -> LaunchSpec:
        return (lse.shape[0],), dict(
            lse_stride_b=lse.stride(0),
            MY_RANK=my_rank,
            WORLD_SIZE=world_size,
            TOTAL_H=total_h,
            H_POW2=_next_power_of_2(total_h),
            launch_pdl=launch_pdl,
            num_warps=_lse_ag_num_warps(total_h),
        )


_LSE_DIRECT_AG_SCATTER_KERNEL = LseDirectAllGatherScatterKernel()
