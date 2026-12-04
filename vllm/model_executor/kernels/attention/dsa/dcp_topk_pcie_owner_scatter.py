# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Owner-filtered PCIe IPC scatter & unpack kernels for DCP indexer top-k."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from vllm.model_executor.kernels.attention.dsa.dcp_topk_pcie_kernels import (
    _DEFAULT_BLOCK_SIZE,
    _current_dcp_rank,
    _merge_topk_and_interleave,
)
from vllm.model_executor.warmup.jit_warmup import kernel_launcher
from vllm.model_executor.warmup.jit_warmup_triton_helper import (
    LaunchSpec,
    TritonWarmupTensor,
    VllmTritonJitKernel,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton


class ScatterOwnerFilteredDCPTopkKernel(
    VllmTritonJitKernel["ScatterOwnerFilteredDCPTopkKernel.CompileKey"]
):
    """Scatter each global top-k winner only to the DCP rank that owns its KV."""

    @dataclass(frozen=True, slots=True)
    class CompileKey:
        my_rank: int
        world_size: int
        cp_interleave: int
        topk: int
        launch_pdl: bool

    @staticmethod
    @triton.jit(do_not_specialize=["num_rows", "shard_rows", "max_rows"])
    def kernel(
        local_topk_ptr,
        peer_out_ptrs,
        peer_cnt_ptrs,
        write_seq,
        num_rows,
        shard_rows,
        max_rows,
        MY_RANK: tl.constexpr,
        WORLD_SIZE: tl.constexpr,
        CP_INTERLEAVE: tl.constexpr,
        TOPK: tl.constexpr,
        launch_pdl: tl.constexpr,
    ):
        local_r = tl.program_id(0)
        global_row = MY_RANK * shard_rows + local_r
        if global_row >= num_rows:
            return
        dst_idx = tl.program_id(1)
        is_pow2: tl.constexpr = (WORLD_SIZE & (WORLD_SIZE - 1)) == 0
        dst_rank = dst_idx ^ MY_RANK if is_pow2 else (dst_idx + MY_RANK) % WORLD_SIZE
        slot = (tl.load(write_seq) & 1).to(tl.int64)
        if launch_pdl:
            tl.extra.cuda.gdc_wait()

        offs = tl.arange(0, TOPK)
        tok = tl.load(local_topk_ptr + local_r.to(tl.int64) * TOPK + offs)
        valid = (tok >= 0) & (((tok // CP_INTERLEAVE) % WORLD_SIZE) == dst_rank)

        v_i32 = valid.to(tl.int32)
        pos = tl.cumsum(v_i32, axis=0) - v_i32
        count = tl.sum(v_i32, axis=0)

        peer_out_u64 = tl.load(peer_out_ptrs.to(tl.pointer_type(tl.uint64)) + dst_rank)
        peer_out = peer_out_u64.to(tl.pointer_type(tl.int32))
        dst_row_off = (slot * max_rows + global_row).to(tl.int64) * TOPK
        tl.store(peer_out + dst_row_off + pos, tok, mask=valid)

        peer_cnt_u64 = tl.load(peer_cnt_ptrs.to(tl.pointer_type(tl.uint64)) + dst_rank)
        peer_cnt = peer_cnt_u64.to(tl.pointer_type(tl.int32))
        tl.store(peer_cnt + slot * max_rows + global_row, count)
        if launch_pdl:
            tl.extra.cuda.gdc_launch_dependents()

    def dispatch(self, *, launch_pdl: bool, **fields: int) -> CompileKey:
        return self.CompileKey(**fields, launch_pdl=launch_pdl)

    def get_warmup_keys(self, vllm_config: Any) -> list[CompileKey]:
        from vllm.model_executor.kernels.attention.dsa.dcp_topk_pcie_sharded import (
            dcp_topk_pcie_sharded_enabled,
        )

        w = vllm_config.parallel_config.decode_context_parallel_size
        if w <= 1 or not dcp_topk_pcie_sharded_enabled():
            return []
        topk, interleave = _merge_topk_and_interleave(vllm_config)
        if topk <= 0 or (topk & (topk - 1)) != 0:
            return []
        return self._trace_dispatch(self.dispatch)(
            my_rank=_current_dcp_rank(),
            world_size=w,
            cp_interleave=interleave,
            topk=topk,
            launch_pdl=current_platform.is_arch_support_pdl(),
        )

    def warmup_inputs(self, key: CompileKey) -> dict[str, Any]:
        return dict(
            local_topk=TritonWarmupTensor(torch.int32, shape=(1, key.topk)),
            peer_out_ptrs=TritonWarmupTensor(torch.int64, shape=(key.world_size,)),
            peer_cnt_ptrs=TritonWarmupTensor(torch.int64, shape=(key.world_size,)),
            write_seq=TritonWarmupTensor(torch.int64, shape=(1,)),
            num_rows=1,
            shard_rows=1,
            max_rows=1,
            my_rank=key.my_rank,
            world_size=key.world_size,
            cp_interleave=key.cp_interleave,
            topk=key.topk,
            launch_pdl=key.launch_pdl,
        )

    @kernel_launcher
    def __call__(
        self,
        local_topk: torch.Tensor,
        peer_out_ptrs: torch.Tensor,
        peer_cnt_ptrs: torch.Tensor,
        write_seq: torch.Tensor,
        *,
        num_rows: int,
        shard_rows: int,
        max_rows: int,
        my_rank: int,
        world_size: int,
        cp_interleave: int,
        topk: int,
        launch_pdl: bool,
    ) -> LaunchSpec:
        grid = (shard_rows, world_size)
        return grid, dict(
            local_topk_ptr=local_topk,
            MY_RANK=my_rank,
            WORLD_SIZE=world_size,
            CP_INTERLEAVE=cp_interleave,
            TOPK=topk,
            launch_pdl=launch_pdl,
            num_warps=4,
        )


class UnpackOwnerFilteredDCPTopkKernel(
    VllmTritonJitKernel["UnpackOwnerFilteredDCPTopkKernel.CompileKey"]
):
    """Unpack owner-filtered inbox rows into topk_indices padded with -1."""

    @dataclass(frozen=True, slots=True)
    class CompileKey:
        topk: int
        block_size: int
        launch_pdl: bool

    @staticmethod
    @triton.jit(do_not_specialize=["dst_stride0", "max_rows"])
    def kernel(
        local_out_inbox,
        local_cnt_inbox,
        write_seq,
        dst_ptr,
        dst_stride0,
        max_rows,
        TOPK: tl.constexpr,
        BLOCK: tl.constexpr,
        launch_pdl: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = cols < TOPK
        if launch_pdl:
            tl.extra.cuda.gdc_wait()
        slot = ((tl.load(write_seq) - 1) & 1).to(tl.int64)
        cnt = tl.load(local_cnt_inbox + slot * max_rows + row)
        in_cnt = cols < cnt
        src_off = (slot * max_rows + row).to(tl.int64) * TOPK + cols.to(tl.int64)
        val = tl.load(local_out_inbox + src_off, mask=mask & in_cnt, other=-1)
        tl.store(
            dst_ptr + row.to(tl.int64) * dst_stride0 + cols.to(tl.int64), val, mask=mask
        )
        if launch_pdl:
            tl.extra.cuda.gdc_launch_dependents()

    def dispatch(self, *, launch_pdl: bool, **fields: int) -> CompileKey:
        return self.CompileKey(**fields, launch_pdl=launch_pdl)

    def get_warmup_keys(self, vllm_config: Any) -> list[CompileKey]:
        from vllm.model_executor.kernels.attention.dsa.dcp_topk_pcie_sharded import (
            dcp_topk_pcie_sharded_enabled,
        )

        w = vllm_config.parallel_config.decode_context_parallel_size
        if w <= 1 or not dcp_topk_pcie_sharded_enabled():
            return []
        topk, _ = _merge_topk_and_interleave(vllm_config)
        if topk <= 0:
            return []
        return self._trace_dispatch(self.dispatch)(
            topk=topk,
            block_size=_DEFAULT_BLOCK_SIZE,
            launch_pdl=current_platform.is_arch_support_pdl(),
        )

    def warmup_inputs(self, key: CompileKey) -> dict[str, Any]:
        return dict(
            local_out_inbox=TritonWarmupTensor(torch.int32, shape=(2, 1, key.topk)),
            local_cnt_inbox=TritonWarmupTensor(torch.int32, shape=(2, 1)),
            write_seq=TritonWarmupTensor(torch.int64, shape=(1,)),
            dst=TritonWarmupTensor(torch.int32, shape=(1, key.topk)),
            num_rows=1,
            max_rows=1,
            topk=key.topk,
            block_size=key.block_size,
            launch_pdl=key.launch_pdl,
        )

    @kernel_launcher
    def __call__(
        self,
        local_out_inbox: torch.Tensor,
        local_cnt_inbox: torch.Tensor,
        write_seq: torch.Tensor,
        dst: torch.Tensor,
        *,
        num_rows: int,
        max_rows: int,
        topk: int,
        block_size: int,
        launch_pdl: bool,
    ) -> LaunchSpec:
        grid = (num_rows, triton.cdiv(topk, block_size))
        return grid, dict(
            dst_ptr=dst,
            TOPK=topk,
            BLOCK=block_size,
            launch_pdl=launch_pdl,
            num_warps=4,
        )


_SCATTER_OWNER_FILTERED_DCP_TOPK_KERNEL = ScatterOwnerFilteredDCPTopkKernel()
_UNPACK_OWNER_FILTERED_DCP_TOPK_KERNEL = UnpackOwnerFilteredDCPTopkKernel()
