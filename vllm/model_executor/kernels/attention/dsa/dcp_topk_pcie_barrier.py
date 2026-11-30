# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""System-scope PCIe IPC barrier kernel for CUDA-Graph-safe DCP top-k merge."""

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

_DEFAULT_MAX_SPINS = 100_000_000


def _next_power_of_2(n: int) -> int:
    return 1 << (max(n, 1) - 1).bit_length()


class PciePublishAndWaitKernel(
    VllmTritonJitKernel["PciePublishAndWaitKernel.CompileKey"]
):
    """System-scope PCIe IPC barrier: posted release stores + local VRAM polls.

    Advances `write_seq`, publishes `epoch` to every peer's local flag slot
    after `fence.sc.sys` (strictly ordered after all prior PCIe inbox stores),
    and polls local VRAM flags with `ld.acquire.sys` (zero remote PCIe spin
    traffic and zero PCIe AtomicOp dependency).
    """

    @dataclass(frozen=True, slots=True)
    class CompileKey:
        world_size: int
        block_size: int
        max_spins: int
        launch_pdl: bool

    @staticmethod
    @triton.jit
    def kernel(
        peer_flag_ptrs,
        local_flags,
        write_seq,
        WORLD_SIZE: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        MAX_SPINS: tl.constexpr,
        launch_pdl: tl.constexpr,
    ):
        if launch_pdl:
            tl.extra.cuda.gdc_wait()
        epoch = tl.load(write_seq) + 1
        tl.store(write_seq, epoch)

        peer = tl.arange(0, BLOCK_SIZE)
        mask = peer < WORLD_SIZE
        safe_peer = tl.minimum(peer, WORLD_SIZE - 1)
        peer_flag = tl.load(peer_flag_ptrs + safe_peer).to(tl.uint64)
        epoch_vec = epoch + tl.zeros([BLOCK_SIZE], dtype=tl.int64)
        active = mask.to(tl.int32)

        tl.inline_asm_elementwise(
            asm=(
                "{ .reg .pred p; setp.ne.u32 p, $3, 0; fence.sc.sys;"
                " @p st.release.sys.global.u64 [$1], $2; mov.u32 $0, 0; }"
            ),
            constraints="=r,l,l,r",
            args=[peer_flag, epoch_vec, active],
            dtype=tl.int32,
            is_pure=False,
            pack=1,
        )

        local_flag = (local_flags + safe_peer).to(tl.uint64)
        observed = tl.inline_asm_elementwise(
            asm=(
                "{ .reg .pred p; setp.ne.u32 p, $3, 0;"
                " @p ld.acquire.sys.global.u64 $0, [$1]; @!p mov.u64 $0, $2; }"
            ),
            constraints="=l,l,l,r",
            args=[local_flag, epoch_vec, active],
            dtype=tl.int64,
            is_pure=False,
            pack=1,
        )
        pending = tl.max(tl.where(mask & (observed < epoch), 1, 0))
        spins = 0
        while (pending != 0) & (spins < MAX_SPINS):
            observed = tl.inline_asm_elementwise(
                asm=(
                    "{ .reg .pred p; setp.ne.u32 p, $3, 0; nanosleep.u32 64;"
                    " @p ld.acquire.sys.global.u64 $0, [$1]; @!p mov.u64 $0, $2; }"
                ),
                constraints="=l,l,l,r",
                args=[local_flag, epoch_vec, active],
                dtype=tl.int64,
                is_pure=False,
                pack=1,
            )
            pending = tl.max(tl.where(mask & (observed < epoch), 1, 0))
            spins += 1

        tl.inline_asm_elementwise(
            asm="{ .reg .pred f; setp.ne.u32 f, $1, 0; @f trap; mov.u32 $0, 0; }",
            constraints="=r,r",
            args=[pending],
            dtype=tl.int32,
            is_pure=False,
            pack=1,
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
        return self._trace_dispatch(self.dispatch)(
            world_size=w,
            block_size=_next_power_of_2(w),
            max_spins=_DEFAULT_MAX_SPINS,
            launch_pdl=current_platform.is_arch_support_pdl(),
        )

    def warmup_inputs(self, key: CompileKey) -> dict[str, Any]:
        return dict(
            peer_flag_ptrs=TritonWarmupTensor(torch.int64, shape=(key.world_size,)),
            local_flags=TritonWarmupTensor(torch.int64, shape=(key.world_size,)),
            write_seq=TritonWarmupTensor(torch.int64, shape=(1,)),
            world_size=key.world_size,
            block_size=key.block_size,
            max_spins=key.max_spins,
            launch_pdl=key.launch_pdl,
        )

    @kernel_launcher
    def __call__(
        self,
        peer_flag_ptrs: torch.Tensor,
        local_flags: torch.Tensor,
        write_seq: torch.Tensor,
        *,
        world_size: int,
        block_size: int,
        max_spins: int = _DEFAULT_MAX_SPINS,
        launch_pdl: bool = False,
    ) -> LaunchSpec:
        return (1,), dict(
            WORLD_SIZE=world_size,
            BLOCK_SIZE=block_size,
            MAX_SPINS=max_spins,
            launch_pdl=launch_pdl,
            num_warps=1,
        )


_PCIE_PUBLISH_AND_WAIT_KERNEL = PciePublishAndWaitKernel()


def pcie_publish_and_wait(
    peer_flag_ptrs: torch.Tensor,
    local_flags: torch.Tensor,
    write_seq: torch.Tensor,
    world_size: int,
    launch_pdl: bool = False,
) -> None:
    """Publish incremented epoch to all peers and spin on local VRAM flags."""
    _PCIE_PUBLISH_AND_WAIT_KERNEL(
        peer_flag_ptrs,
        local_flags,
        write_seq,
        world_size=world_size,
        block_size=_next_power_of_2(world_size),
        max_spins=_DEFAULT_MAX_SPINS,
        launch_pdl=launch_pdl,
    )
