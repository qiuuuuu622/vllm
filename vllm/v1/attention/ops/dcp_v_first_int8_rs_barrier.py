# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""System-scope PCIe IPC subgroup barrier for fused INT8 DCP ReduceScatter."""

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


def _resolve_mla_warmup_dims(
    vllm_config: Any,
    *,
    output_dtype: torch.dtype | None = None,
    heads_per_rank: int | None = None,
    head_dim: int | None = None,
    world_size: int | None = None,
) -> tuple[int, int, int, torch.dtype] | None:
    import vllm.envs as envs

    if not envs.VLLM_DCP_V_FIRST_INT8_RS or envs.VLLM_BATCH_INVARIANT:
        return None
    w = (
        world_size
        if world_size is not None
        else int(vllm_config.parallel_config.decode_context_parallel_size)
    )
    if w <= 1:
        return None
    if heads_per_rank is None:
        heads_per_rank = int(
            vllm_config.model_config.hf_config.num_attention_heads
        ) // int(vllm_config.parallel_config.tensor_parallel_size)
    if head_dim is None:
        from vllm.model_executor.layers.attention.mla_attention import get_mla_dims

        head_dim = int(get_mla_dims(vllm_config.model_config).v_head_dim)
    dt = vllm_config.model_config.dtype if output_dtype is None else output_dtype
    if heads_per_rank <= 0 or head_dim <= 0 or (head_dim & (head_dim - 1)) != 0:
        return None
    return w, int(heads_per_rank), int(head_dim), dt


def _barrier_block_size(num_peers: int) -> int:
    # Keep BLOCK_SIZE >= 2 so Triton always lowers vector reductions cleanly,
    # including 1-peer cross-socket partner barriers (NUM_PEERS=1 -> BLOCK_SIZE=2).
    return max(1 << (max(num_peers, 1) - 1).bit_length(), 2)


class PcieSubgroupBarrierKernel(
    VllmTritonJitKernel["PcieSubgroupBarrierKernel.CompileKey"]
):
    """System-scope PCIe IPC subgroup barrier: posted release + local VRAM poll.

    When `ADVANCE_SEQ=True`, increments `write_seq` and publishes the new epoch
    to `NUM_PEERS` peers after `fence.sc.sys`. When `ADVANCE_SEQ=False`, reuses
    the current `write_seq` epoch (e.g. Stage-2 partner barrier in 4+4 mode).
    Zero remote PCIe spin traffic and zero PCIe AtomicOp dependency.
    """

    @dataclass(frozen=True, slots=True)
    class CompileKey:
        num_peers: int
        block_size: int
        advance_seq: bool
        max_spins: int
        launch_pdl: bool

    @staticmethod
    @triton.jit
    def kernel(
        peer_flag_ptrs,
        local_flags,
        write_seq,
        NUM_PEERS: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        ADVANCE_SEQ: tl.constexpr,
        MAX_SPINS: tl.constexpr,
        launch_pdl: tl.constexpr,
    ):
        if launch_pdl:
            tl.extra.cuda.gdc_wait()
        if ADVANCE_SEQ:
            epoch = tl.load(write_seq) + 1
            tl.store(write_seq, epoch)
        else:
            epoch = tl.load(write_seq)

        peer = tl.arange(0, BLOCK_SIZE)
        mask = peer < NUM_PEERS
        safe_peer = tl.minimum(peer, NUM_PEERS - 1)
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

    def dispatch(
        self,
        *,
        num_peers: int,
        block_size: int,
        advance_seq: bool,
        max_spins: int,
        launch_pdl: bool,
    ) -> CompileKey:
        return self.CompileKey(
            num_peers=num_peers,
            block_size=block_size,
            advance_seq=advance_seq,
            max_spins=max_spins,
            launch_pdl=launch_pdl,
        )

    def get_warmup_keys(
        self,
        vllm_config: Any,
        *,
        num_peers: int | None = None,
        advance_seq: bool | None = None,
        ordered_4plus4: bool | None = None,
        world_size: int | None = None,
    ) -> list[CompileKey]:
        import vllm.envs as envs

        w = (
            int(world_size)
            if world_size is not None
            else int(vllm_config.parallel_config.decode_context_parallel_size)
        )
        if w <= 1 or not envs.VLLM_DCP_V_FIRST_INT8_RS or envs.VLLM_BATCH_INVARIANT:
            return []
        pdl = current_platform.is_arch_support_pdl()
        if num_peers is not None:
            adv = True if advance_seq is None else advance_seq
            return self._trace_dispatch(self.dispatch)(
                num_peers=num_peers,
                block_size=_barrier_block_size(num_peers),
                advance_seq=adv,
                max_spins=_DEFAULT_MAX_SPINS,
                launch_pdl=pdl,
            )
        # Always warm the W-peer barrier for 1-shot PCIe IPC LSE AllGather
        # (and Direct Stage-1 RS), plus 4+4 intra-socket & partner barriers.
        pairs: list[tuple[int, bool]] = [(w, True)]
        if w == 8 and ordered_4plus4 is not False:
            pairs.extend(((4, True), (1, False)))
        keys: list[PcieSubgroupBarrierKernel.CompileKey] = []
        for peers, adv in pairs:
            keys.extend(
                self._trace_dispatch(self.dispatch)(
                    num_peers=peers,
                    block_size=_barrier_block_size(peers),
                    advance_seq=adv,
                    max_spins=_DEFAULT_MAX_SPINS,
                    launch_pdl=pdl,
                )
            )
        return keys

    def warmup_inputs(self, compile_key: CompileKey) -> dict[str, Any]:
        return dict(
            peer_flag_ptrs=TritonWarmupTensor(
                torch.int64, shape=(compile_key.num_peers,)
            ),
            local_flags=TritonWarmupTensor(torch.int64, shape=(compile_key.num_peers,)),
            write_seq=TritonWarmupTensor(torch.int64, shape=(1,)),
            num_peers=compile_key.num_peers,
            advance_seq=compile_key.advance_seq,
            max_spins=compile_key.max_spins,
            launch_pdl=compile_key.launch_pdl,
        )

    @kernel_launcher
    def __call__(
        self,
        peer_flag_ptrs: torch.Tensor,
        local_flags: torch.Tensor,
        write_seq: torch.Tensor,
        *,
        num_peers: int,
        advance_seq: bool = True,
        max_spins: int = _DEFAULT_MAX_SPINS,
        launch_pdl: bool = False,
    ) -> LaunchSpec:
        return (1,), dict(
            NUM_PEERS=num_peers,
            BLOCK_SIZE=_barrier_block_size(num_peers),
            ADVANCE_SEQ=advance_seq,
            MAX_SPINS=max_spins,
            launch_pdl=launch_pdl,
            num_warps=1,
        )


_PCIE_SUBGROUP_BARRIER_KERNEL = PcieSubgroupBarrierKernel()


def pcie_subgroup_barrier(
    peer_flag_ptrs: torch.Tensor,
    local_flags: torch.Tensor,
    write_seq: torch.Tensor,
    num_peers: int,
    *,
    advance_seq: bool = True,
    launch_pdl: bool = False,
) -> None:
    """Publish epoch to `num_peers` peers and poll local VRAM flags."""
    _PCIE_SUBGROUP_BARRIER_KERNEL(
        peer_flag_ptrs,
        local_flags,
        write_seq,
        num_peers=num_peers,
        advance_seq=advance_seq,
        max_spins=_DEFAULT_MAX_SPINS,
        launch_pdl=launch_pdl,
    )
