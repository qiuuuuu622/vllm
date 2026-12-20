# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Specialized from FlashInfer's oneshotAllreduceFusionKernel.

"""Routed AllReduce/RMSNorm with CTA-specialized ReduceScatter early exit."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from typing import Any

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem
from cutlass import BFloat16, Float32, Int32, Int64, Uint32
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm, vector
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream
from cutlass.cutlass_dsl import T, dsl_user_op

from vllm.model_executor.layers.fused_moe.moe_output import UnfinalizedMoEOutput
from vllm.models.common.ops.moe_tail_fusion.primitives import (
    LAMPORT_GENERATIONS,
    PACKED_BYTES,
    VEC_BF16,
    bf16x8_to_packed_u32x4,
    fragment_is_dirty,
    load_acquire_gpu_u32,
    load_global_u32x4,
    load_shared_f32x2,
    load_shared_f32x4,
    load_volatile_u32,
    map_shared_to_peer,
    packed_u32x4_to_bf16x8,
    red_async_release_gpu_add_u32,
    sanitize_negative_zero_u32x4,
    stmc_bf16x8,
    store_global_u32x4,
    store_lamport_sentinel_128,
    store_shared_cluster_f32,
    to_cute,
    to_cute_dynamic_m,
    warp_sum_specialized,
)

_SEVEN_CTA_MAX_M = 4
_WIDE_FLAT_DEFAULT_MIN_M = 129
_WIDE_FLAT_THREADS = 448
_WIDE_FLAT_WARPS = _WIDE_FLAT_THREADS // 32  # 14 full warps
_WIDE_FLAT_SUBGROUPS = 4  # 4 * 112 = 448 threads -> 112 shard vectors (896 BF16)
_WIDE_FLAT_SHARD_VECTORS = 112
_WIDE_FLAT_SMEM_FLOATS = 2 * _WIDE_FLAT_SUBGROUPS * VEC_BF16 * _WIDE_FLAT_SHARD_VECTORS
_SYMM_SLAB_ALIGN = 4096

_TORCH_TO_CUTLASS_DTYPE = {
    torch.bfloat16: BFloat16,
    torch.float32: Float32,
    torch.int32: Int32,
    torch.int64: Int64,
    torch.uint32: Uint32,
}


def _align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def _torch_to_cutlass_dtype(dtype: torch.dtype):
    try:
        return _TORCH_TO_CUTLASS_DTYPE[dtype]
    except KeyError as exc:
        raise ValueError(f"Unsupported tensor dtype for CuTe compile: {dtype}") from exc


def _make_fake_row_major(
    dtype,
    shape: tuple[Any, ...],
    *,
    assumed_align: int = 16,
):
    stride_order = tuple(reversed(range(len(shape))))
    return make_fake_compact_tensor(
        dtype,
        shape,
        stride_order=stride_order,
        assumed_align=assumed_align,
    )


def _workspace_shape_signature(
    latent_output: torch.Tensor,
    routed_workspace: torch.Tensor,
    routed_flags: torch.Tensor,
    shared_output: torch.Tensor,
    shared_workspace: torch.Tensor,
    shared_flags: torch.Tensor,
    shared_peer_ptrs: torch.Tensor,
) -> tuple[Any, ...]:
    return (
        tuple(latent_output.shape),
        tuple(routed_workspace.view(torch.bfloat16).shape),
        (routed_flags.dtype, tuple(routed_flags.shape)),
        tuple(shared_output.shape),
        tuple(shared_workspace.shape),
        (shared_flags.dtype, tuple(shared_flags.shape)),
        (shared_peer_ptrs.dtype, tuple(shared_peer_ptrs.shape)),
    )


@dataclass(frozen=True, slots=True)
class PooledSymmetricWorkspaces:
    """Single-rendezvous symmetric slab backing routed, shared, and mailbox buffers."""

    slab: torch.Tensor
    symm_mem_handle: Any
    routed_workspace: torch.Tensor
    routed_bytes_per_buffer: int
    routed_multicast_ptr: int
    shared_workspace: torch.Tensor
    shared_peer_ptrs: torch.Tensor
    mailbox: torch.Tensor | None = None
    mailbox_multicast_ptr: int | None = None


def allocate_pooled_symmetric_workspaces(
    *,
    group: dist.ProcessGroup,
    tp_size: int,
    latent_dim: int,
    hidden_dim: int,
    max_m: int,
    device: torch.device,
    include_mailbox: bool = True,
) -> PooledSymmetricWorkspaces:
    """Pool routed, shared, and optional mailbox workspaces into one rendezvous.

    All sub-regions share the identical 0x80000000 Lamport sentinel bit pattern
    (FP32 -0.0 == int32 -0x80000000) and are 4096-byte aligned so TMA/NVLS/CuTe
    alignment (16/32 B) and cache-line isolation hold strictly across regions.
    """
    validate_shape(tp_size=tp_size, latent_dim=latent_dim, hidden_dim=hidden_dim)
    shard_dim = hidden_dim // tp_size
    routed_bytes_per_buffer = max_m * tp_size * latent_dim * 2
    routed_bytes = LAMPORT_GENERATIONS * routed_bytes_per_buffer
    shared_bytes = LAMPORT_GENERATIONS * max_m * tp_size * shard_dim * 2
    mailbox_bytes = max_m * hidden_dim * 2 if include_mailbox else 0

    routed_offset = 0
    shared_offset = _align_up(routed_bytes, _SYMM_SLAB_ALIGN)
    mailbox_offset = _align_up(shared_offset + shared_bytes, _SYMM_SLAB_ALIGN)
    total_bytes = _align_up(mailbox_offset + mailbox_bytes, _SYMM_SLAB_ALIGN)

    slab = symm_mem.empty(total_bytes, dtype=torch.uint8, device=device)
    handle = symm_mem.rendezvous(slab, group)
    if handle.buffer_size < total_bytes:
        raise RuntimeError("latent MoE tail symmetric workspace is too small")
    multicast_ptr = handle.multicast_ptr
    if multicast_ptr is None or multicast_ptr == 0:
        raise RuntimeError("routed NVLS multicast mapping is unavailable")
    base_multicast_ptr = int(multicast_ptr)

    # One memset initializes all Lamport generations across every pooled region.
    slab.view(torch.int32).fill_(-0x80000000)

    routed_workspace = slab[routed_offset : routed_offset + routed_bytes].view(
        torch.float32
    )
    shared_workspace = (
        slab[shared_offset : shared_offset + shared_bytes]
        .view(torch.bfloat16)
        .view(LAMPORT_GENERATIONS, max_m, tp_size, shard_dim)
    )
    peer_base_ptrs = [
        handle.get_buffer(peer, (total_bytes,), torch.uint8).data_ptr()
        for peer in range(tp_size)
    ]
    if any(pointer == 0 for pointer in peer_base_ptrs):
        raise RuntimeError("shared LSA peer mapping is unavailable")
    shared_peer_ptrs = torch.tensor(
        [pointer + shared_offset for pointer in peer_base_ptrs],
        dtype=torch.int64,
        device=device,
    )
    mailbox = (
        slab[mailbox_offset : mailbox_offset + mailbox_bytes]
        .view(torch.bfloat16)
        .view(1, max_m, hidden_dim)
        if include_mailbox
        else None
    )
    mailbox_multicast_ptr = (
        base_multicast_ptr + mailbox_offset if include_mailbox else None
    )

    torch.accelerator.synchronize(device)
    dist.barrier(group=group, device_ids=[device.index])
    return PooledSymmetricWorkspaces(
        slab=slab,
        symm_mem_handle=handle,
        routed_workspace=routed_workspace,
        routed_bytes_per_buffer=routed_bytes_per_buffer,
        routed_multicast_ptr=base_multicast_ptr + routed_offset,
        shared_workspace=shared_workspace,
        shared_peer_ptrs=shared_peer_ptrs,
        mailbox=mailbox,
        mailbox_multicast_ptr=mailbox_multicast_ptr,
    )


def _make_top16_bf16_finalize_asm() -> str:
    lines = [
        "{",
        ".reg .pred _valid<16>;",
        ".reg .s32 _index<16>;",
        ".reg .b32 _weight_words<8>;",
        ".reg .b16 _weights<16>;",
        ".reg .b32 _data<64>;",
        ".reg .b16 _lo, _hi;",
        ".reg .f32 _acc<8>;",
        ".reg .u64 _address<16>;",
        "ld.global.v4.u32 {_index0, _index1, _index2, _index3}, [$5];",
        "ld.global.v4.u32 {_index4, _index5, _index6, _index7}, [$5+16];",
        "ld.global.v4.u32 {_index8, _index9, _index10, _index11}, [$5+32];",
        "ld.global.v4.u32 {_index12, _index13, _index14, _index15}, [$5+48];",
        (
            "ld.global.v4.u32 "
            "{_weight_words0, _weight_words1, _weight_words2, "
            "_weight_words3}, [$6];"
        ),
        (
            "ld.global.v4.u32 "
            "{_weight_words4, _weight_words5, _weight_words6, "
            "_weight_words7}, [$6+16];"
        ),
    ]
    for pair in range(8):
        lines.append(
            f"mov.b32 {{_weights{2 * pair}, _weights{2 * pair + 1}}}, "
            f"_weight_words{pair};"
        )
    for element in range(8):
        lines.append(f"mov.f32 _acc{element}, 0f00000000;")
    for route in range(16):
        data = 4 * route
        lines.extend(
            [
                f"setp.ge.s32 _valid{route}, _index{route}, 0;",
                (
                    f"@_valid{route} mad.wide.s32 _address{route}, "
                    f"_index{route}, 7168, $4;"
                ),
                (
                    f"@_valid{route} ld.global.v4.u32 "
                    f"{{_data{data}, _data{data + 1}, _data{data + 2}, "
                    f"_data{data + 3}}}, [_address{route}];"
                ),
            ]
        )
    for route in range(16):
        for pair in range(4):
            data = 4 * route + pair
            element = 2 * pair
            lines.extend(
                [
                    f"@_valid{route} mov.b32 {{_lo, _hi}}, _data{data};",
                    (
                        f"@_valid{route} fma.rn.f32.bf16 _acc{element}, _lo, "
                        f"_weights{route}, _acc{element};"
                    ),
                    (
                        f"@_valid{route} fma.rn.f32.bf16 _acc{element + 1}, _hi, "
                        f"_weights{route}, _acc{element + 1};"
                    ),
                ]
            )
    for pair in range(4):
        lines.append(f"cvt.rn.bf16x2.f32 ${pair}, _acc{2 * pair + 1}, _acc{2 * pair};")
    lines.append("}")
    return "\n".join(lines)


_TOP16_BF16_FINALIZE_ASM = _make_top16_bf16_finalize_asm()


@dsl_user_op
def finalize_top16_bf16(
    gemm2_vector: cute.Pointer,
    route_indices: cute.Pointer,
    route_weights: cute.Pointer,
    *,
    loc=None,
    ip=None,
):
    """Finalize one Kimi K3 top-16 vector with wide metadata loads."""
    addresses = [
        pointer.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)
        for pointer in (gemm2_vector, route_indices, route_weights)
    ]
    out = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        addresses,
        _TOP16_BF16_FINALIZE_ASM,
        "=r,=r,=r,=r,l,l,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    packed = vector.from_elements(
        ir.VectorType.get([4], T.i32(), loc=loc),
        [llvm.extractvalue(T.i32(), out, [i], loc=loc, ip=ip) for i in range(4)],
        loc=loc,
        ip=ip,
    )
    return cute.TensorSSA(packed, 4, Uint32)


def _mapping(
    tp_size: int,
    latent_dim: int,
    hidden_dim: int,
) -> tuple[int, int, int, int]:
    shard_dim = hidden_dim // tp_size
    cluster_ctas = latent_dim // shard_dim
    threads = shard_dim // VEC_BF16
    shared_roles = tp_size // cluster_ctas
    return shard_dim, cluster_ctas, threads, shared_roles


def validate_shape(*, tp_size: int, latent_dim: int, hidden_dim: int) -> None:
    """Validate constraints imposed by the fused collective mapping."""
    if tp_size <= 0 or latent_dim <= 0 or hidden_dim <= 0:
        raise ValueError("collective dimensions must be positive")
    if hidden_dim % tp_size:
        raise ValueError("hidden_dim must be divisible by tp_size")
    shard, cluster, threads, _ = _mapping(tp_size, latent_dim, hidden_dim)
    if shard % VEC_BF16:
        raise ValueError("hidden_dim / tp_size must be divisible by 8")
    if latent_dim % shard:
        raise ValueError("latent_dim must be an integer multiple of shard_dim")
    if cluster > 16 or cluster & (cluster - 1):
        raise ValueError("collective cluster width must be a power of two <= 16")
    if tp_size % cluster:
        raise ValueError("tp_size must be divisible by collective cluster width")
    if not 32 <= threads <= 1024:
        raise ValueError("collective threads per CTA must be in [32, 1024]")
    if threads < cluster:
        raise ValueError("collective threads must cover every cluster CTA")


def _select_routed_schedule(
    tp_size: int,
    latent_dim: int,
    hidden_dim: int,
    max_m: int,
) -> tuple[int, int]:
    """Match upstream MNNVL's one-cluster-per-token occupancy policy."""
    _, cluster_ctas, threads, _ = _mapping(tp_size, latent_dim, hidden_dim)
    sm_count = torch.cuda.get_device_properties(
        torch.accelerator.current_device_index()
    ).multi_processor_count
    while max_m * cluster_ctas > sm_count and cluster_ctas > 1 and threads <= 512:
        cluster_ctas //= 2
        threads *= 2
    return threads, cluster_ctas


class AllReduceRMSNormWithReduceScatterEarlyExit:
    """One routed role plus one compact ReduceScatter role."""

    def __init__(
        self,
        *,
        rank: int,
        tp_size: int,
        latent_dim: int,
        hidden_dim: int,
        max_m: int,
        max_token_ctas: int,
        fp32_internal: bool = False,
        include_reduce_scatter: bool = True,
        include_routed: bool = True,
        top_k: int = 0,
    ):
        validate_shape(
            tp_size=tp_size,
            latent_dim=latent_dim,
            hidden_dim=hidden_dim,
        )
        if not 0 <= rank < tp_size:
            raise ValueError(f"rank must be in [0,{tp_size}), got {rank}")
        if not include_routed and not include_reduce_scatter:
            raise ValueError("at least one collective role must be enabled")
        self.rank = rank
        self.tp_size = tp_size
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        (
            self.shard_dim,
            mapped_cluster,
            mapped_threads,
            shared_roles,
        ) = _mapping(tp_size, latent_dim, hidden_dim)
        seven_cta_geometry = (
            include_routed
            and max_m <= _SEVEN_CTA_MAX_M
            and max_token_ctas == max_m
            and (tp_size, latent_dim, hidden_dim) == (8, 3584, 7168)
        )
        self.seven_cta_geometry = seven_cta_geometry
        self.single_token_geometry = seven_cta_geometry and max_m == 1
        if include_reduce_scatter:
            if seven_cta_geometry:
                self.cluster_ctas = 7
                self.threads = 64
                shared_roles = (tp_size + self.cluster_ctas - 1) // self.cluster_ctas
            else:
                self.cluster_ctas = mapped_cluster
                self.threads = mapped_threads
        else:
            if seven_cta_geometry:
                self.threads, self.cluster_ctas = 64, 7
            else:
                self.threads, self.cluster_ctas = _select_routed_schedule(
                    tp_size, latent_dim, hidden_dim, max_m
                )
        self.shared_roles = 1 if include_reduce_scatter else shared_roles
        self.shared_destination_stride = self.shared_roles * self.cluster_ctas
        self.shared_destinations_per_cta = (
            self.tp_size + self.shared_destination_stride - 1
        ) // self.shared_destination_stride
        self.shard_vectors = self.shard_dim // VEC_BF16
        # Diagnostic specialization: a one-role grid executes only the routed
        # AllReduce/RMSNorm path.  Keep this compile-time so the production
        # fused path is unchanged when include_reduce_scatter=True.
        if include_routed and include_reduce_scatter:
            self.roles = 1 + self.shared_roles
        elif include_routed:
            self.roles = 1
        else:
            self.roles = self.shared_roles
        self.warps = (self.threads + 31) // 32
        self.last_warp_lanes = self.threads - (self.warps - 1) * 32
        self.last_warp_mask = (1 << self.last_warp_lanes) - 1
        # The upstream MNNVL oneshot protocol assigns one cluster to each
        # token.  Keep that exact ownership in the routed-only diagnostic;
        # reusing a cluster for multiple token waves allows the Lamport
        # generation metadata to change between waves.
        self.token_ctas = (
            min(max_m, max_token_ctas) if include_reduce_scatter else max_m
        )
        self.fp32_internal = fp32_internal
        self.include_routed = include_routed
        self.top_k = top_k

    @cute.jit
    def __call__(
        self,
        latent_source: cute.Tensor,
        gamma: cute.Tensor,
        latent_output: cute.Tensor,
        routed_workspace: cute.Tensor,
        latent_flags: cute.Tensor,
        latent_multicast_ptr: Int64,
        shared_source: cute.Tensor,
        shared_output: cute.Tensor,
        shared_workspace: cute.Tensor,
        shared_flags: cute.Tensor,
        shared_peer_ptrs: cute.Tensor,
        m: Int32,
        epsilon: Float32,
        stream: cuda.CUstream,
        expert_weights: cute.Tensor,
        expanded_idx_to_permuted_idx: cute.Tensor,
    ):
        grid_x = m if cutlass.const_expr(self.seven_cta_geometry) else self.token_ctas
        self.kernel(
            latent_source,
            gamma,
            latent_output,
            routed_workspace,
            latent_flags,
            latent_multicast_ptr,
            shared_source,
            shared_output,
            shared_workspace,
            shared_flags,
            shared_peer_ptrs,
            m,
            epsilon,
            expert_weights,
            expanded_idx_to_permuted_idx,
        ).launch(
            grid=(grid_x, self.cluster_ctas, self.roles),
            block=(self.threads, 1, 1),
            cluster=(1, self.cluster_ctas, 1),
            smem=2 * self.cluster_ctas * self.warps * 4,
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def kernel(
        self,
        latent_source: cute.Tensor,
        gamma: cute.Tensor,
        latent_output: cute.Tensor,
        routed_workspace: cute.Tensor,
        latent_flags: cute.Tensor,
        latent_multicast_ptr: Int64,
        shared_source: cute.Tensor,
        shared_output: cute.Tensor,
        shared_workspace: cute.Tensor,
        shared_flags: cute.Tensor,
        shared_peer_ptrs: cute.Tensor,
        m: Int32,
        epsilon: Float32,
        expert_weights: cute.Tensor,
        expanded_idx_to_permuted_idx: cute.Tensor,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        token_cta, cta_y, role = cute.arch.block_idx()
        logical_role = role
        if cutlass.const_expr(not self.include_routed):
            # A shared-only grid starts at z=0, while _token_device reserves
            # logical role 0 for the routed collective.
            logical_role = role + Int32(1)
        cluster_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())

        cute.arch.griddepcontrol_wait()
        token = token_cta
        parity = Int32(0)
        while token < m:
            self._token_device(
                latent_source,
                gamma,
                latent_output,
                routed_workspace,
                latent_flags,
                latent_multicast_ptr,
                shared_source,
                shared_output,
                shared_workspace,
                shared_flags,
                shared_peer_ptrs,
                m,
                epsilon,
                token,
                parity,
                token_cta,
                cta_y,
                logical_role,
                cluster_rank,
                tidx,
                expert_weights,
                expanded_idx_to_permuted_idx,
            )
            token = token + self.token_ctas
            parity = parity ^ Int32(1)

    @cute.jit
    def _token_device(
        self,
        latent_source: cute.Tensor,
        gamma: cute.Tensor,
        latent_output: cute.Tensor,
        routed_workspace: cute.Tensor,
        latent_flags: cute.Tensor,
        latent_multicast_ptr: Int64,
        shared_source: cute.Tensor,
        shared_output: cute.Tensor,
        shared_workspace: cute.Tensor,
        shared_flags: cute.Tensor,
        shared_peer_ptrs: cute.Tensor,
        m: Int32,
        epsilon: Float32,
        token: Int32,
        parity: Int32,
        token_cta: Int32,
        cta_y: Int32,
        role: Int32,
        cluster_rank: Int32,
        tidx: Int32,
        expert_weights: cute.Tensor,
        expanded_idx_to_permuted_idx: cute.Tensor,
    ):
        if role == 0:
            # ---------------- routed AllReduce + RMSNorm ----------------
            packed_idx = cluster_rank * self.threads + tidx
            element_offset = (
                Int64(token) * self.latent_dim + Int64(packed_idx) * VEC_BF16
            )
            current_index = cute.arch.load((latent_flags.iterator + 0).llvm_ptr, Uint32)
            dirty_index = cute.arch.load((latent_flags.iterator + 1).llvm_ptr, Uint32)
            bytes_per_buffer = cute.arch.load(
                (latent_flags.iterator + 2).llvm_ptr, Uint32
            )
            dirty_num_stages = cute.arch.load(
                (latent_flags.iterator + 3).llvm_ptr, Uint32
            )
            bytes_to_clear = cute.arch.load(
                (latent_flags.iterator + 4).llvm_ptr, Uint32
            )
            current_elements = Int64(current_index) * (
                Int64(bytes_per_buffer) // Int64(2)
            )
            dirty_elements = Int64(dirty_index) * (Int64(bytes_per_buffer) // Int64(2))

            if cutlass.const_expr(self.top_k > 0):
                # finalize topk reduction
                if cutlass.const_expr(
                    self.top_k == 16
                    and self.latent_dim == 3584
                    and expert_weights.element_type == BFloat16
                ):
                    gemm2_vector = cute.make_ptr(
                        BFloat16,
                        (
                            latent_source.iterator + Int64(packed_idx) * VEC_BF16
                        ).llvm_ptr,
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    )
                    route_indices = cute.make_ptr(
                        Int32,
                        (
                            expanded_idx_to_permuted_idx.iterator
                            + Int64(token) * self.top_k
                        ).llvm_ptr,
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    )
                    route_weights = cute.make_ptr(
                        BFloat16,
                        (expert_weights.iterator + Int64(token) * self.top_k).llvm_ptr,
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    )
                    local_packed = sanitize_negative_zero_u32x4(
                        finalize_top16_bf16(
                            gemm2_vector,
                            route_indices,
                            route_weights,
                        )
                    )
                else:
                    local_values = cute.make_rmem_tensor(
                        cute.make_layout((VEC_BF16,)), Float32
                    )
                    for element in cutlass.range_constexpr(VEC_BF16):
                        local_values[element] = Float32(0.0)
                    for slot in cutlass.range_constexpr(self.top_k):
                        permuted_idx = expanded_idx_to_permuted_idx[token, slot]
                        if permuted_idx >= Int32(0):
                            permuted_element = (
                                Int64(permuted_idx) * self.latent_dim
                                + Int64(packed_idx) * VEC_BF16
                            )
                            permuted_ptr = cute.make_ptr(
                                BFloat16,
                                (latent_source.iterator + permuted_element).llvm_ptr,
                                cute.AddressSpace.gmem,
                                assumed_align=16,
                            )
                            values = packed_u32x4_to_bf16x8(
                                load_global_u32x4(permuted_ptr, volatile=False)
                            )
                            weight = expert_weights[token, slot].to(Float32)
                            for element in cutlass.range_constexpr(VEC_BF16):
                                local_values[element] = (
                                    local_values[element]
                                    + values[element].to(Float32) * weight
                                )
                    local_packed = sanitize_negative_zero_u32x4(
                        bf16x8_to_packed_u32x4(local_values.load().to(BFloat16))
                    )
            else:
                local_ptr = cute.make_ptr(
                    BFloat16,
                    (latent_source.iterator + element_offset).llvm_ptr,
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                )
                local_packed = sanitize_negative_zero_u32x4(
                    load_global_u32x4(local_ptr, volatile=False)
                )
            multicast_offset = (
                Int64(current_index) * Int64(bytes_per_buffer)
                + (
                    (Int64(token) * self.tp_size + self.rank) * self.latent_dim
                    + Int64(packed_idx) * VEC_BF16
                )
                * 2
            )
            stmc_bf16x8(
                latent_multicast_ptr + multicast_offset,
                local_packed,
            )
            cute.arch.griddepcontrol_launch_dependents()

            if cutlass.const_expr(not self.single_token_geometry):
                cute.arch.cluster_arrive()
                if cluster_rank == 0 and tidx < 32:
                    cute.arch.cluster_wait()
                    if tidx == 0:
                        red_async_release_gpu_add_u32(
                            latent_flags.iterator + 8, Uint32(1)
                        )

            global_tid = (
                Int64(token) * self.cluster_ctas + Int64(cta_y)
            ) * self.threads + Int64(tidx)
            total_threads = Int64(m) * self.cluster_ctas * self.threads
            clear_fragments = (Int64(bytes_to_clear) + PACKED_BYTES - 1) // PACKED_BYTES
            clear_idx = global_tid
            if dirty_num_stages > Uint32(0):
                while clear_idx < clear_fragments:
                    clear_ptr = cute.make_ptr(
                        BFloat16,
                        (
                            routed_workspace.iterator
                            + dirty_elements
                            + clear_idx * VEC_BF16
                        ).llvm_ptr,
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    )
                    store_lamport_sentinel_128(clear_ptr)
                    clear_idx = clear_idx + total_threads

            rank_words = cute.make_rmem_tensor(
                cute.make_layout((self.tp_size, 4), stride=(4, 1)), Uint32
            )
            for word in cutlass.range_constexpr(4):
                rank_words[self.rank, word] = local_packed[word]
            valid = False
            while not valid:
                valid = True
                for source_rank in cutlass.range_constexpr(self.tp_size):
                    if cutlass.const_expr(source_rank != self.rank):
                        remote_element = current_elements + (
                            (Int64(token) * self.tp_size + source_rank)
                            * self.latent_dim
                            + Int64(packed_idx) * VEC_BF16
                        )
                        remote_ptr = cute.make_ptr(
                            BFloat16,
                            (routed_workspace.iterator + remote_element).llvm_ptr,
                            cute.AddressSpace.gmem,
                            assumed_align=16,
                        )
                        remote = load_global_u32x4(remote_ptr, volatile=True)
                        for word in cutlass.range_constexpr(4):
                            rank_words[source_rank, word] = remote[word]
                        valid = valid & (not fragment_is_dirty(remote))

            accum = cute.make_rmem_tensor(cute.make_layout((VEC_BF16,)), Float32)
            for element in cutlass.range_constexpr(VEC_BF16):
                accum[element] = Float32(0.0)
            for source_rank in cutlass.range_constexpr(self.tp_size):
                values = packed_u32x4_to_bf16x8(
                    rank_words[source_rank, None].load()
                ).to(Float32)
                for element in cutlass.range_constexpr(VEC_BF16):
                    accum[element] = accum[element] + values[element]

            if cutlass.const_expr(self.fp32_internal):
                # High-precision fused mode: retain the rank reduction in
                # FP32 through the RMS square and row reduction.
                norm_input = accum.load()
                norm_square = norm_input * norm_input
            else:
                norm_input_bf16 = accum.load().to(BFloat16)
                norm_input = norm_input_bf16.to(Float32)
                # Upstream-compatible mode: FlashInfer evaluates BF16 *
                # BF16 first, then promotes the rounded square to FP32.
                norm_square = (norm_input_bf16 * norm_input_bf16).to(Float32)
            thread_sum = norm_square.reduce(
                cute.ReductionOp.ADD,
                init_val=Float32(0.0),
                reduction_profile=0,
            )
            smem = cutlass.memory.SmemAllocator()
            cluster_sums = smem.allocate_tensor(
                Float32,
                cute.make_layout((2 * self.cluster_ctas * self.warps,)),
                byte_alignment=16,
            )
            lane = cute.arch.lane_idx()
            warp_idx = cute.arch.warp_idx()
            warp_sum = warp_sum_specialized(
                thread_sum,
                warp_idx,
                lane,
                self.warps,
                self.last_warp_lanes,
                self.last_warp_mask,
            )
            # Alternate DSM slots until the next cluster synchronization so
            # peers may safely begin publishing the following token wave.
            parity_offset = parity * Int32(self.cluster_ctas * self.warps)
            if lane < self.cluster_ctas:
                local_slot = (
                    cluster_sums.iterator
                    + parity_offset
                    + cluster_rank * self.warps
                    + warp_idx
                )
                remote_slot = map_shared_to_peer(local_slot, lane)
                store_shared_cluster_f32(remote_slot, warp_sum)
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()

            full_sum = Float32(0.0)
            for peer in cutlass.range_constexpr(self.cluster_ctas):
                peer_slot = cluster_sums.iterator + parity_offset + peer * self.warps
                if cutlass.const_expr(self.warps == 4):
                    sum0, sum1, sum2, sum3 = load_shared_f32x4(peer_slot)
                    full_sum = full_sum + sum0 + sum1 + sum2 + sum3
                elif cutlass.const_expr(self.warps == 2):
                    sum0, sum1 = load_shared_f32x2(peer_slot)
                    full_sum = full_sum + sum0 + sum1
                else:
                    for peer_warp in cutlass.range_constexpr(self.warps):
                        full_sum = (
                            full_sum
                            + cluster_sums[
                                parity_offset + peer * self.warps + peer_warp
                            ]
                        )
            inv_rms = cute.math.rsqrt(
                full_sum / Float32(self.latent_dim) + epsilon, fastmath=True
            )
            gamma_ptr = cute.make_ptr(
                BFloat16,
                (gamma.iterator + Int64(packed_idx) * VEC_BF16).llvm_ptr,
                cute.AddressSpace.gmem,
                assumed_align=16,
            )
            gamma_values = packed_u32x4_to_bf16x8(
                load_global_u32x4(gamma_ptr, volatile=False)
            )
            result = (norm_input * inv_rms * gamma_values.to(Float32)).to(BFloat16)
            store_global_u32x4(
                Int64((latent_output.iterator + element_offset).toint()),
                bf16x8_to_packed_u32x4(result),
                volatile=False,
            )

            # The general schedule waits until every token cluster has loaded
            # this generation. The M=1 schedule has only this cluster, whose
            # DSM barrier above already covers all routed CTAs.
            if (
                token_cta == 0
                and token + self.token_ctas >= m
                and cta_y == 0
                and tidx == 0
            ):
                access_counter = latent_flags.iterator + 8
                if cutlass.const_expr(not self.single_token_geometry):
                    arrived = load_volatile_u32(access_counter)
                    while arrived < Uint32(m):
                        arrived = load_volatile_u32(access_counter)
                next_index = (current_index + Uint32(1)) % Uint32(LAMPORT_GENERATIONS)
                actual_bytes = Uint32(m) * Uint32(self.tp_size * self.latent_dim * 2)
                cute.arch.store((latent_flags.iterator + 0).llvm_ptr, next_index)
                cute.arch.store((latent_flags.iterator + 1).llvm_ptr, current_index)
                cute.arch.store(
                    (latent_flags.iterator + 2).llvm_ptr,
                    bytes_per_buffer,
                )
                cute.arch.store((latent_flags.iterator + 3).llvm_ptr, Uint32(1))
                cute.arch.store((latent_flags.iterator + 4).llvm_ptr, actual_bytes)
                for index in cutlass.range_constexpr(5, 8):
                    cute.arch.store(
                        (latent_flags.iterator + index).llvm_ptr,
                        Uint32(0),
                    )
                cute.arch.store(access_counter.llvm_ptr, Uint32(0))

        else:
            # ---------------- shared ReduceScatter ----------------
            shared_group = role - 1
            destination = shared_group * self.cluster_ctas + cluster_rank
            current_index = cute.arch.load((shared_flags.iterator + 0).llvm_ptr, Uint32)
            dirty_index = cute.arch.load((shared_flags.iterator + 1).llvm_ptr, Uint32)
            bytes_per_buffer = cute.arch.load(
                (shared_flags.iterator + 2).llvm_ptr, Uint32
            )
            dirty_num_stages = cute.arch.load(
                (shared_flags.iterator + 3).llvm_ptr, Uint32
            )
            bytes_to_clear = cute.arch.load(
                (shared_flags.iterator + 4).llvm_ptr, Uint32
            )
            current_elements = Int64(current_index) * (
                Int64(bytes_per_buffer) // Int64(2)
            )
            dirty_elements = Int64(dirty_index) * (Int64(bytes_per_buffer) // Int64(2))

            for destination_round in cutlass.range_constexpr(
                self.shared_destinations_per_cta
            ):
                round_destination = destination + Int32(
                    destination_round * self.shared_destination_stride
                )
                if round_destination < Int32(self.tp_size):
                    peer_base = cute.arch.load(
                        (shared_peer_ptrs.iterator + round_destination).llvm_ptr,
                        Int64,
                    )
                    vector = tidx
                    while vector < self.shard_vectors:
                        source_element = (
                            Int64(token) * self.hidden_dim
                            + Int64(round_destination) * self.shard_dim
                            + Int64(vector) * VEC_BF16
                        )
                        source_ptr = cute.make_ptr(
                            BFloat16,
                            (shared_source.iterator + source_element).llvm_ptr,
                            cute.AddressSpace.gmem,
                            assumed_align=16,
                        )
                        local_packed = sanitize_negative_zero_u32x4(
                            load_global_u32x4(source_ptr, volatile=False)
                        )
                        destination_element = current_elements + (
                            (Int64(token) * self.tp_size + self.rank) * self.shard_dim
                            + Int64(vector) * VEC_BF16
                        )
                        store_global_u32x4(
                            peer_base + destination_element * 2,
                            local_packed,
                            volatile=False,
                        )
                        vector = vector + self.threads

            cute.arch.griddepcontrol_launch_dependents()

            # One arrival per shared cluster and token.
            cute.arch.cluster_arrive()
            if cluster_rank == 0 and tidx < 32:
                cute.arch.cluster_wait()
                if tidx == 0:
                    red_async_release_gpu_add_u32(shared_flags.iterator + 8, Uint32(1))

            total_threads = Int64(m) * self.tp_size * self.threads
            clear_fragments = (Int64(bytes_to_clear) + PACKED_BYTES - 1) // PACKED_BYTES
            for destination_round in cutlass.range_constexpr(
                self.shared_destinations_per_cta
            ):
                round_destination = destination + Int32(
                    destination_round * self.shared_destination_stride
                )
                global_tid = (
                    Int64(token) * self.tp_size + Int64(round_destination)
                ) * self.threads + Int64(tidx)
                clear_idx = global_tid
                if round_destination < Int32(
                    self.tp_size
                ) and dirty_num_stages > Uint32(0):
                    while clear_idx < clear_fragments:
                        clear_ptr = cute.make_ptr(
                            BFloat16,
                            (
                                shared_workspace.iterator
                                + dirty_elements
                                + clear_idx * VEC_BF16
                            ).llvm_ptr,
                            cute.AddressSpace.gmem,
                            assumed_align=16,
                        )
                        store_lamport_sentinel_128(clear_ptr)
                        clear_idx = clear_idx + total_threads

                if round_destination == self.rank:
                    vector = tidx
                    while vector < self.shard_vectors:
                        rank_words = cute.make_rmem_tensor(
                            cute.make_layout((self.tp_size, 4), stride=(4, 1)),
                            Uint32,
                        )
                        valid = False
                        while not valid:
                            valid = True
                            for source_rank in cutlass.range_constexpr(self.tp_size):
                                remote_element = current_elements + (
                                    (Int64(token) * self.tp_size + source_rank)
                                    * self.shard_dim
                                    + Int64(vector) * VEC_BF16
                                )
                                remote_ptr = cute.make_ptr(
                                    BFloat16,
                                    (
                                        shared_workspace.iterator + remote_element
                                    ).llvm_ptr,
                                    cute.AddressSpace.gmem,
                                    assumed_align=16,
                                )
                                remote = load_global_u32x4(remote_ptr, volatile=True)
                                for word in cutlass.range_constexpr(4):
                                    rank_words[source_rank, word] = remote[word]
                                valid = valid & (not fragment_is_dirty(remote))

                        accum = cute.make_rmem_tensor(
                            cute.make_layout((VEC_BF16,)), Float32
                        )
                        for element in cutlass.range_constexpr(VEC_BF16):
                            accum[element] = Float32(0.0)
                        for source_rank in cutlass.range_constexpr(self.tp_size):
                            values = packed_u32x4_to_bf16x8(
                                rank_words[source_rank, None].load()
                            ).to(Float32)
                            for element in cutlass.range_constexpr(VEC_BF16):
                                accum[element] = accum[element] + values[element]
                        result = accum.load().to(BFloat16)
                        output_element = (
                            Int64(token) * self.hidden_dim
                            + self.rank * self.shard_dim
                            + Int64(vector) * VEC_BF16
                        )
                        store_global_u32x4(
                            Int64((shared_output.iterator + output_element).toint()),
                            bf16x8_to_packed_u32x4(result),
                            volatile=False,
                        )
                        vector = vector + self.threads

                    cute.arch.barrier()
            if (
                token_cta == 0
                and token + self.token_ctas >= m
                and shared_group == 0
                and cluster_rank == 0
                and tidx == 0
            ):
                access_counter = shared_flags.iterator + 8
                arrived = load_volatile_u32(access_counter)
                target = Uint32(m) * Uint32(self.shared_roles)
                while arrived < target:
                    arrived = load_volatile_u32(access_counter)
                next_index = (current_index + Uint32(1)) % Uint32(LAMPORT_GENERATIONS)
                actual_bytes = Uint32(m) * Uint32(self.tp_size * self.shard_dim * 2)
                cute.arch.store((shared_flags.iterator + 0).llvm_ptr, next_index)
                cute.arch.store((shared_flags.iterator + 1).llvm_ptr, current_index)
                cute.arch.store(
                    (shared_flags.iterator + 2).llvm_ptr,
                    bytes_per_buffer,
                )
                cute.arch.store((shared_flags.iterator + 3).llvm_ptr, Uint32(1))
                cute.arch.store((shared_flags.iterator + 4).llvm_ptr, actual_bytes)
                for index in cutlass.range_constexpr(5, 8):
                    cute.arch.store(
                        (shared_flags.iterator + index).llvm_ptr,
                        Uint32(0),
                    )
                cute.arch.store(access_counter.llvm_ptr, Uint32(0))


_COMPILED: dict[tuple[object, ...], Any] = {}
_WIDE_FLAT_COMPILED: dict[tuple[object, ...], Any] = {}


class WideFlatAllReduceRMSNormWithReduceScatter:
    """Non-cluster 2-phase (publish-all -> clear-dirty -> poll-all) wide-M
    routed AllReduce+RMSNorm + shared ReduceScatter for TP=8 Kimi-K3
    (latent_dim=3584, hidden_dim=7168, top_k=0).

    Design invariants:
    - cluster=(1, 1, 1), threads=448 (14 full warps), roles=2.
    - token_ctas <= sm_count // 2 so total CTAs (<= sm_count) are guaranteed
      simultaneously resident across all 8 ranks (deadlock-free Lamport).
    - Phase 1 blasts all tokens owned by a CTA back-to-back before Phase 2
      clears the prior dirty Lamport generation (overlapping NVLink flight),
      collapsing M/32 serial NVLink RTT stalls down to 1 RTT per call.
    - Both roles use deterministic FP32 software reduction (never NVLS
      hardware BF16 ld_reduce, avoiding SM103 BF16 rounding drift).
    - Role 1 splits the 8-rank ReduceScatter receive across all 4 subgroups
      (2 source ranks per thread) with bank-conflict-free SoA double-buffered
      SMEM (28 KiB), eliminating the 75% idle CTAs of the 4-CTA cluster kernel.
    """

    def __init__(
        self,
        *,
        rank: int,
        tp_size: int,
        latent_dim: int,
        hidden_dim: int,
        max_m: int,
        max_token_ctas: int,
        fp32_internal: bool = False,
    ) -> None:
        if (tp_size, latent_dim, hidden_dim) != (8, 3584, 7168):
            raise ValueError(
                "WideFlatAllReduceRMSNormWithReduceScatter requires "
                "(tp_size=8, latent_dim=3584, hidden_dim=7168), got "
                f"({tp_size}, {latent_dim}, {hidden_dim})."
            )
        if not 0 <= rank < tp_size:
            raise ValueError(f"rank must be in [0,{tp_size}), got {rank}")
        if max_m < 1 or max_token_ctas < 1:
            raise ValueError(
                f"max_m ({max_m}) and max_token_ctas ({max_token_ctas}) must be >= 1"
            )
        self.rank = rank
        self.tp_size = tp_size
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.shard_dim = hidden_dim // tp_size  # 896
        self.shard_vectors = _WIDE_FLAT_SHARD_VECTORS  # 112
        self.threads = _WIDE_FLAT_THREADS  # 448
        self.warps = _WIDE_FLAT_WARPS  # 14
        self.roles = 2
        self.token_ctas = min(max_m, max_token_ctas)
        self.fp32_internal = fp32_internal

    @cute.jit
    def __call__(
        self,
        latent_source: cute.Tensor,
        gamma: cute.Tensor,
        latent_output: cute.Tensor,
        routed_workspace: cute.Tensor,
        latent_flags: cute.Tensor,
        latent_multicast_ptr: Int64,
        shared_source: cute.Tensor,
        shared_output: cute.Tensor,
        shared_workspace: cute.Tensor,
        shared_flags: cute.Tensor,
        shared_peer_ptrs: cute.Tensor,
        m: Int32,
        epsilon: Float32,
        stream: cuda.CUstream,
    ):
        grid_x = cutlass.min(m, Int32(self.token_ctas))
        self.kernel(
            latent_source,
            gamma,
            latent_output,
            routed_workspace,
            latent_flags,
            latent_multicast_ptr,
            shared_source,
            shared_output,
            shared_workspace,
            shared_flags,
            shared_peer_ptrs,
            m,
            epsilon,
        ).launch(
            grid=(grid_x, 1, self.roles),
            block=(self.threads, 1, 1),
            smem=_WIDE_FLAT_SMEM_FLOATS * 4,
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def kernel(
        self,
        latent_source: cute.Tensor,
        gamma: cute.Tensor,
        latent_output: cute.Tensor,
        routed_workspace: cute.Tensor,
        latent_flags: cute.Tensor,
        latent_multicast_ptr: Int64,
        shared_source: cute.Tensor,
        shared_output: cute.Tensor,
        shared_workspace: cute.Tensor,
        shared_flags: cute.Tensor,
        shared_peer_ptrs: cute.Tensor,
        m: Int32,
        epsilon: Float32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        token_cta, _, role = cute.arch.block_idx()
        grid_x, _, _ = cute.arch.grid_dim()
        smem = cutlass.memory.SmemAllocator()
        smem_buf = smem.allocate_tensor(
            Float32,
            cute.make_layout((_WIDE_FLAT_SMEM_FLOATS,)),
            byte_alignment=16,
        )

        cute.arch.griddepcontrol_wait()

        if role == Int32(0):
            # ---------------- routed AllReduce + RMSNorm ----------------
            current_index = cute.arch.load((latent_flags.iterator + 0).llvm_ptr, Uint32)
            dirty_index = cute.arch.load((latent_flags.iterator + 1).llvm_ptr, Uint32)
            bytes_per_buffer = cute.arch.load(
                (latent_flags.iterator + 2).llvm_ptr, Uint32
            )
            dirty_num_stages = cute.arch.load(
                (latent_flags.iterator + 3).llvm_ptr, Uint32
            )
            bytes_to_clear = cute.arch.load(
                (latent_flags.iterator + 4).llvm_ptr, Uint32
            )
            current_elements = Int64(current_index) * (
                Int64(bytes_per_buffer) // Int64(2)
            )
            dirty_elements = Int64(dirty_index) * (Int64(bytes_per_buffer) // Int64(2))

            # Phase 1: blast all owned tokens out over NVLS multicast.
            token = token_cta
            while token < m:
                element_offset = (
                    Int64(token) * self.latent_dim + Int64(tidx) * VEC_BF16
                )
                local_ptr = cute.make_ptr(
                    BFloat16,
                    (latent_source.iterator + element_offset).llvm_ptr,
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                )
                local_packed = sanitize_negative_zero_u32x4(
                    load_global_u32x4(local_ptr, volatile=False)
                )
                multicast_offset = (
                    Int64(current_index) * Int64(bytes_per_buffer)
                    + (
                        (Int64(token) * self.tp_size + self.rank) * self.latent_dim
                        + Int64(tidx) * VEC_BF16
                    )
                    * 2
                )
                stmc_bf16x8(
                    latent_multicast_ptr + multicast_offset,
                    local_packed,
                )
                token = token + grid_x

            cute.arch.barrier()
            if tidx == Int32(0):
                red_async_release_gpu_add_u32(latent_flags.iterator + 8, Uint32(1))
            cute.arch.griddepcontrol_launch_dependents()

            # Phase 2: clear previous dirty generation while NVLink data flies.
            if dirty_num_stages > Uint32(0):
                clear_fragments = (
                    Int64(bytes_to_clear) + PACKED_BYTES - 1
                ) // PACKED_BYTES
                global_tid = Int64(token_cta) * self.threads + Int64(tidx)
                total_threads = Int64(grid_x) * self.threads
                clear_idx = global_tid
                while clear_idx < clear_fragments:
                    clear_ptr = cute.make_ptr(
                        BFloat16,
                        (
                            routed_workspace.iterator
                            + dirty_elements
                            + clear_idx * VEC_BF16
                        ).llvm_ptr,
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    )
                    store_lamport_sentinel_128(clear_ptr)
                    clear_idx = clear_idx + total_threads

            # Phase 3: poll peers, deterministic FP32 sum, single-CTA RMSNorm.
            gamma_ptr = cute.make_ptr(
                BFloat16,
                (gamma.iterator + Int64(tidx) * VEC_BF16).llvm_ptr,
                cute.AddressSpace.gmem,
                assumed_align=16,
            )
            gamma_packed = load_global_u32x4(gamma_ptr, volatile=False)
            lane = cute.arch.lane_idx()
            warp_idx = cute.arch.warp_idx()
            rank_words = cute.make_rmem_tensor(
                cute.make_layout((self.tp_size, 4), stride=(4, 1)), Uint32
            )
            accum = cute.make_rmem_tensor(cute.make_layout((VEC_BF16,)), Float32)

            token = token_cta
            parity = Int32(0)
            while token < m:
                element_offset = (
                    Int64(token) * self.latent_dim + Int64(tidx) * VEC_BF16
                )
                local_ptr = cute.make_ptr(
                    BFloat16,
                    (latent_source.iterator + element_offset).llvm_ptr,
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                )
                self_packed = load_global_u32x4(local_ptr, volatile=False)
                for word in cutlass.range_constexpr(4):
                    rank_words[self.rank, word] = self_packed[word]

                valid = False
                while not valid:
                    valid = True
                    for source_rank in cutlass.range_constexpr(self.tp_size):
                        if cutlass.const_expr(source_rank != self.rank):
                            remote_element = current_elements + (
                                (Int64(token) * self.tp_size + source_rank)
                                * self.latent_dim
                                + Int64(tidx) * VEC_BF16
                            )
                            remote_ptr = cute.make_ptr(
                                BFloat16,
                                (routed_workspace.iterator + remote_element).llvm_ptr,
                                cute.AddressSpace.gmem,
                                assumed_align=16,
                            )
                            remote = load_global_u32x4(remote_ptr, volatile=True)
                            for word in cutlass.range_constexpr(4):
                                rank_words[source_rank, word] = remote[word]
                            valid = valid & (not fragment_is_dirty(remote))

                for element in cutlass.range_constexpr(VEC_BF16):
                    accum[element] = Float32(0.0)
                for source_rank in cutlass.range_constexpr(self.tp_size):
                    values = packed_u32x4_to_bf16x8(
                        rank_words[source_rank, None].load()
                    ).to(Float32)
                    for element in cutlass.range_constexpr(VEC_BF16):
                        accum[element] = accum[element] + values[element]

                if cutlass.const_expr(self.fp32_internal):
                    norm_input = accum.load()
                    norm_square = norm_input * norm_input
                else:
                    norm_input_bf16 = accum.load().to(BFloat16)
                    norm_input = norm_input_bf16.to(Float32)
                    norm_square = (norm_input_bf16 * norm_input_bf16).to(Float32)

                thread_sum = norm_square.reduce(
                    cute.ReductionOp.ADD,
                    init_val=Float32(0.0),
                    reduction_profile=0,
                )
                warp_sum = thread_sum
                for offset in cutlass.range_constexpr(16, 0, -1):
                    if cutlass.const_expr(offset in (16, 8, 4, 2, 1)):
                        warp_sum = warp_sum + cute.arch.shuffle_sync_bfly(
                            warp_sum,
                            offset=offset,
                            mask=-1,
                            mask_and_clamp=31,
                        )
                warp_base = parity * Int32(self.warps)
                if lane == Int32(0):
                    smem_buf[warp_base + warp_idx] = warp_sum
                cute.arch.barrier()

                full_sum = Float32(0.0)
                for w in cutlass.range_constexpr(_WIDE_FLAT_WARPS):
                    full_sum = full_sum + smem_buf[warp_base + Int32(w)]

                inv_rms = cute.math.rsqrt(
                    full_sum / Float32(self.latent_dim) + epsilon, fastmath=True
                )
                gamma_values = packed_u32x4_to_bf16x8(gamma_packed).to(Float32)
                result = (norm_input * inv_rms * gamma_values).to(BFloat16)
                store_global_u32x4(
                    Int64((latent_output.iterator + element_offset).toint()),
                    bf16x8_to_packed_u32x4(result),
                    volatile=False,
                )
                token = token + grid_x
                parity = parity ^ Int32(1)

            if token_cta == Int32(0) and tidx == Int32(0):
                access_counter = latent_flags.iterator + 8
                arrived = load_acquire_gpu_u32(access_counter)
                while arrived < Uint32(grid_x):
                    arrived = load_acquire_gpu_u32(access_counter)
                next_index = (current_index + Uint32(1)) % Uint32(LAMPORT_GENERATIONS)
                actual_bytes = Uint32(m) * Uint32(self.tp_size * self.latent_dim * 2)
                cute.arch.store((latent_flags.iterator + 0).llvm_ptr, next_index)
                cute.arch.store((latent_flags.iterator + 1).llvm_ptr, current_index)
                cute.arch.store(
                    (latent_flags.iterator + 2).llvm_ptr,
                    bytes_per_buffer,
                )
                cute.arch.store((latent_flags.iterator + 3).llvm_ptr, Uint32(1))
                cute.arch.store((latent_flags.iterator + 4).llvm_ptr, actual_bytes)
                for index in cutlass.range_constexpr(5, 8):
                    cute.arch.store(
                        (latent_flags.iterator + index).llvm_ptr,
                        Uint32(0),
                    )
                cute.arch.store(access_counter.llvm_ptr, Uint32(0))
        else:
            # ---------------- shared ReduceScatter ----------------
            sub = tidx // Int32(_WIDE_FLAT_SHARD_VECTORS)
            vec = tidx - sub * Int32(_WIDE_FLAT_SHARD_VECTORS)

            current_index = cute.arch.load((shared_flags.iterator + 0).llvm_ptr, Uint32)
            dirty_index = cute.arch.load((shared_flags.iterator + 1).llvm_ptr, Uint32)
            bytes_per_buffer = cute.arch.load(
                (shared_flags.iterator + 2).llvm_ptr, Uint32
            )
            dirty_num_stages = cute.arch.load(
                (shared_flags.iterator + 3).llvm_ptr, Uint32
            )
            bytes_to_clear = cute.arch.load(
                (shared_flags.iterator + 4).llvm_ptr, Uint32
            )
            current_elements = Int64(current_index) * (
                Int64(bytes_per_buffer) // Int64(2)
            )
            dirty_elements = Int64(dirty_index) * (Int64(bytes_per_buffer) // Int64(2))

            dest0 = sub
            dest1 = sub + Int32(_WIDE_FLAT_SUBGROUPS)
            peer_base_0 = cute.arch.load(
                (shared_peer_ptrs.iterator + dest0).llvm_ptr, Int64
            )
            peer_base_1 = cute.arch.load(
                (shared_peer_ptrs.iterator + dest1).llvm_ptr, Int64
            )

            # Phase 1: blast all 8 shards for every owned token to peers.
            token = token_cta
            while token < m:
                dst_element = current_elements + (
                    (Int64(token) * self.tp_size + self.rank) * self.shard_dim
                    + Int64(vec) * VEC_BF16
                )
                src_element_0 = (
                    Int64(token) * self.hidden_dim
                    + Int64(dest0) * self.shard_dim
                    + Int64(vec) * VEC_BF16
                )
                src_ptr_0 = cute.make_ptr(
                    BFloat16,
                    (shared_source.iterator + src_element_0).llvm_ptr,
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                )
                packed_0 = sanitize_negative_zero_u32x4(
                    load_global_u32x4(src_ptr_0, volatile=False)
                )
                store_global_u32x4(
                    peer_base_0 + dst_element * 2,
                    packed_0,
                    volatile=False,
                )

                src_element_1 = (
                    Int64(token) * self.hidden_dim
                    + Int64(dest1) * self.shard_dim
                    + Int64(vec) * VEC_BF16
                )
                src_ptr_1 = cute.make_ptr(
                    BFloat16,
                    (shared_source.iterator + src_element_1).llvm_ptr,
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                )
                packed_1 = sanitize_negative_zero_u32x4(
                    load_global_u32x4(src_ptr_1, volatile=False)
                )
                store_global_u32x4(
                    peer_base_1 + dst_element * 2,
                    packed_1,
                    volatile=False,
                )
                token = token + grid_x

            cute.arch.barrier()
            if tidx == Int32(0):
                red_async_release_gpu_add_u32(shared_flags.iterator + 8, Uint32(1))
            cute.arch.griddepcontrol_launch_dependents()

            # Phase 2: clear previous dirty generation while NVLink data flies.
            if dirty_num_stages > Uint32(0):
                clear_fragments = (
                    Int64(bytes_to_clear) + PACKED_BYTES - 1
                ) // PACKED_BYTES
                global_tid = Int64(token_cta) * self.threads + Int64(tidx)
                total_threads = Int64(grid_x) * self.threads
                clear_idx = global_tid
                while clear_idx < clear_fragments:
                    clear_ptr = cute.make_ptr(
                        BFloat16,
                        (
                            shared_workspace.iterator
                            + dirty_elements
                            + clear_idx * VEC_BF16
                        ).llvm_ptr,
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    )
                    store_lamport_sentinel_128(clear_ptr)
                    clear_idx = clear_idx + total_threads

            # Phase 3: all 4 subgroups cooperatively poll & reduce 2 ranks each
            # into bank-conflict-free SoA SMEM (2, 4, 8, 112), then sub==0
            # finishes the deterministic 4-way FP32 sum and stores shared_output.
            r0 = sub * Int32(2)
            pair_words = cute.make_rmem_tensor(
                cute.make_layout((2, 4), stride=(4, 1)), Uint32
            )
            accum = cute.make_rmem_tensor(cute.make_layout((VEC_BF16,)), Float32)

            token = token_cta
            parity = Int32(0)
            while token < m:
                valid = False
                while not valid:
                    valid = True
                    for pair_slot in cutlass.range_constexpr(2):
                        src_rank = r0 + Int32(pair_slot)
                        remote_element = current_elements + (
                            (Int64(token) * self.tp_size + Int64(src_rank))
                            * self.shard_dim
                            + Int64(vec) * VEC_BF16
                        )
                        remote_ptr = cute.make_ptr(
                            BFloat16,
                            (shared_workspace.iterator + remote_element).llvm_ptr,
                            cute.AddressSpace.gmem,
                            assumed_align=16,
                        )
                        remote = load_global_u32x4(remote_ptr, volatile=True)
                        for word in cutlass.range_constexpr(4):
                            pair_words[pair_slot, word] = remote[word]
                        valid = valid & (not fragment_is_dirty(remote))

                v0 = packed_u32x4_to_bf16x8(pair_words[0, None].load()).to(Float32)
                v1 = packed_u32x4_to_bf16x8(pair_words[1, None].load()).to(Float32)
                pbase = parity * Int32(
                    _WIDE_FLAT_SUBGROUPS * VEC_BF16 * _WIDE_FLAT_SHARD_VECTORS
                )
                sub_base = pbase + sub * Int32(VEC_BF16 * _WIDE_FLAT_SHARD_VECTORS)
                for element in cutlass.range_constexpr(VEC_BF16):
                    smem_buf[
                        sub_base + Int32(element * _WIDE_FLAT_SHARD_VECTORS) + vec
                    ] = v0[element] + v1[element]
                cute.arch.barrier()

                if sub == Int32(0):
                    for element in cutlass.range_constexpr(VEC_BF16):
                        s0 = smem_buf[
                            pbase + Int32(element * _WIDE_FLAT_SHARD_VECTORS) + vec
                        ]
                        s1 = smem_buf[
                            pbase
                            + Int32((VEC_BF16 + element) * _WIDE_FLAT_SHARD_VECTORS)
                            + vec
                        ]
                        s2 = smem_buf[
                            pbase
                            + Int32((2 * VEC_BF16 + element) * _WIDE_FLAT_SHARD_VECTORS)
                            + vec
                        ]
                        s3 = smem_buf[
                            pbase
                            + Int32((3 * VEC_BF16 + element) * _WIDE_FLAT_SHARD_VECTORS)
                            + vec
                        ]
                        accum[element] = (s0 + s1) + (s2 + s3)
                    result = accum.load().to(BFloat16)
                    output_element = (
                        Int64(token) * self.hidden_dim
                        + self.rank * self.shard_dim
                        + Int64(vec) * VEC_BF16
                    )
                    store_global_u32x4(
                        Int64((shared_output.iterator + output_element).toint()),
                        bf16x8_to_packed_u32x4(result),
                        volatile=False,
                    )
                token = token + grid_x
                parity = parity ^ Int32(1)

            if token_cta == Int32(0) and tidx == Int32(0):
                access_counter = shared_flags.iterator + 8
                arrived = load_acquire_gpu_u32(access_counter)
                while arrived < Uint32(grid_x):
                    arrived = load_acquire_gpu_u32(access_counter)
                next_index = (current_index + Uint32(1)) % Uint32(LAMPORT_GENERATIONS)
                actual_bytes = Uint32(m) * Uint32(self.tp_size * self.shard_dim * 2)
                cute.arch.store((shared_flags.iterator + 0).llvm_ptr, next_index)
                cute.arch.store((shared_flags.iterator + 1).llvm_ptr, current_index)
                cute.arch.store(
                    (shared_flags.iterator + 2).llvm_ptr,
                    bytes_per_buffer,
                )
                cute.arch.store((shared_flags.iterator + 3).llvm_ptr, Uint32(1))
                cute.arch.store((shared_flags.iterator + 4).llvm_ptr, actual_bytes)
                for index in cutlass.range_constexpr(5, 8):
                    cute.arch.store(
                        (shared_flags.iterator + index).llvm_ptr,
                        Uint32(0),
                    )
                cute.arch.store(access_counter.llvm_ptr, Uint32(0))


def _wide_flat_compile_key(
    rank: int,
    tp_size: int,
    latent_dim: int,
    hidden_dim: int,
    max_m: int,
    max_token_ctas: int,
    fp32_internal: bool,
    workspace_signature: tuple[Any, ...],
):
    return (
        torch.accelerator.current_device_index(),
        rank,
        tp_size,
        latent_dim,
        hidden_dim,
        max_m,
        max_token_ctas,
        fp32_internal,
        workspace_signature,
    )


def _wide_flat_compile_args(
    *,
    latent_dim: int,
    hidden_dim: int,
    max_m: int,
    latent_output: torch.Tensor,
    routed_workspace: torch.Tensor,
    routed_flags: torch.Tensor,
    shared_output: torch.Tensor,
    shared_workspace: torch.Tensor,
    shared_flags: torch.Tensor,
    shared_peer_ptrs: torch.Tensor,
):
    """Symbolic AOT-cacheable arguments matching `_wide_flat_runtime_args` ABI."""
    return (
        _make_fake_row_major(BFloat16, (cute.sym_int32(), latent_dim), assumed_align=16),
        _make_fake_row_major(BFloat16, (latent_dim,), assumed_align=16),
        _make_fake_row_major(BFloat16, tuple(latent_output.shape), assumed_align=16),
        _make_fake_row_major(
            BFloat16,
            tuple(routed_workspace.view(torch.bfloat16).shape),
            assumed_align=16,
        ),
        _make_fake_row_major(
            _torch_to_cutlass_dtype(routed_flags.dtype),
            tuple(routed_flags.shape),
            assumed_align=16,
        ),
        Int64(0),
        _make_fake_row_major(BFloat16, (cute.sym_int32(), hidden_dim), assumed_align=16),
        _make_fake_row_major(BFloat16, tuple(shared_output.shape), assumed_align=16),
        _make_fake_row_major(BFloat16, tuple(shared_workspace.shape), assumed_align=16),
        _make_fake_row_major(
            _torch_to_cutlass_dtype(shared_flags.dtype),
            tuple(shared_flags.shape),
            assumed_align=16,
        ),
        _make_fake_row_major(
            _torch_to_cutlass_dtype(shared_peer_ptrs.dtype),
            tuple(shared_peer_ptrs.shape),
            assumed_align=16,
        ),
        Int32(max_m),
        Float32(0.0),
        make_fake_stream(),
    )


def _wide_flat_runtime_args(
    latent_source: torch.Tensor,
    gamma: torch.Tensor,
    latent_output: torch.Tensor,
    routed_workspace: torch.Tensor,
    routed_flags: torch.Tensor,
    routed_multicast_ptr: int,
    shared_source: torch.Tensor,
    shared_output: torch.Tensor,
    shared_workspace: torch.Tensor,
    shared_flags: torch.Tensor,
    shared_peer_ptrs: torch.Tensor,
    rms_eps: float,
):
    return (
        to_cute_dynamic_m(latent_source, mode=0, assumed_align=16),
        to_cute(gamma, 16),
        to_cute(latent_output, 16),
        _routed_workspace_cute(routed_workspace),
        to_cute(routed_flags, 16),
        Int64(routed_multicast_ptr),
        to_cute_dynamic_m(shared_source, mode=0, assumed_align=16),
        to_cute(shared_output, 16),
        to_cute(shared_workspace, 16),
        to_cute(shared_flags, 16),
        to_cute(shared_peer_ptrs, 16),
        Int32(shared_source.shape[0]),
        Float32(rms_eps),
        cuda.CUstream(torch.cuda.current_stream(latent_source.device).cuda_stream),
    )


def compile_wide_flat_kernel(
    *,
    rank: int,
    tp_size: int,
    latent_dim: int,
    hidden_dim: int,
    max_m: int,
    max_token_ctas: int,
    latent_output: torch.Tensor,
    routed_workspace: torch.Tensor,
    routed_flags: torch.Tensor,
    routed_multicast_ptr: int = 0,
    shared_output: torch.Tensor,
    shared_workspace: torch.Tensor,
    shared_flags: torch.Tensor,
    shared_peer_ptrs: torch.Tensor,
    rms_eps: float = 0.0,
    fp32_internal: bool,
) -> None:
    del routed_multicast_ptr, rms_eps
    ws_sig = _workspace_shape_signature(
        latent_output,
        routed_workspace,
        routed_flags,
        shared_output,
        shared_workspace,
        shared_flags,
        shared_peer_ptrs,
    )
    key = _wide_flat_compile_key(
        rank,
        tp_size,
        latent_dim,
        hidden_dim,
        max_m,
        max_token_ctas,
        fp32_internal,
        ws_sig,
    )
    if key in _WIDE_FLAT_COMPILED:
        return
    device = latent_output.device
    kernel = WideFlatAllReduceRMSNormWithReduceScatter(
        rank=rank,
        tp_size=tp_size,
        latent_dim=latent_dim,
        hidden_dim=hidden_dim,
        max_m=max_m,
        max_token_ctas=max_token_ctas,
        fp32_internal=fp32_internal,
    )
    device_ctx = (
        torch.accelerator.device_index(device.index)
        if device.index is not None
        else contextlib.nullcontext()
    )
    with device_ctx:
        _WIDE_FLAT_COMPILED[key] = cute.compile(
            kernel,
            *_wide_flat_compile_args(
                latent_dim=latent_dim,
                hidden_dim=hidden_dim,
                max_m=max_m,
                latent_output=latent_output,
                routed_workspace=routed_workspace,
                routed_flags=routed_flags,
                shared_output=shared_output,
                shared_workspace=shared_workspace,
                shared_flags=shared_flags,
                shared_peer_ptrs=shared_peer_ptrs,
            ),
        )


def launch_wide_flat(
    latent_source: torch.Tensor,
    gamma: torch.Tensor,
    latent_output: torch.Tensor,
    routed_workspace: torch.Tensor,
    routed_flags: torch.Tensor,
    routed_multicast_ptr: int,
    shared_source: torch.Tensor,
    shared_output: torch.Tensor,
    shared_workspace: torch.Tensor,
    shared_flags: torch.Tensor,
    shared_peer_ptrs: torch.Tensor,
    rms_eps: float,
    *,
    rank: int,
    tp_size: int,
    latent_dim: int,
    hidden_dim: int,
    max_m: int,
    max_token_ctas: int,
    fp32_internal: bool,
) -> None:
    compile_wide_flat_kernel(
        rank=rank,
        tp_size=tp_size,
        latent_dim=latent_dim,
        hidden_dim=hidden_dim,
        max_m=max_m,
        max_token_ctas=max_token_ctas,
        latent_output=latent_output,
        routed_workspace=routed_workspace,
        routed_flags=routed_flags,
        routed_multicast_ptr=routed_multicast_ptr,
        shared_output=shared_output,
        shared_workspace=shared_workspace,
        shared_flags=shared_flags,
        shared_peer_ptrs=shared_peer_ptrs,
        rms_eps=rms_eps,
        fp32_internal=fp32_internal,
    )
    ws_sig = _workspace_shape_signature(
        latent_output,
        routed_workspace,
        routed_flags,
        shared_output,
        shared_workspace,
        shared_flags,
        shared_peer_ptrs,
    )
    _WIDE_FLAT_COMPILED[
        _wide_flat_compile_key(
            rank,
            tp_size,
            latent_dim,
            hidden_dim,
            max_m,
            max_token_ctas,
            fp32_internal,
            ws_sig,
        )
    ](
        *_wide_flat_runtime_args(
            latent_source,
            gamma,
            latent_output,
            routed_workspace,
            routed_flags,
            routed_multicast_ptr,
            shared_source,
            shared_output,
            shared_workspace,
            shared_flags,
            shared_peer_ptrs,
            rms_eps,
        )
    )


def _routed_workspace_cute(workspace: torch.Tensor):
    return to_cute(workspace.view(torch.bfloat16), 16)


def _compile_key(
    rank: int,
    tp_size: int,
    latent_dim: int,
    hidden_dim: int,
    max_m: int,
    max_token_ctas: int,
    fp32_internal: bool,
    include_reduce_scatter: bool,
    include_routed: bool,
    workspace_signature: tuple[Any, ...],
    *,
    top_k: int,
):
    return (
        torch.accelerator.current_device_index(),
        rank,
        tp_size,
        latent_dim,
        hidden_dim,
        max_m,
        max_token_ctas,
        fp32_internal,
        include_reduce_scatter,
        include_routed,
        workspace_signature,
        top_k,
    )


def _compile_args(
    *,
    latent_dim: int,
    hidden_dim: int,
    max_m: int,
    top_k: int,
    latent_output: torch.Tensor,
    routed_workspace: torch.Tensor,
    routed_flags: torch.Tensor,
    shared_output: torch.Tensor,
    shared_workspace: torch.Tensor,
    shared_flags: torch.Tensor,
    shared_peer_ptrs: torch.Tensor,
):
    """Symbolic AOT-cacheable arguments matching `_runtime_args` ABI."""
    cols = max(top_k, 1)
    return (
        *_wide_flat_compile_args(
            latent_dim=latent_dim,
            hidden_dim=hidden_dim,
            max_m=max_m,
            latent_output=latent_output,
            routed_workspace=routed_workspace,
            routed_flags=routed_flags,
            shared_output=shared_output,
            shared_workspace=shared_workspace,
            shared_flags=shared_flags,
            shared_peer_ptrs=shared_peer_ptrs,
        ),
        _make_fake_row_major(BFloat16, (cute.sym_int32(), cols), assumed_align=16),
        _make_fake_row_major(Int32, (cute.sym_int32(), cols), assumed_align=16),
    )


def _runtime_args(
    latent_source: torch.Tensor,
    gamma: torch.Tensor,
    latent_output: torch.Tensor,
    routed_workspace: torch.Tensor,
    routed_flags: torch.Tensor,
    routed_multicast_ptr: int,
    shared_source: torch.Tensor,
    shared_output: torch.Tensor,
    shared_workspace: torch.Tensor,
    shared_flags: torch.Tensor,
    shared_peer_ptrs: torch.Tensor,
    rms_eps: float,
    *,
    expert_weights: torch.Tensor,
    expanded_idx_to_permuted_idx: torch.Tensor,
):
    return (
        to_cute_dynamic_m(latent_source, mode=0, assumed_align=16),
        to_cute(gamma, 16),
        to_cute(latent_output, 16),
        _routed_workspace_cute(routed_workspace),
        to_cute(routed_flags, 16),
        Int64(routed_multicast_ptr),
        to_cute_dynamic_m(shared_source, mode=0, assumed_align=16),
        to_cute(shared_output, 16),
        to_cute(shared_workspace, 16),
        to_cute(shared_flags, 16),
        to_cute(shared_peer_ptrs, 16),
        Int32(shared_source.shape[0]),
        Float32(rms_eps),
        cuda.CUstream(torch.cuda.current_stream(latent_source.device).cuda_stream),
        to_cute_dynamic_m(expert_weights, mode=0, assumed_align=16),
        to_cute_dynamic_m(expanded_idx_to_permuted_idx, mode=0, assumed_align=16),
    )


def compile_kernel(
    *,
    rank: int,
    tp_size: int,
    latent_dim: int,
    hidden_dim: int,
    max_m: int,
    max_token_ctas: int,
    latent_output: torch.Tensor,
    routed_workspace: torch.Tensor,
    routed_flags: torch.Tensor,
    routed_multicast_ptr: int = 0,
    shared_output: torch.Tensor,
    shared_workspace: torch.Tensor,
    shared_flags: torch.Tensor,
    shared_peer_ptrs: torch.Tensor,
    rms_eps: float = 0.0,
    fp32_internal: bool,
    include_reduce_scatter: bool = True,
    include_routed: bool = True,
    top_k: int = 0,
) -> None:
    """Compile the rank/M specialization with pure-symbolic fake arguments."""
    del routed_multicast_ptr, rms_eps
    ws_sig = _workspace_shape_signature(
        latent_output,
        routed_workspace,
        routed_flags,
        shared_output,
        shared_workspace,
        shared_flags,
        shared_peer_ptrs,
    )
    key = _compile_key(
        rank,
        tp_size,
        latent_dim,
        hidden_dim,
        max_m,
        max_token_ctas,
        fp32_internal,
        include_reduce_scatter,
        include_routed,
        ws_sig,
        top_k=top_k,
    )
    if key in _COMPILED:
        return
    device = latent_output.device
    kernel = AllReduceRMSNormWithReduceScatterEarlyExit(
        rank=rank,
        tp_size=tp_size,
        latent_dim=latent_dim,
        hidden_dim=hidden_dim,
        max_m=max_m,
        max_token_ctas=max_token_ctas,
        fp32_internal=fp32_internal,
        include_reduce_scatter=include_reduce_scatter,
        include_routed=include_routed,
        top_k=top_k,
    )
    device_ctx = (
        torch.accelerator.device_index(device.index)
        if device.index is not None
        else contextlib.nullcontext()
    )
    with device_ctx:
        _COMPILED[key] = cute.compile(
            kernel,
            *_compile_args(
                latent_dim=latent_dim,
                hidden_dim=hidden_dim,
                max_m=max_m,
                top_k=top_k,
                latent_output=latent_output,
                routed_workspace=routed_workspace,
                routed_flags=routed_flags,
                shared_output=shared_output,
                shared_workspace=shared_workspace,
                shared_flags=shared_flags,
                shared_peer_ptrs=shared_peer_ptrs,
            ),
        )


def launch(
    latent_source: torch.Tensor,
    gamma: torch.Tensor,
    latent_output: torch.Tensor,
    routed_workspace: torch.Tensor,
    routed_flags: torch.Tensor,
    routed_multicast_ptr: int,
    shared_source: torch.Tensor,
    shared_output: torch.Tensor,
    shared_workspace: torch.Tensor,
    shared_flags: torch.Tensor,
    shared_peer_ptrs: torch.Tensor,
    rms_eps: float,
    *,
    rank: int,
    tp_size: int,
    latent_dim: int,
    hidden_dim: int,
    max_m: int,
    max_token_ctas: int,
    fp32_internal: bool,
    include_reduce_scatter: bool = True,
    include_routed: bool = True,
    expert_weights: torch.Tensor,
    expanded_idx_to_permuted_idx: torch.Tensor,
    top_k: int = 0,
) -> None:
    compile_kernel(
        rank=rank,
        tp_size=tp_size,
        latent_dim=latent_dim,
        hidden_dim=hidden_dim,
        max_m=max_m,
        max_token_ctas=max_token_ctas,
        latent_output=latent_output,
        routed_workspace=routed_workspace,
        routed_flags=routed_flags,
        routed_multicast_ptr=routed_multicast_ptr,
        shared_output=shared_output,
        shared_workspace=shared_workspace,
        shared_flags=shared_flags,
        shared_peer_ptrs=shared_peer_ptrs,
        rms_eps=rms_eps,
        fp32_internal=fp32_internal,
        include_reduce_scatter=include_reduce_scatter,
        include_routed=include_routed,
        top_k=top_k,
    )
    ws_sig = _workspace_shape_signature(
        latent_output,
        routed_workspace,
        routed_flags,
        shared_output,
        shared_workspace,
        shared_flags,
        shared_peer_ptrs,
    )
    _COMPILED[
        _compile_key(
            rank,
            tp_size,
            latent_dim,
            hidden_dim,
            max_m,
            max_token_ctas,
            fp32_internal,
            include_reduce_scatter,
            include_routed,
            ws_sig,
            top_k=top_k,
        )
    ](
        *_runtime_args(
            latent_source,
            gamma,
            latent_output,
            routed_workspace,
            routed_flags,
            routed_multicast_ptr,
            shared_source,
            shared_output,
            shared_workspace,
            shared_flags,
            shared_peer_ptrs,
            rms_eps,
            expert_weights=expert_weights,
            expanded_idx_to_permuted_idx=expanded_idx_to_permuted_idx,
        )
    )


class CollectiveKernel:
    """Own and launch the routed AllReduce/RMSNorm plus shared ReduceScatter."""

    def __init__(
        self,
        *,
        group: dist.ProcessGroup,
        rank: int,
        tp_size: int,
        latent_dim: int,
        hidden_dim: int,
        max_m: int,
        max_token_ctas: int,
        rms_eps: float,
        fp32_internal: bool,
        top_k: int = 0,
        wide_flat_min_m: int = 0,
        pooled_workspaces: PooledSymmetricWorkspaces | None = None,
    ) -> None:
        validate_shape(
            tp_size=tp_size,
            latent_dim=latent_dim,
            hidden_dim=hidden_dim,
        )
        self.rank = rank
        self.tp_size = tp_size
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.shard_dim = hidden_dim // tp_size
        self.max_m = max_m
        self.max_token_ctas = max_token_ctas
        self.rms_eps = float(rms_eps)
        self.fp32_internal = fp32_internal
        self.top_k = top_k
        device = torch.device("cuda", torch.accelerator.current_device_index())

        self._dummy_expert_weights = torch.empty(
            (max_m, max(top_k, 1)), dtype=torch.bfloat16, device=device
        )
        self._dummy_expanded_idx = torch.empty(
            (max_m, max(top_k, 1)), dtype=torch.int32, device=device
        )
        self._seven_cta_max_m = (
            min(max_m, _SEVEN_CTA_MAX_M)
            if (tp_size, latent_dim, hidden_dim) == (8, 3584, 7168)
            and top_k == 16
            and self._dummy_expert_weights.dtype == torch.bfloat16
            and torch.cuda.get_device_capability(device)[0] == 10
            else 0
        )
        wide_flat_eligible = (
            wide_flat_min_m > 0
            and max_m >= wide_flat_min_m
            and (tp_size, latent_dim, hidden_dim) == (8, 3584, 7168)
            and top_k == 0
        )
        self._wide_flat_min_m = wide_flat_min_m if wide_flat_eligible else 0
        if self._wide_flat_min_m:
            sm_count = torch.cuda.get_device_properties(device).multi_processor_count
            # Cap grid_x <= sm_count // 2 so total CTAs (2 * grid_x <= sm_count)
            # are guaranteed simultaneously resident on all ranks (zero deadlock).
            self._wide_flat_token_ctas = min(max_m, max(1, sm_count // 2))
        else:
            self._wide_flat_token_ctas = 0

        if pooled_workspaces is None:
            pooled_workspaces = allocate_pooled_symmetric_workspaces(
                group=group,
                tp_size=tp_size,
                latent_dim=latent_dim,
                hidden_dim=hidden_dim,
                max_m=max_m,
                device=device,
                include_mailbox=False,
            )
        self._pooled_workspaces = pooled_workspaces
        self._routed_workspace = pooled_workspaces.routed_workspace
        self._routed_symm_mem = pooled_workspaces.symm_mem_handle
        actual_bytes_per_buffer = pooled_workspaces.routed_bytes_per_buffer // 16 * 16
        self._routed_flags = torch.tensor(
            [0, 2, actual_bytes_per_buffer, 0, 0, 0, 0, 0, 0],
            dtype=torch.uint32,
            device=device,
        )
        self._routed_multicast_ptr = pooled_workspaces.routed_multicast_ptr

        self._latent_output = torch.empty(
            (max_m, latent_dim), dtype=torch.bfloat16, device=device
        )
        self._shared_output = torch.empty(
            (max_m, hidden_dim), dtype=torch.bfloat16, device=device
        )
        shard_start = rank * self.shard_dim
        shard_end = shard_start + self.shard_dim
        self._shared_shard = self._shared_output[:, shard_start:shard_end]

        self._shared_workspace = pooled_workspaces.shared_workspace
        self._shared_symm_mem = pooled_workspaces.symm_mem_handle
        self._shared_flags = torch.zeros(12, dtype=torch.int32, device=device)
        self._shared_flags[1] = 1
        self._shared_flags[2] = max_m * tp_size * self.shard_dim * 2
        self._shared_peer_ptrs = pooled_workspaces.shared_peer_ptrs

        # Each rank owns distinct rank-specialized AOT keys, so all ranks can
        # load warm .cuteaot hits (or compile on cold miss) in parallel without
        # serializing across TP ranks.
        if self._seven_cta_max_m:
            specializations = (
                (1, 1),
                (self._seven_cta_max_m, self._seven_cta_max_m),
            )
            for compile_max_m, compile_token_ctas in specializations:
                if (compile_max_m, compile_token_ctas) == (max_m, max_token_ctas):
                    continue
                compile_kernel(
                    rank=rank,
                    tp_size=tp_size,
                    latent_dim=latent_dim,
                    hidden_dim=hidden_dim,
                    max_m=compile_max_m,
                    max_token_ctas=compile_token_ctas,
                    latent_output=self._latent_output,
                    routed_workspace=self._routed_workspace,
                    routed_flags=self._routed_flags,
                    routed_multicast_ptr=0,
                    shared_output=self._shared_output,
                    shared_workspace=self._shared_workspace,
                    shared_flags=self._shared_flags,
                    shared_peer_ptrs=self._shared_peer_ptrs,
                    rms_eps=self.rms_eps,
                    fp32_internal=fp32_internal,
                    top_k=top_k,
                )
        compile_kernel(
            rank=rank,
            tp_size=tp_size,
            latent_dim=latent_dim,
            hidden_dim=hidden_dim,
            max_m=max_m,
            max_token_ctas=max_token_ctas,
            latent_output=self._latent_output,
            routed_workspace=self._routed_workspace,
            routed_flags=self._routed_flags,
            routed_multicast_ptr=0,
            shared_output=self._shared_output,
            shared_workspace=self._shared_workspace,
            shared_flags=self._shared_flags,
            shared_peer_ptrs=self._shared_peer_ptrs,
            rms_eps=self.rms_eps,
            fp32_internal=fp32_internal,
            top_k=top_k,
        )
        if self._wide_flat_min_m:
            compile_wide_flat_kernel(
                rank=rank,
                tp_size=tp_size,
                latent_dim=latent_dim,
                hidden_dim=hidden_dim,
                max_m=max_m,
                max_token_ctas=self._wide_flat_token_ctas,
                latent_output=self._latent_output,
                routed_workspace=self._routed_workspace,
                routed_flags=self._routed_flags,
                routed_multicast_ptr=0,
                shared_output=self._shared_output,
                shared_workspace=self._shared_workspace,
                shared_flags=self._shared_flags,
                shared_peer_ptrs=self._shared_peer_ptrs,
                rms_eps=self.rms_eps,
                fp32_internal=fp32_internal,
            )

    def __call__(
        self,
        latent_source: torch.Tensor | UnfinalizedMoEOutput,
        shared_source: torch.Tensor,
        gamma: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if shared_source.ndim != 2:
            raise ValueError("shared_source must be rank-2")
        expected: list[tuple[torch.Tensor, tuple[int, ...], str, torch.dtype]]
        if isinstance(latent_source, UnfinalizedMoEOutput):
            if self.top_k <= 0:
                raise ValueError("collective was not configured for top-k finalize")
            gemm2_permuted = latent_source.gemm2_permuted
            expert_weights = latent_source.expert_weights
            expanded_idx = latent_source.expanded_idx_to_permuted_idx
            m = expanded_idx.shape[0]
            expected = [
                (
                    gemm2_permuted,
                    (gemm2_permuted.shape[0], self.latent_dim),
                    "gemm2_permuted",
                    torch.bfloat16,
                ),
                (
                    expert_weights,
                    (m, self.top_k),
                    "expert_weights",
                    torch.bfloat16,
                ),
                (
                    expanded_idx,
                    (m, self.top_k),
                    "expanded_idx_to_permuted_idx",
                    torch.int32,
                ),
            ]
        else:
            if self.top_k > 0:
                raise ValueError("top-k collective requires an unfinalized output")
            if latent_source.ndim != 2:
                raise ValueError("latent_source must be rank-2")
            m = latent_source.shape[0]
            gemm2_permuted = latent_source
            expert_weights = self._dummy_expert_weights
            expanded_idx = self._dummy_expanded_idx
            expected = [
                (
                    latent_source,
                    (m, self.latent_dim),
                    "latent_source",
                    torch.bfloat16,
                ),
            ]
        device = self._routed_workspace.device
        expected.extend(
            [
                (
                    shared_source,
                    (m, self.hidden_dim),
                    "shared_source",
                    torch.bfloat16,
                ),
                (gamma, (self.latent_dim,), "gamma", torch.bfloat16),
            ]
        )
        for tensor, shape, name, dtype in expected:
            if (
                tensor.shape != shape
                or tensor.dtype != dtype
                or tensor.device != device
                or not tensor.is_contiguous()
            ):
                raise ValueError(
                    f"{name} must be contiguous CUDA {dtype} {list(shape)}"
                )
        if not 1 <= m <= self.max_m:
            raise ValueError(f"runtime M={m} must be in [1, {self.max_m}]")

        if self._wide_flat_min_m and m >= self._wide_flat_min_m:
            with torch.accelerator.device_index(device.index):
                launch_wide_flat(
                    gemm2_permuted,
                    gamma,
                    self._latent_output,
                    self._routed_workspace,
                    self._routed_flags,
                    self._routed_multicast_ptr,
                    shared_source,
                    self._shared_output,
                    self._shared_workspace,
                    self._shared_flags,
                    self._shared_peer_ptrs,
                    self.rms_eps,
                    rank=self.rank,
                    tp_size=self.tp_size,
                    latent_dim=self.latent_dim,
                    hidden_dim=self.hidden_dim,
                    max_m=self.max_m,
                    max_token_ctas=self._wide_flat_token_ctas,
                    fp32_internal=self.fp32_internal,
                )
            return (
                self._latent_output[:m],
                self._shared_shard,
            )

        launch_max_m = self.max_m
        launch_token_ctas = self.max_token_ctas
        if self._seven_cta_max_m and m <= self._seven_cta_max_m:
            if m == 1:
                launch_max_m = 1
                launch_token_ctas = 1
            else:
                launch_max_m = self._seven_cta_max_m
                launch_token_ctas = self._seven_cta_max_m
        with torch.accelerator.device_index(device.index):
            launch(
                gemm2_permuted,
                gamma,
                self._latent_output,
                self._routed_workspace,
                self._routed_flags,
                self._routed_multicast_ptr,
                shared_source,
                self._shared_output,
                self._shared_workspace,
                self._shared_flags,
                self._shared_peer_ptrs,
                self.rms_eps,
                rank=self.rank,
                tp_size=self.tp_size,
                latent_dim=self.latent_dim,
                hidden_dim=self.hidden_dim,
                max_m=launch_max_m,
                max_token_ctas=launch_token_ctas,
                fp32_internal=self.fp32_internal,
                top_k=self.top_k,
                expert_weights=expert_weights,
                expanded_idx_to_permuted_idx=expanded_idx,
            )
        return (
            self._latent_output[:m],
            self._shared_shard,
        )

    @property
    def shared_output(self) -> torch.Tensor:
        return self._shared_output
