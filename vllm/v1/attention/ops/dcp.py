# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MLA DCP collective selection and direct symmetric-memory implementations."""

from __future__ import annotations

import functools
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

import torch
import torch.distributed as dist

import vllm.envs as envs
from vllm.config import VllmConfig
from vllm.distributed import get_dcp_group
from vllm.logger import init_logger
from vllm.model_executor.warmup.jit_warmup import (
    WarmupChoices,
    WarmupIntRange,
    kernel_launcher,
)
from vllm.model_executor.warmup.jit_warmup_triton_helper import (
    DispatchSpec,
    LaunchSpec,
    TritonWarmupTensor,
    VllmTritonJitKernel,
    triton_kernel_dispatcher_with_warmup,
    triton_scalar_specialization_rep,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.import_utils import has_cutedsl
from vllm.v1.attention.backend import max_decode_query_len
from vllm.v1.attention.ops.b12x_dcp_a2a import (
    B12xPcieDcpA2A,
    get_b12x_pcie_dcp_a2a,
)
from vllm.v1.attention.ops.cp_common import (
    DirectCPWorkspace,
    direct_cp_enabled,
    direct_cp_multicast_enabled,
)
from vllm.v1.attention.ops.dcp_combine_policy import (
    DCPCombinePolicy,
    default_a2a_v_up_proj_strategy,
    default_ag_rs_v_up_proj_strategy,
)
from vllm.v1.attention.ops.dcp_v_first_int8_rs import (
    PcieVFirstInt8RSWorkspace,
    dcp_v_first_int8_rs_enabled,
    get_pcie_v_first_int8_rs_workspace,
    lookup_pcie_v_first_int8_rs_workspace,
)
from vllm.v1.attention.ops.rocm_dcp_mailbox import (
    get_rocm_dcp_mailbox_workspace,
    try_rocm_dcp_mailbox_combine,
)
from vllm.v1.worker.ubatching import (
    dbo_comm_handoff,
    dbo_current_ubatch_id,
    dbo_enabled,
)

logger = init_logger(__name__)

if TYPE_CHECKING:
    from torch.distributed import ProcessGroup

    from vllm.distributed.parallel_state import GroupCoordinator
    from vllm.model_executor.layers.attention.b12x_mla_bmm import (
        B12xMxfp8BmmWeight,
    )


_b12x_mla_bmm_mod: Any = None


def _get_b12x_mla_bmm() -> Any:
    """Lazy-load `b12x_mla_bmm` to break the `dcp -> layers.attention -> dcp` cycle."""
    global _b12x_mla_bmm_mod
    mod = _b12x_mla_bmm_mod
    if mod is None:
        from vllm.model_executor.layers.attention import b12x_mla_bmm as mod

        _b12x_mla_bmm_mod = mod
    return mod


# LSE/output combine


def _validate_dcp_empty_shard_args(
    seq_lens: torch.Tensor | None,
    query_start_loc: torch.Tensor | None,
) -> bool:
    """Validate the empty-shard mask inputs.

    Returns True when masking is requested, False when it is disabled. Raises on
    an inconsistent pair. Performs no device work so it is safe to call from a
    CUDA-graph-captured region.
    """
    if seq_lens is None and query_start_loc is None:
        return False
    if seq_lens is None or query_start_loc is None:
        raise ValueError("seq_lens and query_start_loc must be provided together")
    if (
        seq_lens.ndim != 1
        or query_start_loc.ndim != 1
        or query_start_loc.shape[0] != seq_lens.shape[0] + 1
    ):
        raise ValueError("query_start_loc must contain one boundary per sequence")
    return True


@triton.jit(
    do_not_specialize=["num_seqs", "num_heads", "lse_stride_B", "lse_stride_H"]
)
def _mask_dcp_empty_shards_kernel(
    lse_ptr,
    seq_lens_ptr,
    query_start_loc_ptr,
    num_seqs,
    num_heads,
    lse_stride_B,
    lse_stride_H,
    NUM_SEQS_POW2: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row_idx = tl.program_id(0).to(tl.int64)
    seq_offsets = tl.arange(0, NUM_SEQS_POW2)
    boundaries = tl.load(
        query_start_loc_ptr + 1 + seq_offsets,
        mask=seq_offsets < num_seqs,
        other=2**31 - 1,
    )
    seq_idx = tl.sum((boundaries <= row_idx).to(tl.int32), axis=0)
    seq_idx = tl.minimum(seq_idx, num_seqs - 1)
    num_rows = tl.load(query_start_loc_ptr + num_seqs)
    seq_len = tl.load(seq_lens_ptr + seq_idx)
    if (row_idx >= num_rows) | (seq_len == 0):
        h_offsets = tl.arange(0, BLOCK_H)
        neg_inf = tl.full([BLOCK_H], float("-inf"), dtype=lse_ptr.dtype.element_ty)
        tl.store(
            lse_ptr + row_idx * lse_stride_B + h_offsets * lse_stride_H,
            neg_inf,
            mask=h_offsets < num_heads,
        )


def mask_dcp_empty_shards_(
    lse: torch.Tensor,
    seq_lens: torch.Tensor | None,
    query_start_loc: torch.Tensor | None,
) -> None:
    if not _validate_dcp_empty_shard_args(seq_lens, query_start_loc):
        return
    assert seq_lens is not None and query_start_loc is not None

    if lse.shape[0] == 0:
        return

    # A DCP rank can receive no local sequences during CUDA graph warmup even
    # though the padded LSE buffer still has rows. In that case every row is an
    # empty shard; avoid indexing the empty seq_lens tensor below.
    if seq_lens.shape[0] == 0:
        lse.fill_(float("-inf"))
        return

    num_seqs = seq_lens.shape[0]
    if (
        lse.is_cuda
        and seq_lens.is_cuda
        and query_start_loc.is_cuda
        and num_seqs <= 1024
        and (lse.ndim == 2 or (lse.ndim > 2 and lse.is_contiguous()))
    ):
        lse_2d = lse if lse.ndim == 2 else lse.view(lse.shape[0], -1)
        num_rows, num_heads = lse_2d.shape
        if num_heads == 0:
            return
        if num_heads <= 4096:
            num_seqs_pow2 = max(16, triton.next_power_of_2(num_seqs))
            block_h = max(16, triton.next_power_of_2(num_heads))
            _mask_dcp_empty_shards_kernel[(num_rows,)](
                lse_2d,
                seq_lens,
                query_start_loc,
                num_seqs,
                num_heads,
                lse_2d.stride(0),
                lse_2d.stride(1),
                NUM_SEQS_POW2=num_seqs_pow2,
                BLOCK_H=block_h,
            )
            return

    row_indices = torch.arange(
        lse.shape[0], device=lse.device, dtype=query_start_loc.dtype
    )
    sequence_indices = torch.searchsorted(
        query_start_loc[1:], row_indices, right=True
    ).clamp_max(num_seqs - 1)
    empty_rows = (row_indices >= query_start_loc[-1]) | (
        seq_lens[sequence_indices] == 0
    )
    lse.masked_fill_(empty_rows[:, None], float("-inf"))


# AG + RS/AR implementation


class CorrectAttnCPOutKernel(VllmTritonJitKernel["CorrectAttnCPOutKernel.CompileKey"]):
    @dataclass(frozen=True, slots=True)
    class CompileKey:
        output_dtype: torch.dtype
        lse_dtype: torch.dtype
        outputs_stride_b: int
        outputs_stride_h: int
        outputs_stride_d: int
        lses_stride_n: int
        lses_stride_b: int
        lses_stride_h: int
        lse_idx: int
        head_dim: int
        n_rounded: int
        is_base_e: bool

    @staticmethod
    @triton.jit
    def kernel(
        outputs_ptr,
        new_output_ptr,
        lses_ptr,
        vlse_ptr,
        outputs_stride_B,
        outputs_stride_H,
        outputs_stride_D,
        lses_stride_N,
        lses_stride_B,
        lses_stride_H,
        lse_idx,
        HEAD_DIM: tl.constexpr,
        N_ROUNDED: tl.constexpr,
        IS_BASE_E: tl.constexpr,
    ):
        """Apply the all-gathered lses to correct each local rank's attention
        output. we still need perform a cross-rank reduction to obtain the
        final attention output.

        Args:
            outputs_ptr (triton.PointerType):
                Pointer to input tensor of shape [ B, H, D ]
            lses_ptr (triton.PointerType):
                Pointer to input tensor of shape [ N, B, H ]
            new_output_ptr (triton.PointerType):
                Pointer to output tensor of shape [ B, H, D ]
            vlse_ptr (triton.PointerType):
                Pointer to output tensor of shape [ B, H ]
            outputs_stride_B (int): Batch stride of `outputs_ptr`
            outputs_stride_H (int): Head stride of `outputs_ptr`
            outputs_stride_D (int): Head-dim stride of `outputs_ptr`
            lses_stride_N (int): Rank stride of `lses_ptr`
            lses_stride_B (int): Batch stride of `lses_ptr`
            lses_stride_H (int): Head stride of `lses_ptr`
            lse_idx (int): Index of this rank's lse within the all-gathered tensor
            HEAD_DIM: Head dimension, as a constexpr
            N_ROUNDED: Rank count rounded to a power of two, as a constexpr
            IS_BASE_E: Whether the lses are natural-log based, as a constexpr

        """
        batch_idx = tl.program_id(axis=0).to(tl.int64)
        head_idx = tl.program_id(axis=1).to(tl.int64)
        d_offsets = tl.arange(0, HEAD_DIM)
        num_n_offsets = tl.arange(0, N_ROUNDED)

        # shape = [N]
        lse_offsets = (
            num_n_offsets * lses_stride_N
            + batch_idx * lses_stride_B
            + head_idx * lses_stride_H
        )

        # calc final lse
        lse = tl.load(lses_ptr + lse_offsets).to(tl.float32)
        lse = tl.where((lse != lse) | (lse == float("inf")), -float("inf"), lse)
        lse_max = tl.max(lse, axis=0)
        lse_max = tl.where(lse_max == -float("inf"), 0, lse_max)
        lse -= lse_max
        if IS_BASE_E:
            lse_exp = tl.exp(lse)
            lse_acc = tl.sum(lse_exp, axis=0)
            lse = tl.log(lse_acc)
        else:
            lse_exp = tl.exp2(lse)
            lse_acc = tl.sum(lse_exp, axis=0)
            lse = tl.log2(lse_acc)
        lse += lse_max

        lse_offsets = batch_idx * lses_stride_B + head_idx * lses_stride_H
        tl.store(vlse_ptr + lse_offsets, lse)

        # shape = [D]
        output_offsets = (
            batch_idx * outputs_stride_B
            + head_idx * outputs_stride_H
            + d_offsets * outputs_stride_D
        )

        # correct output
        lse_offset = (
            lse_idx * lses_stride_N
            + batch_idx * lses_stride_B
            + head_idx * lses_stride_H
        )
        lse_tmp = tl.load(lses_ptr + lse_offset).to(tl.float32)
        lse_finally = lse_tmp - lse
        lse_finally = tl.where(
            (lse_finally != lse_finally) | (lse_finally == float("inf")),
            -float("inf"),
            lse_finally,
        )
        factor = tl.exp(lse_finally) if IS_BASE_E else tl.exp2(lse_finally)
        output = tl.load(outputs_ptr + output_offsets)
        output = output * factor
        output = tl.where(factor == 0.0, 0.0, output)

        tl.store(new_output_ptr + output_offsets, output)

    def dispatch(
        self,
        *,
        output_dtype: torch.dtype,
        lse_dtype: torch.dtype,
        num_tokens: int,
        num_heads: int,
        head_dim: int,
        n_rounded: int,
        lse_idx: int,
        is_base_e: bool,
    ) -> CompileKey:
        # Warm the contiguous [B, H, D] output and [N, B, H] LSE layouts used
        # by the production collective path. Runtime still forwards real
        # strides so unsupported layouts remain correct, but may compile on
        # first use under the JIT monitor.
        outputs_stride_d = 1
        outputs_stride_h = head_dim
        outputs_stride_b = num_heads * head_dim
        lses_stride_h = 1
        lses_stride_b = num_heads
        lses_stride_n = num_tokens * num_heads
        return self.CompileKey(
            output_dtype=output_dtype,
            lse_dtype=lse_dtype,
            outputs_stride_b=triton_scalar_specialization_rep(outputs_stride_b),
            outputs_stride_h=triton_scalar_specialization_rep(outputs_stride_h),
            outputs_stride_d=triton_scalar_specialization_rep(outputs_stride_d),
            lses_stride_n=triton_scalar_specialization_rep(lses_stride_n),
            lses_stride_b=triton_scalar_specialization_rep(lses_stride_b),
            lses_stride_h=triton_scalar_specialization_rep(lses_stride_h),
            lse_idx=triton_scalar_specialization_rep(lse_idx),
            head_dim=head_dim,
            n_rounded=n_rounded,
            is_base_e=is_base_e,
        )

    def get_warmup_keys(
        self,
        vllm_config: Any,
        *,
        output_dtype: torch.dtype | None = None,
        num_heads: int | None = None,
        head_dim: int | None = None,
        is_base_e: bool | tuple[bool, ...] = (False, True),
    ) -> list[CompileKey]:
        from vllm.model_executor.layers.attention.mla_attention import (
            get_mla_dims,
        )

        dcp_world_size = vllm_config.parallel_config.decode_context_parallel_size
        max_tokens = min(
            16,
            vllm_config.scheduler_config.max_num_batched_tokens,
        )
        hf_config = vllm_config.model_config.hf_config
        if num_heads is None:
            num_heads = (
                hf_config.num_attention_heads
                // vllm_config.parallel_config.tensor_parallel_size
            )
        if head_dim is None:
            head_dim = get_mla_dims(vllm_config.model_config).v_head_dim
        if output_dtype is None:
            output_dtype = vllm_config.model_config.dtype
        if dcp_world_size <= 1 or max_tokens <= 0 or num_heads <= 0:
            return []
        return self._trace_dispatch(self.dispatch)(
            output_dtype=output_dtype,
            lse_dtype=torch.float32,
            num_tokens=WarmupIntRange(1, max_tokens + 1),
            num_heads=num_heads,
            head_dim=head_dim,
            n_rounded=dcp_world_size,
            lse_idx=WarmupIntRange(0, dcp_world_size),
            is_base_e=is_base_e,
        )

    def warmup_inputs(self, compile_key: CompileKey) -> dict[str, Any]:
        output_ptr = TritonWarmupTensor(
            compile_key.output_dtype,
            shape=(1, 1, compile_key.head_dim),
            strides=(
                compile_key.outputs_stride_b,
                compile_key.outputs_stride_h,
                compile_key.outputs_stride_d,
            ),
        )
        lse_ptr = TritonWarmupTensor(
            compile_key.lse_dtype,
            shape=(compile_key.n_rounded, 1, 1),
            strides=(
                compile_key.lses_stride_n,
                compile_key.lses_stride_b,
                compile_key.lses_stride_h,
            ),
        )
        return dict(
            outputs=output_ptr,
            new_output=output_ptr,
            lses=lse_ptr,
            vlse=lse_ptr,
            lse_idx=compile_key.lse_idx,
            ctx=None,
            is_base_e=compile_key.is_base_e,
        )

    @kernel_launcher
    def __call__(
        self,
        outputs: torch.Tensor,
        new_output: torch.Tensor,
        lses: torch.Tensor,
        vlse: torch.Tensor,
        lse_idx: int,
        ctx: Any,
        *,
        is_base_e: bool,
    ) -> LaunchSpec:
        num_tokens, num_heads, head_dim = outputs.shape
        n_rounded = lses.shape[0]
        outputs_stride_b, outputs_stride_h, outputs_stride_d = outputs.stride()
        lses_stride_n, lses_stride_b, lses_stride_h = lses.stride()
        grid = (num_tokens, num_heads, 1)
        return grid, dict(
            outputs_stride_B=outputs_stride_b,
            outputs_stride_H=outputs_stride_h,
            outputs_stride_D=outputs_stride_d,
            lses_stride_N=lses_stride_n,
            lses_stride_B=lses_stride_b,
            lses_stride_H=lses_stride_h,
            HEAD_DIM=head_dim,
            N_ROUNDED=n_rounded,
            IS_BASE_E=is_base_e,
            _runtime_launcher=None if self._warming else ctx.call_kernel,
            # CPTritonContext caches the non-constexpr positional prefix; derive
            # its length so adding/reordering a kernel arg cannot silently
            # misalign the cached replay path.
            _runtime_launcher_arg_count=len(self.kernel.arg_names)
            - len(self.kernel.constexprs),
        )


class CPTritonContext:
    """The CPTritonContext is used to avoid recompilation of the Triton JIT."""

    def __init__(self):
        self.inner_kernel = None

    def call_kernel(self, kernel, grid, *regular_args, **const_args):
        if self.inner_kernel is None:
            self.inner_kernel = kernel[grid](*regular_args, **const_args)
        else:
            self.inner_kernel[grid](*regular_args)


def correct_attn_out(
    out: torch.Tensor,
    lses: torch.Tensor,
    cp_rank: int,
    ctx: CPTritonContext,
    is_lse_base_on_e: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Correct the attention output using the all-gathered lses.

    Args:
        out: Tensor of shape [ B, H, D ]
        lses: Tensor of shape [ N, B, H ]
        cp_rank: Current rank in the context-parallel group
        ctx: Triton context to avoid recompilation
        is_lse_base_on_e: Whether the lses use base e rather than base 2

    Returns:
        Tuple of (out, lse) with corrected attention and final log-sum-exp.

    """
    if ctx is None:
        ctx = CPTritonContext()

    # --- Normalize to 3D views ---
    if out.ndim == 4 and out.shape[1] == 1:
        out = out.squeeze(1)
    assert out.ndim == 3, f"expected out [B,H,D] or [B,1,H,D], got {tuple(out.shape)}"

    if lses.ndim == 4 and lses.shape[-1] == 1:
        lses = lses.squeeze(-1)
    if lses.ndim == 4 and lses.shape[1] == 1:
        lses = lses.squeeze(1)
    assert lses.ndim == 3, (
        f"expected lses [N,B,H] (optionally with a 1-sized extra dim), "
        f"got {tuple(lses.shape)}"
    )

    B, H, _ = out.shape

    # Strides after we normalized shapes to 3-D views.  The kernel computes
    # offsets for `vlse_ptr` using lses_stride_B/H, so the output buffer must
    # have the same B/H stride layout as a slice of `lses`.
    _, l_sB, l_sH = lses.stride()

    # Allocate LSE with the same B/H strides as `lses` so writes land correctly
    # even when `lses` is a non-contiguous view (e.g., 4-D to 3-D squeeze).
    lse = torch.empty_strided(
        (B, H), (l_sB, l_sH), device=lses.device, dtype=lses.dtype
    )

    _CORRECT_ATTN_CP_OUT_KERNEL(
        out,
        out,
        lses,
        lse,
        cp_rank,
        ctx,
        is_base_e=is_lse_base_on_e,
    )
    return out, lse


def _cp_lse_common(
    cp_attn_out: torch.Tensor,
    cp_attn_lse: torch.Tensor,
    cp_group: GroupCoordinator,
    ctx: CPTritonContext | None = None,
    is_lse_base_on_e=True,
    seq_lens: torch.Tensor | None = None,
    query_start_loc: torch.Tensor | None = None,
):
    """cp_attn_out: [ B, H, D ]
    cp_attn_lse: [ B, H ]
    """
    if cp_group.world_size == 1:
        return cp_attn_out

    if ctx is None:
        ctx = CPTritonContext()

    cp_attn_lse = cp_attn_lse.contiguous()
    mask_dcp_empty_shards_(cp_attn_lse, seq_lens, query_start_loc)
    lses = cp_group.all_gather(cp_attn_lse, dim=0).reshape(
        (cp_group.world_size,) + cp_attn_lse.shape
    )
    out, lse = correct_attn_out(
        cp_attn_out,
        lses,
        cp_group.rank_in_group,
        ctx,
        is_lse_base_on_e=is_lse_base_on_e,
    )
    return out, lse


# Bytes of partial output reduce-scattered per call. The collective needs a head-major
# copy of its input, so a long prefill chunk (32K tokens x 64 heads x 512) would
# otherwise allocate a second full-size copy that the memory profile never sees.
_HEAD_REDUCE_SCATTER_CHUNK_BYTES = 256 << 20


def _reduce_scatter_heads(
    out: torch.Tensor, cp_group: GroupCoordinator
) -> torch.Tensor:
    """`cp_group.reduce_scatter(out, dim=1)` over bounded token chunks.

    out: [ B, H, D ]; returns [ B, H / world_size, D ].
    """
    row_bytes = out[0].numel() * out.element_size()
    rows = max(1, _HEAD_REDUCE_SCATTER_CHUNK_BYTES // row_bytes)
    if out.shape[0] <= rows:
        return cp_group.reduce_scatter(out, dim=1)
    num_tokens, num_heads, head_dim = out.shape
    result = out.new_empty(num_tokens, num_heads // cp_group.world_size, head_dim)
    for start in range(0, num_tokens, rows):
        end = min(start + rows, num_tokens)
        result[start:end] = cp_group.reduce_scatter(out[start:end], dim=1)
    return result


def cp_lse_ag_out_rs(
    cp_attn_out: torch.Tensor,
    cp_attn_lse: torch.Tensor,
    cp_group: GroupCoordinator,
    ctx: CPTritonContext | None = None,
    return_lse: bool = False,
    is_lse_base_on_e=True,
    seq_lens: torch.Tensor | None = None,
    query_start_loc: torch.Tensor | None = None,
):
    """cp_attn_out: [ B, H, D ]
    cp_attn_lse: [ B, H ]
    """
    out, lse = _cp_lse_common(
        cp_attn_out,
        cp_attn_lse,
        cp_group,
        ctx=ctx,
        is_lse_base_on_e=is_lse_base_on_e,
        seq_lens=seq_lens,
        query_start_loc=query_start_loc,
    )
    # One hand-off for every chunk, so both microbatches yield equally often.
    out = dbo_comm_handoff(_reduce_scatter_heads, out, cp_group)

    if return_lse:
        cp_num_heads = lse.shape[1] // cp_group.world_size
        cp_rank = cp_group.rank_in_group
        lse = lse[:, cp_num_heads * cp_rank : cp_num_heads * (cp_rank + 1)]
        return out, lse
    return out


def _reduce_scatter_heads_hbv(
    out_hbv: torch.Tensor, cp_group: GroupCoordinator
) -> torch.Tensor:
    """`cp_group.reduce_scatter(out_hbv, dim=0)` over bounded token chunks.

    out_hbv: contiguous [ H, B, D ]; returns contiguous [ H / world_size, B, D ].
    """
    num_heads, num_tokens, head_dim = out_hbv.shape
    token_bytes = num_heads * head_dim * out_hbv.element_size()
    rows = max(1, _HEAD_REDUCE_SCATTER_CHUNK_BYTES // token_bytes)
    if num_tokens <= rows:
        return cp_group.reduce_scatter(out_hbv, dim=0)
    result = out_hbv.new_empty(num_heads // cp_group.world_size, num_tokens, head_dim)
    for start in range(0, num_tokens, rows):
        end = min(start + rows, num_tokens)
        result[:, start:end, :] = cp_group.reduce_scatter(
            out_hbv[:, start:end, :].contiguous(), dim=0
        )
    return result


def _run_b12x_combine(
    b12x_a2a: B12xPcieDcpA2A,
    partial_output: torch.Tensor,
    partial_lse: torch.Tensor,
    *,
    is_lse_base_on_e: bool,
    seq_lens: torch.Tensor | None = None,
    query_start_loc: torch.Tensor | None = None,
) -> torch.Tensor:
    if partial_lse.dtype != torch.float32:
        partial_lse = partial_lse.to(torch.float32)
    partial_lse = partial_lse.contiguous()
    mask_dcp_empty_shards_(partial_lse, seq_lens, query_start_loc)
    return b12x_a2a.lse_reduce_scatter(
        partial_output,
        partial_lse,
        is_lse_base_on_e=is_lse_base_on_e,
    )


# Per-device (stream_a, stream_b, ev_fork, ev_join) cache for overlapping the
# W_UV_dcp BMM with LSE all_gather on `ag_rs_v_first`. Two pool streams ensure
# a side stream distinct from `main_stream` even if a capture stream lands on
# the same PyTorch stream-pool slot, with zero per-call allocations.
_DCP_LSE_OVERLAP_STATES: dict[
    int,
    tuple[
        torch.cuda.Stream,
        torch.cuda.Stream,
        torch.cuda.Event,
        torch.cuda.Event,
    ],
] = {}


def _get_dcp_lse_overlap_state(
    device: torch.device,
    main_stream: torch.cuda.Stream,
) -> tuple[torch.cuda.Stream, torch.cuda.Event, torch.cuda.Event]:
    dev_idx = (
        device.index
        if device.index is not None
        else torch.accelerator.current_device_index()
    )
    state = _DCP_LSE_OVERLAP_STATES.get(dev_idx)
    if state is None:
        stream_a = torch.cuda.Stream(device=device)
        stream_b = torch.cuda.Stream(device=device)
        ev_fork = torch.cuda.Event()
        ev_join = torch.cuda.Event()
        state = (stream_a, stream_b, ev_fork, ev_join)
        _DCP_LSE_OVERLAP_STATES[dev_idx] = state
    stream_a, stream_b, ev_fork, ev_join = state
    side_stream = (
        stream_a if stream_a.cuda_stream != main_stream.cuda_stream else stream_b
    )
    return side_stream, ev_fork, ev_join


def _should_overlap_lse_ag(
    cp_attn_out: torch.Tensor,
    cp_attn_lse: torch.Tensor,
) -> bool:
    return bool(
        envs.VLLM_DCP_OVERLAP_LSE_AG
        and cp_attn_out.is_cuda
        and cp_attn_lse.is_cuda
        and not dbo_enabled("all-reduce-overlap")
    )


def _cp_lse_v_first_bmm_and_lse_ag(
    cp_attn_out: torch.Tensor,
    cp_attn_lse: torch.Tensor,
    w_uv: torch.Tensor | B12xMxfp8BmmWeight,
    cp_group: GroupCoordinator,
    *,
    seq_lens: torch.Tensor | None = None,
    query_start_loc: torch.Tensor | None = None,
    int8_ws: PcieVFirstInt8RSWorkspace | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    B, H, _ = cp_attn_out.shape
    V = w_uv.shape[-1]
    device = cp_attn_out.device
    main_stream = torch.cuda.current_stream(device)
    side_stream, ev_fork, ev_join = _get_dcp_lse_overlap_state(device, main_stream)

    # Pre-allocate v_hbv on main_stream before forking so every temporary
    # buffer stays in main_stream's memory pool (reused across layers inside
    # CUDA graphs without record_stream leaks) and outlives ev_join.
    v_hbv = cp_attn_out.new_empty((H, B, V))
    ev_fork.record(main_stream)
    side_stream.wait_event(ev_fork)

    # Launch LSE all_gather on main_stream first:
    # 1. Keeps single-stream PCIe IPC workspaces (bind_stream guard in eager &
    #    capture warmup) and PyNccl strictly on main_stream.
    # 2. Enqueues the small collective first in the DAG so it claims SMs
    #    before the wide W_UV_dcp BMM launches concurrently on side_stream.
    lse_buf = cp_attn_lse.contiguous()
    mask_dcp_empty_shards_(lse_buf, seq_lens, query_start_loc)
    if int8_ws is not None:
        int8_ws.all_gather_lse_into_slot(lse_buf)
        lses: torch.Tensor | None = None
    else:
        lses = cp_group.all_gather(lse_buf, dim=0).reshape(
            (cp_group.world_size,) + lse_buf.shape
        )

    with torch.cuda.stream(side_stream):
        _get_b12x_mla_bmm().mla_bmm(cp_attn_out.transpose(0, 1), w_uv, out=v_hbv)
        ev_join.record(side_stream)

    main_stream.wait_event(ev_join)
    return v_hbv, lses


def _cp_lse_v_first_overlapped(
    cp_attn_out: torch.Tensor,
    cp_attn_lse: torch.Tensor,
    w_uv: torch.Tensor | B12xMxfp8BmmWeight,
    cp_group: GroupCoordinator,
    *,
    ctx: CPTritonContext | None = None,
    is_lse_base_on_e: bool = True,
    seq_lens: torch.Tensor | None = None,
    query_start_loc: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if ctx is None:
        ctx = CPTritonContext()
    v_hbv, lses = _cp_lse_v_first_bmm_and_lse_ag(
        cp_attn_out,
        cp_attn_lse,
        w_uv,
        cp_group,
        seq_lens=seq_lens,
        query_start_loc=query_start_loc,
    )
    assert lses is not None
    return correct_attn_out(
        v_hbv.transpose(0, 1),
        lses,
        cp_group.rank_in_group,
        ctx,
        is_lse_base_on_e=is_lse_base_on_e,
    )


def _cp_lse_ag_rs_v_first(
    cp_attn_out: torch.Tensor,
    cp_attn_lse: torch.Tensor,
    w_uv: torch.Tensor | B12xMxfp8BmmWeight,
    out: torch.Tensor | None,
    cp_group: GroupCoordinator,
    *,
    is_lse_base_on_e: bool = True,
    seq_lens: torch.Tensor | None = None,
    query_start_loc: torch.Tensor | None = None,
    ctx: CPTritonContext | None = None,
    use_dbo_handoff: bool = True,
    use_int8_rs: bool = False,
    out_fp8: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor | None:
    B, H, _ = cp_attn_out.shape
    V = w_uv.shape[-1]
    H_per_rank = H // cp_group.world_size
    int8_ws = (
        lookup_pcie_v_first_int8_rs_workspace(
            cp_group, H_per_rank, V, channel_id=dbo_current_ubatch_id()
        )
        if use_int8_rs
        else None
    )
    if int8_ws is not None and 0 < B <= int8_ws.max_tokens:
        if _should_overlap_lse_ag(cp_attn_out, cp_attn_lse):
            v_hbv, _ = _cp_lse_v_first_bmm_and_lse_ag(
                cp_attn_out,
                cp_attn_lse,
                w_uv,
                cp_group,
                seq_lens=seq_lens,
                query_start_loc=query_start_loc,
                int8_ws=int8_ws,
            )
        else:
            v_hbv = _get_b12x_mla_bmm().mla_bmm(cp_attn_out.transpose(0, 1), w_uv)
            lse_buf = cp_attn_lse.contiguous()
            mask_dcp_empty_shards_(lse_buf, seq_lens, query_start_loc)
            int8_ws.all_gather_lse_into_slot(lse_buf)
        rs_kwargs: dict[str, Any] = {"is_lse_base_on_e": is_lse_base_on_e}
        if out_fp8 is not None:
            rs_kwargs["out_fp8"] = out_fp8[0]
            rs_kwargs["out_fp8_scale"] = out_fp8[1]
            rs_kwargs["out_orig_dtype"] = cp_attn_out.dtype
        if use_dbo_handoff:
            dbo_comm_handoff(
                int8_ws.reduce_scatter_lse_weighted,
                v_hbv,
                None,
                None if out_fp8 is not None else out,
                **rs_kwargs,
            )
        else:
            int8_ws.reduce_scatter_lse_weighted(
                v_hbv,
                None,
                None if out_fp8 is not None else out,
                **rs_kwargs,
            )
        return None

    if _should_overlap_lse_ag(cp_attn_out, cp_attn_lse):
        v_bhv, _ = _cp_lse_v_first_overlapped(
            cp_attn_out,
            cp_attn_lse,
            w_uv,
            cp_group,
            ctx=ctx,
            is_lse_base_on_e=is_lse_base_on_e,
            seq_lens=seq_lens,
            query_start_loc=query_start_loc,
        )
    else:
        v_hbv = _get_b12x_mla_bmm().mla_bmm(cp_attn_out.transpose(0, 1), w_uv)
        v_bhv, _ = _cp_lse_common(
            v_hbv.transpose(0, 1),
            cp_attn_lse,
            cp_group,
            ctx=ctx,
            is_lse_base_on_e=is_lse_base_on_e,
            seq_lens=seq_lens,
            query_start_loc=query_start_loc,
        )
    if use_dbo_handoff:
        merged_hbv = dbo_comm_handoff(
            _reduce_scatter_heads_hbv, v_bhv.transpose(0, 1), cp_group
        )
    else:
        merged_hbv = _reduce_scatter_heads_hbv(v_bhv.transpose(0, 1), cp_group)
    alloc_out = out is None
    if out is None:
        out = torch.empty(
            (B, H_per_rank * V), dtype=cp_attn_out.dtype, device=cp_attn_out.device
        )
    out.view(B, H_per_rank, V).copy_(merged_hbv.transpose(0, 1))
    return out if alloc_out else None


def cp_lse_ag_out_rs_v_up_proj(
    cp_attn_out: torch.Tensor,
    cp_attn_lse: torch.Tensor,
    w_uv: torch.Tensor | B12xMxfp8BmmWeight,
    out: torch.Tensor | None,
    cp_group: GroupCoordinator,
    is_lse_base_on_e: bool = True,
    seq_lens: torch.Tensor | None = None,
    query_start_loc: torch.Tensor | None = None,
    combine_fn: DCPCombine | None = None,
    b12x_a2a: B12xPcieDcpA2A | None = None,
    policy: DCPCombinePolicy | None = None,
    out_fp8: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor | None:
    """Combine partial MLA outputs with AG+RS (or b12x) and up-project by W_UV.

    Dispatches across `b12x_latent`, `ag_rs_v_first`, and `ag_rs_latent` using
    the startup-calibrated `DCPCombinePolicy` (or its byte/roofline analytical
    fallback when uncalibrated). When `out_fp8` is supplied on
    `ag_rs_v_first_int8`, writes per-token FP8 directly into `out_fp8` and
    returns None; when a fallback strategy runs with `out=None`, returns the
    allocated BF16/FP16 output tensor for the caller to quantize.
    """
    B, H, L = cp_attn_out.shape
    V = w_uv.shape[-1]
    H_per_rank = H // cp_group.world_size
    if cp_group.world_size == 1:
        alloc_out = out is None
        if out is None:
            out = torch.empty(
                (B, H_per_rank * V), dtype=cp_attn_out.dtype, device=cp_attn_out.device
            )
        _get_b12x_mla_bmm().mla_bmm(
            cp_attn_out.transpose(0, 1),
            w_uv,
            out=out.view(B, H_per_rank, V).transpose(0, 1),
        )
        return out if alloc_out else None

    can_b12x = (
        b12x_a2a is not None
        and not dbo_enabled("all-reduce-overlap")
        and b12x_a2a.should_combine(cp_attn_out, cp_attn_lse)
    )
    if policy is not None:
        strategy = policy.select_ag_rs_v_up_proj(B, allow_b12x=can_b12x)
    else:
        strategy = default_ag_rs_v_up_proj_strategy(
            num_tokens=B,
            world_size=cp_group.world_size,
            total_heads=H,
            head_dim_l=L,
            v_head_dim=V,
            dtype=cp_attn_out.dtype,
            group=cp_group,
            has_b12x=can_b12x,
        )

    if strategy in ("ag_rs_v_first", "ag_rs_v_first_int8"):
        return _cp_lse_ag_rs_v_first(
            cp_attn_out,
            cp_attn_lse,
            w_uv,
            out,
            cp_group,
            is_lse_base_on_e=is_lse_base_on_e,
            seq_lens=seq_lens,
            query_start_loc=query_start_loc,
            use_dbo_handoff=True,
            use_int8_rs=(strategy == "ag_rs_v_first_int8"),
            out_fp8=out_fp8 if strategy == "ag_rs_v_first_int8" else None,
        )

    rank = cp_group.rank_in_group
    if strategy == "b12x_latent" and can_b12x:
        assert b12x_a2a is not None
        latent = _run_b12x_combine(
            b12x_a2a,
            cp_attn_out,
            cp_attn_lse,
            is_lse_base_on_e=is_lse_base_on_e,
            seq_lens=seq_lens,
            query_start_loc=query_start_loc,
        )
    elif combine_fn is not None:
        latent = combine_fn(
            cp_attn_out,
            cp_attn_lse,
            seq_lens=seq_lens,  # type: ignore[arg-type]
            query_start_loc=query_start_loc,  # type: ignore[arg-type]
        )
    else:
        latent = cp_lse_ag_out_rs(
            cp_attn_out,
            cp_attn_lse,
            cp_group=cp_group,
            is_lse_base_on_e=is_lse_base_on_e,
            seq_lens=seq_lens,
            query_start_loc=query_start_loc,
        )
    assert isinstance(latent, torch.Tensor)
    alloc_out = out is None
    if out is None:
        out = torch.empty(
            (B, H_per_rank * V), dtype=cp_attn_out.dtype, device=cp_attn_out.device
        )
    bmm_mod = _get_b12x_mla_bmm()
    bmm_mod.mla_bmm(
        latent.transpose(0, 1),
        bmm_mod.slice_mla_bmm_weight(w_uv, rank * H_per_rank, (rank + 1) * H_per_rank),
        out=out.view(B, H_per_rank, V).transpose(0, 1),
    )
    return out if alloc_out else None


def cp_lse_ag_out_ar(
    cp_attn_out: torch.Tensor,
    cp_attn_lse: torch.Tensor,
    cp_group: GroupCoordinator,
    ctx: CPTritonContext | None = None,
    return_lse: bool = False,
    is_lse_base_on_e=True,
    seq_lens: torch.Tensor | None = None,
    query_start_loc: torch.Tensor | None = None,
):
    """cp_attn_out: [ B, H, D ]
    cp_attn_lse: [ B, H ]
    """
    out, lse = _cp_lse_common(
        cp_attn_out,
        cp_attn_lse,
        cp_group,
        ctx=ctx,
        is_lse_base_on_e=is_lse_base_on_e,
        seq_lens=seq_lens,
        query_start_loc=query_start_loc,
    )
    out = cp_group.all_reduce(out)

    if return_lse:
        return out, lse
    return out


# Standard A2A implementation


def _lse_weighted_combine(
    outputs: torch.Tensor,
    lses: torch.Tensor,
    return_lse: bool = False,
    is_lse_base_on_e: bool = True,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """CPU reference implementation for LSE-weighted combination.

    This is a pure PyTorch implementation used for testing and validation.

    Args:
        outputs: Partial attention outputs [N, B, H, D]
                 N = number of KV shards (ranks)
                 B = batch size (num_tokens)
                 H = number of heads per rank
                 D = head dimension
        lses: Log-sum-exp values [N, B, H]
        return_lse: If True, also return the global LSE
        is_lse_base_on_e: If True, LSE is base e; if False, base 2

    Returns:
        Combined output [B, H, D], and optionally global LSE [B, H]

    """
    N, B, H, D = outputs.shape

    # Handle NaN and inf in LSEs
    lses = torch.where(
        torch.isnan(lses) | torch.isinf(lses),
        torch.tensor(float("-inf"), device=lses.device, dtype=lses.dtype),
        lses,
    )

    # Compute max LSE for numerical stability
    lse_max, _ = lses.max(dim=0)  # [B, H]
    lse_max = torch.where(
        lse_max == float("-inf"),
        torch.zeros_like(lse_max),
        lse_max,
    )

    # Compute weights: softmax over the N dimension
    if is_lse_base_on_e:
        weights = torch.exp(lses - lse_max.unsqueeze(0))  # [N, B, H]
    else:
        weights = torch.pow(2.0, lses - lse_max.unsqueeze(0))  # [N, B, H]

    # Handle NaN weights
    weights = torch.where(torch.isnan(weights), torch.zeros_like(weights), weights)

    # Normalize weights
    weight_sum = weights.sum(dim=0, keepdim=True)  # [1, B, H]
    weights = weights / weight_sum.clamp(min=1e-10)  # [N, B, H]

    # Weighted combination: sum over N dimension
    weights = weights.unsqueeze(-1)
    outputs = torch.where(weights == 0, torch.zeros_like(outputs), outputs)
    result = (outputs * weights).sum(dim=0)  # [B, H, D]

    if return_lse:
        if is_lse_base_on_e:
            global_lse = torch.log(weight_sum.squeeze(0)) + lse_max  # [B, H]
        else:
            global_lse = torch.log2(weight_sum.squeeze(0)) + lse_max  # [B, H]
        return result, global_lse

    return result


def _dcp_a2a_lse_pack_dim(output_dtype: torch.dtype) -> int:
    bits = torch.finfo(output_dtype).bits
    if bits == 16:
        return 2
    if bits == 32:
        return 1
    raise ValueError(f"Cannot pack fp32 LSE into output dtype {output_dtype}.")


def _dcp_a2a_send_recv_buffers(
    shape: tuple[int, ...],
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Don't use the shared WorkspaceManager here. A FULL cudagraph bakes in the
    # buffer address at capture, but the workspace is growable and sized only to
    # the largest *captured* batch (the cudagraph capture cap). Any eager a2a
    # with a bigger batch regrows it, freeing that address and poisoning every
    # captured graph -> illegal memory access on replay. This bites the very
    # first request: the post-capture warmup runs an eager decode at
    # max_num_seqs (> the cap), so the graphs are already dangling before the
    # server is ready. torch.empty buffers instead live in the graph's private
    # pool and stay valid for its lifetime (as the unpack output and the
    # AG+RS combine path already rely on).
    return (
        torch.empty(shape, device=device, dtype=dtype),
        torch.empty(shape, device=device, dtype=dtype),
    )


# The batch size and the LSE layout (the attention backend's, e.g. a
# transposed [H, B] buffer) change from step to step; only scalar loads use
# them, so the kernel compiles once per NUM_SEQS_POW2 bucket instead of once
# per their alignments.
@triton.jit(do_not_specialize=["num_seqs", "lse_stride_B", "lse_stride_H"])
def _dcp_a2a_pack_send_kernel(
    out_ptr,
    lse_ptr,
    send_ptr,
    seq_lens_ptr,
    query_start_loc_ptr,
    num_seqs,
    out_stride_B,
    out_stride_H,
    out_stride_D,
    lse_stride_B,
    lse_stride_H,
    send_stride_N,
    send_stride_B,
    send_stride_H,
    send_stride_D,
    N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    H_PER_RANK: tl.constexpr,
    LSE_PACK_DIM: tl.constexpr,
    HAS_MASK: tl.constexpr,
    NUM_SEQS_POW2: tl.constexpr,
):
    batch_idx = tl.program_id(0).to(tl.int64)
    local_head_idx = tl.program_id(1).to(tl.int64)
    d_offsets = tl.arange(0, HEAD_DIM)

    # Empty-shard masking, fused in to avoid a separate per-layer pass over the
    # LSE. Rows that belong to a request with no local KV shard, and rows past
    # the end of the batch (CUDA-graph padding), must not contribute to the
    # combine, which the reduction achieves by giving them an LSE of -inf.
    row_is_empty = False
    if HAS_MASK:
        # searchsorted(query_start_loc[1:], batch_idx, right=True), i.e. the
        # number of request boundaries at or below this row.
        seq_offsets = tl.arange(0, NUM_SEQS_POW2)
        boundaries = tl.load(
            query_start_loc_ptr + 1 + seq_offsets,
            mask=seq_offsets < num_seqs,
            other=2**31 - 1,
        )
        seq_idx = tl.sum((boundaries <= batch_idx).to(tl.int32), axis=0)
        seq_idx = tl.minimum(seq_idx, num_seqs - 1)
        num_rows = tl.load(query_start_loc_ptr + num_seqs)
        seq_len = tl.load(seq_lens_ptr + seq_idx)
        row_is_empty = (batch_idx >= num_rows) | (seq_len == 0)

    for rank_idx in tl.static_range(N):
        src_head_idx = rank_idx * H_PER_RANK + local_head_idx
        send_base = (
            rank_idx * send_stride_N
            + batch_idx * send_stride_B
            + local_head_idx * send_stride_H
        )

        out_offsets = (
            batch_idx * out_stride_B
            + src_head_idx * out_stride_H
            + d_offsets * out_stride_D
        )
        tl.store(
            send_ptr + send_base + d_offsets * send_stride_D,
            tl.load(out_ptr + out_offsets),
        )

        lse_val = tl.load(
            lse_ptr + batch_idx * lse_stride_B + src_head_idx * lse_stride_H
        ).to(tl.float32)
        if HAS_MASK:
            lse_val = tl.where(row_is_empty, -float("inf"), lse_val)
        if LSE_PACK_DIM == 1:
            tl.store(
                send_ptr + send_base + HEAD_DIM * send_stride_D,
                lse_val.to(send_ptr.dtype.element_ty),
            )
        else:
            lse_bits = lse_val.to(tl.uint32, bitcast=True)
            lo = (lse_bits & 0xFFFF).to(tl.uint16)
            hi = ((lse_bits >> 16) & 0xFFFF).to(tl.uint16)
            tl.store(
                send_ptr + send_base + HEAD_DIM * send_stride_D,
                lo.to(send_ptr.dtype.element_ty, bitcast=True),
            )
            tl.store(
                send_ptr + send_base + (HEAD_DIM + 1) * send_stride_D,
                hi.to(send_ptr.dtype.element_ty, bitcast=True),
            )


@triton.jit
def _dcp_a2a_unpack_combine_kernel(
    recv_ptr,
    out_ptr,
    out_lse_ptr,
    recv_stride_N,
    recv_stride_B,
    recv_stride_H,
    recv_stride_D,
    out_stride_B,
    out_stride_H,
    out_stride_D,
    out_lse_stride_B,
    out_lse_stride_H,
    N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    IS_BASE_E: tl.constexpr,
    RETURN_LSE: tl.constexpr,
    LSE_PACK_DIM: tl.constexpr,
):
    batch_idx = tl.program_id(0).to(tl.int64)
    head_idx = tl.program_id(1).to(tl.int64)
    d_offsets = tl.arange(0, HEAD_DIM)

    lse_max = -float("inf")
    for rank_idx in tl.static_range(N):
        recv_base = (
            rank_idx * recv_stride_N
            + batch_idx * recv_stride_B
            + head_idx * recv_stride_H
        )
        if LSE_PACK_DIM == 1:
            lse_val = tl.load(recv_ptr + recv_base + HEAD_DIM * recv_stride_D).to(
                tl.float32
            )
        else:
            lo_raw = tl.load(recv_ptr + recv_base + HEAD_DIM * recv_stride_D)
            hi_raw = tl.load(recv_ptr + recv_base + (HEAD_DIM + 1) * recv_stride_D)
            lo = lo_raw.to(tl.uint16, bitcast=True).to(tl.uint32)
            hi = hi_raw.to(tl.uint16, bitcast=True).to(tl.uint32)
            lse_val = (lo | (hi << 16)).to(tl.float32, bitcast=True)
        lse_val = tl.where(
            (lse_val != lse_val) | (lse_val == float("inf")),
            -float("inf"),
            lse_val,
        )
        lse_max = tl.maximum(lse_max, lse_val)

    lse_max = tl.where(lse_max == -float("inf"), 0.0, lse_max)

    lse_sum = 0.0
    for rank_idx in tl.static_range(N):
        recv_base = (
            rank_idx * recv_stride_N
            + batch_idx * recv_stride_B
            + head_idx * recv_stride_H
        )
        if LSE_PACK_DIM == 1:
            lse_val = tl.load(recv_ptr + recv_base + HEAD_DIM * recv_stride_D).to(
                tl.float32
            )
        else:
            lo_raw = tl.load(recv_ptr + recv_base + HEAD_DIM * recv_stride_D)
            hi_raw = tl.load(recv_ptr + recv_base + (HEAD_DIM + 1) * recv_stride_D)
            lo = lo_raw.to(tl.uint16, bitcast=True).to(tl.uint32)
            hi = hi_raw.to(tl.uint16, bitcast=True).to(tl.uint32)
            lse_val = (lo | (hi << 16)).to(tl.float32, bitcast=True)
        lse_val = tl.where(
            (lse_val != lse_val) | (lse_val == float("inf")),
            -float("inf"),
            lse_val,
        )
        if IS_BASE_E:
            lse_sum += tl.exp(lse_val - lse_max)
        else:
            lse_sum += tl.exp2(lse_val - lse_max)

    if IS_BASE_E:  # noqa: SIM108
        global_lse = tl.log(lse_sum) + lse_max
    else:
        global_lse = tl.log2(lse_sum) + lse_max

    acc = tl.zeros([HEAD_DIM], dtype=tl.float32)
    for rank_idx in tl.static_range(N):
        recv_base = (
            rank_idx * recv_stride_N
            + batch_idx * recv_stride_B
            + head_idx * recv_stride_H
        )
        if LSE_PACK_DIM == 1:
            lse_val = tl.load(recv_ptr + recv_base + HEAD_DIM * recv_stride_D).to(
                tl.float32
            )
        else:
            lo_raw = tl.load(recv_ptr + recv_base + HEAD_DIM * recv_stride_D)
            hi_raw = tl.load(recv_ptr + recv_base + (HEAD_DIM + 1) * recv_stride_D)
            lo = lo_raw.to(tl.uint16, bitcast=True).to(tl.uint32)
            hi = hi_raw.to(tl.uint16, bitcast=True).to(tl.uint32)
            lse_val = (lo | (hi << 16)).to(tl.float32, bitcast=True)
        lse_val = tl.where(
            (lse_val != lse_val) | (lse_val == float("inf")),
            -float("inf"),
            lse_val,
        )
        if IS_BASE_E:
            weight = tl.exp(lse_val - global_lse)
        else:
            weight = tl.exp2(lse_val - global_lse)
        weight = tl.where(weight != weight, 0.0, weight)
        partial = tl.load(recv_ptr + recv_base + d_offsets * recv_stride_D).to(
            tl.float32
        )
        partial = tl.where(weight == 0.0, 0.0, partial)
        acc += partial * weight

    final_offsets = (
        batch_idx * out_stride_B + head_idx * out_stride_H + d_offsets * out_stride_D
    )
    tl.store(out_ptr + final_offsets, acc)

    if RETURN_LSE:
        out_lse_offset = batch_idx * out_lse_stride_B + head_idx * out_lse_stride_H
        tl.store(out_lse_ptr + out_lse_offset, global_lse)


def _next_num_seqs_specialization(num_seqs: int) -> int:
    """Advance to the next `num_seqs` with a new pack-kernel specialization.

    The pack kernel specializes on `num_seqs` (Triton's `== 1` and
    multiple-of-16 integer classes) and on `NUM_SEQS_POW2`. Every value up to
    16 is visited; above that, each power-of-two bucket `(p / 2, p]` holds only
    a generic value (first: `p / 2 + 1`) and multiples of 16 (first:
    `p / 2 + 16`), so any `max_num_seqs` cap keeps every reachable class.
    """
    if num_seqs < 16:
        return num_seqs + 1
    bucket = triton.next_power_of_2(num_seqs)
    if num_seqs == bucket // 2 + 1:
        return bucket // 2 + 16
    return bucket + 1


def _dcp_a2a_pack_send_warmup_inputs(
    *,
    output_dtype: torch.dtype,
    num_heads: int,
    head_dim: int,
    world_size: int,
    max_num_seqs: int,
) -> dict[str, Any]:
    # The send-buffer strides scale with the token count; 16 consecutive
    # counts cover every residue modulo 16. LSEs arrive in fp32, or in the
    # query dtype from Triton MLA decode.
    num_tokens: Any = WarmupIntRange(1, 17)
    num_seqs: Any = WarmupIntRange(
        0, max_num_seqs + 1, advance=_next_num_seqs_specialization
    )
    lse_dtype = WarmupChoices(torch.float32, output_dtype)
    heads_per_rank = num_heads // world_size
    lse_pack_dim = _dcp_a2a_lse_pack_dim(output_dtype)
    return dict(
        cp_attn_out=TritonWarmupTensor(
            output_dtype, shape=(num_tokens, num_heads, head_dim)
        ),
        cp_attn_lse=TritonWarmupTensor(lse_dtype, shape=(num_tokens, num_heads)),
        send_buffer=TritonWarmupTensor(
            output_dtype,
            shape=(world_size, num_tokens, heads_per_rank, head_dim + lse_pack_dim),
        ),
        seq_lens=TritonWarmupTensor(torch.int32, shape=(num_seqs,)),
        query_start_loc=TritonWarmupTensor(torch.int32, shape=(num_seqs + 1,)),
        has_mask=True,
        world_size=world_size,
        h_per_rank=heads_per_rank,
        head_dim=head_dim,
        lse_pack_dim=lse_pack_dim,
    )


@triton_kernel_dispatcher_with_warmup(
    kernel=_dcp_a2a_pack_send_kernel,
    warmup_inputs=_dcp_a2a_pack_send_warmup_inputs,
)
def _dcp_a2a_pack_send(
    cp_attn_out: torch.Tensor,
    cp_attn_lse: torch.Tensor,
    send_buffer: torch.Tensor,
    seq_lens: torch.Tensor | None,
    query_start_loc: torch.Tensor | None,
    *,
    has_mask: bool,
    world_size: int,
    h_per_rank: int,
    head_dim: int,
    lse_pack_dim: int,
) -> DispatchSpec:
    num_seqs = seq_lens.shape[0] if has_mask and seq_lens is not None else 0
    grid = (cp_attn_out.shape[0], h_per_rank, 1)
    return grid, dict(
        out_ptr=cp_attn_out,
        lse_ptr=cp_attn_lse,
        send_ptr=send_buffer,
        seq_lens_ptr=seq_lens,
        query_start_loc_ptr=query_start_loc,
        num_seqs=num_seqs,
        out_stride_B=cp_attn_out.stride(0),
        out_stride_H=cp_attn_out.stride(1),
        out_stride_D=cp_attn_out.stride(2),
        lse_stride_B=cp_attn_lse.stride(0),
        lse_stride_H=cp_attn_lse.stride(1),
        send_stride_N=send_buffer.stride(0),
        send_stride_B=send_buffer.stride(1),
        send_stride_H=send_buffer.stride(2),
        send_stride_D=send_buffer.stride(3),
        N=world_size,
        HEAD_DIM=head_dim,
        H_PER_RANK=h_per_rank,
        LSE_PACK_DIM=lse_pack_dim,
        HAS_MASK=has_mask,
        # Only the arange bound is a constexpr: num_seqs itself is a runtime
        # argument so the kernel specializes on at most log2(max_num_seqs)
        # variants instead of one per distinct batch size.
        NUM_SEQS_POW2=triton.next_power_of_2(max(num_seqs, 1)),
    )


def _dcp_a2a_unpack_combine_warmup_inputs(
    *,
    dtype: torch.dtype,
    num_heads: int,
    head_dim: int,
    world_size: int,
    is_base_e: bool,
    return_lse: bool,
) -> dict[str, Any]:
    # Buffers as dcp_a2a_lse_reduce allocates them; the receive-buffer strides
    # scale with the token count.
    num_tokens: Any = WarmupIntRange(1, 17)
    heads_per_rank = num_heads // world_size
    lse_pack_dim = _dcp_a2a_lse_pack_dim(dtype)
    return dict(
        recv_buffer=TritonWarmupTensor(
            dtype,
            shape=(world_size, num_tokens, heads_per_rank, head_dim + lse_pack_dim),
        ),
        out=TritonWarmupTensor(dtype, shape=(num_tokens, heads_per_rank, head_dim)),
        out_lse=TritonWarmupTensor(
            torch.float32 if return_lse else dtype,
            shape=(num_tokens, heads_per_rank) if return_lse else (1, 1),
        ),
        head_dim=head_dim,
        lse_pack_dim=lse_pack_dim,
        return_lse=return_lse,
        is_lse_base_on_e=is_base_e,
    )


@triton_kernel_dispatcher_with_warmup(
    kernel=_dcp_a2a_unpack_combine_kernel,
    warmup_inputs=_dcp_a2a_unpack_combine_warmup_inputs,
)
def _dcp_a2a_unpack_combine(
    recv_buffer: torch.Tensor,
    out: torch.Tensor,
    out_lse: torch.Tensor,
    *,
    head_dim: int,
    lse_pack_dim: int,
    return_lse: bool,
    is_lse_base_on_e: bool,
) -> DispatchSpec:
    world_size, num_tokens, h_per_rank, _ = recv_buffer.shape
    grid = (num_tokens, h_per_rank, 1)
    return grid, dict(
        recv_ptr=recv_buffer,
        out_ptr=out,
        out_lse_ptr=out_lse,
        recv_stride_N=recv_buffer.stride(0),
        recv_stride_B=recv_buffer.stride(1),
        recv_stride_H=recv_buffer.stride(2),
        recv_stride_D=recv_buffer.stride(3),
        out_stride_B=out.stride(0),
        out_stride_H=out.stride(1),
        out_stride_D=out.stride(2),
        out_lse_stride_B=out_lse.stride(0),
        out_lse_stride_H=out_lse.stride(1),
        N=world_size,
        HEAD_DIM=head_dim,
        IS_BASE_E=is_lse_base_on_e,
        RETURN_LSE=return_lse,
        LSE_PACK_DIM=lse_pack_dim,
    )


def dcp_a2a_lse_reduce(
    cp_attn_out: torch.Tensor,
    cp_attn_lse: torch.Tensor,
    cp_group: GroupCoordinator,
    ctx: CPTritonContext | None = None,
    return_lse: bool = False,
    is_lse_base_on_e: bool = True,
    seq_lens: torch.Tensor | None = None,
    query_start_loc: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Combine partial attention outputs across DCP ranks using All-to-All.

    The output and LSE are packed into a single output-dtype buffer, sent
    with one All-to-All, then unpacked and combined with exact LSE weighting.

    Args:
        cp_attn_out: [B, H, D] where B=num_tokens, H=total_heads, D=head_dim
        cp_attn_lse: [B, H] floating-point log-sum-exp values
        cp_group: GroupCoordinator for DCP communication
        ctx: CPTritonContext (unused, for signature compatibility)
        return_lse: If True, also return the combined global LSE
        is_lse_base_on_e: If True, LSE is base e; if False, base 2
        seq_lens: Local KV lengths. Empty shards contribute zero weight.
        query_start_loc: Cumulative query-token offsets for each request.
        out: Optional [B, H/N, D] buffer the combined output is written to.

    Returns:
        Combined output [B, H/N, D] (head-scattered)
        If return_lse=True, also returns global_lse [B, H/N]

    """
    world_size = cp_group.world_size

    if world_size == 1 and out is None:
        if return_lse:
            return cp_attn_out, cp_attn_lse
        return cp_attn_out

    B, H, D = cp_attn_out.shape
    if H % world_size != 0:
        raise ValueError(f"H={H} must be divisible by DCP world size {world_size}.")
    has_mask = _validate_dcp_empty_shard_args(seq_lens, query_start_loc)
    mailbox_out = try_rocm_dcp_mailbox_combine(
        cp_attn_out,
        cp_attn_lse,
        cp_group,
        return_lse=return_lse,
        is_lse_base_on_e=is_lse_base_on_e,
        seq_lens=seq_lens,
        query_start_loc=query_start_loc,
        out=out,
        has_mask=has_mask,
        mask_fn=mask_dcp_empty_shards_,
    )
    if mailbox_out is not None:
        return mailbox_out

    H_per_rank = H // world_size
    lse_pack_dim = _dcp_a2a_lse_pack_dim(cp_attn_out.dtype)

    send_buffer, recv_buffer = _dcp_a2a_send_recv_buffers(
        (world_size, B, H_per_rank, D + lse_pack_dim),
        device=cp_attn_out.device,
        dtype=cp_attn_out.dtype,
    )

    # The empty-shard mask is fused into the pack kernel below rather than
    # applied as a separate pass: the mask is a pure function of seq_lens and
    # query_start_loc, which are identical for every MLA layer in a step, while
    # the eager form costs eight launch-bound kernels per layer.
    _dcp_a2a_pack_send(
        cp_attn_out,
        cp_attn_lse,
        send_buffer,
        seq_lens,
        query_start_loc,
        has_mask=has_mask,
        world_size=world_size,
        h_per_rank=H_per_rank,
        head_dim=D,
        lse_pack_dim=lse_pack_dim,
    )

    work = dist.all_to_all_single(
        recv_buffer.view(-1),
        send_buffer.view(-1),
        group=cp_group.device_group,
        async_op=True,
    )
    work.wait()

    if out is None:
        out = torch.empty(
            (B, H_per_rank, D),
            device=recv_buffer.device,
            dtype=recv_buffer.dtype,
        )
    out_lse = torch.empty(
        (B, H_per_rank) if return_lse else (1, 1),
        device=recv_buffer.device,
        dtype=torch.float32 if return_lse else recv_buffer.dtype,
    )
    _dcp_a2a_unpack_combine(
        recv_buffer,
        out,
        out_lse,
        head_dim=D,
        lse_pack_dim=lse_pack_dim,
        return_lse=return_lse,
        is_lse_base_on_e=is_lse_base_on_e,
    )
    if return_lse:
        return out, out_lse
    return out


def dcp_a2a_v_up_proj_lse_reduce(
    cp_attn_out: torch.Tensor,
    cp_attn_lse: torch.Tensor,
    w_uv: torch.Tensor | B12xMxfp8BmmWeight,
    out: torch.Tensor,
    cp_group: GroupCoordinator,
    is_lse_base_on_e: bool = True,
    seq_lens: torch.Tensor | None = None,
    query_start_loc: torch.Tensor | None = None,
    policy: DCPCombinePolicy | None = None,
) -> None:
    """Combine partial MLA outputs with All-to-All and up-project them by W_UV.

    Selects between `v_first` (up-project before A2A) and `latent_first` (A2A
    before local up-projection) via the startup-calibrated `DCPCombinePolicy`
    or its roofline analytical fallback when uncalibrated.
    """
    B, H, L = cp_attn_out.shape
    V = w_uv.shape[-1]
    strategy = (
        policy.select_a2a_v_up_proj(B)
        if policy is not None
        else default_a2a_v_up_proj_strategy(num_tokens=B, head_dim_l=L, v_head_dim=V)
    )
    if strategy == "latent_first":
        H_per_rank = H // cp_group.world_size
        rank = cp_group.rank_in_group
        latent = dcp_a2a_lse_reduce(
            cp_attn_out,
            cp_attn_lse,
            cp_group,
            is_lse_base_on_e=is_lse_base_on_e,
            seq_lens=seq_lens,
            query_start_loc=query_start_loc,
        )
        assert isinstance(latent, torch.Tensor)
        bmm_mod = _get_b12x_mla_bmm()
        bmm_mod.mla_bmm(
            latent.transpose(0, 1),
            bmm_mod.slice_mla_bmm_weight(
                w_uv, rank * H_per_rank, (rank + 1) * H_per_rank
            ),
            out=out.view(B, H_per_rank, V).transpose(0, 1),
        )
        return
    v = cp_attn_out.new_empty((B, H, V))
    # (H, B, L) x (H, L, V) -> (H, B, V) written transposed into (B, H, V)
    _get_b12x_mla_bmm().mla_bmm(
        cp_attn_out.transpose(0, 1), w_uv, out=v.transpose(0, 1)
    )
    dcp_a2a_lse_reduce(
        v,
        cp_attn_lse,
        cp_group,
        is_lse_base_on_e=is_lse_base_on_e,
        seq_lens=seq_lens,
        query_start_loc=query_start_loc,
        out=out.view(B, -1, V),
    )


def get_dcp_workspace_max_num_tokens(vllm_config: VllmConfig) -> int:
    scheduler_config = vllm_config.scheduler_config
    # num_speculative_tokens also counts a diffusion canvas.
    tokens_per_seq = max(
        1 + vllm_config.num_speculative_tokens, max_decode_query_len(vllm_config)
    )
    return min(
        scheduler_config.max_num_batched_tokens,
        max(
            scheduler_config.max_num_seqs * tokens_per_seq,
            vllm_config.compilation_config.max_cudagraph_capture_size or 0,
        ),
    )


def reserve_query_head_storage(
    query: torch.Tensor, padded_num_heads: int
) -> torch.Tensor:
    """Reserve backing storage for fixed-head decode kernels."""
    assert query.ndim == 3
    assert query.shape[1] <= padded_num_heads
    padded = query.new_empty((query.shape[0], padded_num_heads, query.shape[2]))
    padded.resize_(query.shape)
    padded.copy_(query)
    return padded


# Symmetric-memory A2A implementation


_A2A_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16)


def _use_cutedsl_direct_a2a(
    world_size: int, heads_per_rank: int, head_dim: int, dtype: torch.dtype
) -> bool:
    # The CuTe DSL kernels hold every source in registers (W <= 8), push one
    # LSE per thread (H / W <= 64) and cover MLA's 512-dim BF16 latent.
    return (
        dtype == torch.bfloat16
        and 1 < world_size <= 8
        and 0 < heads_per_rank <= 64
        and head_dim == 512
        and current_platform.is_cuda()
        and current_platform.is_device_capability_family(100)
        and has_cutedsl()
    )


class DirectDCPA2AWorkspace(DirectCPWorkspace):
    """Persistent symmetric buffers for direct DCP output exchange."""

    def __init__(
        self,
        group: ProcessGroup,
        device: torch.device,
        max_num_tokens: int,
        heads_per_rank: int,
        head_dim: int,
        dtype: torch.dtype = torch.bfloat16,
        num_ubatches: int = 1,
    ) -> None:
        if dtype not in _A2A_SUPPORTED_DTYPES:
            raise ValueError(f"Direct DCP A2A does not support {dtype}")
        if num_ubatches < 1:
            raise ValueError(
                f"Direct DCP A2A requires at least one ubatch slot, got {num_ubatches}"
            )
        super().__init__(group, device, num_ubatches)
        self.max_num_tokens = max_num_tokens
        self.heads_per_rank = heads_per_rank
        self.head_dim = head_dim

        output_shape = (
            num_ubatches,
            2,
            self.world_size,
            max_num_tokens,
            heads_per_rank,
            head_dim,
        )
        lse_shape = (
            num_ubatches,
            2,
            self.world_size,
            max_num_tokens,
            heads_per_rank,
        )
        signal_shape = (num_ubatches, 2, self.world_size)
        self.received_output, self.peer_output_ptrs = self._allocate(
            output_shape, dtype
        )
        self.received_lse, self.peer_lse_ptrs = self._allocate(lse_shape, torch.float32)
        self.received_signal, self.peer_signal_ptrs = self._allocate(
            signal_shape, torch.int32
        )
        # Set on SM100 to select the CuTe DSL kernels (same buffers and
        # protocol, two launches instead of four): [W + 1] int32 per ubatch.
        self.cutedsl_counters: torch.Tensor | None = None
        if _use_cutedsl_direct_a2a(self.world_size, heads_per_rank, head_dim, dtype):
            self.cutedsl_counters = torch.zeros(
                (num_ubatches, self.world_size + 1),
                dtype=torch.int32,
                device=self.device,
            )

    def lse_reduce(
        self,
        partial_output: torch.Tensor,
        partial_lse: torch.Tensor,
        is_lse_base_on_e: bool,
        seq_lens: torch.Tensor | None = None,
        query_start_loc: torch.Tensor | None = None,
    ) -> torch.Tensor:
        ubatch = dbo_current_ubatch_id()
        num_tokens = partial_output.shape[0]
        output = partial_output.new_empty(
            (num_tokens, self.heads_per_rank, self.head_dim)
        )
        args = (
            partial_output,
            partial_lse,
            seq_lens,
            query_start_loc,
            self.peer_output_ptrs[ubatch],
            self.peer_lse_ptrs[ubatch],
            self.peer_signal_ptrs[ubatch],
            self.received_output[ubatch],
            self.received_lse[ubatch],
            self.received_signal[ubatch],
            self.epoch[ubatch : ubatch + 1],
            output,
            self.world_size,
            self.rank,
            self.max_num_tokens,
            is_lse_base_on_e,
        )
        if self.cutedsl_counters is None:
            torch.ops._C.direct_dcp_a2a_lse_reduce(*args)
        else:
            from vllm.v1.attention.ops.dcp_direct_a2a_cutedsl import (
                direct_dcp_a2a_lse_reduce_cutedsl,
            )

            direct_dcp_a2a_lse_reduce_cutedsl(
                *args, counters=self.cutedsl_counters[ubatch]
            )
        return output


@functools.cache
def get_direct_dcp_a2a_workspace(
    group: GroupCoordinator,
    device: torch.device,
    max_num_tokens: int,
    heads_per_rank: int,
    head_dim: int,
    dtype: torch.dtype,
    num_ubatches: int,
) -> DirectDCPA2AWorkspace | None:
    if not direct_cp_enabled(
        group, dtype, envs.VLLM_USE_DIRECT_DCP_A2A, _A2A_SUPPORTED_DTYPES
    ):
        return None
    return DirectDCPA2AWorkspace(
        group.device_group,
        device,
        max_num_tokens,
        heads_per_rank,
        head_dim,
        dtype,
        num_ubatches,
    )


# Q gather

# Symmetric-memory implementation


def _q_gather_layout_supported(
    world_size: int,
    heads_per_rank: int,
    head_dim: int,
    dtype: torch.dtype,
    padded_num_heads: int | None,
) -> bool:
    element_size = torch.empty((), dtype=dtype).element_size()
    gathered_num_heads = world_size * heads_per_rank
    storage_num_heads = (
        gathered_num_heads if padded_num_heads is None else padded_num_heads
    )
    return (
        heads_per_rank * head_dim * element_size % 16 == 0
        and storage_num_heads * head_dim * element_size % 16 == 0
    )


class DirectDCPQGatherWorkspace(DirectCPWorkspace):
    """Publish query shards directly into the consumer-final symmetric buffer.

    The final buffer is reusable after the downstream DCP output combine. That
    combine orders all ranks after attention has consumed the gathered query.
    """

    def __init__(
        self,
        group: ProcessGroup,
        device: torch.device,
        max_num_tokens: int,
        heads_per_rank: int,
        head_dim: int,
        dtype: torch.dtype = torch.bfloat16,
        num_ubatches: int = 1,
        padded_num_heads: int | None = None,
    ) -> None:
        if num_ubatches < 1:
            raise ValueError(
                "Direct DCP q-gather requires at least one ubatch slot, "
                f"got {num_ubatches}"
            )
        if max_num_tokens < 1 or heads_per_rank < 1 or head_dim < 1:
            raise ValueError(
                "Direct DCP q-gather dimensions must be positive, got "
                f"T={max_num_tokens}, H={heads_per_rank}, D={head_dim}"
            )
        gathered_num_heads = group.size() * heads_per_rank
        if not _q_gather_layout_supported(
            group.size(), heads_per_rank, head_dim, dtype, padded_num_heads
        ):
            raise ValueError("Direct DCP q-gather requires 16-byte-aligned query rows.")
        super().__init__(group, device, num_ubatches)
        if self.world_size <= 1:
            raise ValueError("Direct DCP q-gather requires at least two ranks")
        self.max_num_tokens = max_num_tokens
        self.heads_per_rank = heads_per_rank
        self.gathered_num_heads = gathered_num_heads
        self.padded_num_heads = (
            self.gathered_num_heads if padded_num_heads is None else padded_num_heads
        )
        if self.padded_num_heads < self.gathered_num_heads:
            raise ValueError(
                "Direct DCP q-gather padded heads must cover gathered heads: "
                f"{self.padded_num_heads} < {self.gathered_num_heads}"
            )
        self.head_dim = head_dim

        query_shape = (
            num_ubatches,
            max_num_tokens,
            self.padded_num_heads,
            head_dim,
        )
        signal_shape = (num_ubatches, 2, self.world_size)
        self.final_query, _ = self._allocate(query_shape, dtype)
        self.received_signal, _ = self._allocate(signal_shape, torch.int32)
        query_multicast_ptrs = self._multicast_ptrs(self.final_query)
        signal_multicast_ptrs = self._multicast_ptrs(self.received_signal)
        self.multicast_ptrs = list(
            zip(query_multicast_ptrs, signal_multicast_ptrs, strict=True)
        )
        if not all(
            query_ptr and signal_ptr for query_ptr, signal_ptr in self.multicast_ptrs
        ):
            raise RuntimeError(
                "Direct DCP q-gather requires NVLS symmetric-memory multicast."
            )
        self.completion = self.received_signal.new_zeros((num_ubatches, 1))
        torch.accelerator.synchronize()

    def gather(self, local_query: torch.Tensor) -> torch.Tensor:
        ubatch = dbo_current_ubatch_id()
        if not 0 <= ubatch < self.num_ubatches:
            raise ValueError(
                f"DCP q-gather ubatch {ubatch} exceeds {self.num_ubatches} slots"
            )
        if local_query.ndim == 3 and local_query.shape[1] != self.heads_per_rank:
            raise ValueError(
                f"DCP q-gather expected {self.heads_per_rank} local query heads, "
                f"got {local_query.shape[1]}"
            )

        num_tokens = local_query.shape[0]
        output = torch.as_strided(
            self.final_query[ubatch],
            size=(num_tokens, self.gathered_num_heads, self.head_dim),
            stride=(
                self.gathered_num_heads * self.head_dim,
                self.head_dim,
                1,
            ),
        )
        query_multicast_ptr, signal_multicast_ptr = self.multicast_ptrs[ubatch]
        torch.ops._C.direct_dcp_q_gather(
            local_query,
            output,
            self.received_signal[ubatch],
            self.completion[ubatch],
            self.epoch[ubatch : ubatch + 1],
            self.world_size,
            self.rank,
            self.max_num_tokens,
            self.padded_num_heads,
            query_multicast_ptr,
            signal_multicast_ptr,
        )
        return output


@functools.cache
def get_direct_dcp_q_gather_workspace(
    group: GroupCoordinator,
    device: torch.device,
    max_num_tokens: int,
    heads_per_rank: int,
    head_dim: int,
    dtype: torch.dtype,
    num_ubatches: int,
    padded_num_heads: int | None = None,
) -> DirectDCPQGatherWorkspace | None:
    if not direct_cp_multicast_enabled(group, dtype, envs.VLLM_USE_DIRECT_DCP_Q_GATHER):
        return None
    if not _q_gather_layout_supported(
        group.world_size, heads_per_rank, head_dim, dtype, padded_num_heads
    ):
        return None
    return DirectDCPQGatherWorkspace(
        group.device_group,
        device,
        max_num_tokens,
        heads_per_rank,
        head_dim,
        dtype,
        num_ubatches,
        padded_num_heads,
    )


# KV gather

# Symmetric-memory implementation


_KV_GATHER_SUPPORTED_DTYPES = (
    torch.float16,
    torch.bfloat16,
    torch.float8_e4m3fn,
)


def _kv_gather_layout_supported(token_dim: int, dtype: torch.dtype) -> bool:
    return token_dim * torch.empty((), dtype=dtype).element_size() % 16 == 0


class DirectDCPKVGatherWorkspace(DirectCPWorkspace):
    """Persistent symmetric buffers for direct DCP KV gather."""

    def __init__(
        self,
        group: ProcessGroup,
        device: torch.device,
        max_gathered_tokens: int,
        token_dim: int,
        dtype: torch.dtype = torch.bfloat16,
        num_ubatches: int = 1,
    ) -> None:
        if dtype not in _KV_GATHER_SUPPORTED_DTYPES:
            raise ValueError(f"Direct DCP kv-gather does not support {dtype}")
        if num_ubatches < 1:
            raise ValueError(
                "Direct DCP kv-gather requires at least one ubatch slot, "
                f"got {num_ubatches}"
            )
        if max_gathered_tokens < 1 or token_dim < 1:
            raise ValueError(
                "Direct DCP kv-gather dimensions must be positive, got "
                f"T={max_gathered_tokens}, D={token_dim}"
            )
        if not _kv_gather_layout_supported(token_dim, dtype):
            raise ValueError("Direct DCP kv-gather requires 16-byte-aligned KV rows.")
        super().__init__(group, device, num_ubatches)
        if self.world_size <= 1:
            raise ValueError("Direct DCP kv-gather requires at least two ranks")
        if max_gathered_tokens % self.world_size != 0:
            raise ValueError(
                "Direct DCP kv-gather capacity must divide evenly across "
                f"ranks: {max_gathered_tokens} % {self.world_size} != 0"
            )
        self.max_gathered_tokens = max_gathered_tokens

        kv_shape = (num_ubatches, 2, max_gathered_tokens, token_dim)
        signal_shape = (num_ubatches, 2, self.world_size)
        self.received_kv, _ = self._allocate(kv_shape, dtype)
        self.received_signal, _ = self._allocate(signal_shape, torch.int32)
        kv_multicast_ptrs = self._multicast_ptrs(self.received_kv)
        signal_multicast_ptrs = self._multicast_ptrs(self.received_signal)
        self.multicast_ptrs = list(
            zip(kv_multicast_ptrs, signal_multicast_ptrs, strict=True)
        )
        if not all(kv_ptr and signal_ptr for kv_ptr, signal_ptr in self.multicast_ptrs):
            raise RuntimeError(
                "Direct DCP kv-gather requires NVLS symmetric-memory multicast."
            )
        self.completion = self.received_signal.new_zeros((num_ubatches, 2))
        torch.accelerator.synchronize()

    def gather(self, gathered_kv: torch.Tensor, local_kv: torch.Tensor) -> None:
        ubatch = dbo_current_ubatch_id()
        if not 0 <= ubatch < self.num_ubatches:
            raise ValueError(
                f"DCP kv-gather ubatch {ubatch} exceeds {self.num_ubatches} slots"
            )
        kv_multicast_ptr, signal_multicast_ptr = self.multicast_ptrs[ubatch]
        torch.ops._C.direct_dcp_kv_gather(
            local_kv,
            self.received_kv[ubatch],
            self.received_signal[ubatch],
            self.completion[ubatch],
            self.epoch[ubatch : ubatch + 1],
            gathered_kv,
            self.world_size,
            self.rank,
            self.max_gathered_tokens,
            kv_multicast_ptr,
            signal_multicast_ptr,
        )


@functools.cache
def get_direct_dcp_kv_gather_workspace(
    group: GroupCoordinator,
    device: torch.device,
    max_gathered_tokens: int,
    token_dim: int,
    dtype: torch.dtype,
    num_ubatches: int,
) -> DirectDCPKVGatherWorkspace | None:
    if not direct_cp_multicast_enabled(
        group,
        dtype,
        envs.VLLM_USE_DIRECT_DCP_KV_GATHER,
        _KV_GATHER_SUPPORTED_DTYPES,
    ):
        return None
    if not _kv_gather_layout_supported(token_dim, dtype):
        return None
    return DirectDCPKVGatherWorkspace(
        group.device_group,
        device,
        max_gathered_tokens,
        token_dim,
        dtype,
        num_ubatches,
    )


# MLA DCP backend selection


class DCPCombine(Protocol):
    def __call__(
        self,
        partial_output: torch.Tensor,
        partial_lse: torch.Tensor,
        *,
        seq_lens: torch.Tensor,
        query_start_loc: torch.Tensor,
    ) -> torch.Tensor: ...


class MLADCPManager:
    """Select and own layer-level collective implementations for MLA DCP."""

    _kv_gather: Callable[[torch.Tensor, torch.Tensor], object]
    dcp_q_replicate: bool = False
    v_head_dim: int | None = None
    v_up_proj_combine: Callable[..., torch.Tensor | None] | None = None

    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
        num_heads: int,
        query_head_dim: int,
        output_head_dim: int,
        query_dtype: torch.dtype,
        output_dtype: torch.dtype,
        padded_num_heads: int | None,
        is_lse_base_on_e: bool,
        use_pcp: bool,
        dcp_q_replicate: bool = False,
        v_head_dim: int | None = None,
    ) -> None:
        parallel_config = vllm_config.parallel_config
        self.group = get_dcp_group()
        self.device = torch.device(device)
        self.num_ubatches = max(parallel_config.num_ubatches, 1)
        self.max_num_tokens = get_dcp_workspace_max_num_tokens(vllm_config)
        self.use_a2a = parallel_config.dcp_comm_backend == "a2a"
        self.padded_num_heads = padded_num_heads
        self.max_num_seqs = vllm_config.scheduler_config.max_num_seqs
        self.num_heads = num_heads
        self.query_head_dim = query_head_dim
        self.output_head_dim = output_head_dim
        self.query_dtype = query_dtype
        self.output_dtype = output_dtype
        self.is_lse_base_on_e = is_lse_base_on_e
        self.use_pcp = use_pcp
        self.dcp_q_replicate = dcp_q_replicate
        self.v_head_dim = v_head_dim
        self.direct_a2a: DirectDCPA2AWorkspace | None = None
        self.b12x_dcp_a2a: B12xPcieDcpA2A | None = None
        self.v_first_int8_rs: PcieVFirstInt8RSWorkspace | None = None
        # Set when the combine can merge W_UV-projected outputs instead.
        self.v_up_proj_combine: Callable[..., torch.Tensor | None] | None = None
        self.policy = DCPCombinePolicy(
            group=self.group,
            total_heads=num_heads * self.group.world_size,
            head_dim_l=output_head_dim,
            v_head_dim=v_head_dim,
            query_head_dim=query_head_dim,
            output_dtype=output_dtype,
            query_dtype=query_dtype,
            use_a2a=self.use_a2a,
        )

        self.combine = self._init_combine(
            vllm_config,
            num_heads,
            output_head_dim,
            output_dtype,
            is_lse_base_on_e,
            use_pcp,
        )
        self.ensure_rocm_mailbox_workspaces()
        if (
            self.v_up_proj_combine is not None
            and not self.use_a2a
            and self.v_head_dim is not None
            and dcp_v_first_int8_rs_enabled()
        ):
            ws0 = get_pcie_v_first_int8_rs_workspace(
                self.group,
                self.device,
                max_tokens=self.max_num_tokens,
                heads_per_rank=num_heads,
                head_dim=self.v_head_dim,
                channel_id=0,
            )
            if ws0 is not None:
                for ubatch_id in range(1, self.num_ubatches):
                    get_pcie_v_first_int8_rs_workspace(
                        self.group,
                        self.device,
                        max_tokens=self.max_num_tokens,
                        heads_per_rank=num_heads,
                        head_dim=self.v_head_dim,
                        channel_id=ubatch_id,
                    )
                self.v_first_int8_rs = ws0
                self.policy.has_v_first_int8 = True
                self.policy.v_first_int8_max_tokens = ws0.max_tokens
        if vllm_config.kernel_config.enable_jit_warmup and not self.use_a2a:
            _CORRECT_ATTN_CP_OUT_KERNEL.register_warmup(
                vllm_config,
                output_dtype=output_dtype,
                num_heads=num_heads,
                head_dim=output_head_dim,
                is_base_e=is_lse_base_on_e,
            )
            if (
                self.v_up_proj_combine is not None
                and self.v_head_dim is not None
                and self.v_head_dim != output_head_dim
            ):
                _CORRECT_ATTN_CP_OUT_KERNEL.register_warmup(
                    vllm_config,
                    output_dtype=output_dtype,
                    num_heads=num_heads,
                    head_dim=self.v_head_dim,
                    is_base_e=is_lse_base_on_e,
                )
        if (
            vllm_config.kernel_config.enable_jit_warmup
            and self.use_a2a
            and (
                self.direct_a2a is None
                or self.max_num_tokens
                < vllm_config.scheduler_config.max_num_batched_tokens
            )
        ):
            # dcp_a2a_lse_reduce is the combine without a direct workspace,
            # and otherwise the fallback for batches larger than it.
            _dcp_a2a_pack_send.register_warmup(
                output_dtype=output_dtype,
                num_heads=num_heads * self.group.world_size,
                head_dim=output_head_dim,
                world_size=self.group.world_size,
                max_num_seqs=vllm_config.scheduler_config.max_num_seqs,
            )
            _dcp_a2a_unpack_combine.register_warmup(
                dtype=output_dtype,
                num_heads=num_heads * self.group.world_size,
                head_dim=output_head_dim,
                world_size=self.group.world_size,
                is_base_e=is_lse_base_on_e,
                return_lse=False,
            )
        if (
            vllm_config.kernel_config.enable_jit_warmup
            and self.direct_a2a is not None
            and self.direct_a2a.cutedsl_counters is not None
        ):
            from vllm.v1.attention.ops import dcp_direct_a2a_cutedsl

            dcp_direct_a2a_cutedsl.register_warmup(self.group.world_size, num_heads)
        # Largest batch the query gather serves without NCCL; 0 if never.
        self.direct_query_gather_max_tokens = 0
        self.query_gather = (
            None
            if use_pcp
            else self._init_query_gather(
                num_heads,
                query_head_dim,
                query_dtype,
            )
        )

    def ensure_rocm_mailbox_workspaces(self) -> None:
        """Pre-allocate ROCm gfx950 FlyDSL DCP mailbox workspaces before capture."""
        if (
            not self.use_a2a
            or self.use_pcp
            or self.direct_a2a is not None
            or self.output_dtype != torch.bfloat16
            or self.device.type != "cuda"
        ):
            return
        dims = [self.output_head_dim]
        if (
            self.v_up_proj_combine is not None
            and self.v_head_dim is not None
            and self.v_head_dim != self.output_head_dim
        ):
            dims.append(self.v_head_dim)
        for dim in dims:
            for ubatch_id in range(self.num_ubatches):
                get_rocm_dcp_mailbox_workspace(
                    self.group,
                    self.device,
                    heads_per_rank=self.num_heads,
                    head_dim=dim,
                    max_tokens=self.max_num_tokens,
                    channel_id=ubatch_id,
                )

    @property
    def dcp_all_gather_widths(self) -> tuple[tuple[int, torch.dtype], ...]:
        """Row widths gathered over the DCP group (query and `ag_rs` LSE)."""
        if self.group.world_size <= 1:
            return ()
        if self.use_a2a and getattr(self, "b12x_dcp_a2a", None) is not None:
            return ()
        widths: list[tuple[int, torch.dtype]] = []
        if (
            not self.dcp_q_replicate
            and self.query_gather is not None
            and self.direct_query_gather_max_tokens == 0
        ):
            widths.append((self.num_heads * self.query_head_dim, self.query_dtype))
        if not self.use_a2a:
            widths.append((self.num_heads * self.group.world_size, torch.float32))
        return tuple(widths)

    @property
    def dcp_reduce_scatter_widths(self) -> tuple[tuple[int, torch.dtype], ...]:
        """Row widths reduce-scattered over the DCP group (`ag_rs` head outputs)."""
        if self.group.world_size <= 1 or self.use_a2a or self.use_pcp:
            return ()
        widths: list[tuple[int, torch.dtype]] = [
            (self.num_heads * self.output_head_dim, self.output_dtype)
        ]
        if (
            self.v_up_proj_combine is not None
            and self.v_head_dim is not None
            and self.v_head_dim != self.output_head_dim
        ):
            widths.append((self.num_heads * self.v_head_dim, self.output_dtype))
        return tuple(widths)

    def query_token_wire_bytes(self, num_tokens: int) -> int:
        """Wire bytes moved per query token by the non-gather DCP path
        (query all-gather + output combine + FP32 LSE)."""
        total_heads = self.num_heads * self.group.world_size
        q_bytes = (
            0
            if self.dcp_q_replicate
            else self.query_head_dim * self.query_dtype.itemsize
        )
        out_dim = self.output_head_dim
        out_elem_bytes = self.output_dtype.itemsize
        out_scale_bytes = 0
        if self.v_up_proj_combine is not None and self.v_head_dim is not None:
            if self.use_a2a:
                if self.policy.select_a2a_v_up_proj(num_tokens) == "v_first":
                    out_dim = self.v_head_dim
            else:
                allow_b12x = not dbo_enabled("all-reduce-overlap")
                strategy = self.policy.select_ag_rs_v_up_proj(
                    num_tokens, allow_b12x=allow_b12x
                )
                # Only discount to INT8 v_first when the fused workspace
                # actually covers `num_tokens`; larger batches fall back to
                # non-fused BF16 v_first + dcp_size* W_UV BMM, whose total
                # cost matches full latent combine rather than raw V bytes.
                if (
                    strategy == "ag_rs_v_first_int8"
                    and self.v_first_int8_rs is not None
                    and 0 < num_tokens <= self.v_first_int8_rs.max_tokens
                ):
                    out_dim = self.v_head_dim
                    out_elem_bytes = 1
                    # One FP32 per-row scale accompanies each INT8 head row.
                    out_scale_bytes = 4
        if out_elem_bytes > 1 and not self.use_a2a:
            dev_comm = getattr(self.group, "device_communicator", None)
            dma_ring = getattr(dev_comm, "pcie_dma_ring", None)
            min_bytes = getattr(dma_ring, "sharded_min_bytes", 0)
            rs_codec = getattr(dma_ring, "rs_codec", "")
            if (
                dma_ring is not None
                and not getattr(dma_ring, "disabled", True)
                and bool(rs_codec)
                and min_bytes > 0
                and num_tokens * total_heads * out_dim * out_elem_bytes >= min_bytes
            ):
                out_elem_bytes = 1
                out_scale_bytes = max(out_dim // 128, 1) * 4
        lse_bytes = 4
        return total_heads * (
            q_bytes + out_dim * out_elem_bytes + out_scale_bytes + lse_bytes
        )

    def _init_combine(
        self,
        vllm_config: VllmConfig,
        num_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        is_lse_base_on_e: bool,
        use_pcp: bool,
    ) -> DCPCombine:
        direct_workspace = None
        if self.use_a2a:
            direct_workspace = get_direct_dcp_a2a_workspace(
                self.group,
                self.device,
                self.max_num_tokens,
                num_heads,
                head_dim,
                dtype,
                self.num_ubatches,
            )
        self.direct_a2a = direct_workspace
        if direct_workspace is not None:
            logger.info_once("Using direct symmetric-memory DCP A2A for MLA.")
            return functools.partial(
                self._direct_workspace_combine,
                direct_workspace,
                is_lse_base_on_e=is_lse_base_on_e,
            )

        combine_fn = (
            dcp_a2a_lse_reduce
            if self.use_a2a
            else cp_lse_ag_out_ar
            if use_pcp
            else cp_lse_ag_out_rs
        )
        fallback = functools.partial(
            combine_fn,
            cp_group=self.group,
            is_lse_base_on_e=is_lse_base_on_e,
        )
        combine: DCPCombine = fallback
        if not use_pcp:
            self.b12x_dcp_a2a = get_b12x_pcie_dcp_a2a(
                self.group,
                self.device,
                total_heads=num_heads * self.group.world_size,
                head_dim=head_dim,
                query_head_dim=self.query_head_dim,
                dtype=dtype,
                query_dtype=self.query_dtype,
                max_num_tokens=self.max_num_tokens,
                is_lse_base_on_e=is_lse_base_on_e,
            )
            if self.b12x_dcp_a2a is not None:
                logger.info_once("Using b12x PCIe DCP A2A for MLA.")
                self.policy.has_b12x = True
                self.policy.b12x_max_batch_size = self.b12x_dcp_a2a.max_batch_size
                combine = functools.partial(
                    self._b12x_pcie_combine,
                    self.b12x_dcp_a2a,
                    fallback,
                    is_lse_base_on_e=is_lse_base_on_e,
                )

        # PCP regroups the merged heads before the up-projection.
        if self.use_a2a and not use_pcp and self.b12x_dcp_a2a is None:
            self.v_up_proj_combine = functools.partial(
                dcp_a2a_v_up_proj_lse_reduce,
                cp_group=self.group,
                is_lse_base_on_e=is_lse_base_on_e,
                policy=self.policy,
            )
        else:
            kv_transfer_config = getattr(vllm_config, "kv_transfer_config", None)
            is_pure_kv_producer = bool(
                kv_transfer_config is not None
                and kv_transfer_config.is_kv_producer
                and not getattr(kv_transfer_config, "is_kv_consumer", False)
            )
            if (
                not self.use_a2a
                and not use_pcp
                and self.direct_a2a is None
                and not is_pure_kv_producer
                and self.v_head_dim is not None
                and 0 < self.v_head_dim < head_dim
                and (self.v_head_dim & (self.v_head_dim - 1)) == 0
            ):
                self.v_up_proj_combine = functools.partial(
                    cp_lse_ag_out_rs_v_up_proj,
                    cp_group=self.group,
                    is_lse_base_on_e=is_lse_base_on_e,
                    combine_fn=fallback,
                    b12x_a2a=self.b12x_dcp_a2a,
                    policy=self.policy,
                )
        return combine

    def _b12x_pcie_combine(
        self,
        b12x_a2a: B12xPcieDcpA2A,
        fallback: DCPCombine,
        partial_output: torch.Tensor,
        partial_lse: torch.Tensor,
        *,
        is_lse_base_on_e: bool,
        seq_lens: torch.Tensor | None = None,
        query_start_loc: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if (
            not dbo_enabled("all-reduce-overlap")
            and b12x_a2a.should_combine(partial_output, partial_lse)
            and self.policy.should_use_b12x_combine(partial_output.shape[0])
        ):
            return _run_b12x_combine(
                b12x_a2a,
                partial_output,
                partial_lse,
                is_lse_base_on_e=is_lse_base_on_e,
                seq_lens=seq_lens,
                query_start_loc=query_start_loc,
            )
        return fallback(
            partial_output,
            partial_lse,
            seq_lens=seq_lens,
            query_start_loc=query_start_loc,
        )

    def _direct_workspace_combine(
        self,
        direct_workspace: DirectDCPA2AWorkspace,
        partial_output: torch.Tensor,
        partial_lse: torch.Tensor,
        is_lse_base_on_e: bool,
        seq_lens: torch.Tensor | None = None,
        query_start_loc: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Forced MQA path pass all batch tokens (including prefill) into combine,
        # which may exceed the direct symmetric-memory workspace. Fall back to
        # the nccl a2a combine for those cases.
        if partial_output.shape[0] <= direct_workspace.max_num_tokens:
            return direct_workspace.lse_reduce(
                partial_output,
                partial_lse,
                is_lse_base_on_e,
                seq_lens,
                query_start_loc,
            )
        return dcp_a2a_lse_reduce(
            partial_output,
            partial_lse,
            cp_group=self.group,
            is_lse_base_on_e=is_lse_base_on_e,
            seq_lens=seq_lens,
            query_start_loc=query_start_loc,
        )

    def _init_query_gather(
        self,
        num_heads: int,
        head_dim: int,
        dtype: torch.dtype,
    ) -> Callable[[torch.Tensor], torch.Tensor]:
        direct_workspace = get_direct_dcp_q_gather_workspace(
            self.group,
            self.device,
            self.max_num_tokens,
            num_heads,
            head_dim,
            dtype,
            self.num_ubatches,
            self.padded_num_heads,
        )
        if direct_workspace is not None:
            logger.info_once("Using direct symmetric-memory DCP query gather for MLA.")
            self.direct_query_gather_max_tokens = direct_workspace.max_num_tokens
            return functools.partial(
                self._direct_workspace_query_gather,
                direct_workspace,
            )
        if self.b12x_dcp_a2a is not None:
            return functools.partial(
                self._b12x_pcie_query_gather,
                self.b12x_dcp_a2a,
            )
        return self._gather_query

    def _b12x_pcie_query_gather(
        self,
        b12x_a2a: B12xPcieDcpA2A,
        query: torch.Tensor,
    ) -> torch.Tensor:
        if (
            not dbo_enabled("all-reduce-overlap")
            and b12x_a2a.should_gather_query(query)
            and self.policy.should_use_b12x_query_gather(query.shape[0], query.dtype)
        ):
            query = b12x_a2a.all_gather_heads(query)
            if self.padded_num_heads is not None:
                query = reserve_query_head_storage(query, self.padded_num_heads)
            return query
        return self._gather_query(query)

    def _can_use_rocm_coalesced_query_gather(self, query: torch.Tensor) -> bool:
        if (
            not current_platform.is_rocm()
            or not query.is_cuda
            or query.ndim != 3
            or query.shape[0] == 0
            or not query.is_contiguous()
            or torch.cuda.is_current_stream_capturing()
            or not hasattr(self.group, "all_gather_into")
        ):
            return False
        # Keep small tensors on AITER IPC custom all-gather (which gathers
        # directly into head-major layout without a separate transpose pass).
        dev_comm = getattr(self.group, "device_communicator", None)
        aiter_comm = getattr(dev_comm, "aiter_ar_comm", None)
        return not (
            getattr(dev_comm, "use_aiter_tp_all_gather", False)
            and aiter_comm is not None
            and aiter_comm.should_custom_ag(query)
        )

    def _gather_query(self, query: torch.Tensor) -> torch.Tensor:
        if self._can_use_rocm_coalesced_query_gather(query):
            T, H, D = query.shape
            W = self.group.world_size
            raw = torch.empty((W, T, H, D), dtype=query.dtype, device=query.device)
            self.group.all_gather_into(raw.view(W * T, H, D), query)
            query = _transpose_dcp_gathered_query(raw)
        else:
            query = self.group.all_gather(query, dim=1)
        if self.padded_num_heads is not None:
            query = reserve_query_head_storage(query, self.padded_num_heads)
        return query

    def _direct_workspace_query_gather(
        self,
        direct_workspace: DirectDCPQGatherWorkspace,
        query: torch.Tensor,
    ) -> torch.Tensor:
        # Forced MQA path can be taken for long sparse MLA prefills, whose batch size
        # may exceed the direct symmetric-memory workspace. Fall back to allgather
        # for those cases.
        if query.shape[0] <= direct_workspace.max_num_tokens:
            return direct_workspace.gather(query)
        return self._gather_query(query)

    def init_kv_gather(
        self,
        workspace: torch.Tensor,
        max_gathered_tokens: int,
    ) -> None:
        world_size = self.group.world_size
        assert max_gathered_tokens > 0
        assert max_gathered_tokens % world_size == 0
        assert workspace.ndim == 2
        assert workspace.is_contiguous()
        assert workspace.shape[0] == (
            max_gathered_tokens + max_gathered_tokens // world_size
        )
        assert workspace.shape[1] > 0

        direct_workspace = get_direct_dcp_kv_gather_workspace(
            self.group,
            workspace.device,
            max_gathered_tokens,
            workspace.shape[1],
            workspace.dtype,
            self.num_ubatches,
        )
        if direct_workspace is not None:
            logger.info_once(
                "Using direct symmetric-memory DCP chunked-context KV gather for MLA."
            )
            self._kv_gather = direct_workspace.gather
        else:
            self._kv_gather = functools.partial(
                torch.distributed.all_gather_single,
                group=self.group.device_group,
            )

    def kv_gather(
        self,
        gathered_kv: torch.Tensor,
        local_kv: torch.Tensor,
    ) -> object:
        return self._kv_gather(gathered_kv, local_kv)


@triton.jit(do_not_specialize=["T", "M"])
def _transpose_dcp_gathered_query_kernel(
    src_ptr,
    dst_ptr,
    T,
    M,
    W: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    """Coalesced `[W, T, M] -> [T, W, M]` copy for large DCP query all-gather.

    Replaces PyTorch's generic non-contiguous `movedim(0, 1).reshape(...)`
    elementwise copy on ROCm when the query exceeds AITER's IPC buffer.
    """
    t = tl.program_id(0).to(tl.int64)
    w = tl.program_id(1).to(tl.int64)
    m_tile = tl.program_id(2)
    offs = m_tile * BLOCK_M + tl.arange(0, BLOCK_M)
    mask = offs < M
    t_stride = tl.cast(T, tl.int64)
    m_stride = tl.cast(M, tl.int64)
    src_off = (w * t_stride + t) * m_stride + offs
    dst_off = (t * W + w) * m_stride + offs
    val = tl.load(src_ptr + src_off, mask=mask)
    tl.store(dst_ptr + dst_off, val, mask=mask)


def _transpose_dcp_gathered_query(raw: torch.Tensor) -> torch.Tensor:
    """Transpose contiguous `[W, T, H, D]` into contiguous `[T, W * H, D]`."""
    W, T, H, D = raw.shape
    out = torch.empty((T, W, H, D), dtype=raw.dtype, device=raw.device)
    if T == 0 or H == 0 or D == 0:
        return out.view(T, W * H, D)
    M = H * D
    block_m = 1024
    _transpose_dcp_gathered_query_kernel[(T, W, triton.cdiv(M, block_m))](
        raw, out, T, M, W=W, BLOCK_M=block_m, num_warps=8
    )
    return out.view(T, W * H, D)


_CORRECT_ATTN_CP_OUT_KERNEL = CorrectAttnCPOutKernel()
