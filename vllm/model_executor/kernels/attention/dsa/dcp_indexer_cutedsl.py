# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass
from typing import Any

import cutlass
import cutlass.cute as cute
import torch
from cuda.bindings.driver import CUstream
from cutlass import Float32, Int32, Uint32, Uint64
from quack.compile_utils import make_fake_tensor

from vllm.cute_utils import recast_val
from vllm.model_executor.warmup.jit_warmup import kernel_launcher
from vllm.model_executor.warmup.jit_warmup_cutedsl_helper import (
    CuTeDSLLaunchSpec,
    VllmCuTeDSLJitKernel,
)
from vllm.model_executor.warmup.jit_warmup_triton_helper import (
    LaunchSpec,
    TritonWarmupTensor,
    VllmTritonJitKernel,
)
from vllm.triton_utils import tl, triton


def _dcp_merge_topk_and_interleave(vllm_config: Any) -> tuple[int, int]:
    """(topk, cp_interleave) the DCP merge runs with.

    Kpool indexers (GLM-5.x) merge pool ids: topk and the interleave are both
    in units of `index_kpool` tokens.
    """
    hf_text_config = vllm_config.model_config.hf_text_config
    topk = hf_text_config.index_topk
    cp_interleave = vllm_config.parallel_config.cp_kv_cache_interleave_size
    kpool = getattr(hf_text_config, "index_kpool", None) or 1
    if kpool > 1:
        topk //= kpool
        cp_interleave //= kpool
    return topk, cp_interleave


def dcp_topk_score_bits(logits_dtype: torch.dtype) -> int:
    """High score bits that rank: BF16 logits, upcast to FP32 for the top-k,
    have a zero low half. Derived from the configured logits dtype, so every
    DCP rank (even one with no logits this step) and the warm-up agree."""
    return 16 if logits_dtype == torch.bfloat16 else 32


def dcp_topk_id_bits(num_positions: int) -> int:
    """Bits that hold every candidate id (a position below num_positions)."""
    return max(1, min(32, (num_positions - 1).bit_length()))


# Compact word layouts the kernels decode; `dcp_topk_compact_wire_spec` only
# issues the lossless ones (a whole 16-bit BF16 score key).
_COMPACT_MAX_LOCAL_ID_BITS = 18
_COMPACT_MIN_SCORE_BITS = 32 - _COMPACT_MAX_LOCAL_ID_BITS


def stable_topk_from_gathered_candidates_cutedsl(
    gathered: torch.Tensor,
    topk: int,
    out: torch.Tensor | None = None,
    score_bits: int = 32,
    id_bits: int = 32,
    local_id_bits: int = 0,
    cp_interleave: int = 1,
    prev_rank_bits: int = 0,
    full_world_size: int = 0,
    return_packed: bool = False,
) -> torch.Tensor:
    """Select each row's global top-`topk` from all ranks' candidates.

    `gathered` is rank-major `[world_size, rows, topk, 2]` fp32 pairs (legacy
    8-byte wire) or `[world_size, rows, topk]` int32 words when
    `local_id_bits > 0` (compact 4-byte wire, where high `score_bits` bits hold
    the ordered score key and low `local_id_bits` bits hold each rank's local KV
    id, reconstructed to global id via `(src_rank, local_id, cp_interleave)`).
    It is read in place without a dim-1 reorder copy. The key ranks only the
    high `score_bits` of each score and the low `id_bits` of each id.
    """
    if local_id_bits > 0:
        assert gathered.dim() == 3 and gathered.shape[2] == topk, (
            f"Expected [world_size, rows, {topk}] compact candidates, "
            f"got {tuple(gathered.shape)}"
        )
        assert gathered.dtype == torch.int32, (
            f"Expected torch.int32 compact candidates, got {gathered.dtype}"
        )
        assert gathered.stride(-1) == 1, (
            f"Compact candidates must be contiguous in last dim, "
            f"got strides {gathered.stride()}"
        )
        stored_rank_bits = prev_rank_bits + (1 if return_packed else 0)
        assert (
            _COMPACT_MIN_SCORE_BITS <= score_bits <= 31
            and 1 <= local_id_bits <= _COMPACT_MAX_LOCAL_ID_BITS
            and prev_rank_bits >= 0
            and score_bits + local_id_bits + stored_rank_bits <= 32
        ), (
            f"Invalid compact wire layout: {score_bits=}, {local_id_bits=}, "
            f"{prev_rank_bits=}, {return_packed=}"
        )
        assert cp_interleave > 0, f"Expected cp_interleave > 0, got {cp_interleave}"
    else:
        assert gathered.dim() == 4 and gathered.shape[2:] == (topk, 2), (
            f"Expected [world_size, rows, {topk}, 2] candidates, "
            f"got {tuple(gathered.shape)}"
        )
        assert gathered.stride(-1) == 1 and gathered.stride(-2) == 2, (
            f"Candidate pairs must be contiguous, got strides {gathered.stride()}"
        )
    if out is None:
        if return_packed and local_id_bits == 0:
            out = torch.empty(
                (gathered.shape[1], topk, 2),
                dtype=torch.float32,
                device=gathered.device,
            )
        else:
            out = torch.empty(
                (gathered.shape[1], topk),
                dtype=torch.int32,
                device=gathered.device,
            )
    if gathered.shape[1] == 0:
        return out
    _STABLE_TOPK_FROM_GATHERED_CANDIDATES_KERNEL(
        gathered,
        out,
        topk=topk,
        score_bits=score_bits,
        id_bits=id_bits,
        local_id_bits=local_id_bits,
        cp_interleave=cp_interleave,
        prev_rank_bits=prev_rank_bits,
        full_world_size=full_world_size,
        return_packed=return_packed,
    )
    return out


def stable_topk_from_pair_candidates_cutedsl(
    src0: torch.Tensor,
    src1: torch.Tensor,
    topk: int,
    out: torch.Tensor | None = None,
    score_bits: int = 32,
    id_bits: int = 32,
    local_id_bits: int = 0,
    cp_interleave: int = 1,
    prev_rank_bits: int = 0,
    full_world_size: int = 0,
    return_packed: bool = False,
) -> torch.Tensor:
    """Zero-copy 2-way exact stable top-k merge for recursive halving.

    Reads `src0` (`src_idx = 0`) and `src1` (`src_idx = 1`) directly without
    stacking them into a contiguous `[2, rows, ...]` buffer. When
    `return_packed=True`, emits packed candidates for the next halving stage;
    when `return_packed=False`, emits final global `int32` token ids.
    """
    if local_id_bits > 0:
        assert (
            src0.dim() == 2
            and src1.dim() == 2
            and src0.shape == src1.shape
            and src0.shape[1] == topk
        ), (
            f"Expected matching [rows, {topk}] compact pair inputs, "
            f"got {tuple(src0.shape)} and {tuple(src1.shape)}"
        )
        assert src0.dtype == torch.int32 and src1.dtype == torch.int32, (
            f"Expected torch.int32 compact pair inputs, "
            f"got {src0.dtype} and {src1.dtype}"
        )
        assert src0.stride(-1) == 1 and src1.stride(-1) == 1, (
            "Compact pair inputs must be contiguous in last dim"
        )
        stored_rank_bits = prev_rank_bits + (1 if return_packed else 0)
        assert (
            _COMPACT_MIN_SCORE_BITS <= score_bits <= 31
            and 1 <= local_id_bits <= _COMPACT_MAX_LOCAL_ID_BITS
            and prev_rank_bits >= 0
            and score_bits + local_id_bits + stored_rank_bits <= 32
        ), (
            f"Invalid compact wire layout: {score_bits=}, {local_id_bits=}, "
            f"{prev_rank_bits=}, {return_packed=}"
        )
        assert cp_interleave > 0, f"Expected cp_interleave > 0, got {cp_interleave}"
    else:
        assert (
            src0.dim() == 3
            and src1.dim() == 3
            and src0.shape == src1.shape
            and src0.shape[1:] == (topk, 2)
        ), (
            f"Expected matching [rows, {topk}, 2] pair inputs, "
            f"got {tuple(src0.shape)} and {tuple(src1.shape)}"
        )
        assert src0.dtype == torch.float32 and src1.dtype == torch.float32, (
            f"Expected torch.float32 pair inputs, got {src0.dtype} and {src1.dtype}"
        )
        assert (
            src0.stride(-1) == 1
            and src0.stride(-2) == 2
            and src1.stride(-1) == 1
            and src1.stride(-2) == 2
        ), "Pair candidate tuples must be contiguous"
    rows = src0.shape[0]
    if out is None:
        if return_packed and local_id_bits == 0:
            out = torch.empty((rows, topk, 2), dtype=torch.float32, device=src0.device)
        else:
            out = torch.empty((rows, topk), dtype=torch.int32, device=src0.device)
    if rows == 0:
        return out
    _STABLE_TOPK_FROM_PAIR_CANDIDATES_KERNEL(
        src0,
        src1,
        out,
        topk=topk,
        score_bits=score_bits,
        id_bits=id_bits,
        local_id_bits=local_id_bits,
        cp_interleave=cp_interleave,
        prev_rank_bits=prev_rank_bits,
        full_world_size=full_world_size,
        return_packed=return_packed,
    )
    return out


def pack_dcp_topk_candidates_compact_cutedsl(
    logits: torch.Tensor,
    topk_indices: torch.Tensor,
    packed: torch.Tensor,
    wire_score_bits: int,
    local_id_bits: int,
    row_starts: torch.Tensor | None = None,
    owner_shard_rows: int = 0,
    bit_rev_bits: int = 0,
) -> None:
    """Pack each rank's local top-k candidates into 4-byte `int32` words.

    High `wire_score_bits` bits store the order-preserving unsigned score key
    (clamped to >=1 for valid candidates; 0 marks invalid `-1` candidates) and
    low `local_id_bits` bits store the rank-local KV position. When
    `bit_rev_bits > 0`, rows are scattered directly into bit-reversed owner
    shards of size `owner_shard_rows` (padding rows above `topk_indices.shape[0]`
    are zeroed in place).
    """
    if bit_rev_bits > 0:
        expected_rows = (1 << bit_rev_bits) * owner_shard_rows
        assert (
            owner_shard_rows > 0
            and packed.dim() == 2
            and packed.shape == (expected_rows, topk_indices.shape[1])
            and expected_rows >= topk_indices.shape[0]
        ), (
            f"Expected compact packed shape ({expected_rows}, {topk_indices.shape[1]}) "
            f"for bit_rev_bits={bit_rev_bits}, owner_shard_rows={owner_shard_rows}, "
            f"got {tuple(packed.shape)}"
        )
    else:
        assert packed.dim() == 2 and packed.shape == topk_indices.shape, (
            f"Expected compact packed shape {tuple(topk_indices.shape)}, "
            f"got {tuple(packed.shape)}"
        )
    assert packed.dtype == torch.int32, (
        f"Expected torch.int32 compact packed tensor, got {packed.dtype}"
    )
    assert (
        _COMPACT_MIN_SCORE_BITS <= wire_score_bits <= 31
        and 1 <= local_id_bits <= _COMPACT_MAX_LOCAL_ID_BITS
        and wire_score_bits + local_id_bits <= 32
    ), f"Invalid compact wire layout: {wire_score_bits=}, {local_id_bits=}"
    if topk_indices.shape[0] == 0:
        if bit_rev_bits > 0:
            packed.zero_()
        return
    topk = topk_indices.shape[1]
    row_starts_arg = row_starts if row_starts is not None else topk_indices
    _PACK_DCP_TOPK_CANDIDATES_COMPACT_KERNEL(
        logits,
        topk_indices,
        packed,
        row_starts_arg,
        logits_stride0=logits.stride(0),
        logits_stride1=logits.stride(1),
        topk_stride0=topk_indices.stride(0),
        topk_stride1=topk_indices.stride(1),
        packed_stride0=packed.stride(0),
        packed_stride1=packed.stride(1),
        num_cols=logits.shape[1],
        num_rows=topk_indices.shape[0],
        owner_shard_rows=owner_shard_rows,
        wire_score_bits=wire_score_bits,
        local_id_bits=local_id_bits,
        has_row_starts=row_starts is not None,
        topk=topk,
        block_size=512,
        bit_rev_bits=bit_rev_bits,
    )


def pack_dcp_topk_candidates_cutedsl(
    logits: torch.Tensor,
    topk_indices: torch.Tensor,
    packed: torch.Tensor,
    dcp_rank: int,
    dcp_world_size: int,
    cp_interleave: int,
    row_starts: torch.Tensor | None,
    owner_shard_rows: int = 0,
    bit_rev_bits: int = 0,
) -> None:
    if bit_rev_bits > 0:
        expected_rows = (1 << bit_rev_bits) * owner_shard_rows
        assert (
            owner_shard_rows > 0
            and packed.dim() == 3
            and packed.shape == (expected_rows, topk_indices.shape[1], 2)
            and expected_rows >= topk_indices.shape[0]
        ), (
            f"Expected packed shape ({expected_rows}, {topk_indices.shape[1]}, 2) "
            f"for bit_rev_bits={bit_rev_bits}, owner_shard_rows={owner_shard_rows}, "
            f"got {tuple(packed.shape)}"
        )
    if topk_indices.shape[0] == 0:
        if bit_rev_bits > 0:
            packed[:, :, 0].fill_(float("-inf"))
            packed[:, :, 1].fill_(-1.0)
        return
    topk = topk_indices.shape[1]
    row_starts_arg = row_starts if row_starts is not None else topk_indices
    _PACK_DCP_TOPK_CANDIDATES_KERNEL(
        logits,
        topk_indices,
        packed,
        row_starts_arg,
        logits_stride0=logits.stride(0),
        logits_stride1=logits.stride(1),
        topk_stride0=topk_indices.stride(0),
        topk_stride1=topk_indices.stride(1),
        packed_stride0=packed.stride(0),
        packed_stride1=packed.stride(1),
        packed_stride2=packed.stride(2),
        num_cols=logits.shape[1],
        num_rows=topk_indices.shape[0],
        owner_shard_rows=owner_shard_rows,
        dcp_rank=dcp_rank,
        dcp_world_size=dcp_world_size,
        cp_interleave=cp_interleave,
        has_row_starts=row_starts is not None,
        topk=topk,
        block_size=512,
        bit_rev_bits=bit_rev_bits,
    )


class PackDCPTopkCandidatesKernel(
    VllmTritonJitKernel["PackDCPTopkCandidatesKernel.CompileKey"]
):
    @dataclass(frozen=True, slots=True)
    class CompileKey:
        dcp_rank: int
        dcp_world_size: int
        cp_interleave: int
        has_row_starts: bool
        topk: int
        block_size: int
        bit_rev_bits: int = 0

    # These scalars only describe runtime layouts and bounds; the constexpr
    # fields below own the launch geometry and algorithmic specialization.
    @staticmethod
    @triton.jit(
        do_not_specialize=[
            "logits_stride0",
            "logits_stride1",
            "topk_stride0",
            "topk_stride1",
            "packed_stride0",
            "packed_stride1",
            "packed_stride2",
            "num_cols",
            "num_rows",
            "owner_shard_rows",
        ]
    )
    def kernel(
        logits,
        topk_indices,
        packed,
        row_starts,
        logits_stride0,
        logits_stride1,
        topk_stride0,
        topk_stride1,
        packed_stride0,
        packed_stride1,
        packed_stride2,
        num_cols,
        num_rows,
        owner_shard_rows,
        DCP_RANK: tl.constexpr,
        DCP_WORLD_SIZE: tl.constexpr,
        CP_INTERLEAVE: tl.constexpr,
        HAS_ROW_STARTS: tl.constexpr,
        TOPK: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        BIT_REV_BITS: tl.constexpr,
    ):
        row = tl.program_id(0)
        tile = tl.program_id(1)
        cols = tile * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = cols < TOPK
        in_bounds = row < num_rows
        safe_row = tl.minimum(row, tl.maximum(num_rows - 1, 0))

        local_idx = tl.load(
            topk_indices + safe_row * topk_stride0 + cols * topk_stride1,
            mask=mask & in_bounds,
            other=-1,
        )
        valid = local_idx >= 0
        safe_local_idx = tl.maximum(local_idx, 0)

        row_start = 0
        if HAS_ROW_STARTS:
            row_start = tl.load(row_starts + safe_row)

        score_col = safe_local_idx + row_start
        score_col = tl.minimum(score_col, tl.maximum(num_cols - 1, 0))
        score = tl.load(
            logits + safe_row * logits_stride0 + score_col * logits_stride1,
            mask=mask & valid,
            other=-float("inf"),
        )

        global_id = (
            (safe_local_idx // CP_INTERLEAVE) * (DCP_WORLD_SIZE * CP_INTERLEAVE)
            + DCP_RANK * CP_INTERLEAVE
            + safe_local_idx % CP_INTERLEAVE
        )
        global_id = tl.where(valid, global_id, -1)

        dst_row = row
        if BIT_REV_BITS > 0:
            owner = row // owner_shard_rows
            off = row - owner * owner_shard_rows
            rev_owner = 0
            for b in tl.static_range(BIT_REV_BITS):
                rev_owner = (rev_owner << 1) | ((owner >> b) & 1)
            dst_row = rev_owner * owner_shard_rows + off

        packed_base = packed + dst_row * packed_stride0 + cols * packed_stride1
        tl.store(packed_base, score, mask=mask)
        tl.store(packed_base + packed_stride2, global_id.to(tl.float32), mask=mask)

    def dispatch(
        self,
        *,
        has_row_starts: bool,
        **compile_key_fields: int,
    ) -> CompileKey:
        return self.CompileKey(
            **compile_key_fields,
            has_row_starts=has_row_starts,
        )

    def get_warmup_keys(self, vllm_config: Any) -> list[CompileKey]:
        dcp_world_size = vllm_config.parallel_config.decode_context_parallel_size
        if dcp_world_size <= 1:
            return []
        topk, cp_interleave = _dcp_merge_topk_and_interleave(vllm_config)
        if topk <= 0:
            return []

        try:
            from vllm.distributed.parallel_state import get_dcp_group

            dcp_rank = get_dcp_group().rank_in_group
        except Exception:
            dcp_rank = 0

        bit_rev_choices: tuple[int, ...] = (0,)
        if dcp_world_size >= 4 and (dcp_world_size & (dcp_world_size - 1)) == 0:
            bit_rev_choices = (0, dcp_world_size.bit_length() - 1)

        return self._trace_dispatch(self.dispatch)(
            dcp_rank=dcp_rank,
            dcp_world_size=dcp_world_size,
            cp_interleave=cp_interleave,
            has_row_starts=(False, True),
            topk=topk,
            block_size=512,
            bit_rev_bits=bit_rev_choices,
        )

    def warmup_inputs(self, compile_key: CompileKey) -> dict[str, Any]:
        fp32_ptr = TritonWarmupTensor(torch.float32)
        int32_ptr = TritonWarmupTensor(torch.int32)
        packed_rows = max(1, 1 << compile_key.bit_rev_bits)
        return dict(
            logits=fp32_ptr,
            topk_indices=TritonWarmupTensor(torch.int32, shape=(1, compile_key.topk)),
            packed=TritonWarmupTensor(
                torch.float32, shape=(packed_rows, compile_key.topk, 2)
            ),
            row_starts_arg=int32_ptr,
            logits_stride0=1,
            logits_stride1=1,
            topk_stride0=1,
            topk_stride1=1,
            packed_stride0=1,
            packed_stride1=1,
            packed_stride2=1,
            num_cols=1,
            num_rows=1,
            owner_shard_rows=1,
            dcp_rank=compile_key.dcp_rank,
            dcp_world_size=compile_key.dcp_world_size,
            cp_interleave=compile_key.cp_interleave,
            has_row_starts=compile_key.has_row_starts,
            topk=compile_key.topk,
            block_size=compile_key.block_size,
            bit_rev_bits=compile_key.bit_rev_bits,
        )

    @kernel_launcher
    def __call__(
        self,
        logits: torch.Tensor,
        topk_indices: torch.Tensor,
        packed: torch.Tensor,
        row_starts_arg: torch.Tensor,
        *,
        logits_stride0: int,
        logits_stride1: int,
        topk_stride0: int,
        topk_stride1: int,
        packed_stride0: int,
        packed_stride1: int,
        packed_stride2: int,
        num_cols: int,
        num_rows: int,
        owner_shard_rows: int,
        dcp_rank: int,
        dcp_world_size: int,
        cp_interleave: int,
        has_row_starts: bool,
        topk: int,
        block_size: int,
        bit_rev_bits: int = 0,
    ) -> LaunchSpec:
        grid_rows = packed.shape[0] if bit_rev_bits > 0 else topk_indices.shape[0]
        grid = (grid_rows, triton.cdiv(topk, block_size))
        return grid, dict(
            row_starts=row_starts_arg,
            DCP_RANK=dcp_rank,
            DCP_WORLD_SIZE=dcp_world_size,
            CP_INTERLEAVE=cp_interleave,
            HAS_ROW_STARTS=has_row_starts,
            TOPK=topk,
            BLOCK_SIZE=block_size,
            BIT_REV_BITS=bit_rev_bits,
            num_warps=8,
        )


class PackDCPTopkCandidatesCompactKernel(
    VllmTritonJitKernel["PackDCPTopkCandidatesCompactKernel.CompileKey"]
):
    @dataclass(frozen=True, slots=True)
    class CompileKey:
        wire_score_bits: int
        local_id_bits: int
        has_row_starts: bool
        topk: int
        block_size: int
        bit_rev_bits: int = 0

    @staticmethod
    @triton.jit(
        do_not_specialize=[
            "logits_stride0",
            "logits_stride1",
            "topk_stride0",
            "topk_stride1",
            "packed_stride0",
            "packed_stride1",
            "num_cols",
            "num_rows",
            "owner_shard_rows",
        ]
    )
    def kernel(
        logits,
        topk_indices,
        packed,
        row_starts,
        logits_stride0,
        logits_stride1,
        topk_stride0,
        topk_stride1,
        packed_stride0,
        packed_stride1,
        num_cols,
        num_rows,
        owner_shard_rows,
        WIRE_SCORE_BITS: tl.constexpr,
        LOCAL_ID_BITS: tl.constexpr,
        HAS_ROW_STARTS: tl.constexpr,
        TOPK: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        BIT_REV_BITS: tl.constexpr,
    ):
        row = tl.program_id(0)
        tile = tl.program_id(1)
        cols = tile * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = cols < TOPK
        in_bounds = row < num_rows
        safe_row = tl.minimum(row, tl.maximum(num_rows - 1, 0))

        local_idx = tl.load(
            topk_indices + safe_row * topk_stride0 + cols * topk_stride1,
            mask=mask & in_bounds,
            other=-1,
        )
        valid = local_idx >= 0
        safe_local_idx = tl.maximum(local_idx, 0)

        row_start = 0
        if HAS_ROW_STARTS:
            row_start = tl.load(row_starts + safe_row)

        score_col = safe_local_idx + row_start
        score_col = tl.minimum(score_col, tl.maximum(num_cols - 1, 0))
        score = tl.load(
            logits + safe_row * logits_stride0 + score_col * logits_stride1,
            mask=mask & valid,
            other=-float("inf"),
        )

        # Convert FP32 score bits to an unsigned order-preserving uint32:
        # invert all bits for negative floats, flip bit 31 for non-negative.
        bits_i32 = score.to(tl.int32, bitcast=True)
        bits_u32 = bits_i32.to(tl.uint32, bitcast=True)
        one_u32 = tl.cast(1, tl.uint32)
        zero_u32 = tl.cast(0, tl.uint32)
        sign_bit = one_u32 << 31
        all_ones = zero_u32 - one_u32
        sign_mask = tl.where(bits_i32 < 0, all_ones, sign_bit)
        ordered = bits_u32 ^ sign_mask

        shift_u32 = tl.cast(32 - WIRE_SCORE_BITS, tl.uint32)
        score_field = ordered >> shift_u32
        # Reserve score_field == 0 exclusively for invalid (-1) candidates;
        # all finite floats and +/-inf already have score_field >= 1 for
        # WIRE_SCORE_BITS >= 10 (only negative NaNs can map to 0).
        score_field = tl.where(score_field == zero_u32, one_u32, score_field)

        local_id_mask = (1 << LOCAL_ID_BITS) - 1
        local_id_u32 = safe_local_idx.to(tl.uint32) & tl.cast(local_id_mask, tl.uint32)
        packed_word = (score_field << shift_u32) | local_id_u32
        packed_word = tl.where(valid, packed_word, zero_u32)

        dst_row = row
        if BIT_REV_BITS > 0:
            owner = row // owner_shard_rows
            off = row - owner * owner_shard_rows
            rev_owner = 0
            for b in tl.static_range(BIT_REV_BITS):
                rev_owner = (rev_owner << 1) | ((owner >> b) & 1)
            dst_row = rev_owner * owner_shard_rows + off

        tl.store(
            packed + dst_row * packed_stride0 + cols * packed_stride1,
            packed_word.to(tl.int32, bitcast=True),
            mask=mask,
        )

    def dispatch(
        self,
        *,
        has_row_starts: bool,
        **compile_key_fields: int,
    ) -> CompileKey:
        return self.CompileKey(
            **compile_key_fields,
            has_row_starts=has_row_starts,
        )

    def get_warmup_keys(self, vllm_config: Any) -> list[CompileKey]:
        dcp_world_size = vllm_config.parallel_config.decode_context_parallel_size
        if dcp_world_size <= 1:
            return []
        topk, cp_interleave = _dcp_merge_topk_and_interleave(vllm_config)
        if topk <= 0:
            return []
        model_config = vllm_config.model_config
        kpool = getattr(model_config.hf_text_config, "index_kpool", None) or 1
        num_positions = model_config.max_model_len // kpool
        logits_dtype = getattr(
            torch,
            vllm_config.attention_config.resolve_indexer_logits_dtype("float32"),
        )
        from vllm.model_executor.kernels.attention.dsa.dcp_topk_plan import (
            dcp_topk_compact_max_positions,
            dcp_topk_compact_wire_spec,
        )

        keys: list[PackDCPTopkCandidatesCompactKernel.CompileKey] = []
        spec = dcp_topk_compact_wire_spec(
            num_positions, dcp_world_size, cp_interleave, logits_dtype
        )
        if spec is not None:
            keys.extend(
                self._trace_dispatch(self.dispatch)(
                    wire_score_bits=spec.wire_score_bits,
                    local_id_bits=spec.local_id_bits,
                    has_row_starts=(False, True),
                    topk=topk,
                    block_size=512,
                    bit_rev_bits=0,
                )
            )
        if dcp_world_size >= 4 and (dcp_world_size & (dcp_world_size - 1)) == 0:
            bits = dcp_world_size.bit_length() - 1
            rh_max_positions = dcp_topk_compact_max_positions(
                dcp_world_size, cp_interleave, extra_rank_bits=bits - 1
            )
            rh_spec = (
                dcp_topk_compact_wire_spec(
                    min(num_positions, rh_max_positions),
                    dcp_world_size,
                    cp_interleave,
                    logits_dtype,
                    extra_rank_bits=bits - 1,
                )
                if rh_max_positions > 0
                else None
            )
            if rh_spec is not None:
                keys.extend(
                    self._trace_dispatch(self.dispatch)(
                        wire_score_bits=rh_spec.wire_score_bits,
                        local_id_bits=rh_spec.local_id_bits,
                        has_row_starts=(False, True),
                        topk=topk,
                        block_size=512,
                        bit_rev_bits=bits,
                    )
                )
        return keys

    def warmup_inputs(self, compile_key: CompileKey) -> dict[str, Any]:
        fp32_ptr = TritonWarmupTensor(torch.float32)
        int32_ptr = TritonWarmupTensor(torch.int32)
        packed_rows = max(1, 1 << compile_key.bit_rev_bits)
        return dict(
            logits=fp32_ptr,
            topk_indices=TritonWarmupTensor(torch.int32, shape=(1, compile_key.topk)),
            packed=TritonWarmupTensor(
                torch.int32, shape=(packed_rows, compile_key.topk)
            ),
            row_starts_arg=int32_ptr,
            logits_stride0=1,
            logits_stride1=1,
            topk_stride0=1,
            topk_stride1=1,
            packed_stride0=1,
            packed_stride1=1,
            num_cols=1,
            num_rows=1,
            owner_shard_rows=1,
            wire_score_bits=compile_key.wire_score_bits,
            local_id_bits=compile_key.local_id_bits,
            has_row_starts=compile_key.has_row_starts,
            topk=compile_key.topk,
            block_size=compile_key.block_size,
            bit_rev_bits=compile_key.bit_rev_bits,
        )

    @kernel_launcher
    def __call__(
        self,
        logits: torch.Tensor,
        topk_indices: torch.Tensor,
        packed: torch.Tensor,
        row_starts_arg: torch.Tensor,
        *,
        logits_stride0: int,
        logits_stride1: int,
        topk_stride0: int,
        topk_stride1: int,
        packed_stride0: int,
        packed_stride1: int,
        num_cols: int,
        num_rows: int,
        owner_shard_rows: int,
        wire_score_bits: int,
        local_id_bits: int,
        has_row_starts: bool,
        topk: int,
        block_size: int,
        bit_rev_bits: int = 0,
    ) -> LaunchSpec:
        grid_rows = packed.shape[0] if bit_rev_bits > 0 else topk_indices.shape[0]
        grid = (grid_rows, triton.cdiv(topk, block_size))
        return grid, dict(
            row_starts=row_starts_arg,
            WIRE_SCORE_BITS=wire_score_bits,
            LOCAL_ID_BITS=local_id_bits,
            HAS_ROW_STARTS=has_row_starts,
            TOPK=topk,
            BLOCK_SIZE=block_size,
            BIT_REV_BITS=bit_rev_bits,
            num_warps=8,
        )


def _build_stable_topk_kernel(
    *,
    topk: int,
    num_candidates: int,
    score_bits: int,
    id_bits: int,
    local_id_bits: int,
    cp_interleave: int,
    prev_rank_bits: int = 0,
    full_world_size: int = 0,
    return_packed: bool = False,
    pairwise: bool = False,
    pingpong: bool = False,
    use_pdl: bool = False,
) -> Any:
    assert not (pairwise and pingpong), "pairwise and pingpong are mutually exclusive"
    tb_size = StableTopKFromGatheredCandidatesKernel.tb_size
    hist_bins = StableTopKFromGatheredCandidatesKernel.hist_bins
    radix_bits = StableTopKFromGatheredCandidatesKernel.radix_bits
    key_bits = StableTopKFromGatheredCandidatesKernel.key_bits
    hist_chunks = StableTopKFromGatheredCandidatesKernel.hist_chunks
    warps_per_block = StableTopKFromGatheredCandidatesKernel.warps_per_block

    compact = local_id_bits > 0
    assert 0 < score_bits <= 32 and 0 < id_bits <= 32
    if compact:
        stored_rank_bits = prev_rank_bits + (1 if return_packed else 0)
        assert (
            _COMPACT_MIN_SCORE_BITS <= score_bits <= 31
            and 1 <= local_id_bits <= _COMPACT_MAX_LOCAL_ID_BITS
            and prev_rank_bits >= 0
            and score_bits + local_id_bits + stored_rank_bits <= 32
            and cp_interleave > 0
        )
    used_bits = score_bits + id_bits
    radix_passes = (used_bits + radix_bits - 1) // radix_bits
    final_radix_bits = used_bits - radix_bits * (radix_passes - 1)
    id_shift = key_bits - used_bits
    id_mask = (1 << id_bits) - 1
    local_id_mask = (1 << local_id_bits) - 1 if compact else 0
    prev_rank_mask = (1 << prev_rank_bits) - 1 if prev_rank_bits > 0 else 0
    world_size = num_candidates // topk
    eff_world_size = full_world_size if full_world_size > 0 else world_size
    if pairwise:
        assert world_size == 2, f"Pairwise merge expects 2 inputs, got {world_size=}"
    assert hist_bins == 1 << radix_bits
    assert num_candidates % tb_size == 0, (
        "StableTopK kernel requires candidate count "
        f"to be a multiple of {tb_size}, got {num_candidates}"
    )
    keys_per_thread = num_candidates // tb_size
    # Each input contributes topk candidates, so whole tb_size-wide slices fall
    # in one source input with compile-time source rank and offset.
    assert topk % tb_size == 0, f"Expected {topk=} to be a multiple of {tb_size=}"

    @cute.struct
    class SharedStorage:
        hist: cute.struct.MemRange[Int32, hist_bins]
        committed_count: cute.struct.MemRange[Int32, 1]
        running_count: cute.struct.MemRange[Int32, 1]
        threshold_bin: cute.struct.MemRange[Int32, 1]
        threshold_found: cute.struct.MemRange[Int32, 1]
        include_threshold_bin: cute.struct.MemRange[Int32, 1]
        prefix_s: cute.struct.Align[cute.struct.MemRange[Uint64, 1], 8]
        warp_totals: cute.struct.MemRange[Int32, warps_per_block]

    shared_storage = SharedStorage

    @cute.jit
    def warp_scan_inclusive_i32(val: Int32, lane: Int32) -> Int32:
        for i in cutlass.range_constexpr(cute.arch.WARP_SIZE.bit_length() - 1):
            offset = 1 << i
            partial = cute.arch.shuffle_sync_up(val, offset=offset, mask_and_clamp=0)
            if lane >= offset:
                val += partial
        return val

    @cute.jit
    def block_scan_inclusive_i32(
        val: Int32,
        lane: Int32,
        warp_id: Int32,
        warp_scratch: cute.Tensor,
        warps_per_block: int,
    ) -> Int32:
        prefix = warp_scan_inclusive_i32(val, lane)
        if lane == Int32(cute.arch.WARP_SIZE - 1):
            warp_scratch[0, warp_id] = prefix
        cute.arch.sync_threads()

        if warp_id == Int32(0):
            warp_total = Int32(0)
            if lane < Int32(warps_per_block):
                warp_total = warp_scratch[0, lane]
            warp_prefix = warp_scan_inclusive_i32(warp_total, lane)
            if lane < Int32(warps_per_block):
                warp_scratch[0, lane] = warp_prefix - warp_total
        cute.arch.sync_threads()

        return prefix + warp_scratch[0, warp_id]

    if compact:
        if cp_interleave == 1:

            @cute.jit
            def reconstruct_global_id(local_id: Uint32, rank_offset: Uint32) -> Uint32:
                return local_id * Uint32(eff_world_size) + rank_offset

        elif (cp_interleave & (cp_interleave - 1)) == 0:
            interleave_shift = cp_interleave.bit_length() - 1
            interleave_mask = cp_interleave - 1

            @cute.jit
            def reconstruct_global_id(local_id: Uint32, rank_offset: Uint32) -> Uint32:
                return (
                    (local_id >> Uint32(interleave_shift))
                    * Uint32(eff_world_size * cp_interleave)
                    + rank_offset
                    + (local_id & Uint32(interleave_mask))
                )

        else:

            @cute.jit
            def reconstruct_global_id(local_id: Uint32, rank_offset: Uint32) -> Uint32:
                return (
                    (local_id // Uint32(cp_interleave))
                    * Uint32(eff_world_size * cp_interleave)
                    + rank_offset
                    + (local_id % Uint32(cp_interleave))
                )

        if return_packed:
            if cp_interleave == 1 and (eff_world_size & (eff_world_size - 1)) == 0:
                w_shift = eff_world_size.bit_length() - 1
                w_mask = eff_world_size - 1

                @cute.jit
                def invert_global_id(gid: Uint32) -> tuple[Uint32, Uint32]:
                    return gid & Uint32(w_mask), gid >> Uint32(w_shift)

            elif (cp_interleave & (cp_interleave - 1)) == 0 and (
                eff_world_size & (eff_world_size - 1)
            ) == 0:
                i_shift = cp_interleave.bit_length() - 1
                i_mask = cp_interleave - 1
                w_shift = eff_world_size.bit_length() - 1
                w_mask = eff_world_size - 1

                @cute.jit
                def invert_global_id(gid: Uint32) -> tuple[Uint32, Uint32]:
                    q = gid >> Uint32(i_shift)
                    out_r = q & Uint32(w_mask)
                    lid = ((q >> Uint32(w_shift)) << Uint32(i_shift)) | (
                        gid & Uint32(i_mask)
                    )
                    return out_r, lid

            else:

                @cute.jit
                def invert_global_id(gid: Uint32) -> tuple[Uint32, Uint32]:
                    q = gid // Uint32(cp_interleave)
                    r_i = gid % Uint32(cp_interleave)
                    out_r = q % Uint32(eff_world_size)
                    blk = q // Uint32(eff_world_size)
                    return out_r, blk * Uint32(cp_interleave) + r_i

        @cute.jit
        def compact_word_to_key(raw_word: Int32, src_rank: Int32) -> Uint64:
            word = recast_val(raw_word, Uint32)
            score_field = word >> Uint32(32 - score_bits)
            local_id = word & Uint32(local_id_mask)
            if cutlass.const_expr(prev_rank_bits > 0):
                prev_r = (word >> Uint32(local_id_bits)) & Uint32(prev_rank_mask)
                cur_r = (Uint32(src_rank) << Uint32(prev_rank_bits)) | prev_r
            else:
                cur_r = Uint32(src_rank)
            rank_offset = cur_r * Uint32(cp_interleave)
            global_id = reconstruct_global_id(local_id, rank_offset)
            score_key = Uint64(score_field) << Uint64(key_bits - score_bits)
            id_key = Uint64(~global_id & Uint32(id_mask)) << Uint64(id_shift)
            key = score_key | id_key
            if score_field == Uint32(0):
                key = Uint64(0)
            return key

        if pairwise:

            @cute.jit
            def load_key(
                input: cute.Tensor,
                src_rank: Int32,
                row: Int32,
                cand: Int32,
            ) -> Uint64:
                return compact_word_to_key(Int32(input[row, cand]), src_rank)

        elif pingpong:

            @cute.jit
            def load_key(
                input: cute.Tensor,
                slot_rank: Int32,
                src_rank: Int32,
                row: Int32,
                cand: Int32,
            ) -> Uint64:
                return compact_word_to_key(Int32(input[slot_rank, row, cand]), src_rank)

        else:

            @cute.jit
            def load_key(
                input: cute.Tensor,
                src_rank: Int32,
                row: Int32,
                cand: Int32,
            ) -> Uint64:
                return compact_word_to_key(Int32(input[src_rank, row, cand]), src_rank)

    else:

        @cute.jit
        def stable_key(score: Float32, token_id: Int32) -> Uint64:
            bits = recast_val(score, Uint32)
            mask = Uint32(0x80000000)
            if (bits & Uint32(0x80000000)) != Uint32(0):
                mask = Uint32(0xFFFFFFFF)
            score_key = Uint64((bits ^ mask) >> Uint32(32 - score_bits)) << Uint64(
                key_bits - score_bits
            )
            id_key = Uint64(~Uint32(token_id) & Uint32(id_mask)) << Uint64(id_shift)
            key = score_key | id_key
            if token_id < Int32(0):
                key = Uint64(0)
            return key

        if pairwise:

            @cute.jit
            def load_key(
                input: cute.Tensor,
                src_rank: Int32,
                row: Int32,
                cand: Int32,
            ) -> Uint64:
                score = Float32(input[row, cand, 0])
                token_id = Int32(input[row, cand, 1])
                return stable_key(score, token_id)

        elif pingpong:

            @cute.jit
            def load_key(
                input: cute.Tensor,
                slot_rank: Int32,
                src_rank: Int32,
                row: Int32,
                cand: Int32,
            ) -> Uint64:
                score = Float32(input[slot_rank, row, cand, 0])
                token_id = Int32(input[slot_rank, row, cand, 1])
                return stable_key(score, token_id)

        else:

            @cute.jit
            def load_key(
                input: cute.Tensor,
                src_rank: Int32,
                row: Int32,
                cand: Int32,
            ) -> Uint64:
                score = Float32(input[src_rank, row, cand, 0])
                token_id = Int32(input[src_rank, row, cand, 1])
                return stable_key(score, token_id)

    if not return_packed:

        @cute.jit
        def store_selected(output: cute.Tensor, dst: Int32, key: Uint64) -> None:
            token_id = Int32(-1)
            if key != Uint64(0):
                id_key = Uint32(key >> Uint64(id_shift))
                token_id = recast_val(~id_key & Uint32(id_mask), Int32)
            output[dst] = token_id

    elif compact:

        @cute.jit
        def store_selected(output: cute.Tensor, dst: Int32, key: Uint64) -> None:
            packed_word = Int32(0)
            if key != Uint64(0):
                sf = Uint32(key >> Uint64(key_bits - score_bits))
                id_key = Uint32(key >> Uint64(id_shift))
                gid = ~id_key & Uint32(id_mask)
                out_r, lid = invert_global_id(gid)
                word_u32 = (
                    (sf << Uint32(32 - score_bits))
                    | (out_r << Uint32(local_id_bits))
                    | lid
                )
                packed_word = recast_val(word_u32, Int32)
            output[dst] = packed_word

    else:
        score_shift = 32 - score_bits
        sign_bit_hi = 1 << (score_bits - 1)
        low_ones = (1 << score_shift) - 1

        @cute.jit
        def store_selected(output: cute.Tensor, dst: Int32, key: Uint64) -> None:
            out_score = recast_val(Uint32(0xFF800000), Float32)
            out_id = Float32(-1.0)
            if key != Uint64(0):
                ordered_hi = Uint32(key >> Uint64(key_bits - score_bits))
                raw_bits = Uint32(0)
                if (ordered_hi & Uint32(sign_bit_hi)) != Uint32(0):
                    raw_bits = (ordered_hi << Uint32(score_shift)) ^ Uint32(0x80000000)
                else:
                    raw_bits = (
                        (ordered_hi << Uint32(score_shift)) | Uint32(low_ones)
                    ) ^ Uint32(0xFFFFFFFF)
                out_score = recast_val(raw_bits, Float32)
                id_key = Uint32(key >> Uint64(id_shift))
                token_id = recast_val(~id_key & Uint32(id_mask), Int32)
                out_id = Float32(token_id)
            output[dst, 0] = out_score
            output[dst, 1] = out_id

    @cute.jit
    def prefix_matches(
        key: Uint64,
        prefix: Uint64,
        prefix_bits: Int32,
    ):
        matches = prefix_bits == Int32(0)
        if prefix_bits != Int32(0):
            shift = Int32(key_bits) - prefix_bits
            matches = (key >> Uint64(shift)) == (prefix >> Uint64(shift))
        return matches

    @cute.jit
    def radix_pass(
        keys: cute.Tensor,
        output: cute.Tensor,
        storage,
        tid: Int32,
        step: Int32,
        bits: int,
        is_final_pass: bool,
    ):
        hist_smem = storage.hist.get_tensor(cute.make_layout((hist_bins,)))
        committed_count_smem = storage.committed_count.data_ptr()
        running_count_smem = storage.running_count.data_ptr()
        threshold_bin_smem = storage.threshold_bin.data_ptr()
        threshold_found_smem = storage.threshold_found.data_ptr()
        include_threshold_bin_smem = storage.include_threshold_bin.data_ptr()
        prefix_smem = storage.prefix_s.data_ptr()
        warp_totals_smem = storage.warp_totals.get_tensor(
            cute.make_layout((1, warps_per_block))
        )

        prefix_bits = step * Int32(radix_bits)
        num_bins = 1 << bits
        # Narrow final passes still scan whole tb_size slices; bins at or
        # above num_bins stay zero.
        scan_bins = max(num_bins, tb_size)
        block_scan_iterations = scan_bins // tb_size
        shift = Int32(key_bits) - prefix_bits - Int32(bits)
        bin_mask = Uint64(num_bins - 1)
        prefix = prefix_smem.load()

        for chunk in cutlass.range_constexpr(hist_chunks):
            hist_smem[tid + Int32(chunk * tb_size)] = Int32(0)
        if tid == Int32(0):
            running_count_smem.store(committed_count_smem.load())
            include_threshold_bin_smem.store(Int32(0))
            threshold_found_smem.store(Int32(0))
        cute.arch.sync_threads()

        for key_idx in cutlass.range_constexpr(keys_per_thread):
            key = keys[key_idx]
            if prefix_matches(key, prefix, prefix_bits):
                bin_idx = Int32((key >> Uint64(shift)) & bin_mask)
                cute.arch.atomic_add(
                    hist_smem.iterator + bin_idx,
                    Int32(1),
                    sem="relaxed",
                    scope="cta",
                )
        cute.arch.sync_threads()

        lane = cute.arch.lane_idx()
        warp_id = cute.arch.warp_idx()
        # Each iteration scans one tb_size-wide slice of bins, high to low.
        iter = Int32(0)
        threshold_found = threshold_found_smem.load()
        while threshold_found == Int32(0) and iter < Int32(block_scan_iterations):
            bin_idx = Int32(scan_bins - 1) - (iter * Int32(tb_size) + tid)
            count = hist_smem[bin_idx]
            chunk_inclusive = block_scan_inclusive_i32(
                count,
                lane,
                warp_id,
                warp_totals_smem,
                warps_per_block,
            )
            running_count = running_count_smem.load()
            prior_in_scan_slice = chunk_inclusive - count
            remaining = Int32(topk) - running_count - prior_in_scan_slice
            if count > Int32(0) and remaining > Int32(0) and remaining <= count:
                threshold_bin_smem.store(bin_idx)
                if count <= remaining or cutlass.const_expr(is_final_pass):
                    include_threshold_bin_smem.store(Int32(1))
                threshold_found_smem.store(Int32(1))
            # Barrier: every thread must finish reading running_count for this
            # slice before tb_size-1 advances it, else a warp racing ahead to
            # the store makes a lagging thread double-count the slice total
            # (-> remaining too small -> threshold too high -> under-fill).
            cute.arch.sync_threads()
            if tid == Int32(tb_size - 1):
                running_count_smem.store(running_count + chunk_inclusive)
            cute.arch.sync_threads()

            threshold_found = threshold_found_smem.load()
            iter += Int32(1)

        threshold = threshold_bin_smem.load()
        should_include_threshold = include_threshold_bin_smem.load() != Int32(0)
        for key_idx in cutlass.range_constexpr(keys_per_thread):
            key = keys[key_idx]
            if prefix_matches(key, prefix, prefix_bits):
                bin_idx = Int32((key >> Uint64(shift)) & bin_mask)
                selected = bin_idx > threshold
                if should_include_threshold:
                    selected = selected or bin_idx == threshold
                if selected:
                    dst = cute.arch.atomic_add(
                        committed_count_smem,
                        Int32(1),
                        sem="relaxed",
                        scope="cta",
                    )
                    if dst < Int32(topk):
                        store_selected(output, dst, key)
        cute.arch.sync_threads()

        pass_finished = include_threshold_bin_smem.load()
        if tid == Int32(0) and pass_finished == Int32(0):
            prefix_smem.store(prefix | (Uint64(threshold) << Uint64(shift)))
        cute.arch.sync_threads()
        return pass_finished

    @cute.jit
    def run_radix_select(keys: cute.Tensor, output_row: cute.Tensor, tid: Int32):
        smem = cutlass.memory.SmemAllocator()
        storage = smem.allocate(shared_storage, 8)
        committed_count_smem = storage.committed_count.data_ptr()
        prefix_smem = storage.prefix_s.data_ptr()
        if tid == Int32(0):
            committed_count_smem.store(Int32(0))
            prefix_smem.store(Uint64(0))
        cute.arch.sync_threads()

        step = Int32(0)
        finished = Int32(0)
        while finished == Int32(0) and step < Int32(radix_passes - 1):
            finished = radix_pass(
                keys, output_row, storage, tid, step, radix_bits, False
            )
            step += Int32(1)

        if finished == Int32(0):
            radix_pass(
                keys,
                output_row,
                storage,
                tid,
                Int32(radix_passes - 1),
                final_radix_bits,
                True,
            )

    if return_packed and not compact:

        @cute.jit
        def init_output_row(out: cute.Tensor, row: Int32, tid: Int32):
            output_row = out[row, None, None]
            neg_inf = recast_val(Uint32(0xFF800000), Float32)
            for i in range(tid, topk, tb_size):
                output_row[i, 0] = neg_inf
                output_row[i, 1] = Float32(-1.0)
            return output_row

    elif return_packed and compact:

        @cute.jit
        def init_output_row(out: cute.Tensor, row: Int32, tid: Int32):
            output_row = out[row, None]
            for i in range(tid, topk, tb_size):
                output_row[i] = Int32(0)
            return output_row

    else:

        @cute.jit
        def init_output_row(out: cute.Tensor, row: Int32, tid: Int32):
            output_row = out[row, None]
            for i in range(tid, topk, tb_size):
                output_row[i] = Int32(-1)
            return output_row

    if pairwise:

        @cute.kernel
        def pair_device_kernel(src0: cute.Tensor, src1: cute.Tensor, out: cute.Tensor):
            row, _, _ = cute.arch.block_idx()
            tid, _, _ = cute.arch.thread_idx()
            output_row = init_output_row(out, row, tid)
            keys = cute.make_rmem_tensor((keys_per_thread,), Uint64)
            for key_idx in cutlass.range_constexpr(keys_per_thread):
                src_rank_const = (key_idx * tb_size) // topk
                cand = tid + Int32((key_idx * tb_size) % topk)
                if cutlass.const_expr(src_rank_const == 0):
                    keys[key_idx] = load_key(src0, Int32(0), row, cand)
                else:
                    keys[key_idx] = load_key(src1, Int32(1), row, cand)
            run_radix_select(keys, output_row, tid)

        @cute.jit
        def pair_host_entrypoint(
            src0: cute.Tensor,
            src1: cute.Tensor,
            out: cute.Tensor,
            stream: CUstream,
        ):
            grid = (src0.shape[0], 1, 1)
            pair_device_kernel(src0, src1, out).launch(
                grid=grid,
                block=(tb_size, 1, 1),
                stream=stream,
            )

        return pair_host_entrypoint

    if pingpong:

        @cute.kernel
        def pingpong_device_kernel(
            inboxes: cute.Tensor,
            write_seq: cute.Tensor,
            out: cute.Tensor,
        ):
            row, _, _ = cute.arch.block_idx()
            tid, _, _ = cute.arch.thread_idx()
            if cutlass.const_expr(use_pdl):
                cute.arch.griddepcontrol_wait()
            epoch = Int32(write_seq[0])
            slot = (epoch - Int32(1)) & Int32(1)
            slot_base = slot * Int32(world_size)
            output_row = init_output_row(out, row, tid)
            keys = cute.make_rmem_tensor((keys_per_thread,), Uint64)
            for key_idx in cutlass.range_constexpr(keys_per_thread):
                src_rank = Int32((key_idx * tb_size) // topk)
                cand = tid + Int32((key_idx * tb_size) % topk)
                keys[key_idx] = load_key(
                    inboxes, slot_base + src_rank, src_rank, row, cand
                )
            run_radix_select(keys, output_row, tid)

        @cute.jit
        def pingpong_host_entrypoint(
            inboxes: cute.Tensor,
            write_seq: cute.Tensor,
            out: cute.Tensor,
            stream: CUstream,
        ):
            grid = (out.shape[0], 1, 1)
            pingpong_device_kernel(inboxes, write_seq, out).launch(
                grid=grid,
                block=(tb_size, 1, 1),
                stream=stream,
                use_pdl=use_pdl,
            )

        return pingpong_host_entrypoint

    @cute.kernel
    def device_kernel(input: cute.Tensor, out: cute.Tensor):
        row, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        output_row = init_output_row(out, row, tid)
        keys = cute.make_rmem_tensor((keys_per_thread,), Uint64)
        for key_idx in cutlass.range_constexpr(keys_per_thread):
            src_rank = Int32((key_idx * tb_size) // topk)
            cand = tid + Int32((key_idx * tb_size) % topk)
            keys[key_idx] = load_key(input, src_rank, row, cand)
        run_radix_select(keys, output_row, tid)

    @cute.jit
    def host_entrypoint(
        gathered: cute.Tensor,
        out: cute.Tensor,
        stream: CUstream,
    ):
        grid = (gathered.shape[1], 1, 1)  # rows (rank-major input)
        device_kernel(gathered, out).launch(
            grid=grid,
            block=(tb_size, 1, 1),
            stream=stream,
        )

    return host_entrypoint


class StableTopKFromGatheredCandidatesKernel(
    VllmCuTeDSLJitKernel["StableTopKFromGatheredCandidatesKernel.CompileKey"]
):
    tb_size = 512
    hist_bins = 2048
    radix_bits = (hist_bins - 1).bit_length()
    key_bits = Uint64.width
    hist_chunks = (hist_bins + tb_size - 1) // tb_size
    warps_per_block = tb_size // cute.arch.WARP_SIZE

    @dataclass(frozen=True, slots=True)
    class CompileKey:
        topk: int
        num_candidates: int
        # The key holds the top score_bits of the score (16 for upcast BF16
        # logits, whose low half is zero, on the 8B and the compact 4B wire)
        # and the id_bits that hold every token id, so the radix never spends a
        # pass on constant bits.
        score_bits: int = 32
        id_bits: int = 32
        # When local_id_bits > 0, gathered is compact 4B [world_size, rows,
        # topk] int32 words and global_id is reconstructed per rank.
        local_id_bits: int = 0
        cp_interleave: int = 1
        prev_rank_bits: int = 0
        full_world_size: int = 0
        return_packed: bool = False

    @staticmethod
    def kernel(compile_key: CompileKey) -> Any:
        return _build_stable_topk_kernel(
            topk=compile_key.topk,
            num_candidates=compile_key.num_candidates,
            score_bits=compile_key.score_bits,
            id_bits=compile_key.id_bits,
            local_id_bits=compile_key.local_id_bits,
            cp_interleave=compile_key.cp_interleave,
            prev_rank_bits=compile_key.prev_rank_bits,
            full_world_size=compile_key.full_world_size,
            return_packed=compile_key.return_packed,
            pairwise=False,
        )

    def dispatch(
        self,
        *,
        return_packed: bool = False,
        **compile_key_fields: int,
    ) -> CompileKey:
        return self.CompileKey(**compile_key_fields, return_packed=return_packed)

    def get_warmup_keys(self, vllm_config: Any) -> list[CompileKey]:
        dcp_world_size = vllm_config.parallel_config.decode_context_parallel_size
        if dcp_world_size <= 1:
            return []
        topk, cp_interleave = _dcp_merge_topk_and_interleave(vllm_config)
        # The merge only runs with topk in (512, 1024, 2048): whole tb_size
        # slices of each rank's candidates.
        if topk <= 0 or topk % self.tb_size != 0:
            return []
        model_config = vllm_config.model_config
        kpool = getattr(model_config.hf_text_config, "index_kpool", None) or 1
        num_positions = model_config.max_model_len // kpool
        logits_dtype = getattr(
            torch,
            vllm_config.attention_config.resolve_indexer_logits_dtype("float32"),
        )
        from vllm.model_executor.kernels.attention.dsa.dcp_topk_plan import (
            dcp_topk_compact_wire_spec,
        )

        compact_spec = dcp_topk_compact_wire_spec(
            num_positions, dcp_world_size, cp_interleave, logits_dtype
        )
        if compact_spec is not None:
            return self._trace_dispatch(self.dispatch)(
                topk=topk,
                num_candidates=topk * dcp_world_size,
                score_bits=compact_spec.wire_score_bits,
                id_bits=dcp_topk_id_bits(num_positions),
                local_id_bits=compact_spec.local_id_bits,
                cp_interleave=cp_interleave,
            )
        return self._trace_dispatch(self.dispatch)(
            topk=topk,
            num_candidates=topk * dcp_world_size,
            score_bits=dcp_topk_score_bits(logits_dtype),
            # Candidate ids are positions (pool ids for kpool) in max_model_len.
            id_bits=dcp_topk_id_bits(num_positions),
            local_id_bits=0,
            cp_interleave=1,
        )

    def warmup_inputs(self, compile_key: CompileKey) -> tuple[Any, ...]:
        num_rows = cute.sym_int()
        world_size = compile_key.num_candidates // compile_key.topk
        if compile_key.local_id_bits > 0:
            gathered = cute.runtime.make_fake_tensor(
                Int32,
                (world_size, num_rows, compile_key.topk),
                stride=(
                    cute.sym_int64(divisibility=1),
                    cute.sym_int64(divisibility=1),
                    1,
                ),
                assumed_align=4,
            )
        else:
            gathered = cute.runtime.make_fake_tensor(
                Float32,
                (world_size, num_rows, compile_key.topk, 2),
                stride=(
                    cute.sym_int64(divisibility=2),
                    cute.sym_int64(divisibility=2),
                    2,
                    1,
                ),
                assumed_align=8,
            )
        if compile_key.return_packed and compile_key.local_id_bits == 0:
            out = cute.runtime.make_fake_tensor(
                Float32,
                (num_rows, compile_key.topk, 2),
                stride=(cute.sym_int64(divisibility=2), 2, 1),
                assumed_align=8,
            )
        else:
            out = make_fake_tensor(
                Int32,
                (num_rows, compile_key.topk),
                divisibility=1,
            )
        return gathered, out

    @kernel_launcher
    def __call__(
        self,
        gathered: torch.Tensor,
        out: torch.Tensor,
        *,
        topk: int,
        score_bits: int = 32,
        id_bits: int = 32,
        local_id_bits: int = 0,
        cp_interleave: int = 1,
        prev_rank_bits: int = 0,
        full_world_size: int = 0,
        return_packed: bool = False,
    ) -> CuTeDSLLaunchSpec[CompileKey]:
        compile_key = self.dispatch(
            topk=topk,
            num_candidates=gathered.shape[0] * topk,
            score_bits=score_bits,
            id_bits=id_bits,
            local_id_bits=local_id_bits,
            cp_interleave=cp_interleave if local_id_bits > 0 else 1,
            prev_rank_bits=prev_rank_bits if local_id_bits > 0 else 0,
            full_world_size=full_world_size if local_id_bits > 0 else 0,
            return_packed=return_packed,
        )
        return compile_key, (gathered, out)


class StableTopKFromPairCandidatesKernel(
    VllmCuTeDSLJitKernel["StableTopKFromPairCandidatesKernel.CompileKey"]
):
    tb_size = StableTopKFromGatheredCandidatesKernel.tb_size

    @dataclass(frozen=True, slots=True)
    class CompileKey:
        topk: int
        score_bits: int = 32
        id_bits: int = 32
        local_id_bits: int = 0
        cp_interleave: int = 1
        prev_rank_bits: int = 0
        full_world_size: int = 0
        return_packed: bool = False

    @staticmethod
    def kernel(compile_key: CompileKey) -> Any:
        return _build_stable_topk_kernel(
            topk=compile_key.topk,
            num_candidates=compile_key.topk * 2,
            score_bits=compile_key.score_bits,
            id_bits=compile_key.id_bits,
            local_id_bits=compile_key.local_id_bits,
            cp_interleave=compile_key.cp_interleave,
            prev_rank_bits=compile_key.prev_rank_bits,
            full_world_size=compile_key.full_world_size,
            return_packed=compile_key.return_packed,
            pairwise=True,
        )

    def dispatch(
        self,
        *,
        return_packed: bool = False,
        **compile_key_fields: int,
    ) -> CompileKey:
        return self.CompileKey(**compile_key_fields, return_packed=return_packed)

    def get_warmup_keys(self, vllm_config: Any) -> list[CompileKey]:
        dcp_world_size = vllm_config.parallel_config.decode_context_parallel_size
        if dcp_world_size < 4 or (dcp_world_size & (dcp_world_size - 1)) != 0:
            return []
        topk, cp_interleave = _dcp_merge_topk_and_interleave(vllm_config)
        if topk <= 0 or topk % self.tb_size != 0:
            return []
        model_config = vllm_config.model_config
        kpool = getattr(model_config.hf_text_config, "index_kpool", None) or 1
        num_positions = model_config.max_model_len // kpool
        logits_dtype = getattr(
            torch,
            vllm_config.attention_config.resolve_indexer_logits_dtype("float32"),
        )
        id_bits = dcp_topk_id_bits(num_positions)
        bits = dcp_world_size.bit_length() - 1
        from vllm.model_executor.kernels.attention.dsa.dcp_topk_plan import (
            dcp_topk_compact_max_positions,
            dcp_topk_compact_wire_spec,
        )

        flat_spec = dcp_topk_compact_wire_spec(
            num_positions, dcp_world_size, cp_interleave, logits_dtype
        )
        rh_max_positions = dcp_topk_compact_max_positions(
            dcp_world_size, cp_interleave, extra_rank_bits=bits - 1
        )
        rh_spec = (
            dcp_topk_compact_wire_spec(
                min(num_positions, rh_max_positions),
                dcp_world_size,
                cp_interleave,
                logits_dtype,
                extra_rank_bits=bits - 1,
            )
            if rh_max_positions > 0
            else None
        )
        keys: list[StableTopKFromPairCandidatesKernel.CompileKey] = []
        if rh_spec is not None:
            for stage in range(bits):
                keys.extend(
                    self._trace_dispatch(self.dispatch)(
                        topk=topk,
                        score_bits=rh_spec.wire_score_bits,
                        id_bits=id_bits,
                        local_id_bits=rh_spec.local_id_bits,
                        cp_interleave=cp_interleave,
                        prev_rank_bits=stage,
                        full_world_size=dcp_world_size,
                        return_packed=stage < bits - 1,
                    )
                )
        if flat_spec is None:
            keys.extend(
                self._trace_dispatch(self.dispatch)(
                    topk=topk,
                    score_bits=dcp_topk_score_bits(logits_dtype),
                    id_bits=id_bits,
                    local_id_bits=0,
                    cp_interleave=1,
                    prev_rank_bits=0,
                    full_world_size=0,
                    return_packed=(True, False),
                )
            )
        return keys

    def warmup_inputs(self, compile_key: CompileKey) -> tuple[Any, ...]:
        num_rows = cute.sym_int()
        if compile_key.local_id_bits > 0:
            src0 = cute.runtime.make_fake_tensor(
                Int32,
                (num_rows, compile_key.topk),
                stride=(cute.sym_int64(divisibility=1), 1),
                assumed_align=4,
            )
            src1 = cute.runtime.make_fake_tensor(
                Int32,
                (num_rows, compile_key.topk),
                stride=(cute.sym_int64(divisibility=1), 1),
                assumed_align=4,
            )
            out = make_fake_tensor(
                Int32,
                (num_rows, compile_key.topk),
                divisibility=1,
            )
        else:
            src0 = cute.runtime.make_fake_tensor(
                Float32,
                (num_rows, compile_key.topk, 2),
                stride=(cute.sym_int64(divisibility=2), 2, 1),
                assumed_align=8,
            )
            src1 = cute.runtime.make_fake_tensor(
                Float32,
                (num_rows, compile_key.topk, 2),
                stride=(cute.sym_int64(divisibility=2), 2, 1),
                assumed_align=8,
            )
            if compile_key.return_packed:
                out = cute.runtime.make_fake_tensor(
                    Float32,
                    (num_rows, compile_key.topk, 2),
                    stride=(cute.sym_int64(divisibility=2), 2, 1),
                    assumed_align=8,
                )
            else:
                out = make_fake_tensor(
                    Int32,
                    (num_rows, compile_key.topk),
                    divisibility=1,
                )
        return src0, src1, out

    @kernel_launcher
    def __call__(
        self,
        src0: torch.Tensor,
        src1: torch.Tensor,
        out: torch.Tensor,
        *,
        topk: int,
        score_bits: int = 32,
        id_bits: int = 32,
        local_id_bits: int = 0,
        cp_interleave: int = 1,
        prev_rank_bits: int = 0,
        full_world_size: int = 0,
        return_packed: bool = False,
    ) -> CuTeDSLLaunchSpec[CompileKey]:
        compile_key = self.dispatch(
            topk=topk,
            score_bits=score_bits,
            id_bits=id_bits,
            local_id_bits=local_id_bits,
            cp_interleave=cp_interleave if local_id_bits > 0 else 1,
            prev_rank_bits=prev_rank_bits if local_id_bits > 0 else 0,
            full_world_size=full_world_size if local_id_bits > 0 else 0,
            return_packed=return_packed,
        )
        return compile_key, (src0, src1, out)


_PACK_DCP_TOPK_CANDIDATES_KERNEL = PackDCPTopkCandidatesKernel()
_PACK_DCP_TOPK_CANDIDATES_COMPACT_KERNEL = PackDCPTopkCandidatesCompactKernel()
_STABLE_TOPK_FROM_GATHERED_CANDIDATES_KERNEL = StableTopKFromGatheredCandidatesKernel()
_STABLE_TOPK_FROM_PAIR_CANDIDATES_KERNEL = StableTopKFromPairCandidatesKernel()
