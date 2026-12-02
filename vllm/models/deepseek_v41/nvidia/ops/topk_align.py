# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The DSv4 top-k and the routed experts' block alignment in one CTA, in
CuTe DSL, for decode steps of up to 32 rows.

Between the router GEMM and the first routed-expert GEMM the modular MoE runs
three kernels: the DSv4 top-k (`dsv4_topk.py`) and `moe_align_block_size`'s
two (expert counts with the padded prefix sum, then the sorted token ids).
`TopkAlign` replaces them with one launch of 1,024 threads:

1. the top-k, bitwise that of the Triton kernel where it has one (top-6
   of 256 or 384 experts): with the fused front's helpers
   (`specialized_decode/moe/routed_expert_front_cute.py`), each row takes
   1, 2 or 4 warps (up to 32, 16 or 8 rows), each warp the top-k of its
   share of the experts, and one warp per row merges the candidates and
   normalizes; a CUDA graph padding row gets ids -1 and weights 0;
2. the alignment, `moe_align_block_size`'s outputs without an expert map,
   ignoring invalid ids: experts in ascending id order, each one's slots
   padded to a multiple of `block`, `numel` (rows x top-k) in the padding and
   past the last expert, expert -1 for the blocks past it. A slot's place in
   its expert's segment is the number of earlier rows that chose the expert
   (a row mask per expert), so the token order within an expert is ascending
   where the CUDA kernel's atomics leave it unordered; the experts compute
   each token independently, so the outputs are those of the stock path.
"""

from functools import cache

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, Uint32
from cutlass.cute.runtime import make_fake_stream, make_ptr

from vllm.utils.torch_utils import current_stream

from ..specialized_decode.moe.routed_expert_front_cute import (
    MAX_PARTS,
    merge_row,
    part_top_k,
)
from ..specialized_decode.moe.routed_expert_gemm import FrontConfig

THREADS = 1024
MAX_ROWS = 32
WIDTHS = (8, 16, 32)  # the row counts kernels are built for


class TopkAlign:
    """The kernel (module docstring) for `experts` experts, `top_k` of them
    a row, alignment blocks of `block` rows and calls of up to `max_rows`
    rows; `image`: whether image sentinel tokens select with `bias_vl`."""

    def __init__(
        self, experts: int, image: bool, block: int, max_rows: int, top_k: int
    ):
        assert max_rows in WIDTHS and experts <= THREADS
        self.experts = experts
        self.top_k = top_k
        self.image = image
        self.block = block
        self.max_rows = max_rows
        self.parts = min(THREADS // 32 // max_rows, MAX_PARTS)
        assert experts % (32 * self.parts) == 0
        self.per_lane = experts // 32 // self.parts
        self.candidates = self.parts * top_k
        assert self.candidates <= 32

    @cute.jit
    def __call__(
        self,
        logits_ptr: cute.Pointer,
        bias_ptr: cute.Pointer,
        bias_vl_ptr: cute.Pointer,
        input_ids_ptr: cute.Pointer,
        ids_are_64bit: Int32,
        sentinel_lo: Int32,
        scale: Float32,
        is_padding_ptr: cute.Pointer,
        has_padding: Int32,
        topk_ids_ptr: cute.Pointer,
        topk_weights_ptr: cute.Pointer,
        sorted_ids_ptr: cute.Pointer,
        expert_ids_ptr: cute.Pointer,
        total_ptr: cute.Pointer,
        rows: Int32,
        max_padded: Int32,
        max_blocks: Int32,
        stream: cuda.CUstream,
    ):
        """`logits`: FP32 [rows, experts]; `bias`, `bias_vl`: FP32
        [experts]; `input_ids`: [rows] int32, or int64 if `ids_are_64bit`,
        as Int32 words (read only with image routing); `is_padding`: bool
        [rows], read only if `has_padding`; outputs: `topk_ids` int32 /
        `topk_weights` FP32 [rows, top_k], `sorted_ids` int32 [max_padded],
        `expert_ids` int32 [max_blocks], `total` int32 [1]."""
        experts = self.experts
        slots = cute.make_layout(rows * self.top_k)
        self.kernel(
            cute.make_tensor(logits_ptr, cute.make_layout(rows * experts)),
            cute.make_tensor(bias_ptr, cute.make_layout(experts)),
            cute.make_tensor(bias_vl_ptr, cute.make_layout(experts)),
            cute.make_tensor(input_ids_ptr, cute.make_layout(2 * rows)),
            ids_are_64bit,
            sentinel_lo,
            scale,
            cute.make_tensor(is_padding_ptr, cute.make_layout(rows)),
            has_padding,
            cute.make_tensor(topk_ids_ptr, slots),
            cute.make_tensor(topk_weights_ptr, slots),
            cute.make_tensor(sorted_ids_ptr, cute.make_layout(max_padded)),
            cute.make_tensor(expert_ids_ptr, cute.make_layout(max_blocks)),
            cute.make_tensor(total_ptr, cute.make_layout(1)),
            rows,
            max_padded,
            max_blocks,
        ).launch(grid=(1, 1, 1), block=[THREADS, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(
        self,
        logits: cute.Tensor,
        bias: cute.Tensor,
        bias_vl: cute.Tensor,
        input_ids: cute.Tensor,
        ids_are_64bit: Int32,
        sentinel_lo: Int32,
        scale: Float32,
        is_padding: cute.Tensor,
        has_padding: Int32,
        topk_ids: cute.Tensor,
        topk_weights: cute.Tensor,
        sorted_ids: cute.Tensor,
        expert_ids: cute.Tensor,
        total: cute.Tensor,
        rows: Int32,
        max_padded: Int32,
        max_blocks: Int32,
    ):
        experts, block, top_k = self.experts, self.block, self.top_k
        parts, per_lane, candidates = self.parts, self.per_lane, self.candidates
        held = self.max_rows * candidates

        @cute.struct
        class Shared:
            candidate_key: cute.struct.MemRange[Uint32, held]
            candidate_id: cute.struct.MemRange[Int32, held]
            candidate_score: cute.struct.MemRange[Float32, held]
            rows_of: cute.struct.MemRange[Uint32, experts]
            offset: cute.struct.MemRange[Int32, experts + 1]
            warp_sum: cute.struct.MemRange[Int32, 32]

        shared = cutlass.memory.SmemAllocator().allocate(Shared)

        def view(member, size):
            return cute.make_tensor(member.data_ptr(), cute.make_layout(size))

        candidate_key = view(shared.candidate_key, held)
        candidate_id = view(shared.candidate_id, held)
        candidate_score = view(shared.candidate_score, held)
        rows_of = view(shared.rows_of, experts)
        offset = view(shared.offset, experts + 1)
        warp_sum = view(shared.warp_sum, 32)

        thread, _, _ = cute.arch.thread_idx()
        warp = thread >> 5
        lane = thread & 31
        row = warp // parts
        part = warp % parts
        base = part * 32 * per_lane  # this warp's experts: base + lane + 32 j
        if thread < experts:
            rows_of[thread] = Uint32(0)
        # The biases are weights: read them before the router GEMM finishes.
        row_bias = cute.make_rmem_tensor((per_lane,), Float32)
        row_bias_vl = cute.make_rmem_tensor((per_lane,), Float32)
        if row < rows:
            for j in cutlass.range_constexpr(per_lane):
                row_bias[j] = bias[base + lane + 32 * j]
                if cutlass.const_expr(self.image):
                    row_bias_vl[j] = bias_vl[base + lane + 32 * j]
        cute.arch.griddepcontrol_wait()

        # ---- top-k: each warp its share, then one warp per row merges ----
        if row < rows:
            logit = cute.make_rmem_tensor((per_lane,), Float32)
            for j in cutlass.range_constexpr(per_lane):
                logit[j] = logits[row * experts + base + lane + 32 * j]
            if cutlass.const_expr(self.image):
                token = Int64(input_ids[row])
                if ids_are_64bit != 0:
                    low_word = Int64(Uint32(input_ids[2 * row]))
                    token = (Int64(input_ids[2 * row + 1]) << 32) | low_word
                low = Int64(sentinel_lo)
                if token >= low and token < low + 5:
                    for j in cutlass.range_constexpr(per_lane):
                        row_bias[j] = row_bias_vl[j]
            key, expert, score = part_top_k(logit, row_bias, base, lane, top_k)
            if lane < top_k:
                slot = row * candidates + part * top_k + lane
                candidate_key[slot] = key
                candidate_id[slot] = expert
                candidate_score[slot] = score
        cute.arch.sync_threads()
        slot_id = Int32(-1)
        if row < rows and part == 0:
            key = Uint32(0)
            expert = Int32(-1)
            score = Float32(0.0)
            if lane < candidates:
                key = Uint32(candidate_key[row * candidates + lane])
                expert = candidate_id[row * candidates + lane]
                score = candidate_score[row * candidates + lane]
            padding = Int32(0)
            if has_padding != 0:
                padding = Int32(is_padding[row])
            slot_id, slot_weight = merge_row(
                key, expert, score, scale, lane, padding, top_k
            )
            if lane < top_k:
                topk_ids[row * top_k + lane] = slot_id
                topk_weights[row * top_k + lane] = slot_weight
                if slot_id >= 0:
                    cute.arch.atomic_or(
                        rows_of.iterator + slot_id, Uint32(1) << Uint32(row)
                    )
        cute.arch.sync_threads()

        # ---- padded counts and their exclusive prefix over the experts ----
        padded = Int32(0)
        if thread < experts:
            count = Int32(cute.arch.popc(rows_of[thread]))
            padded = (count + block - 1) // block * block
        inclusive = padded
        for shift in cutlass.range_constexpr(5):
            below = cute.arch.shuffle_sync_up(inclusive, 1 << shift)
            if lane >= (1 << shift):
                inclusive = inclusive + below
        if lane == 31:
            warp_sum[warp] = inclusive
        cute.arch.sync_threads()
        if warp == 0:
            own = Int32(0)
            if lane < (experts + 31) // 32:
                own = warp_sum[lane]
            prefix = own
            for shift in cutlass.range_constexpr(5):
                below = cute.arch.shuffle_sync_up(prefix, 1 << shift)
                if lane >= (1 << shift):
                    prefix = prefix + below
            warp_sum[lane] = prefix - own
        cute.arch.sync_threads()
        if thread < experts:
            start = inclusive - padded + warp_sum[warp]
            offset[thread] = start
            if thread == experts - 1:
                offset[experts] = start + padded
                total[0] = start + padded
        cute.arch.sync_threads()

        # ---- the padding and expert ids, then each slot at its place ----
        numel = rows * top_k
        for i in cutlass.range(thread, max_padded, THREADS):
            sorted_ids[i] = numel
        if thread < experts:
            for b in cutlass.range(
                offset[thread] // block, offset[thread + 1] // block
            ):
                expert_ids[b] = thread
        first_unused = offset[experts] // block
        for b in cutlass.range(first_unused + thread, max_blocks, THREADS):
            expert_ids[b] = Int32(-1)
        cute.arch.sync_threads()
        if row < rows and part == 0 and lane < top_k and slot_id >= 0:
            earlier = (Uint32(1) << Uint32(row)) - Uint32(1)
            place = offset[slot_id] + Int32(cute.arch.popc(rows_of[slot_id] & earlier))
            sorted_ids[place] = row * top_k + lane


def _pointer(dtype: type[cutlass.Numeric], tensor: torch.Tensor, align: int):
    """A CuTe DSL global-memory pointer to `tensor`'s data."""
    return make_ptr(
        dtype, tensor.data_ptr(), cute.AddressSpace.gmem, assumed_align=align
    )


def _fake(dtype: type[cutlass.Numeric], align: int):
    """A placeholder pointer for compilation."""
    return make_ptr(dtype, align, cute.AddressSpace.gmem, assumed_align=align)


@cache
def _kernel(
    device_index: int, experts: int, image: bool, block: int, max_rows: int, top_k: int
):
    """`TopkAlign` compiled for a device and variant."""
    with torch.accelerator.device_index(device_index):
        return cute.compile(
            TopkAlign(experts, image, block, max_rows, top_k),
            _fake(cutlass.Float32, 16),
            _fake(cutlass.Float32, 16),
            _fake(cutlass.Float32, 16),
            _fake(cutlass.Int32, 4),
            Int32(0),
            Int32(0),
            Float32(1.0),
            _fake(cutlass.Uint8, 1),
            Int32(0),
            _fake(cutlass.Int32, 16),
            _fake(cutlass.Float32, 16),
            _fake(cutlass.Int32, 4),
            _fake(cutlass.Int32, 4),
            _fake(cutlass.Int32, 4),
            Int32(1),
            Int32(1),
            Int32(1),
            make_fake_stream(),
        )


def max_padded_rows(slots: int, experts: int, block: int) -> int:
    """`moe_align_block_size`'s sorted-ids length for `slots` top-k slots."""
    padded = slots + experts * (block - 1)
    return min(slots * block, padded) if slots < experts else padded


def topk_align(
    logits: torch.Tensor,
    config: FrontConfig,
    block: int,
    input_ids: torch.Tensor | None = None,
    is_padding: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The DSv4 top-`config.top_k` of `logits` (FP32 [rows, experts],
    rows <= 32) and `moe_align_block_size(topk_ids, block, experts,
    ignore_invalid_experts=True)`'s outputs: `(topk_weights, topk_ids,
    sorted_ids, expert_ids, num_tokens_post_padded)`."""
    rows, experts = logits.shape
    assert 1 <= rows <= MAX_ROWS and logits.dtype == torch.float32
    assert logits.is_contiguous()
    device = logits.device
    top_k = config.top_k
    max_padded = max_padded_rows(rows * top_k, experts, block)
    max_blocks = (max_padded + block - 1) // block
    topk_ids = torch.empty((rows, top_k), dtype=torch.int32, device=device)
    topk_weights = torch.empty((rows, top_k), dtype=torch.float32, device=device)
    sorted_ids = torch.empty(max_padded, dtype=torch.int32, device=device)
    expert_ids = torch.empty(max_blocks, dtype=torch.int32, device=device)
    total = torch.empty(1, dtype=torch.int32, device=device)
    image = config.bias_vl is not None
    ids = topk_ids
    if image:
        assert input_ids is not None
        ids = input_ids
    width = next(w for w in WIDTHS if rows <= w)
    _kernel(device.index, experts, image, block, width, top_k)(
        _pointer(cutlass.Float32, logits, 16),
        _pointer(cutlass.Float32, config.bias, 16),
        _pointer(cutlass.Float32, config.bias_vl if image else config.bias, 16),
        _pointer(cutlass.Int32, ids, 4),
        Int32(int(ids.dtype == torch.int64)),
        Int32(config.image_sentinel_lo),
        Float32(config.scale),
        _pointer(cutlass.Uint8, topk_ids if is_padding is None else is_padding, 1),
        Int32(is_padding is not None),
        _pointer(cutlass.Int32, topk_ids, 16),
        _pointer(cutlass.Float32, topk_weights, 16),
        _pointer(cutlass.Int32, sorted_ids, 4),
        _pointer(cutlass.Int32, expert_ids, 4),
        _pointer(cutlass.Int32, total, 4),
        Int32(rows),
        Int32(max_padded),
        Int32(max_blocks),
        cuda.CUstream(current_stream().cuda_stream),
    )
    return topk_weights, topk_ids, sorted_ids, expert_ids, total
