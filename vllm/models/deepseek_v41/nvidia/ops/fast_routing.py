# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# mypy: ignore-errors
"""PDL-chained multi-CTA DSv4 top-k (`FastTopk`) and 1-CTA SMEM-atomic block
alignment (`FastAlign`) in CuTe DSL for Pure-TP8 SM120 decode (`VLLM_DSV41_TP_FAST_ROUTING=1`).

Replaces the 3-kernel stock routing prologue (`_dsv4_topk_kernel` +
`moe_align_block_size_kernel` + `count_and_sort_expert_tokens_kernel`) with
2 PDL-overlapped launches:
  1. `FastTopk`: 1 CTA per row (`grid=(rows, 1, 1)`, 4 warps/CTA = 128 threads,
     `E / 128` experts per lane), reusing the bitwise-exact `part_top_k` /
     `merge_row` PTX helpers from `routed_expert_front_cute.py`.
  2. `FastAlign`: 1 CTA (`1024` threads), single-pass SMEM `atomicAdd` into
     register-held `(expert, rank)` pairs, 2-level warp-shuffle exclusive prefix
     sum, and disjoint parallel scatter + padding + `expert_ids` writes with
     zero global atomics and PDL overlap from `FastTopk`.
"""

from functools import cache
from typing import Any

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, Uint32
from cutlass.cute.runtime import make_fake_stream

from vllm.utils.torch_utils import current_stream

from ..specialized_decode.moe.routed_expert_front_cute import (
    MAX_PARTS,
    add_f32,
    merge_row,
    normalized_weight,
    part_top_k,
)
from ..specialized_decode.moe.routed_expert_gemm import FrontConfig
from .topk_align import _fake, _pointer, max_padded_rows

FAST_ROUTING_MAX_ROWS = 256
FUSED_FAST_ROUTING_MAX_ROWS = 128
FUSED_FAST_ROUTING_ITERS = (1, 2, 4)
ALIGN_THREADS = 1024


class FastTopk:
    """1-CTA/row (4 warps/CTA) bitwise-exact DSv4 top-k with PDL."""

    def __init__(self, experts: int, image: bool, top_k: int, parts: int = MAX_PARTS):
        assert experts % (32 * parts) == 0
        self.experts = experts
        self.image = image
        self.top_k = top_k
        self.parts = parts
        self.per_lane = experts // (32 * parts)
        self.candidates = parts * top_k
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
        rows: Int32,
        stream: cuda.CUstream,
    ):
        slots = cute.make_layout(rows * self.top_k)
        self.kernel(
            cute.make_tensor(logits_ptr, cute.make_layout(rows * self.experts)),
            cute.make_tensor(bias_ptr, cute.make_layout(self.experts)),
            cute.make_tensor(bias_vl_ptr, cute.make_layout(self.experts)),
            cute.make_tensor(input_ids_ptr, cute.make_layout(2 * rows)),
            ids_are_64bit,
            sentinel_lo,
            scale,
            cute.make_tensor(is_padding_ptr, cute.make_layout(rows)),
            has_padding,
            cute.make_tensor(topk_ids_ptr, slots),
            cute.make_tensor(topk_weights_ptr, slots),
        ).launch(
            grid=(rows, 1, 1),
            block=[self.parts * 32, 1, 1],
            stream=stream,
            use_pdl=True,
        )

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
    ):
        experts, top_k, parts, per_lane, candidates = (
            self.experts,
            self.top_k,
            self.parts,
            self.per_lane,
            self.candidates,
        )
        row, _, _ = cute.arch.block_idx()
        thread, _, _ = cute.arch.thread_idx()
        part = thread >> 5
        lane = thread & 31
        base = part * 32 * per_lane

        row_bias = cute.make_rmem_tensor((per_lane,), Float32)
        row_bias_vl = cute.make_rmem_tensor((per_lane,), Float32)
        for j in cutlass.range_constexpr(per_lane):
            row_bias[j] = bias[base + lane + 32 * j]
            if cutlass.const_expr(self.image):
                row_bias_vl[j] = bias_vl[base + lane + 32 * j]

        cute.arch.griddepcontrol_wait()

        logit = cute.make_rmem_tensor((per_lane,), Float32)
        for j in cutlass.range_constexpr(per_lane):
            logit[j] = logits[row * experts + base + lane + 32 * j]
        if cutlass.const_expr(self.image):
            token = Int64(0)
            if ids_are_64bit != 0:
                low_word = Int64(Uint32(input_ids[2 * row]))
                token = (Int64(input_ids[2 * row + 1]) << 32) | low_word
            else:
                token = Int64(input_ids[row])
            low = Int64(sentinel_lo)
            if token >= low and token < low + 5:
                for j in cutlass.range_constexpr(per_lane):
                    row_bias[j] = row_bias_vl[j]

        key, expert, score = part_top_k(logit, row_bias, base, lane, top_k)

        @cute.struct
        class Shared:
            ckey: cute.struct.MemRange[Uint32, candidates]
            cid: cute.struct.MemRange[Int32, candidates]
            cscore: cute.struct.MemRange[Float32, candidates]

        sh = cutlass.memory.SmemAllocator().allocate(Shared)
        ckey = cute.make_tensor(sh.ckey.data_ptr(), cute.make_layout(candidates))
        cid = cute.make_tensor(sh.cid.data_ptr(), cute.make_layout(candidates))
        cscore = cute.make_tensor(sh.cscore.data_ptr(), cute.make_layout(candidates))
        if lane < top_k:
            slot = part * top_k + lane
            ckey[slot] = key
            cid[slot] = expert
            cscore[slot] = score
        cute.arch.sync_threads()
        if part == 0:
            mkey = Uint32(0)
            mexp = Int32(-1)
            mscore = Float32(0.0)
            if lane < candidates:
                mkey = Uint32(ckey[lane])
                mexp = cid[lane]
                mscore = cscore[lane]
            padding = Int32(0)
            if has_padding != 0:
                padding = Int32(is_padding[row])
            slot_id, slot_weight = merge_row(
                mkey, mexp, mscore, scale, lane, padding, top_k
            )
            # FastTopk always feeds FastAlign, which calls griddepcontrol_wait()
            # before reading topk_ids.
            cute.arch.griddepcontrol_launch_dependents()
            if lane < top_k:
                topk_ids[row * top_k + lane] = slot_id
                topk_weights[row * top_k + lane] = slot_weight


class FastAlign:
    """1-CTA 1024-thread SMEM-atomic block alignment with PDL."""

    def __init__(self, experts: int, block: int, max_items_per_thread: int = 2):
        assert experts <= ALIGN_THREADS
        self.experts = experts
        self.block = block
        self.max_items = max_items_per_thread

    @cute.jit
    def __call__(
        self,
        topk_ids_ptr: cute.Pointer,
        sorted_ids_ptr: cute.Pointer,
        expert_ids_ptr: cute.Pointer,
        total_ptr: cute.Pointer,
        numel: Int32,
        max_padded: Int32,
        max_blocks: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            cute.make_tensor(topk_ids_ptr, cute.make_layout(numel)),
            cute.make_tensor(sorted_ids_ptr, cute.make_layout(max_padded)),
            cute.make_tensor(expert_ids_ptr, cute.make_layout(max_blocks)),
            cute.make_tensor(total_ptr, cute.make_layout(1)),
            numel,
            max_padded,
            max_blocks,
        ).launch(
            grid=(1, 1, 1), block=[ALIGN_THREADS, 1, 1], stream=stream, use_pdl=True
        )

    @cute.kernel
    def kernel(
        self,
        topk_ids: cute.Tensor,
        sorted_ids: cute.Tensor,
        expert_ids: cute.Tensor,
        total: cute.Tensor,
        numel: Int32,
        max_padded: Int32,
        max_blocks: Int32,
    ):
        # Do not call griddepcontrol_launch_dependents(): downstream Humming
        # GROUPED_INDEXED kernels read total, expert_ids, and sorted_ids in
        # their scheduler before calling griddepcontrol.wait() (see
        # HummingExpertsBase.use_pdl and topk_align.py).
        experts, block = self.experts, self.block

        @cute.struct
        class Shared:
            cnt: cute.struct.MemRange[Int32, experts]
            offset: cute.struct.MemRange[Int32, experts + 1]
            warp_sum: cute.struct.MemRange[Int32, 32]

        sh = cutlass.memory.SmemAllocator().allocate(Shared)
        cnt = cute.make_tensor(sh.cnt.data_ptr(), cute.make_layout(experts))
        offset = cute.make_tensor(sh.offset.data_ptr(), cute.make_layout(experts + 1))
        warp_sum = cute.make_tensor(sh.warp_sum.data_ptr(), cute.make_layout(32))

        thread, _, _ = cute.arch.thread_idx()
        warp = thread >> 5
        lane = thread & 31

        if thread < experts:
            cnt[thread] = Int32(0)
        cute.arch.sync_threads()
        cute.arch.griddepcontrol_wait()

        my_e = cute.make_rmem_tensor((self.max_items,), Int32)
        my_r = cute.make_rmem_tensor((self.max_items,), Int32)
        for it in cutlass.range_constexpr(self.max_items):
            idx = thread + it * ALIGN_THREADS
            e_val = Int32(-1)
            r_val = Int32(0)
            if idx < numel:
                e = topk_ids[idx]
                if e >= 0 and e < experts:
                    e_val = e
                    r_val = cute.arch.atomic_add(
                        cnt.iterator + e, Int32(1), sem="relaxed", scope="cta"
                    )
            my_e[it] = e_val
            my_r[it] = r_val
        cute.arch.sync_threads()

        padded = Int32(0)
        if thread < experts:
            c = cnt[thread]
            padded = (c + block - 1) // block * block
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

        for i in cutlass.range(thread, max_padded, ALIGN_THREADS):
            sorted_ids[i] = numel
        if thread < experts:
            for b in cutlass.range(
                offset[thread] // block, offset[thread + 1] // block
            ):
                expert_ids[b] = thread
        first_unused = offset[experts] // block
        for b in cutlass.range(first_unused + thread, max_blocks, ALIGN_THREADS):
            expert_ids[b] = Int32(-1)
        cute.arch.sync_threads()

        for it in cutlass.range_constexpr(self.max_items):
            e_val = my_e[it]
            if e_val >= 0:
                sorted_ids[offset[e_val] + my_r[it]] = thread + it * ALIGN_THREADS


@cache
def _fast_topk_kernel(device_index: int, experts: int, image: bool, top_k: int):
    with torch.accelerator.device_index(device_index):
        return cute.compile(
            FastTopk(experts, image, top_k, parts=MAX_PARTS),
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
            Int32(1),
            make_fake_stream(),
        )


@cache
def _fast_align_kernel(device_index: int, experts: int, block: int, max_items: int):
    with torch.accelerator.device_index(device_index):
        return cute.compile(
            FastAlign(experts, block, max_items_per_thread=max_items),
            _fake(cutlass.Int32, 4),
            _fake(cutlass.Int32, 4),
            _fake(cutlass.Int32, 4),
            _fake(cutlass.Int32, 4),
            Int32(1),
            Int32(1),
            Int32(1),
            make_fake_stream(),
        )


def fast_topk_align(
    logits: torch.Tensor,
    config: FrontConfig,
    block: int,
    input_ids: torch.Tensor | None = None,
    is_padding: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """PDL-chained FastTopk + FastAlign for 1 <= rows <= 256 (0-ULP bit-exact topk)."""
    rows, experts = logits.shape
    top_k = config.top_k
    numel = rows * top_k
    assert 1 <= rows <= FAST_ROUTING_MAX_ROWS and logits.dtype == torch.float32
    assert experts <= ALIGN_THREADS and experts % (32 * MAX_PARTS) == 0
    assert 1 <= top_k <= 32 // MAX_PARTS
    assert logits.is_contiguous() and numel <= 2 * ALIGN_THREADS
    device = logits.device
    max_padded = max_padded_rows(numel, experts, block)
    max_blocks = (max_padded + block - 1) // block
    topk_ids = torch.empty((rows, top_k), dtype=torch.int32, device=device)
    topk_weights = torch.empty((rows, top_k), dtype=torch.float32, device=device)
    sorted_ids = torch.empty(max_padded, dtype=torch.int32, device=device)
    expert_ids = torch.empty(max_blocks, dtype=torch.int32, device=device)
    total = torch.empty(1, dtype=torch.int32, device=device)
    image = config.bias_vl is not None
    if image:
        assert input_ids is not None
        assert input_ids.dtype in (torch.int32, torch.int64)
        assert input_ids.numel() >= rows
        ids = input_ids.contiguous()
    else:
        ids = topk_ids
    if is_padding is not None:
        assert is_padding.dtype in (torch.bool, torch.uint8)
        assert is_padding.numel() >= rows
        is_padding = is_padding.contiguous()
    stream = cuda.CUstream(current_stream().cuda_stream)
    _fast_topk_kernel(device.index, experts, image, top_k)(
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
        Int32(rows),
        stream,
    )
    max_items = 1 if numel <= ALIGN_THREADS else 2
    _fast_align_kernel(device.index, experts, block, max_items)(
        _pointer(cutlass.Int32, topk_ids, 4),
        _pointer(cutlass.Int32, sorted_ids, 4),
        _pointer(cutlass.Int32, expert_ids, 4),
        _pointer(cutlass.Int32, total, 4),
        Int32(numel),
        Int32(max_padded),
        Int32(max_blocks),
        stream,
    )
    return topk_weights, topk_ids, sorted_ids, expert_ids, total


@cute.jit
def _normalize_selected(
    slot_id: Int32,
    slot_score: Float32,
    scale: Float32,
    lane: Int32,
    padding: Int32,
    top_k: cutlass.Constexpr,
):
    """Normalize 1-warp `part_top_k` outputs bitwise identically to `merge_row`."""
    total = slot_score
    if cutlass.const_expr(top_k > 1):
        for shift in cutlass.range_constexpr((top_k - 1).bit_length() - 1, -1, -1):
            total = add_f32(total, cute.arch.shuffle_sync_bfly(total, 1 << shift))
    weight = Float32(0.0)
    if lane < top_k:
        weight = normalized_weight(scale, total, slot_score)
        if padding != 0:
            slot_id = Int32(-1)
            weight = Float32(0.0)
    return slot_id, weight


def fused_topk_align_row_iters(rows: int) -> int:
    """Return the compiled `max_row_iters` bucket (`1`, `2`, or `4`) for `rows`."""
    if rows <= 32:
        return 1
    if rows <= 64:
        return 2
    if rows <= FUSED_FAST_ROUTING_MAX_ROWS:
        return 4
    raise ValueError(
        f"rows={rows} exceeds FUSED_FAST_ROUTING_MAX_ROWS={FUSED_FAST_ROUTING_MAX_ROWS}"
    )


class FusedTopkAlign:
    """Single-CTA (1024-thread, 32-warp) fused DSv4 top-k + SMEM-atomic block
    alignment with PDL for `rows <= 128` (`VLLM_DSV41_TP_FAST_ROUTING_FUSED=1`).

    Eliminates the 2-kernel `FastTopk -> FastAlign` launch chain and global
    `topk_ids` round-trip while staying 0-ULP bit-exact to `dsv4_topk` +
    `moe_align_block_size`:
      - Pre-loads `bias` / `bias_vl` once per warp BEFORE `griddepcontrol_wait()`
        and reuses them in registers across `max_row_iters` (1..4) rows.
      - Each warp runs 1-warp `part_top_k` + `_normalize_selected` directly with
        zero SMEM candidate staging, writes `topk_ids`/`topk_weights`, and
        immediately SMEM-atomics into `cnt[experts]` keeping `(expert, rank)`
        in registers for direct scatter after the 2-level warp-shuffle prefix sum.
    """

    def __init__(
        self,
        experts: int,
        image: bool,
        block: int,
        top_k: int,
        max_row_iters: int,
    ):
        assert experts <= ALIGN_THREADS and experts % 32 == 0
        assert 1 <= top_k <= 32
        assert max_row_iters in FUSED_FAST_ROUTING_ITERS
        self.experts = experts
        self.image = image
        self.block = block
        self.top_k = top_k
        self.max_row_iters = max_row_iters
        self.per_lane = experts // 32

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
        ).launch(
            grid=(1, 1, 1), block=[ALIGN_THREADS, 1, 1], stream=stream, use_pdl=True
        )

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
        # Do not call griddepcontrol_launch_dependents(): downstream Humming
        # GROUPED_INDEXED kernels read total, expert_ids, and sorted_ids in
        # their scheduler before calling griddepcontrol.wait().
        experts, block, top_k, per_lane = (
            self.experts,
            self.block,
            self.top_k,
            self.per_lane,
        )

        @cute.struct
        class Shared:
            cnt: cute.struct.MemRange[Int32, experts]
            offset: cute.struct.MemRange[Int32, experts + 1]
            warp_sum: cute.struct.MemRange[Int32, 32]

        sh = cutlass.memory.SmemAllocator().allocate(Shared)
        cnt = cute.make_tensor(sh.cnt.data_ptr(), cute.make_layout(experts))
        offset = cute.make_tensor(sh.offset.data_ptr(), cute.make_layout(experts + 1))
        warp_sum = cute.make_tensor(sh.warp_sum.data_ptr(), cute.make_layout(32))

        thread, _, _ = cute.arch.thread_idx()
        warp = thread >> 5
        lane = thread & 31

        if thread < experts:
            cnt[thread] = Int32(0)
        row_bias = cute.make_rmem_tensor((per_lane,), Float32)
        row_bias_vl = cute.make_rmem_tensor((per_lane,), Float32)
        for j in cutlass.range_constexpr(per_lane):
            row_bias[j] = bias[lane + 32 * j]
            if cutlass.const_expr(self.image):
                row_bias_vl[j] = bias_vl[lane + 32 * j]
        cute.arch.sync_threads()
        cute.arch.griddepcontrol_wait()

        my_e = cute.make_rmem_tensor((self.max_row_iters,), Int32)
        my_r = cute.make_rmem_tensor((self.max_row_iters,), Int32)
        for it in cutlass.range_constexpr(self.max_row_iters):
            row = warp + Int32(it * 32)
            e_val = Int32(-1)
            r_val = Int32(0)
            if row < rows:
                logit = cute.make_rmem_tensor((per_lane,), Float32)
                for j in cutlass.range_constexpr(per_lane):
                    logit[j] = logits[row * experts + lane + 32 * j]
                if cutlass.const_expr(self.image):
                    token = Int64(0)
                    if ids_are_64bit != 0:
                        low_word = Int64(Uint32(input_ids[2 * row]))
                        token = (Int64(input_ids[2 * row + 1]) << 32) | low_word
                    else:
                        token = Int64(input_ids[row])
                    low = Int64(sentinel_lo)
                    cur_bias = cute.make_rmem_tensor((per_lane,), Float32)
                    if token >= low and token < low + Int64(5):
                        for j in cutlass.range_constexpr(per_lane):
                            cur_bias[j] = row_bias_vl[j]
                    else:
                        for j in cutlass.range_constexpr(per_lane):
                            cur_bias[j] = row_bias[j]
                    _, slot_id, slot_score = part_top_k(
                        logit, cur_bias, Int32(0), lane, top_k
                    )
                else:
                    _, slot_id, slot_score = part_top_k(
                        logit, row_bias, Int32(0), lane, top_k
                    )
                padding = Int32(0)
                if has_padding != 0:
                    padding = Int32(is_padding[row])
                slot_id, slot_weight = _normalize_selected(
                    slot_id, slot_score, scale, lane, padding, top_k
                )
                if lane < top_k:
                    topk_ids[row * top_k + lane] = slot_id
                    topk_weights[row * top_k + lane] = slot_weight
                    if slot_id >= 0 and slot_id < experts:
                        e_val = slot_id
                        r_val = cute.arch.atomic_add(
                            cnt.iterator + slot_id, Int32(1), sem="relaxed", scope="cta"
                        )
            my_e[it] = e_val
            my_r[it] = r_val
        cute.arch.sync_threads()

        padded = Int32(0)
        if thread < experts:
            c = cnt[thread]
            padded = (c + block - 1) // block * block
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

        numel = rows * top_k
        for i in cutlass.range(thread, max_padded, ALIGN_THREADS):
            sorted_ids[i] = numel
        if thread < experts:
            for b in cutlass.range(
                offset[thread] // block, offset[thread + 1] // block
            ):
                expert_ids[b] = thread
        first_unused = offset[experts] // block
        for b in cutlass.range(first_unused + thread, max_blocks, ALIGN_THREADS):
            expert_ids[b] = Int32(-1)
        cute.arch.sync_threads()

        for it in cutlass.range_constexpr(self.max_row_iters):
            e_val = my_e[it]
            if e_val >= 0:
                row = warp + Int32(it * 32)
                sorted_ids[offset[e_val] + my_r[it]] = row * top_k + lane


_fused_topk_align_cache: dict[tuple[int, int, bool, int, int, int], Any] = {}


def _get_fused_topk_align_kernel(
    device_index: int,
    experts: int,
    image: bool,
    block: int,
    top_k: int,
    max_row_iters: int,
) -> Any | None:
    key = (device_index, experts, image, block, top_k, max_row_iters)
    compiled = _fused_topk_align_cache.get(key)
    if compiled is not None:
        return compiled
    if torch.cuda.is_current_stream_capturing():
        return None
    with torch.accelerator.device_index(device_index):
        compiled = cute.compile(
            FusedTopkAlign(experts, image, block, top_k, max_row_iters),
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
    _fused_topk_align_cache[key] = compiled
    return compiled


def fused_topk_align(
    logits: torch.Tensor,
    config: FrontConfig,
    block: int,
    input_ids: torch.Tensor | None = None,
    is_padding: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Single-CTA fused Top-K + SMEM-atomic block alignment for `1 <= rows <= 128`.

    Returns `None` if uncompiled while a CUDA Graph is actively capturing.
    """
    rows, experts = logits.shape
    top_k = config.top_k
    assert 1 <= rows <= FUSED_FAST_ROUTING_MAX_ROWS and logits.dtype == torch.float32
    assert experts <= ALIGN_THREADS and experts % 32 == 0
    assert 1 <= top_k <= 32
    assert logits.is_contiguous()
    device = logits.device
    image = config.bias_vl is not None
    max_row_iters = fused_topk_align_row_iters(rows)
    kernel = _get_fused_topk_align_kernel(
        device.index, experts, image, block, top_k, max_row_iters
    )
    if kernel is None:
        return None
    numel = rows * top_k
    max_padded = max_padded_rows(numel, experts, block)
    max_blocks = (max_padded + block - 1) // block
    topk_ids = torch.empty((rows, top_k), dtype=torch.int32, device=device)
    topk_weights = torch.empty((rows, top_k), dtype=torch.float32, device=device)
    sorted_ids = torch.empty(max_padded, dtype=torch.int32, device=device)
    expert_ids = torch.empty(max_blocks, dtype=torch.int32, device=device)
    total = torch.empty(1, dtype=torch.int32, device=device)
    if image:
        assert input_ids is not None
        assert input_ids.dtype in (torch.int32, torch.int64)
        assert input_ids.numel() >= rows
        ids = input_ids.contiguous()
    else:
        ids = topk_ids
    if is_padding is not None:
        assert is_padding.dtype in (torch.bool, torch.uint8)
        assert is_padding.numel() >= rows
        is_padding = is_padding.contiguous()
    stream = cuda.CUstream(current_stream().cuda_stream)
    kernel(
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
        stream,
    )
    return topk_weights, topk_ids, sorted_ids, expert_ids, total
