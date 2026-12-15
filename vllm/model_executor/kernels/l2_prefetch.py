# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bulk L2 prefetch of fixed device memory regions (SM90 and newer).

Decode steps of a few rows leave DRAM idle while latency-bound kernels run
(all-reduces, routing, attention), and then read each weight in a short GEMM
that cannot reach full bandwidth. Prefetching the weights a later part of the
step reads moves that DRAM traffic into the idle stretches. `L2Prefetch`
holds a table of 64 KiB chunks of 16-byte aligned regions, built once;
`launch` issues one `cp.async.bulk.prefetch.L2` per chunk from one small
grid, returns as soon as they are issued and is CUDA-graph safe.
"""

from collections.abc import Iterable

import torch

from vllm.triton_utils import tl, triton

import os

CHUNK_BYTES = 1 << 16
# D16 Target 3: default 32 chunks (2 MiB/CTA, 1 warp: 15.9 us issue, 87.5% DRAM,
# zero short-window regression across C=22..86 us on M=12..288 vs 59 us at _BLOCK=128).
_BLOCK = 32


def resolve_l2_prefetch_block_and_warps(
    block_kb: int | None = None,
) -> tuple[int, int]:
    """Resolve `(BLOCK_CHUNKS, num_warps)` from `VLLM_D16_L2_PREFETCH_BLOCK_KB`.

    Each chunk is `CHUNK_BYTES = 64 KiB`:
      - `256 KiB`  -> `BLOCK=4,   num_warps=1`
      - `512 KiB`  -> `BLOCK=8,   num_warps=1`
      - `1024 KiB` -> `BLOCK=16,  num_warps=1` (1 MiB/SM, 9.6 us issue)
      - `2048 KiB` -> `BLOCK=32,  num_warps=1` (default, 2 MiB/SM, 15.9 us issue, 87.5% DRAM)
      - `4096 KiB` -> `BLOCK=64,  num_warps=2` (4 MiB/SM, 30.3 us issue, max Track 1B win)
      - `8192 KiB` or `0` -> `BLOCK=128, num_warps=4` (legacy 8 MiB/SM, 59 us issue)
    """
    if block_kb is None:
        try:
            from vllm import envs

            block_kb = int(getattr(envs, "VLLM_D16_L2_PREFETCH_BLOCK_KB", 2048))
        except Exception:
            block_kb = int(os.getenv("VLLM_D16_L2_PREFETCH_BLOCK_KB", "2048"))
    if block_kb <= 0:
        return 128, 4
    raw_chunks = max(4, min(128, block_kb // 64))
    # Round up to power-of-two Triton BLOCK in {4, 8, 16, 32, 64, 128}.
    block = 1 << (raw_chunks - 1).bit_length()
    block = max(4, min(128, block))
    warps = 1 if block <= 32 else (2 if block == 64 else 4)
    return block, warps


@triton.jit
def _l2_prefetch_kernel(addrs, sizes, num_chunks, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < num_chunks
    addr = tl.load(addrs + offs, mask=mask, other=0)
    size = tl.load(sizes + offs, mask=mask, other=0)
    tl.inline_asm_elementwise(
        "{ .reg .pred p; setp.ne.b32 p, $2, 0; "
        "@p cp.async.bulk.prefetch.L2.global [$1], $2; mov.u32 $0, 0; }",
        "=r,l,r",
        [addr, size],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


class L2Prefetch:
    """Prefetches the storages of `tensors` (each counted once) into L2."""

    def __init__(self, tensors: Iterable[torch.Tensor], device: torch.device):
        regions: dict[tuple[int, int], None] = {}
        for tensor in tensors:
            if tensor.numel() == 0:
                continue
            storage = tensor.untyped_storage()
            storage_start = storage.data_ptr()
            storage_end = (storage_start + storage.nbytes()) & ~15
            if tensor.is_contiguous():
                raw_start = tensor.data_ptr()
                raw_end = raw_start + tensor.numel() * tensor.element_size()
                base = max(storage_start, raw_start & ~15)
                end = min(storage_end, (raw_end + 15) & ~15)
            else:
                base = storage_start
                end = storage_end
            nbytes = end - base
            if nbytes > 0:
                regions[(base, nbytes)] = None
        addrs: list[int] = []
        sizes: list[int] = []
        for base, nbytes in regions:
            for offset in range(0, nbytes, CHUNK_BYTES):
                addrs.append(base + offset)
                sizes.append(min(CHUNK_BYTES, nbytes - offset))
        self.nbytes = sum(sizes)
        self.num_chunks = len(addrs)
        self._addrs = torch.tensor(addrs, dtype=torch.int64, device=device)
        self._sizes = torch.tensor(sizes, dtype=torch.int32, device=device)
        self._block, self._num_warps = resolve_l2_prefetch_block_and_warps()

    def launch(
        self,
        *,
        block_chunks: int | None = None,
        num_warps: int | None = None,
    ) -> None:
        if self.num_chunks:
            blk = self._block if block_chunks is None else int(block_chunks)
            nw = (
                self._num_warps
                if num_warps is None
                else int(num_warps)
            )
            if block_chunks is not None and num_warps is None:
                nw = 1 if blk <= 32 else (2 if blk == 64 else 4)
            _l2_prefetch_kernel[(triton.cdiv(self.num_chunks, blk),)](
                self._addrs,
                self._sizes,
                self.num_chunks,
                BLOCK=blk,
                num_warps=nw,
            )
