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

CHUNK_BYTES = 1 << 16
_BLOCK = 128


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
        storages: dict[int, int] = {}
        for tensor in tensors:
            storage = tensor.untyped_storage()
            if storage.nbytes():
                storages[storage.data_ptr()] = storage.nbytes()
        addrs: list[int] = []
        sizes: list[int] = []
        for base, nbytes in storages.items():
            # Regions start 16-byte aligned (allocator blocks); a trailing
            # partial 16 bytes is left out.
            nbytes -= nbytes % 16
            for offset in range(0, nbytes, CHUNK_BYTES):
                addrs.append(base + offset)
                sizes.append(min(CHUNK_BYTES, nbytes - offset))
        self.nbytes = sum(sizes)
        self.num_chunks = len(addrs)
        self._addrs = torch.tensor(addrs, dtype=torch.int64, device=device)
        self._sizes = torch.tensor(sizes, dtype=torch.int32, device=device)

    def launch(self) -> None:
        if self.num_chunks:
            _l2_prefetch_kernel[(triton.cdiv(self.num_chunks, _BLOCK),)](
                self._addrs, self._sizes, self.num_chunks, BLOCK=_BLOCK
            )
