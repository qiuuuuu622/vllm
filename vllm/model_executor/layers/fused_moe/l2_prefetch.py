# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefetch the weights the next GEMM reads into L2 while an EP all-to-all runs.

Decode dispatch and combine move a few MB per rank but take tens of µs, and the
memory bandwidth sits idle meanwhile. A few CTAs on a side stream issue TMA
`cp.async.bulk.prefetch.L2` for the leading bytes of the tensors the next
weight-bound GEMM reads, so it starts with part of its weights already in L2.
MoE GEMMs walk experts in order, so the leading bytes are the first ones read.
The prefetch only moves data into the cache: outputs are unchanged.
"""

from collections.abc import Iterable
from itertools import pairwise

import torch

from vllm.model_executor.kernels.l2_prefetch import L2Prefetch
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import is_non_overlapping_and_dense

# Share of L2 the prefetch may fill, leaving room for activations.
_L2_SHARE = 0.7
# Bytes per prefetch instruction and CTAs issuing them: the all-to-all
# kernels leave a few SMs idle, and a CTA of one warp fits beside theirs.
_CHUNK_BYTES = 64 << 10
_PROGRAMS = 12


@triton.jit
def _l2_prefetch_kernel(base_ptr, num_bytes, CHUNK: tl.constexpr, LANES: tl.constexpr):
    lanes = tl.arange(0, LANES)
    step = tl.num_programs(0).to(tl.int64) * LANES * CHUNK
    first = (tl.program_id(0) * LANES + lanes).to(tl.int64) * CHUNK
    for start in range(0, num_bytes, step):
        offset = start + first
        size = tl.where(offset < num_bytes, tl.minimum(num_bytes - offset, CHUNK), 0)
        tl.inline_asm_elementwise(
            "{ .reg .pred p; setp.gt.s32 p, $2, 0; "
            "@p cp.async.bulk.prefetch.L2.global [$1], $2; mov.u32 $0, 0; }",
            "=r,l,r",
            [base_ptr + offset, size.to(tl.int32)],
            dtype=tl.int32,
            is_pure=False,
            pack=1,
        )


def _byte_view(tensor: object) -> torch.Tensor | None:
    """The bytes of a gapless CUDA tensor in address order, including permuted
    views such as the transposed weights FP8 GEMMs read."""
    if (
        not isinstance(tensor, torch.Tensor)
        or not tensor.is_cuda
        or tensor.numel() == 0
        or not is_non_overlapping_and_dense(tensor)
    ):
        return None
    size = tensor.element_size()
    return torch.empty(0, dtype=torch.uint8, device=tensor.device).set_(
        tensor.untyped_storage(),
        tensor.storage_offset() * size,
        (tensor.numel() * size,),
        (1,),
    )


class L2Prefetcher:
    """Prefetch tensor prefixes on a side stream forked from the current one.

    `fork` must be paired with `join` on the stream that forked, before the
    data dependency it hides ends (or before CUDA graph capture ends).
    """

    def __init__(self, device: torch.device):
        props = torch.cuda.get_device_properties(device)
        self.budget = int(props.L2_cache_size * _L2_SHARE)
        self.stream = torch.cuda.Stream(device)

    @staticmethod
    def supported() -> bool:
        # TMA bulk prefetch needs SM90 or newer.
        return current_platform.is_cuda() and current_platform.has_device_capability(90)

    def fork(self, tensors: Iterable[object], table: L2Prefetch | None = None) -> bool:
        """Prefetch the leading bytes of the CUDA tensors among `tensors`, in
        proportion to their sizes, up to the L2 budget, then all of `table`
        (counted against the budget first). Returns whether anything was
        launched."""
        views = [v for t in tensors if (v := _byte_view(t)) is not None]
        total = sum(v.numel() for v in views)
        table_bytes = table.nbytes if table is not None else 0
        share = min(1.0, max(self.budget - table_bytes, 0) / total) if total else 0.0
        launches = [
            (view, num_bytes)
            for view in views
            if (num_bytes := int(view.numel() * share) // 16 * 16)
        ]
        if not launches and table_bytes == 0:
            return False
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            for view, num_bytes in launches:
                _l2_prefetch_kernel[(_PROGRAMS,)](
                    view, num_bytes, CHUNK=_CHUNK_BYTES, LANES=32, num_warps=1
                )
            if table is not None and table_bytes:
                table.launch()
        return True

    def join(self) -> None:
        torch.cuda.current_stream().wait_stream(self.stream)


_prefetchers: dict[int, L2Prefetcher] = {}


def get_l2_prefetcher() -> L2Prefetcher | None:
    """The process-wide prefetcher for the current device, or None where TMA
    bulk prefetch is unavailable."""
    if not L2Prefetcher.supported():
        return None
    index = torch.accelerator.current_device_index()
    if index not in _prefetchers:
        _prefetchers[index] = L2Prefetcher(torch.device("cuda", index))
    return _prefetchers[index]


def prefetch_next_attention(layers: Iterable[torch.nn.Module]) -> None:
    """Stage each MoE layer's next attention projections (and EPLB routing
    tables, when present) in L2 while its EP combine runs."""
    for layer, next_layer in pairwise(layers):
        shared = getattr(
            getattr(getattr(layer, "mlp", None), "experts", None),
            "shared_experts",
            None,
        )
        next_attn = getattr(next_layer, "self_attn", None)
        if shared is not None and next_attn is not None:
            shared.prefetch_after = (next_attn,)
            next_eplb = getattr(
                getattr(getattr(next_layer, "mlp", None), "experts", None),
                "eplb_state",
                None,
            )
            if next_eplb is not None:
                shared.prefetch_after_eplb = next_eplb
