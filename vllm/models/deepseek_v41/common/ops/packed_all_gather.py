# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Coalesced dim-0 row all-gather for DeepSeek-V4.1 token-parallel attention.

Packs multiple same-layer tensors (e.g. `kv` / `window_kv` and compressor
`latent`) into a single contiguous dim-0 all-gather so small per-layer gathers
halve collective launches and cross PCIe DMA ring payload thresholds.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from vllm.distributed.parallel_state import GroupCoordinator

_BYTE_ALIGN = 16


def _align_up(value: int, alignment: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def _can_pack_rows_directly(tensors: Sequence[torch.Tensor]) -> bool:
    first = tensors[0]
    if first.dim() < 1:
        return False
    dtype = first.dtype
    tail = first.shape[1:]
    return all(
        t.dim() >= 1 and t.dtype == dtype and t.shape[1:] == tail for t in tensors
    )


def _all_gather_same_row_layout(
    group: GroupCoordinator, tensors: list[torch.Tensor]
) -> list[torch.Tensor]:
    world = group.world_size
    tail = tensors[0].shape[1:]
    row_counts = [int(t.shape[0]) for t in tensors]
    total_rows = sum(row_counts)
    if total_rows == 0:
        return [t.new_empty((0, *tail)) for t in tensors]

    packed = torch.cat(tensors, dim=0)
    gathered = group.all_gather(packed, dim=0)
    per_rank = gathered.view(world, total_rows, *tail)
    return [
        part.reshape(world * rows, *tail).contiguous()
        for part, rows in zip(per_rank.split(row_counts, dim=1), row_counts)
    ]


def _all_gather_byte_packed(
    group: GroupCoordinator, tensors: list[torch.Tensor]
) -> list[torch.Tensor]:
    world = group.world_size
    offsets: list[tuple[int, int]] = []
    cursor = 0
    for tensor in tensors:
        nbytes = int(tensor.nbytes)
        offsets.append((cursor, nbytes))
        cursor = _align_up(cursor + nbytes, _BYTE_ALIGN)

    if cursor == 0:
        return [t.new_empty((int(t.shape[0]) * world, *t.shape[1:])) for t in tensors]

    device = tensors[0].device
    all_aligned = all(
        nbytes == 0
        or (
            nbytes % _BYTE_ALIGN == 0
            and (tensor.storage_offset() * tensor.element_size()) % 8 == 0
        )
        for tensor, (_, nbytes) in zip(tensors, offsets)
    )
    if all_aligned:
        # 16-byte aligned payloads use 8-byte word cat/unpack instead of
        # 1-byte uint8 copies (and skip zero-initializing the full buffer).
        packed_words = torch.cat(
            [
                tensor.reshape(-1).view(torch.int64)
                for tensor, (_, nbytes) in zip(tensors, offsets)
                if nbytes
            ],
            dim=0,
        )
        gathered_i64 = (
            group.all_gather(packed_words.view(torch.bfloat16), dim=0)
            .view(torch.int64)
            .view(world, cursor // 8)
        )
        outputs: list[torch.Tensor] = []
        for tensor, (off, nbytes) in zip(tensors, offsets):
            out_shape = (int(tensor.shape[0]) * world, *tensor.shape[1:])
            if nbytes == 0:
                outputs.append(tensor.new_empty(out_shape))
            else:
                outputs.append(
                    gathered_i64[:, off // 8 : (off + nbytes) // 8]
                    .contiguous()
                    .view(tensor.dtype)
                    .reshape(out_shape)
                )
        return outputs

    packed_bytes = torch.zeros(cursor, dtype=torch.uint8, device=device)
    for tensor, (off, nbytes) in zip(tensors, offsets):
        if nbytes:
            packed_bytes[off : off + nbytes].copy_(tensor.reshape(-1).view(torch.uint8))

    # View as BF16 words so copy-engine PCIe DMA ring accepts the 1D gather.
    gathered_bytes = (
        group.all_gather(packed_bytes.view(torch.bfloat16), dim=0)
        .view(torch.uint8)
        .view(world, cursor)
    )
    outputs = []
    for tensor, (off, nbytes) in zip(tensors, offsets):
        out_shape = (int(tensor.shape[0]) * world, *tensor.shape[1:])
        if nbytes == 0:
            outputs.append(tensor.new_empty(out_shape))
        else:
            outputs.append(
                gathered_bytes[:, off : off + nbytes]
                .contiguous()
                .view(tensor.dtype)
                .reshape(out_shape)
            )
    return outputs


def all_gather_coalesced_rows(
    group: GroupCoordinator,
    tensors: Sequence[torch.Tensor],
) -> list[torch.Tensor]:
    """All-gather each tensor along dim 0 using a single group collective.

    Preserves exact `[rank_0, rank_1, ..., rank_{W-1}]` dim-0 ordering for
    every input tensor, including mismatched row counts across inputs.
    """
    if not tensors:
        return []
    contigs = [t.contiguous() for t in tensors]
    if group.world_size == 1:
        return contigs
    if len(contigs) == 1:
        return [group.all_gather(contigs[0], dim=0)]
    if _can_pack_rows_directly(contigs):
        return _all_gather_same_row_layout(group, contigs)
    return _all_gather_byte_packed(group, contigs)
