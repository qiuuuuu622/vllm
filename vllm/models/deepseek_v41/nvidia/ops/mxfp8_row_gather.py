# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MXFP8 rows for the token-parallel MoE all-gather.

A token-parallel layer gathers every rank's rows of the MoE input before the
TP-sharded experts. `pack_rows` turns a rank's rows into their MXFP8 codes and
UE8M0 scales of 32 columns, by the Humming experts' activation rule (scale
`2^ceil(log2(max(max|x| / 448, 1e-30)))`, codes rounded to nearest E4M3),
followed by the rows' FP32 router logits: `H + H / 32 + 4E` bytes per row in
place of `2H`. `unpack_rows` expands gathered rows back to BF16, which is exact
(an E4M3 code times a power of two is a BF16), so the experts requantize them
to the same codes, and returns the router logits beside them.
"""

import torch

from vllm.distributed import get_tp_group
from vllm.triton_utils import tl, triton

GROUP = 32
_GROUPS_PER_PROGRAM = 16


def row_bytes(hidden: int, experts: int) -> int:
    """Bytes of one packed row."""
    return hidden + hidden // GROUP + 4 * experts


def gathers_on_ring(x: torch.Tensor, experts: int) -> bool:
    """Whether the TP all-gather of `x`'s packed rows runs on the PCIe DMA ring,
    the path whose time follows the bytes. Smaller gathers keep BF16 rows, and
    with them the experts' small-batch kernels that take BF16 activations."""
    ring = getattr(get_tp_group().device_communicator, "int8_ar_comm", None)
    if ring is None:
        return False
    world = get_tp_group().world_size
    return ring.should_use_sharded(
        x, x.shape[0] * world * row_bytes(x.shape[1], experts) // 2
    )


@triton.jit
def _pack_rows_kernel(
    x_ptr,
    logits_ptr,
    out_ptr,
    x_stride,
    logits_stride,
    out_stride,
    HIDDEN: tl.constexpr,
    EXPERTS: tl.constexpr,
    EXPERTS_P2: tl.constexpr,
    GROUPS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    block = tl.program_id(1)
    group = block * GROUPS + tl.arange(0, GROUPS)
    in_row = group < HIDDEN // 32
    cols = group[:, None] * 32 + tl.arange(0, 32)[None, :]
    x = tl.load(x_ptr + row * x_stride + cols, mask=in_row[:, None], other=0.0).to(
        tl.float32
    )
    amax = tl.max(tl.abs(x), axis=1)
    raw = tl.maximum(tl.math.div_rn(amax, 448.0), 1e-30)
    bits = (raw.to(tl.uint32, bitcast=True) + 0x007FFFFF) & 0x7F800000
    multiplier = tl.math.div_rn(1.0, bits.to(tl.float32, bitcast=True))
    codes = (x * multiplier[:, None]).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
    out_row = out_ptr + row * out_stride
    tl.store(out_row + cols, codes, mask=in_row[:, None])
    tl.store(out_row + HIDDEN + group, (bits >> 23).to(tl.uint8), mask=in_row)
    if block == 0:
        expert = tl.arange(0, EXPERTS_P2)
        logits = tl.load(
            logits_ptr + row * logits_stride + expert, mask=expert < EXPERTS
        )
        logits_out = (out_row + HIDDEN + HIDDEN // 32).to(tl.pointer_type(tl.float32))
        tl.store(logits_out + expert, logits, mask=expert < EXPERTS)


@triton.jit
def _unpack_rows_kernel(
    packed_ptr,
    x_ptr,
    logits_ptr,
    packed_stride,
    x_stride,
    logits_stride,
    HIDDEN: tl.constexpr,
    EXPERTS: tl.constexpr,
    EXPERTS_P2: tl.constexpr,
    GROUPS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    block = tl.program_id(1)
    group = block * GROUPS + tl.arange(0, GROUPS)
    in_row = group < HIDDEN // 32
    cols = group[:, None] * 32 + tl.arange(0, 32)[None, :]
    packed_row = packed_ptr + row * packed_stride
    codes = tl.load(packed_row + cols, mask=in_row[:, None], other=0)
    values = codes.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    exponent = tl.load(packed_row + HIDDEN + group, mask=in_row, other=0)
    scale = (exponent.to(tl.uint32) << 23).to(tl.float32, bitcast=True)
    tl.store(
        x_ptr + row * x_stride + cols,
        (values * scale[:, None]).to(tl.bfloat16),
        mask=in_row[:, None],
    )
    if block == 0:
        expert = tl.arange(0, EXPERTS_P2)
        logits_in = (packed_row + HIDDEN + HIDDEN // 32).to(tl.pointer_type(tl.float32))
        logits = tl.load(logits_in + expert, mask=expert < EXPERTS)
        tl.store(
            logits_ptr + row * logits_stride + expert, logits, mask=expert < EXPERTS
        )


def pack_rows(x: torch.Tensor, router_logits: torch.Tensor) -> torch.Tensor:
    """`x [T, H]` (BF16) and its FP32 router logits `[T, E]` as packed rows,
    viewed as BF16 `[T, row_bytes / 2]` for the BF16 all-gather paths."""
    rows, hidden = x.shape
    experts = router_logits.shape[1]
    assert x.dtype == torch.bfloat16 and x.stride(1) == 1 and hidden % GROUP == 0
    assert router_logits.dtype == torch.float32 and router_logits.stride(1) == 1
    assert router_logits.shape[0] == rows
    width = row_bytes(hidden, experts)
    assert width % 16 == 0
    out = torch.empty((rows, width), dtype=torch.uint8, device=x.device)
    if rows:
        groups = hidden // GROUP
        grid = (rows, triton.cdiv(groups, _GROUPS_PER_PROGRAM))
        _pack_rows_kernel[grid](
            x,
            router_logits,
            out,
            x.stride(0),
            router_logits.stride(0),
            out.stride(0),
            HIDDEN=hidden,
            EXPERTS=experts,
            EXPERTS_P2=triton.next_power_of_2(experts),
            GROUPS=_GROUPS_PER_PROGRAM,
        )
    return out.view(torch.bfloat16)


def unpack_rows(
    packed: torch.Tensor, hidden: int, experts: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """The BF16 rows `[N, H]` and FP32 router logits `[N, E]` of packed rows."""
    rows = packed.shape[0]
    raw = packed.view(torch.uint8)
    assert raw.shape[1] == row_bytes(hidden, experts) and raw.stride(1) == 1
    x = torch.empty((rows, hidden), dtype=torch.bfloat16, device=packed.device)
    logits = torch.empty((rows, experts), dtype=torch.float32, device=packed.device)
    if rows:
        groups = hidden // GROUP
        grid = (rows, triton.cdiv(groups, _GROUPS_PER_PROGRAM))
        _unpack_rows_kernel[grid](
            raw,
            x,
            logits,
            raw.stride(0),
            x.stride(0),
            logits.stride(0),
            HIDDEN=hidden,
            EXPERTS=experts,
            EXPERTS_P2=triton.next_power_of_2(experts),
            GROUPS=_GROUPS_PER_PROGRAM,
        )
    return x, logits
