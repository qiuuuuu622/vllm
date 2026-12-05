# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MXFP8 rows for the token-parallel MoE all-gather.

A token-parallel layer gathers every rank's rows of the MoE input before the
TP-sharded experts. `pack_rows` turns a rank's rows into their MXFP8 codes and
UE8M0 scales of 32 columns, by the Humming experts' activation rule (scale
`2^ceil(log2(max(max|x| / 448, 1e-30)))`, codes rounded to nearest E4M3),
followed by the rows' top-k routing (FP32 weights, int32 expert ids): `H +
H / 32 + 8k` bytes per row, rounded up to 16, in place of `2H`. `unpack_rows`
splits gathered rows into contiguous codes, scale bytes and routing, which the
experts and the shared expert take as their input in place of quantizing it.
"""

import torch

from vllm.distributed import get_tp_group
from vllm.distributed.device_communicators.pcie_transport import TransportContext
from vllm.triton_utils import tl, triton

GROUP = 32
_GROUPS_PER_PROGRAM = 16


def row_bytes(hidden: int, top_k: int) -> int:
    """Bytes of one packed row."""
    return -(-(hidden + hidden // GROUP + 8 * top_k) // 16) * 16


def gathers_on_ring(x: torch.Tensor, top_k: int) -> bool:
    """Whether the TP all-gather of `x`'s packed rows should use the MXFP8
    path. Smaller gathers keep BF16 rows, and with them the experts'
    small-batch kernels that take BF16 activations."""
    router = getattr(get_tp_group().device_communicator, "pcie", None)
    if router is None:
        return False
    world = get_tp_group().world_size
    ctx = TransportContext.current()
    packed_numel = x.shape[0] * world * row_bytes(x.shape[1], top_k) // 2
    if router.use_dma(x, packed_numel, "all_gather", ctx):
        return True
    # Keep packing when a calibrated NCCL dip rejects the smaller packed
    # payload while the ~2x larger BF16 payload would still hit the ring.
    ring = router.dma_ring
    return (
        ring is not None
        and ring.supports_sharded(x, packed_numel, min_bytes=ring.sharded_min_bytes)
        and router.use_dma(x, x.numel() * world, "all_gather", ctx)
    )


@triton.jit
def _pack_rows_kernel(
    x_ptr,
    weights_ptr,
    ids_ptr,
    out_ptr,
    x_stride,
    out_stride,
    HIDDEN: tl.constexpr,
    TOP_K: tl.constexpr,
    TOP_K_P2: tl.constexpr,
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
        k = tl.arange(0, TOP_K_P2)
        routing = (out_row + HIDDEN + HIDDEN // 32).to(tl.pointer_type(tl.int32))
        weights = tl.load(weights_ptr + row * TOP_K + k, mask=k < TOP_K)
        ids = tl.load(ids_ptr + row * TOP_K + k, mask=k < TOP_K)
        tl.store(routing + k, weights.to(tl.int32, bitcast=True), mask=k < TOP_K)
        tl.store(routing + TOP_K + k, ids, mask=k < TOP_K)


@triton.jit
def _unpack_rows_kernel(
    packed_ptr,
    codes_ptr,
    scales_ptr,
    weights_ptr,
    ids_ptr,
    packed_stride,
    HIDDEN: tl.constexpr,
    TOP_K: tl.constexpr,
    TOP_K_P2: tl.constexpr,
    GROUPS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    block = tl.program_id(1)
    group = block * GROUPS + tl.arange(0, GROUPS)
    in_row = group < HIDDEN // 32
    cols = group[:, None] * 32 + tl.arange(0, 32)[None, :]
    packed_row = packed_ptr + row * packed_stride
    codes = tl.load(packed_row + cols, mask=in_row[:, None])
    tl.store(codes_ptr + row * HIDDEN + cols, codes, mask=in_row[:, None])
    exponents = tl.load(packed_row + HIDDEN + group, mask=in_row)
    tl.store(scales_ptr + row * (HIDDEN // 32) + group, exponents, mask=in_row)
    if block == 0:
        k = tl.arange(0, TOP_K_P2)
        routing = (packed_row + HIDDEN + HIDDEN // 32).to(tl.pointer_type(tl.int32))
        weights = tl.load(routing + k, mask=k < TOP_K)
        ids = tl.load(routing + TOP_K + k, mask=k < TOP_K)
        tl.store(
            weights_ptr + row * TOP_K + k,
            weights.to(tl.float32, bitcast=True),
            mask=k < TOP_K,
        )
        tl.store(ids_ptr + row * TOP_K + k, ids, mask=k < TOP_K)


@triton.jit
def _quantize_mxfp8_rows_kernel(
    x_ptr,
    codes_ptr,
    scales_ptr,
    x_stride,
    HIDDEN: tl.constexpr,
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
    tl.store(codes_ptr + row * HIDDEN + cols, codes, mask=in_row[:, None])
    tl.store(
        scales_ptr + row * (HIDDEN // 32) + group,
        (bits >> 23).to(tl.uint8),
        mask=in_row,
    )


def quantize_mxfp8_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize `x [T, H]` (BF16) to contiguous E4M3 codes `[T, H]` and UE8M0
    scale bytes `[T, H / 32]` matching Humming's MXFP8 activation rule."""
    rows, hidden = x.shape
    assert x.dtype == torch.bfloat16 and x.stride(1) == 1 and hidden % GROUP == 0
    codes = torch.empty((rows, hidden), dtype=torch.float8_e4m3fn, device=x.device)
    scales = torch.empty((rows, hidden // GROUP), dtype=torch.uint8, device=x.device)
    if rows:
        grid = (rows, triton.cdiv(hidden // GROUP, _GROUPS_PER_PROGRAM))
        _quantize_mxfp8_rows_kernel[grid](
            x,
            codes.view(torch.uint8),
            scales,
            x.stride(0),
            HIDDEN=hidden,
            GROUPS=_GROUPS_PER_PROGRAM,
        )
    return codes, scales


def pack_rows(
    x: torch.Tensor, topk_weights: torch.Tensor, topk_ids: torch.Tensor
) -> torch.Tensor:
    """`x [T, H]` (BF16) and its rows' routing (`[T, k]` FP32 weights and int32
    expert ids) as packed rows, viewed as BF16 `[T, row_bytes / 2]` for the BF16
    all-gather paths."""
    rows, hidden = x.shape
    top_k = topk_ids.shape[1]
    assert x.dtype == torch.bfloat16 and x.stride(1) == 1 and hidden % GROUP == 0
    assert topk_weights.dtype == torch.float32 and topk_ids.dtype == torch.int32
    assert topk_weights.is_contiguous() and topk_ids.is_contiguous()
    assert topk_weights.shape == topk_ids.shape == (rows, top_k)
    out = torch.empty(
        (rows, row_bytes(hidden, top_k)), dtype=torch.uint8, device=x.device
    )
    if rows:
        grid = (rows, triton.cdiv(hidden // GROUP, _GROUPS_PER_PROGRAM))
        _pack_rows_kernel[grid](
            x,
            topk_weights,
            topk_ids,
            out,
            x.stride(0),
            out.stride(0),
            HIDDEN=hidden,
            TOP_K=top_k,
            TOP_K_P2=triton.next_power_of_2(top_k),
            GROUPS=_GROUPS_PER_PROGRAM,
        )
    return out.view(torch.bfloat16)


def unpack_rows(
    packed: torch.Tensor, hidden: int, top_k: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The MXFP8 rows of packed rows, `[N, H]` E4M3 codes and `[N, H / 32]`
    UE8M0 scale bytes (row-major, as compact MXFP8 scales and as Humming's
    group scales, four groups to an int32 low byte first), and their routing
    (`[N, k]` FP32 weights, int32 expert ids)."""
    rows = packed.shape[0]
    raw = packed.view(torch.uint8)
    assert raw.shape[1] == row_bytes(hidden, top_k) and raw.stride(1) == 1
    device = packed.device
    codes = torch.empty((rows, hidden), dtype=torch.float8_e4m3fn, device=device)
    scales = torch.empty((rows, hidden // GROUP), dtype=torch.uint8, device=device)
    weights = torch.empty((rows, top_k), dtype=torch.float32, device=device)
    ids = torch.empty((rows, top_k), dtype=torch.int32, device=device)
    if rows:
        grid = (rows, triton.cdiv(hidden // GROUP, _GROUPS_PER_PROGRAM))
        _unpack_rows_kernel[grid](
            raw,
            codes.view(torch.uint8),
            scales,
            weights,
            ids,
            raw.stride(0),
            HIDDEN=hidden,
            TOP_K=top_k,
            TOP_K_P2=triton.next_power_of_2(top_k),
            GROUPS=_GROUPS_PER_PROGRAM,
        )
    return codes, scales, weights, ids
