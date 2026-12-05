# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NVFP4 rows for the token-parallel MoE all-gather.

A token-parallel layer gathers every rank's rows of the MoE input before the
TP-sharded experts. `pack_rows` quantizes a rank's BF16 rows to NVFP4 codes
(`[T, H/2]` uint8) and row-major E4M3 block scales (`[T, H/16]` float8_e4m3fn)
with the layer's shared `a1_gscale`, followed by the rows' top-k routing (FP32
weights, int32 expert ids): `H / 2 + H / 16 + 8k` bytes per row, rounded up to
16 (~3.5x smaller than BF16, ~1.83x smaller than MXFP8). `unpack_rows` splits
gathered rows in one pass into contiguous NVFP4 codes, scales, and routing for
the routed experts (`FlashInferCuteDSLSm12xExperts`), while optionally
reconstructing MXFP8 or BF16 rows in registers for the shared experts.
"""

from typing import Literal

import torch

from vllm import _custom_ops as ops
from vllm.distributed import get_tp_group
from vllm.distributed.device_communicators.pcie_transport import TransportContext
from vllm.triton_utils import tl, triton

GROUP = 16
MXFP8_GROUP = 32
_GROUPS_PER_PROGRAM = 16
_E2M1_TABLE = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def row_bytes(hidden: int, top_k: int) -> int:
    """Bytes of one packed NVFP4 + routing row."""
    return -(-(hidden // 2 + hidden // GROUP + 8 * top_k) // 16) * 16


def gathers_on_ring(x: torch.Tensor, top_k: int) -> bool:
    """Whether the TP all-gather of `x`'s packed NVFP4 rows should use the
    DMA ring path."""
    router = getattr(get_tp_group().device_communicator, "pcie", None)
    if router is None:
        return False
    world = get_tp_group().world_size
    ctx = TransportContext.current()
    packed_numel = x.shape[0] * world * row_bytes(x.shape[1], top_k) // 2
    if router.use_dma(x, packed_numel, "all_gather", ctx):
        return True
    # Keep packing when a calibrated NCCL dip rejects the smaller packed
    # payload while the ~3.5x larger BF16 payload would still hit the ring.
    ring = router.dma_ring
    return (
        ring is not None
        and ring.supports_sharded(x, packed_numel, min_bytes=ring.sharded_min_bytes)
        and router.use_dma(x, x.numel() * world, "all_gather", ctx)
    )


@triton.jit
def _decode_e2m1(nibble):
    sign = (nibble & 0x08) != 0
    mag = nibble & 0x07
    abs_val = tl.where(
        mag <= 4,
        mag.to(tl.float32) * 0.5,
        tl.where(mag == 5, 3.0, tl.where(mag == 6, 4.0, 6.0)),
    )
    return tl.where(sign, -abs_val, abs_val)


@triton.jit
def _pack_prequant_rows_kernel(
    codes_ptr,
    scales_ptr,
    weights_ptr,
    ids_ptr,
    out_ptr,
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
    byte_cols = group[:, None] * 16 + tl.arange(0, 16)[None, :]
    codes = tl.load(codes_ptr + row * (HIDDEN // 2) + byte_cols, mask=in_row[:, None])
    out_row = out_ptr + row * out_stride
    tl.store(out_row + byte_cols, codes, mask=in_row[:, None])
    scale_cols = group[:, None] * 2 + tl.arange(0, 2)[None, :]
    scales = tl.load(
        scales_ptr + row * (HIDDEN // 16) + scale_cols, mask=in_row[:, None]
    )
    tl.store(out_row + HIDDEN // 2 + scale_cols, scales, mask=in_row[:, None])
    if block == 0:
        k = tl.arange(0, TOP_K_P2)
        routing = (out_row + HIDDEN // 2 + HIDDEN // 16).to(tl.pointer_type(tl.int32))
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
    a1_gscale_ptr,
    shared_out_ptr,
    shared_scales_ptr,
    packed_stride,
    HIDDEN: tl.constexpr,
    TOP_K: tl.constexpr,
    TOP_K_P2: tl.constexpr,
    GROUPS: tl.constexpr,
    SHARED_MODE: tl.constexpr,  # 0: none, 1: mxfp8, 2: bf16
):
    row = tl.program_id(0).to(tl.int64)
    block = tl.program_id(1)
    group = block * GROUPS + tl.arange(0, GROUPS)
    in_row = group < HIDDEN // 32
    byte_cols = group[:, None] * 16 + tl.arange(0, 16)[None, :]
    packed_row = packed_ptr + row * packed_stride

    raw_bytes = tl.load(packed_row + byte_cols, mask=in_row[:, None], other=0)
    tl.store(
        codes_ptr + row * (HIDDEN // 2) + byte_cols, raw_bytes, mask=in_row[:, None]
    )

    s0_u8 = tl.load(packed_row + HIDDEN // 2 + group * 2, mask=in_row, other=0)
    s1_u8 = tl.load(packed_row + HIDDEN // 2 + group * 2 + 1, mask=in_row, other=0)
    tl.store(scales_ptr + row * (HIDDEN // 16) + group * 2, s0_u8, mask=in_row)
    tl.store(scales_ptr + row * (HIDDEN // 16) + group * 2 + 1, s1_u8, mask=in_row)

    if SHARED_MODE != 0:
        inv_gscale = tl.math.div_rn(1.0, tl.load(a1_gscale_ptr).to(tl.float32))
        sf0 = s0_u8.to(tl.float8e4nv, bitcast=True).to(tl.float32) * inv_gscale
        sf1 = s1_u8.to(tl.float8e4nv, bitcast=True).to(tl.float32) * inv_gscale
        sf = tl.where(tl.arange(0, 16)[None, :] < 8, sf0[:, None], sf1[:, None])
        val_lo = _decode_e2m1(raw_bytes & 0x0F) * sf
        val_hi = _decode_e2m1((raw_bytes >> 4) & 0x0F) * sf
        if SHARED_MODE == 1:
            amax = tl.max(tl.maximum(tl.abs(val_lo), tl.abs(val_hi)), axis=1)
            raw = tl.maximum(tl.math.div_rn(amax, 448.0), 1e-30)
            bits = (raw.to(tl.uint32, bitcast=True) + 0x007FFFFF) & 0x7F800000
            multiplier = tl.math.div_rn(1.0, bits.to(tl.float32, bitcast=True))
            c_lo = (
                (val_lo * multiplier[:, None])
                .to(tl.float8e4nv)
                .to(tl.uint8, bitcast=True)
            )
            c_hi = (
                (val_hi * multiplier[:, None])
                .to(tl.float8e4nv)
                .to(tl.uint8, bitcast=True)
            )
            packed_i16 = (c_lo.to(tl.uint16) | (c_hi.to(tl.uint16) << 8)).to(
                tl.int16, bitcast=True
            )
            tl.store(
                shared_out_ptr + row * (HIDDEN // 2) + byte_cols,
                packed_i16,
                mask=in_row[:, None],
            )
            tl.store(
                shared_scales_ptr + row * (HIDDEN // 32) + group,
                (bits >> 23).to(tl.uint8),
                mask=in_row,
            )
        else:
            b_lo = val_lo.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint32)
            b_hi = val_hi.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint32)
            packed_i32 = (b_lo | (b_hi << 16)).to(tl.int32, bitcast=True)
            tl.store(
                shared_out_ptr + row * (HIDDEN // 2) + byte_cols,
                packed_i32,
                mask=in_row[:, None],
            )

    if block == 0:
        k = tl.arange(0, TOP_K_P2)
        routing = (packed_row + HIDDEN // 2 + HIDDEN // 16).to(
            tl.pointer_type(tl.int32)
        )
        weights = tl.load(routing + k, mask=k < TOP_K)
        ids = tl.load(routing + TOP_K + k, mask=k < TOP_K)
        tl.store(
            weights_ptr + row * TOP_K + k,
            weights.to(tl.float32, bitcast=True),
            mask=k < TOP_K,
        )
        tl.store(ids_ptr + row * TOP_K + k, ids, mask=k < TOP_K)


def _quantize_nvfp4_cpu(
    x: torch.Tensor, a1_gscale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """CPU reference NVFP4 quantizer matching `scaled_fp4_quant`."""
    rows, hidden = x.shape
    gscale = a1_gscale.reshape(-1)[:1].float()
    groups = x.float().reshape(rows, hidden // GROUP, GROUP)
    sf_f32 = (groups.abs().amax(dim=-1) / 6.0 * gscale).clamp(max=448.0)
    scales = sf_f32.to(torch.float8_e4m3fn)
    eff_scale = scales.float() / gscale
    norm = torch.where(
        eff_scale[..., None] > 0,
        groups / eff_scale[..., None],
        torch.zeros_like(groups),
    )
    mag = norm.abs()
    q_idx = torch.zeros_like(mag, dtype=torch.uint8)
    q_idx = torch.where((mag > 0.25) & (mag < 0.75), 1, q_idx)
    q_idx = torch.where((mag >= 0.75) & (mag <= 1.25), 2, q_idx)
    q_idx = torch.where((mag > 1.25) & (mag < 1.75), 3, q_idx)
    q_idx = torch.where((mag >= 1.75) & (mag <= 2.5), 4, q_idx)
    q_idx = torch.where((mag > 2.5) & (mag < 3.5), 5, q_idx)
    q_idx = torch.where((mag >= 3.5) & (mag <= 5.0), 6, q_idx)
    q_idx = torch.where(mag > 5.0, 7, q_idx)
    nibbles = q_idx | ((norm < 0).to(torch.uint8) << 3)
    nibbles = nibbles.reshape(rows, hidden // 2, 2)
    codes = (nibbles[..., 0] | (nibbles[..., 1] << 4)).contiguous()
    return codes, scales.contiguous()


def _dequantize_nvfp4_cpu(
    codes: torch.Tensor, scales: torch.Tensor, a1_gscale: torch.Tensor
) -> torch.Tensor:
    rows, packed_k = codes.shape
    hidden = packed_k * 2
    lut = torch.tensor(_E2M1_TABLE, dtype=torch.float32, device=codes.device)
    lo = codes & 0x0F
    hi = (codes >> 4) & 0x0F
    nibs = torch.stack((lo, hi), dim=-1).reshape(rows, hidden // GROUP, GROUP)
    vals = lut[(nibs & 0x07).long()] * torch.where((nibs & 0x08) != 0, -1.0, 1.0)
    sf = scales.view(torch.float8_e4m3fn).float() / a1_gscale.reshape(-1)[:1].float()
    return (vals * sf[..., None]).reshape(rows, hidden)


def pack_prequant_rows(
    codes: torch.Tensor,
    scales: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
) -> torch.Tensor:
    """Pack pre-quantized NVFP4 codes `[T, H/2]` (uint8), row-major E4M3 scales
    `[T, H/16]`, and routing (`[T, k]` FP32 weights, int32 ids) into BF16 rows
    `[T, row_bytes / 2]` for the token-parallel all-gather."""
    rows, packed_k = codes.shape
    hidden = packed_k * 2
    top_k = topk_ids.shape[1]
    assert codes.dtype == torch.uint8 and codes.is_contiguous()
    assert hidden % 64 == 0
    scales_u8 = scales.view(torch.uint8).reshape(rows, hidden // GROUP)
    assert scales_u8.is_contiguous()
    assert topk_weights.dtype == torch.float32 and topk_ids.dtype == torch.int32
    assert topk_weights.is_contiguous() and topk_ids.is_contiguous()
    assert topk_weights.shape == topk_ids.shape == (rows, top_k)

    stride = row_bytes(hidden, top_k)
    out = torch.empty((rows, stride), dtype=torch.uint8, device=codes.device)
    if rows:
        if codes.is_cuda:
            grid = (rows, triton.cdiv(hidden // MXFP8_GROUP, _GROUPS_PER_PROGRAM))
            _pack_prequant_rows_kernel[grid](
                codes,
                scales_u8,
                topk_weights,
                topk_ids,
                out,
                out.stride(0),
                HIDDEN=hidden,
                TOP_K=top_k,
                TOP_K_P2=triton.next_power_of_2(top_k),
                GROUPS=_GROUPS_PER_PROGRAM,
            )
        else:
            out.zero_()
            scale_end = packed_k + hidden // GROUP
            out[:, :packed_k] = codes
            out[:, packed_k:scale_end] = scales_u8
            out[:, scale_end : scale_end + 4 * top_k] = topk_weights.view(
                torch.uint8
            ).reshape(rows, 4 * top_k)
            out[:, scale_end + 4 * top_k : scale_end + 8 * top_k] = topk_ids.view(
                torch.uint8
            ).reshape(rows, 4 * top_k)
    return out.view(torch.bfloat16)


def pack_rows(
    x: torch.Tensor,
    a1_gscale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
) -> torch.Tensor:
    """Quantize `x [T, H]` (BF16) to NVFP4 with `a1_gscale` and pack with
    routing into BF16 rows `[T, row_bytes / 2]`."""
    rows, hidden = x.shape
    assert x.dtype == torch.bfloat16 and x.stride(1) == 1 and hidden % 64 == 0
    if rows == 0:
        return torch.empty(
            (0, row_bytes(hidden, topk_ids.shape[1]) // 2),
            dtype=torch.bfloat16,
            device=x.device,
        )
    gscale = a1_gscale.reshape(-1)[:1]
    if x.is_cuda:
        codes, scales = ops.scaled_fp4_quant(x, gscale, is_sf_swizzled_layout=False)
    else:
        codes, scales = _quantize_nvfp4_cpu(x, gscale)
    return pack_prequant_rows(codes, scales, topk_weights, topk_ids)


def unpack_rows(
    packed: torch.Tensor,
    hidden: int,
    top_k: int,
    a1_gscale: torch.Tensor | None = None,
    *,
    shared_format: Literal["none", "mxfp8", "bf16"] = "mxfp8",
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    tuple[torch.Tensor, torch.Tensor] | torch.Tensor | None,
]:
    """Unpack gathered NVFP4 rows into contiguous routed-expert inputs
    (`codes [N, H/2]` uint8, `scales [N, H/16]` float8_e4m3fn), routing
    (`weights [N, k]` fp32, `ids [N, k]` int32), and optional shared-expert
    input (`(mxfp8_codes, mxfp8_scales)`, `bf16` tensor, or `None`)."""
    assert hidden % 64 == 0
    rows = packed.shape[0]
    raw = packed.view(torch.uint8)
    assert raw.shape[1] == row_bytes(hidden, top_k) and raw.stride(1) == 1
    if shared_format != "none" and a1_gscale is None:
        raise ValueError("a1_gscale is required when reconstructing shared input")

    device = packed.device
    codes = torch.empty((rows, hidden // 2), dtype=torch.uint8, device=device)
    scales = torch.empty(
        (rows, hidden // GROUP), dtype=torch.float8_e4m3fn, device=device
    )
    weights = torch.empty((rows, top_k), dtype=torch.float32, device=device)
    ids = torch.empty((rows, top_k), dtype=torch.int32, device=device)

    shared_out: tuple[torch.Tensor, torch.Tensor] | torch.Tensor | None
    if shared_format == "mxfp8":
        shared_codes = torch.empty(
            (rows, hidden), dtype=torch.float8_e4m3fn, device=device
        )
        shared_scales = torch.empty(
            (rows, hidden // MXFP8_GROUP), dtype=torch.uint8, device=device
        )
        shared_out = (shared_codes, shared_scales)
        shared_mode = 1
    elif shared_format == "bf16":
        shared_bf16 = torch.empty((rows, hidden), dtype=torch.bfloat16, device=device)
        shared_out = shared_bf16
        shared_mode = 2
    else:
        shared_out = None
        shared_mode = 0

    if rows == 0:
        return codes, scales, weights, ids, shared_out

    if packed.is_cuda:
        gscale_ptr = codes if a1_gscale is None else a1_gscale.reshape(-1)[:1]
        if shared_mode == 1:
            assert isinstance(shared_out, tuple)
            shared_ptr = shared_out[0].view(torch.uint8).view(torch.int16)
            shared_scales_ptr = shared_out[1]
        elif shared_mode == 2:
            assert isinstance(shared_out, torch.Tensor)
            shared_ptr = shared_out.view(torch.int32)
            shared_scales_ptr = codes
        else:
            shared_ptr = codes
            shared_scales_ptr = codes
        grid = (rows, triton.cdiv(hidden // MXFP8_GROUP, _GROUPS_PER_PROGRAM))
        _unpack_rows_kernel[grid](
            raw,
            codes,
            scales.view(torch.uint8),
            weights,
            ids,
            gscale_ptr,
            shared_ptr,
            shared_scales_ptr,
            raw.stride(0),
            HIDDEN=hidden,
            TOP_K=top_k,
            TOP_K_P2=triton.next_power_of_2(top_k),
            GROUPS=_GROUPS_PER_PROGRAM,
            SHARED_MODE=shared_mode,
        )
        return codes, scales, weights, ids, shared_out

    packed_k = hidden // 2
    scale_end = packed_k + hidden // GROUP
    codes.copy_(raw[:, :packed_k])
    scales.view(torch.uint8).copy_(raw[:, packed_k:scale_end])
    routing = raw[:, scale_end : scale_end + 8 * top_k].contiguous().view(torch.int32)
    weights.copy_(routing[:, :top_k].view(torch.float32))
    ids.copy_(routing[:, top_k:])
    if shared_mode != 0:
        assert a1_gscale is not None
        deq = _dequantize_nvfp4_cpu(codes, scales, a1_gscale)
        if shared_mode == 1:
            assert isinstance(shared_out, tuple)
            groups = deq.reshape(rows, hidden // MXFP8_GROUP, MXFP8_GROUP)
            raw_scale = torch.clamp_min(groups.abs().amax(dim=-1) / 448.0, 1e-30)
            bits = (raw_scale.view(torch.int32) + 0x007FFFFF) & 0x7F800000
            mxfp8_codes = (groups / bits.view(torch.float32)[..., None]).to(
                torch.float8_e4m3fn
            )
            shared_out[0].copy_(mxfp8_codes.reshape(rows, hidden))
            shared_out[1].copy_((bits >> 23).to(torch.uint8))
        else:
            assert isinstance(shared_out, torch.Tensor)
            shared_out.copy_(deq.to(torch.bfloat16))
    return codes, scales, weights, ids, shared_out
