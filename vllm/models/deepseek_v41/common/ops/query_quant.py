# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


import torch

import vllm.envs as envs
from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation,
    get_input_quant_key,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton


@triton.jit
def _norm_row(x, weight, row, stride, eps, SIZE: tl.constexpr, BLOCK: tl.constexpr):
    cols = tl.arange(0, BLOCK)
    w = tl.load(weight + cols, cols < SIZE, 0).to(tl.float32)
    values = tl.load(x + row * stride + cols, cols < SIZE, 0).to(tl.float32)
    rrms = tl.rsqrt(tl.sum(values * values, 0) / SIZE + eps)
    return values * rrms * w


@triton.jit
def mxfp8_scale_offset(row, group, GROUPS: tl.constexpr):
    """F8_128x4: [row/128, group/4, row%32, row%128/32, group%4]."""
    offset = (row // 128 * triton.cdiv(GROUPS, 4) + group // 4) * 512
    return offset + row % 32 * 16 + row % 128 // 32 * 4 + group % 4


def mxfp8_scale_bytes(tokens: int, width: int) -> int:
    """Bytes of F8_128x4 scales for `tokens` rows of `width` MXFP8 values."""
    return triton.cdiv(tokens, 128) * 128 * triton.cdiv(width // 32, 4) * 4


def _q_kv_norm_mxfp8_enabled() -> bool:
    # VLLM_PREFILL_QUANT_FUSION
    if not envs.VLLM_PREFILL_QUANT_FUSION:
        return False
    return envs.VLLM_DSV41_Q_KV_NORM_MXFP8


_Q_KV_NORM_1LAUNCH_WARMED_KEYS: set[tuple[int, int, int, torch.dtype, bool]] = set()


def _cuda_device_index(device: torch.device) -> int:
    if device.index is not None:
        return int(device.index)
    return torch.accelerator.current_device_index() if device.type == "cuda" else 0


@triton.jit(do_not_specialize=["num_tokens", "m_pad", "q_stride", "kv_stride"])
def _q_kv_norm_quant_1launch_kernel(
    q,
    kv,
    qw,
    kvw,
    qo,
    kvo,
    scales,
    num_tokens,
    m_pad,
    q_stride,
    kv_stride,
    eps,
    Q_SIZE: tl.constexpr,
    KV_SIZE: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_KV: tl.constexpr,
    KV_ROWS: tl.constexpr,
    B12X_ZERO_SCALE_127: tl.constexpr,
):
    """D26-B: Single-launch fused Q norm+MXFP8 quant + multi-row dedicated KV
    RMSNorm (`BLOCK_KV=512`, `KV_ROWS=4`).

    Eliminates 75% masked-out threads and dead padding CTAs on the KV half of
    `_q_kv_norm_quant_kernel`, reuses `kvw` 4x in registers, applies
    `evict_first` to streaming Prefill `qr`/`kv`/`qo`, and keeps exact
    `num_warps=8` Q tree reduction for 0-ULP bitwise parity.
    """
    pid = tl.program_id(0).to(tl.int64)
    q_grid = ((num_tokens + 127) // 128).to(tl.int64) * 128
    if pid < q_grid:
        row = pid
        cols_q = tl.arange(0, BLOCK_Q)
        groups = tl.arange(0, BLOCK_Q // 32)
        if row < num_tokens:
            w_q = tl.load(qw + cols_q, cols_q < Q_SIZE, 0).to(tl.float32)
            v_q = tl.load(
                q + row * q_stride + cols_q,
                cols_q < Q_SIZE,
                0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            rrms_q = tl.rsqrt(tl.sum(v_q * v_q, 0) / Q_SIZE + eps)
            y_q = (v_q * rrms_q * w_q).to(q.dtype.element_ty).to(tl.float32)
            grouped = tl.reshape(y_q, (BLOCK_Q // 32, 32))
            amax = tl.max(tl.abs(grouped), 1)
            normalized = amax * (1.0 / 448.0)
            bits = normalized.to(tl.uint32, bitcast=True)
            exponent = (bits >> 23) & 255
            mantissa = bits & 0x7FFFFF
            if B12X_ZERO_SCALE_127:
                sf = tl.minimum(exponent + (mantissa != 0).to(tl.uint32), 254)
                sf = tl.where(amax <= 0.0, 127, sf)
            else:
                bump = (mantissa != 0) & ~((exponent == 0) & (mantissa <= 0x400000))
                sf = tl.minimum(exponent + bump, 254)
                sf = tl.where(normalized <= 0, 0, sf)
            inv_bits = tl.where((sf == 0) | (sf >= 255), 0, (254 - sf) << 23)
            inv_scale = inv_bits.to(tl.float32, bitcast=True)
            quantized = tl.reshape(grouped * inv_scale[:, None], (BLOCK_Q,))
            tl.store(
                qo + row * Q_SIZE + cols_q,
                quantized,
                cols_q < Q_SIZE,
                eviction_policy="evict_first",
            )
        elif row < m_pad:
            tl.store(
                qo + row * Q_SIZE + cols_q,
                tl.zeros((BLOCK_Q,), dtype=tl.float32),
                cols_q < Q_SIZE,
                eviction_policy="evict_first",
            )
            sf = tl.full((BLOCK_Q // 32,), 127, tl.uint32)
        else:
            sf = tl.full((BLOCK_Q // 32,), 0, tl.uint32)
        padded_groups: tl.constexpr = triton.cdiv(Q_SIZE // 32, 4) * 4
        sf = tl.where(groups < Q_SIZE // 32, sf, 0)
        offsets = mxfp8_scale_offset(row, groups, Q_SIZE // 32)
        tl.store(scales + offsets, sf, groups < padded_groups)
    else:
        kv_pid = pid - q_grid
        rows = kv_pid * KV_ROWS + tl.arange(0, KV_ROWS)
        valid_r = rows < num_tokens
        cols_kv = tl.arange(0, BLOCK_KV)
        valid_c = cols_kv < KV_SIZE
        mask = valid_r[:, None] & valid_c[None, :]
        w_kv = tl.load(kvw + cols_kv, mask=valid_c, other=0.0).to(tl.float32)
        v_kv = tl.load(
            kv + rows[:, None] * kv_stride + cols_kv[None, :],
            mask=mask,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        rrms_kv = tl.rsqrt(tl.sum(v_kv * v_kv, axis=1) / KV_SIZE + eps)
        tl.store(
            kvo + rows[:, None] * KV_SIZE + cols_kv[None, :],
            v_kv * rrms_kv[:, None] * w_kv[None, :],
            mask=mask,
        )


@triton.jit(do_not_specialize=["num_tokens", "m_pad"])
def _q_kv_norm_quant_kernel(
    q,
    kv,
    qw,
    kvw,
    qo,
    kvo,
    scales,
    num_tokens,
    m_pad,
    q_stride,
    kv_stride,
    eps,
    Q_SIZE: tl.constexpr,
    KV_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
    LAUNCH_PDL: tl.constexpr,
    TRIGGER_FIRST: tl.constexpr,
    B12X_ZERO_SCALE_127: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    if LAUNCH_PDL:
        if TRIGGER_FIRST:
            tl.extra.cuda.gdc_launch_dependents()
        tl.extra.cuda.gdc_wait()
        if not TRIGGER_FIRST:
            tl.extra.cuda.gdc_launch_dependents()
    if tl.program_id(1) == 0:
        groups = tl.arange(0, BLOCK // 32)
        if row < num_tokens:
            y = _norm_row(q, qw, row, q_stride, eps, Q_SIZE, BLOCK)
            # Preserve the materialized normalization output's rounding boundary.
            y = y.to(q.dtype.element_ty).to(tl.float32)
            grouped = tl.reshape(y, (BLOCK // 32, 32))
            amax = tl.max(tl.abs(grouped), 1)
            normalized = amax * (1.0 / 448.0)
            bits = normalized.to(tl.uint32, bitcast=True)
            exponent = (bits >> 23) & 255
            mantissa = bits & 0x7FFFFF
            if B12X_ZERO_SCALE_127:
                sf = tl.minimum(exponent + (mantissa != 0).to(tl.uint32), 254)
                sf = tl.where(amax <= 0.0, 127, sf)
            else:
                bump = (mantissa != 0) & ~((exponent == 0) & (mantissa <= 0x400000))
                sf = tl.minimum(exponent + bump, 254)
                sf = tl.where(normalized <= 0, 0, sf)
            inv_bits = tl.where((sf == 0) | (sf >= 255), 0, (254 - sf) << 23)
            inv_scale = inv_bits.to(tl.float32, bitcast=True)
            quantized = tl.reshape(grouped * inv_scale[:, None], (BLOCK,))
            tl.store(qo + row * Q_SIZE + cols, quantized, cols < Q_SIZE)
        elif row < m_pad:
            tl.store(
                qo + row * Q_SIZE + cols,
                tl.zeros((BLOCK,), dtype=tl.float32),
                cols < Q_SIZE,
            )
            sf = tl.full((BLOCK // 32,), 127, tl.uint32)
        else:
            sf = tl.full((BLOCK // 32,), 0, tl.uint32)
        padded_groups: tl.constexpr = triton.cdiv(Q_SIZE // 32, 4) * 4
        sf = tl.where(groups < Q_SIZE // 32, sf, 0)
        offsets = mxfp8_scale_offset(row, groups, Q_SIZE // 32)
        tl.store(scales + offsets, sf, groups < padded_groups)
    elif row < num_tokens:
        y = _norm_row(kv, kvw, row, kv_stride, eps, KV_SIZE, BLOCK)
        tl.store(kvo + row * KV_SIZE + cols, y, cols < KV_SIZE)


def fused_q_kv_rmsnorm_quant(
    qr: torch.Tensor,
    kv: torch.Tensor,
    q_weight: torch.Tensor,
    kv_weight: torch.Tensor,
    eps: float,
    early_trigger: bool = False,
    *,
    qo_out: torch.Tensor | None = None,
    scales_out: torch.Tensor | None = None,
    kv_out: torch.Tensor | None = None,
    pad_m16: bool = False,
    b12x_zero_scale_127: bool = False,
) -> tuple[QuantizedActivation, torch.Tensor]:
    """Normalize Q/KV and quantize Q with `F8_128x4` swizzled MXFP8 scales.
    Supports optional pre-allocated output slices and OPT16 M16 zero-pad so
    split-overlap `attn.wq_b` and `indexer.wq_b` share one contiguous buffer."""
    assert qr.ndim == kv.ndim == 2 and qr.shape[0] == kv.shape[0]
    assert qr.stride(-1) == kv.stride(-1) == 1
    assert q_weight.is_contiguous() and kv_weight.is_contiguous()
    assert qr.shape[1] % 32 == 0
    tokens, q_size = int(qr.shape[0]), int(qr.shape[1])
    kv_size = int(kv.shape[1])
    m_pad = tokens
    if (
        pad_m16
        and tokens > 0
        and (tokens % 16) != 0
        and qr.is_cuda
        and not torch.compiler.is_compiling()
        and not torch.cuda.is_current_stream_capturing()
    ):
        from vllm.model_executor.kernels.linear.mxfp8.b12x import (
            _m16_zeropad_enabled,
        )

        if _m16_zeropad_enabled():
            m_pad = (tokens + 15) & ~15
    if qo_out is None:
        qo_full = torch.empty(
            (m_pad, q_size), dtype=torch.float8_e4m3fn, device=qr.device
        )
    else:
        assert (
            qo_out.ndim == 2
            and qo_out.shape[0] >= m_pad
            and qo_out.shape[1] == q_size
            and qo_out.dtype == torch.float8_e4m3fn
            and qo_out.is_contiguous()
        )
        qo_full = qo_out[:m_pad]
    if kv_out is None:
        kvo = torch.empty(kv.shape, dtype=kv.dtype, device=kv.device)
    else:
        assert (
            kv_out.shape == kv.shape
            and kv_out.dtype == kv.dtype
            and kv_out.is_contiguous()
        )
        kvo = kv_out
    padded_tokens = triton.cdiv(tokens, 128) * 128
    req_scale_bytes = mxfp8_scale_bytes(tokens, q_size)
    if scales_out is None:
        scales = torch.empty(req_scale_bytes, dtype=torch.uint8, device=qr.device)
    else:
        assert (
            scales_out.ndim == 1
            and scales_out.numel() >= req_scale_bytes
            and scales_out.dtype == torch.uint8
            and scales_out.is_contiguous()
        )
        scales = scales_out[:req_scale_bytes]
    if tokens:
        capturing = torch.cuda.is_current_stream_capturing() if qr.is_cuda else False
        warm_key = (
            _cuda_device_index(qr.device),
            q_size,
            kv_size,
            qr.dtype,
            bool(b12x_zero_scale_127),
        )
        if (
            envs.VLLM_PREFILL_POST_GEMM_QUANT
            and tokens >= 1024
            and qr.is_cuda
            and q_size <= 2048
            and kv_size <= 1024
            and not torch.compiler.is_compiling()
            and (
                not capturing
                or (
                    envs.VLLM_MXFP8_CUBLAS_IN_CUDAGRAPH
                    and warm_key in _Q_KV_NORM_1LAUNCH_WARMED_KEYS
                )
            )
        ):
            block_q = triton.next_power_of_2(q_size)
            block_kv = triton.next_power_of_2(kv_size)
            kv_rows = 4
            grid = (padded_tokens + triton.cdiv(tokens, kv_rows),)
            _q_kv_norm_quant_1launch_kernel[grid](
                qr,
                kv,
                q_weight,
                kv_weight,
                qo_full,
                kvo,
                scales,
                tokens,
                m_pad,
                qr.stride(0),
                kv.stride(0),
                eps,
                Q_SIZE=q_size,
                BLOCK_Q=block_q,
                KV_SIZE=kv_size,
                BLOCK_KV=block_kv,
                KV_ROWS=kv_rows,
                B12X_ZERO_SCALE_127=b12x_zero_scale_127,
                num_warps=8 if block_q >= 2048 else 4,
            )
            if not capturing:
                _Q_KV_NORM_1LAUNCH_WARMED_KEYS.add(warm_key)
        else:
            block = triton.next_power_of_2(max(q_size, kv_size))
            launch_pdl = current_platform.is_arch_support_pdl()
            _q_kv_norm_quant_kernel[(padded_tokens, 2)](
                qr,
                kv,
                q_weight,
                kv_weight,
                qo_full,
                kvo,
                scales,
                tokens,
                m_pad,
                qr.stride(0),
                kv.stride(0),
                eps,
                q_size,
                kv_size,
                block,
                launch_pdl,
                launch_pdl and early_trigger,
                b12x_zero_scale_127,
                num_warps=8 if block >= 2048 else 4,
                launch_pdl=launch_pdl,
            )
    if m_pad > tokens:
        from vllm.model_executor.kernels.linear.mxfp8.b12x import (
            _attach_m16_padded_2d,
        )

        qo = qo_full[:tokens]
        _attach_m16_padded_2d(qo, qo_full, scales_clean=True)
    else:
        qo = qo_full[:tokens]
    return QuantizedActivation(qo, scales, qr.dtype, qr.shape, kMxfp8Dynamic), kvo


def is_b12x_query_quant_consumer(linears: list[torch.nn.Module]) -> bool:
    from vllm.model_executor.kernels.linear.mxfp8.b12x import (
        B12xMxfp8LinearKernel,
    )

    return bool(linears) and all(
        type(getattr(getattr(linear, "quant_method", None), "kernel", None))
        is B12xMxfp8LinearKernel
        and getattr(linear, "b12x_mxfp8_packed_weight", None) is not None
        and not getattr(linear, "requires_unquantized_input", False)
        for linear in linears
    )


def can_fuse_query_quant(linears: list[torch.nn.Module]) -> bool:
    """Require all local projections to use the same `F8_128x4` MXFP8 ABI."""
    if not current_platform.is_cuda():
        return False
    from vllm.model_executor.kernels.linear.mxfp8.flashinfer import (
        FlashInferCutedslMxfp8LinearKernel,
        FlashInferCutlassMxfp8LinearKernel,
    )
    from vllm.model_executor.kernels.linear.mxfp8.pytorch import (
        TorchMxFp8LinearKernel,
    )

    if all(
        get_input_quant_key(linear) == kMxfp8Dynamic
        and type(getattr(getattr(linear, "quant_method", None), "kernel", None))
        in (
            FlashInferCutedslMxfp8LinearKernel,
            FlashInferCutlassMxfp8LinearKernel,
            TorchMxFp8LinearKernel,
        )
        for linear in linears
    ):
        return True
    if (
        current_platform.is_device_capability_family(120)
        and _q_kv_norm_mxfp8_enabled()
        and is_b12x_query_quant_consumer(linears)
    ):
        for linear in linears:
            packed = getattr(linear, "b12x_mxfp8_packed_weight", None)
            if (
                packed is None
                or getattr(packed, "in_features", None)
                != getattr(packed, "padded_in_features", None)
                or int(getattr(packed, "in_features", 0)) % 128 != 0
            ):
                return False
        return True
    return False
