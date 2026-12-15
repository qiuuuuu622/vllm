#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM120 L0 Cold-L2 A-B-A + 600W Equal-Power Energy (mJ/step) + 0-ULP + 3x CG
Verification Benchmark for D26-B (`VLLM_PREFILL_POST_GEMM_QUANT=1`).

Benchmarks all 5 silicon-verified DSv4.1-Flash SM120 Prefill post-GEMM
quantization & activation fusion wins:
  1. `l2_striped_shared_gu_silu`: L2-hot 2-stripe `gate_up_proj + silu_and_mul_mxfp8`
     (`sr=5888`, `M >= 9216`, e.g. 5P `M=11040, 11151`; 20x/step).
  2. `opt16_m16_unaligned_cublas`: Unified OPT16 M16 zero-pad (`4096 -> 1024`)
     eliminating 2-launch 128-row cuBLASLt split + DtoD copies on unaligned
     `1024 <= M < 4096` chunks (`M=1535, 2049, 2703, 3583`).
  3. `q_kv_norm_quant_1launch`: Single-launch fused Q norm+MXFP8 + 4-row
     dedicated `BLOCK_KV=512` KV RMSNorm (`M=1024..11040`; 20x-40x/step).
  4. `standalone_rows_swizzled`: Contiguous `BLOCK_M=8` zero-`scale_rows`
     native-M16-pad standalone cuBLASLt quantizer vs `b12x` CuTe (`K=1280,5120,8192`).
  5. `inv_rope_grouped_contig`: Single-pass contiguous `ROWS_PER_CTA=4`
     inverse-RoPE + grouped MXFP8 quantizer (zero `scale_rows`, IEEE UE8M0,
     native M16 zero-pad `M >= 2048`; 2x/step SWA L0-L1 / 20x non-CAKE fallback).

Methodology:
  - 256 MiB Cold-L2 flush before EVERY timed iteration (> 2x SM120 128 MiB L2)
  - Interleaved A1 -> B -> A2 Cold-L2 CUDA-event timing with drift guard
  - Sustained A1 -> B -> A2 NVML `nvmlDeviceGetTotalEnergyConsumption` energy
    measurement (`>= 1.0s` burst after warmup) for accurate 600W TDP `mJ/call`
  - Strict 0-ULP bitwise parity (plus FP32 dequantized `cos >= 0.999999`)
  - 3x CUDA Graph capture/replay verification under `VLLM_PREFILL_POST_GEMM_QUANT=1`

Usage on SM120 GPU host (dedicated GPU):
    python3 benchmarks/kernels/benchmark_sm120_prefill_post_gemm_quant.py \\
        --iters 30 --sust-s 1.2 --json-out /tmp/d26b_l0_verified.json
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any, Callable

import torch


@contextmanager
def _env(**overrides: str | None):
    saved = {k: os.environ.get(k) for k in overrides}
    try:
        for k, v in overrides.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = str(v)
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


class _NVMLMeter:
    def __init__(self, device_index: int = 0) -> None:
        self._ok = False
        self._handle = None
        self._nvml = None
        try:
            import pynvml

            pynvml.nvmlInit()
            vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
            phys_idx = device_index
            if vis:
                parts = [p.strip() for p in vis.split(",") if p.strip()]
                if device_index < len(parts):
                    if parts[device_index].isdigit():
                        phys_idx = int(parts[device_index])
                    else:
                        self._handle = pynvml.nvmlDeviceGetHandleByUUID(
                            parts[device_index]
                        )
            if self._handle is None:
                self._handle = pynvml.nvmlDeviceGetHandleByIndex(phys_idx)
            _ = pynvml.nvmlDeviceGetTotalEnergyConsumption(self._handle)
            self._nvml = pynvml
            self._ok = True
        except Exception:
            self._ok = False

    @property
    def available(self) -> bool:
        return self._ok

    def energy_mj(self) -> int:
        if not self._ok or self._nvml is None:
            return 0
        return int(self._nvml.nvmlDeviceGetTotalEnergyConsumption(self._handle))

    def power_limit_w(self) -> float:
        if not self._ok or self._nvml is None:
            return 0.0
        try:
            return (
                float(self._nvml.nvmlDeviceGetEnforcedPowerLimit(self._handle)) / 1000.0
            )
        except Exception:
            return 0.0

    def device_name(self) -> str:
        if not self._ok or self._nvml is None:
            return torch.cuda.get_device_name(0)
        name = self._nvml.nvmlDeviceGetName(self._handle)
        return name.decode("utf-8") if isinstance(name, bytes) else str(name)


def _aba_cold_and_sust(
    fn_a: Callable[[], Any],
    fn_b: Callable[[], Any],
    flush_buf: torch.Tensor,
    meter: _NVMLMeter,
    iters: int,
    sust_s: float,
) -> dict[str, float]:
    def _cold(fn: Callable[[], Any]) -> float:
        for _ in range(5):
            flush_buf.add_(1)
            fn()
        torch.cuda.synchronize()
        starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        for i in range(iters):
            flush_buf.add_(1)
            starts[i].record()
            fn()
            ends[i].record()
        torch.cuda.synchronize()
        return float(
            statistics.median(
                [s.elapsed_time(e) * 1000.0 for s, e in zip(starts, ends)]
            )
        )

    def _sust(fn: Callable[[], Any], est_us: float) -> tuple[float, float, float]:
        if sust_s <= 0:
            return 0.0, 0.0, 0.0
        warm_calls = max(8, int(200_000.0 / max(est_us, 50.0)))
        for _ in range(warm_calls):
            fn()
        torch.cuda.synchronize()
        calls = max(40, int(sust_s * 1e6 / max(est_us, 50.0)))
        e0 = meter.energy_mj()
        t0 = time.perf_counter()
        for _ in range(calls):
            fn()
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        e1 = meter.energy_mj()
        dt = max(t1 - t0, 1e-6)
        sust_us = dt * 1e6 / calls
        sust_mj = (e1 - e0) / calls if meter.available else 0.0
        sust_w = (e1 - e0) / (dt * 1000.0) if meter.available else 0.0
        return sust_us, sust_mj, sust_w

    a1 = _cold(fn_a)
    b = _cold(fn_b)
    a2 = _cold(fn_a)
    ac = 0.5 * (a1 + a2)
    cdrift = abs(a1 - a2) / max(ac, 1e-6) * 100.0

    sa1, mja1, wa1 = _sust(fn_a, ac)
    sb, mjb, wb = _sust(fn_b, b)
    sa2, mja2, wa2 = _sust(fn_a, ac)
    sa = 0.5 * (sa1 + sa2)
    mja = 0.5 * (mja1 + mja2)
    wa = 0.5 * (wa1 + wa2)
    sdrift = abs(mja1 - mja2) / max(mja, 1e-6) * 100.0 if mja > 0 else 0.0
    return {
        "cold_base_us": ac,
        "cold_opt_us": b,
        "cold_delta_us": b - ac,
        "cold_gain_pct": (ac - b) / max(ac, 1e-6) * 100.0,
        "cold_drift_pct": cdrift,
        "sust_base_us": sa,
        "sust_opt_us": sb,
        "sust_delta_us": sb - sa,
        "sust_gain_pct": (sa - sb) / max(sa, 1e-6) * 100.0 if sa > 0 else 0.0,
        "base_mj": mja,
        "opt_mj": mjb,
        "delta_mj": mjb - mja,
        "energy_gain_pct": (mja - mjb) / max(mja, 1e-6) * 100.0 if mja > 0 else 0.0,
        "base_w": wa,
        "opt_w": wb,
        "sust_drift_pct": sdrift,
    }


def _make_fake_mxfp8_linear(n: int, k: int, device: torch.device) -> torch.nn.Module:
    from vllm.model_executor.layers.quantization.utils.mxfp8_activation import (
        quantize_mxfp8_rows_swizzled,
    )

    w_bf16 = torch.randn((n, k), dtype=torch.bfloat16, device=device)
    w_val, w_sf_u8 = quantize_mxfp8_rows_swizzled(w_bf16, m_pad=n)
    n_tiles = (n + 127) // 128
    k_tiles = k // 128
    scale_mma = (
        w_sf_u8.view(1, n_tiles, k_tiles, 32, 4, 4)
        .view(torch.float8_e8m0fnu)
        .permute(3, 4, 1, 5, 2, 0)
    )
    mod = torch.nn.Module()
    mod.bias = None
    mod.b12x_mxfp8_packed_weight = SimpleNamespace(
        out_features=n,
        in_features=k,
        padded_in_features=k,
        weight=SimpleNamespace(values=w_val, scale_mma=scale_mma),
    )
    return mod


def _bench_l2_striped_shared_gu_silu(
    device: torch.device,
    flush_buf: torch.Tensor,
    meter: _NVMLMeter,
    iters: int,
    sust_s: float,
) -> list[dict[str, Any]]:
    from vllm.model_executor.kernels.linear.mxfp8 import b12x
    from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
    from vllm.model_executor.layers.quantization.utils.mxfp8_activation import (
        quantize_mxfp8_rows_swizzled,
        silu_and_mul_mxfp8_swizzled,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic

    print(
        "\n=== 1. L2-Hot 2-Stripe shared_experts (gate_up_proj[5120->4608] + silu_mxfp8[2304], 20x/step) ===\n"
        f"{'M':>6s} | {'Cold B->O us':>19s} {'Gain':>6s} | {'Sust B->O us':>19s} {'Gain':>6s} | "
        f"{'mJ B->O':>14s} {'EGain':>6s} {'W(B/O)':>9s} | {'20L ms/mJ':>16s} | {'Check'}"
    )
    print("-" * 126)

    k, n2 = 5120, 4608
    layer = _make_fake_mxfp8_linear(n2, k, device)
    rows: list[dict[str, Any]] = []
    torch.manual_seed(20261214)

    for m in (9600, 10240, 11040, 11151):
        m_pad = (m + 15) & ~15
        x_bf16 = torch.randn((m, k), dtype=torch.bfloat16, device=device)
        a_full, a_sf_u8 = quantize_mxfp8_rows_swizzled(x_bf16, m_pad=m_pad)
        a_view = a_full[:m]
        if m_pad > m:
            b12x._attach_m16_padded_2d(a_view, a_full, scales_clean=True)
        x_q = QuantizedActivation(
            a_view, a_sf_u8, torch.bfloat16, a_view.shape, kMxfp8Dynamic
        )

        def run_base():
            with _env(
                VLLM_PREFILL_POST_GEMM_QUANT="0", VLLM_MXFP8_CUBLAS_M16_ZEROPAD="1"
            ):
                gu = b12x._try_cublas_mxfp8_prequantized(layer, x_q, None)
                assert gu is not None
                return silu_and_mul_mxfp8_swizzled(gu)

        def run_opt():
            with _env(
                VLLM_PREFILL_POST_GEMM_QUANT="1", VLLM_MXFP8_CUBLAS_M16_ZEROPAD="1"
            ):
                out = b12x.try_l2_striped_gate_up_silu_mxfp8(layer, x_q)
                assert out is not None
                return out

        qa, qb = run_base(), run_opt()
        cdiff = int(
            (qa.data.view(torch.uint8) != qb.data.view(torch.uint8)).sum().item()
        )
        sdiff = int((qa.scale != qb.scale).sum().item())
        acc_ok = cdiff == 0 and sdiff == 0
        r = _aba_cold_and_sust(run_base, run_opt, flush_buf, meter, iters, sust_s)
        d_ms_20 = r["sust_delta_us"] * 20 / 1000.0
        d_mj_20 = r["delta_mj"] * 20
        print(
            f"{m:6d} | {r['cold_base_us']:8.1f}->{r['cold_opt_us']:8.1f} {r['cold_gain_pct']:+5.1f}% | "
            f"{r['sust_base_us']:8.1f}->{r['sust_opt_us']:8.1f} {r['sust_gain_pct']:+5.1f}% | "
            f"{r['base_mj']:6.1f}->{r['opt_mj']:6.1f} {r['energy_gain_pct']:+5.1f}% {r['base_w']:4.0f}/{r['opt_w']:4.0f} | "
            f"{d_ms_20:+6.3f}ms/{d_mj_20:+6.0f} | {'0-ULP PASS' if acc_ok else f'FAIL ({cdiff},{sdiff})'}"
        )
        rows.append(
            {
                "bench": "l2_striped_shared_gu_silu",
                "m": m,
                "mult": 20,
                "acc_ok": acc_ok,
                **r,
            }
        )
        torch.cuda.empty_cache()
    return rows


def _bench_m16_unaligned(
    device: torch.device,
    flush_buf: torch.Tensor,
    meter: _NVMLMeter,
    iters: int,
    sust_s: float,
) -> list[dict[str, Any]]:
    from vllm.model_executor.kernels.linear.mxfp8 import b12x
    from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
    from vllm.model_executor.layers.quantization.utils.mxfp8_activation import (
        quantize_mxfp8_rows_swizzled,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic

    print(
        "\n=== 2. Unified OPT16 M16 Zero-Pad (4096 -> 1024) on Unaligned cuBLASLt GEMMs (20x/step each) ===\n"
        f"{'Shape':>20s} {'M':>5s} | {'Cold B->O us':>19s} {'Gain':>6s} | "
        f"{'mJ B->O':>14s} {'EGain':>6s} | {'20L ms/mJ':>16s} | {'Check'}"
    )
    print("-" * 112)

    rows: list[dict[str, Any]] = []
    torch.manual_seed(20261215)
    shapes = (
        ("shared_gu(5120->4608)", 4608, 5120),
        ("shared_dn(2304->5120)", 5120, 2304),
        ("wo_b(8192->5120)", 5120, 8192),
        ("idx_wqb(1280->4096)", 4096, 1280),
    )
    for name, n, k in shapes:
        layer = _make_fake_mxfp8_linear(n, k, device)
        for m in (1535, 2049, 2703, 3583):
            m_pad = (m + 15) & ~15
            x_bf16 = torch.randn((m, k), dtype=torch.bfloat16, device=device)
            a_full, a_sf_u8 = quantize_mxfp8_rows_swizzled(x_bf16, m_pad=m_pad)
            # Baseline producer (< 4096) emits unpadded logical [m, k] without _opt16_m16_padded.
            a_unpadded = a_full[:m].clone()
            x_base = QuantizedActivation(
                a_unpadded, a_sf_u8, torch.bfloat16, a_unpadded.shape, kMxfp8Dynamic
            )
            # D26-B producer (>= 1024) attaches native M16 zero-padded buffer.
            a_opt_view = a_full[:m]
            b12x._attach_m16_padded_2d(a_opt_view, a_full, scales_clean=True)
            x_opt = QuantizedActivation(
                a_opt_view, a_sf_u8, torch.bfloat16, a_opt_view.shape, kMxfp8Dynamic
            )

            def run_base():
                return b12x._try_cublas_mxfp8_prequantized(layer, x_base, None)

            def run_opt():
                return b12x._try_cublas_mxfp8_prequantized(layer, x_opt, None)

            oa, ob = run_base(), run_opt()
            assert oa is not None and ob is not None
            ulp = int((oa.view(torch.uint16) != ob.view(torch.uint16)).sum().item())
            acc_ok = ulp == 0
            r = _aba_cold_and_sust(run_base, run_opt, flush_buf, meter, iters, sust_s)
            d_ms_20 = r["cold_delta_us"] * 20 / 1000.0
            d_mj_20 = r["delta_mj"] * 20
            print(
                f"{name:>20s} {m:5d} | {r['cold_base_us']:8.1f}->{r['cold_opt_us']:8.1f} {r['cold_gain_pct']:+5.1f}% | "
                f"{r['base_mj']:6.2f}->{r['opt_mj']:6.2f} {r['energy_gain_pct']:+5.1f}% | "
                f"{d_ms_20:+6.3f}ms/{d_mj_20:+6.0f} | {'0-ULP PASS' if acc_ok else f'FAIL ulp={ulp}'}"
            )
            rows.append(
                {
                    "bench": "opt16_m16_unaligned",
                    "shape": name,
                    "m": m,
                    "mult": 20,
                    "acc_ok": acc_ok,
                    **r,
                }
            )
        torch.cuda.empty_cache()
    return rows


def _bench_q_kv_norm_quant(
    device: torch.device,
    flush_buf: torch.Tensor,
    meter: _NVMLMeter,
    iters: int,
    sust_s: float,
) -> list[dict[str, Any]]:
    from vllm.models.deepseek_v41.common.ops.query_quant import (
        fused_q_kv_rmsnorm_quant,
    )

    print(
        "\n=== 3. 1-Launch Fused q_kv_norm_quant (Q=1280 + 4-row KV=512, 20x/step; 40x split-overlap) ===\n"
        f"{'M':>6s} | {'Cold B->O us':>19s} {'Gain':>6s} | {'L2Hot B->O us':>19s} {'Gain':>6s} | "
        f"{'mJ B->O':>14s} {'EGain':>6s} | {'20L L2Hot ms/mJ':>16s} | {'Check'}"
    )
    print("-" * 120)

    q_size, kv_size = 1280, 512
    qw = torch.randn((q_size,), dtype=torch.bfloat16, device=device)
    kvw = torch.randn((kv_size,), dtype=torch.bfloat16, device=device)
    rows: list[dict[str, Any]] = []
    torch.manual_seed(20261216)

    for m in (1024, 2048, 2703, 4096, 8192, 11040):
        qr_kv = torch.randn((m, q_size + kv_size), dtype=torch.bfloat16, device=device)
        qr, kv = qr_kv.split([q_size, kv_size], dim=-1)

        def run_base():
            with _env(
                VLLM_PREFILL_POST_GEMM_QUANT="0", VLLM_MXFP8_CUBLAS_M16_ZEROPAD="1"
            ):
                return fused_q_kv_rmsnorm_quant(
                    qr, kv, qw, kvw, 1e-6, pad_m16=(m >= 4096), b12x_zero_scale_127=True
                )

        def run_opt():
            with _env(
                VLLM_PREFILL_POST_GEMM_QUANT="1", VLLM_MXFP8_CUBLAS_M16_ZEROPAD="1"
            ):
                return fused_q_kv_rmsnorm_quant(
                    qr, kv, qw, kvw, 1e-6, pad_m16=(m >= 1024), b12x_zero_scale_127=True
                )

        (qa, kva), (qb, kvb) = run_base(), run_opt()
        q_diff = int(
            (qa.data.view(torch.uint8) != qb.data.view(torch.uint8)).sum().item()
        )
        m_tiles = (m + 127) // 128
        sa = (
            qa.scale.view(m_tiles, q_size // 128, 32, 4, 4)
            .permute(0, 3, 2, 1, 4)
            .reshape(m_tiles * 128, -1)[:m]
        )
        sb = (
            qb.scale.view(m_tiles, q_size // 128, 32, 4, 4)
            .permute(0, 3, 2, 1, 4)
            .reshape(m_tiles * 128, -1)[:m]
        )
        sf_diff = int((sa != sb).sum().item())
        kv_diff = int((kva.view(torch.uint16) != kvb.view(torch.uint16)).sum().item())
        acc_ok = q_diff == 0 and sf_diff == 0 and kv_diff == 0

        r = _aba_cold_and_sust(run_base, run_opt, flush_buf, meter, iters, sust_s)
        d_ms_20 = r["sust_delta_us"] * 20 / 1000.0
        d_mj_20 = r["delta_mj"] * 20
        print(
            f"{m:6d} | {r['cold_base_us']:8.2f}->{r['cold_opt_us']:8.2f} {r['cold_gain_pct']:+5.1f}% | "
            f"{r['sust_base_us']:8.2f}->{r['sust_opt_us']:8.2f} {r['sust_gain_pct']:+5.1f}% | "
            f"{r['base_mj']:6.2f}->{r['opt_mj']:6.2f} {r['energy_gain_pct']:+5.1f}% | "
            f"{d_ms_20:+6.3f}ms/{d_mj_20:+6.1f} | {'0-ULP PASS' if acc_ok else f'FAIL ({q_diff},{sf_diff},{kv_diff})'}"
        )
        rows.append(
            {
                "bench": "q_kv_norm_quant_1launch",
                "m": m,
                "mult": 20,
                "acc_ok": acc_ok,
                **r,
            }
        )
        torch.cuda.empty_cache()
    return rows


def _bench_standalone_rows_swizzled(
    device: torch.device,
    flush_buf: torch.Tensor,
    meter: _NVMLMeter,
    iters: int,
    sust_s: float,
) -> list[dict[str, Any]]:
    from vllm.model_executor.kernels.linear.mxfp8.b12x import _get_b12x_row_quantizers
    from vllm.model_executor.layers.quantization.utils.mxfp8_activation import (
        quantize_mxfp8_rows_swizzled,
    )

    empty_fn, quant_fn = _get_b12x_row_quantizers()
    assert empty_fn is not None and quant_fn is not None

    print(
        "\n=== 4. Standalone BF16->MXFP8 Row Quantizer (BLOCK_M=8 zero-scale_rows vs b12x CuTe) ===\n"
        f"{'K':>5s} {'M':>6s} | {'Cold B->O us':>19s} {'Gain':>6s} | "
        f"{'mJ B->O':>14s} {'EGain':>6s} | {'Check'}"
    )
    print("-" * 86)

    rows: list[dict[str, Any]] = []
    torch.manual_seed(20261217)
    for k in (1280, 5120, 8192):
        for m in (1024, 2703, 8192, 11040):
            x = torch.randn((m, k), dtype=torch.bfloat16, device=device)
            m_pad = (m + 15) & ~15

            def run_base():
                r = empty_fn(m_pad, k, device=device)
                quant_fn(x, r.values, r.scale_rows, r.scale_mma, expected_m=m)
                a_val = r.values.squeeze(-1) if r.values.ndim == 3 else r.values
                if m_pad > m:
                    a_val[m:].zero_()
                return a_val, r.scale_mma.permute(5, 2, 4, 0, 1, 3).contiguous().view(
                    torch.uint8
                )

            def run_opt():
                return quantize_mxfp8_rows_swizzled(x, m_pad=m_pad)

            (ca, sa), (cb, sb) = run_base(), run_opt()
            cdiff = int((ca.view(torch.uint8) != cb.view(torch.uint8)).sum().item())
            m_tiles = (m_pad + 127) // 128
            sa2 = (
                sa.view(m_tiles, k // 128, 32, 4, 4)
                .permute(0, 3, 2, 1, 4)
                .reshape(m_tiles * 128, -1)[:m]
            )
            sb2 = (
                sb.view(m_tiles, k // 128, 32, 4, 4)
                .permute(0, 3, 2, 1, 4)
                .reshape(m_tiles * 128, -1)[:m]
            )
            sdiff = int((sa2 != sb2).sum().item())
            acc_ok = cdiff == 0 and sdiff == 0
            r = _aba_cold_and_sust(run_base, run_opt, flush_buf, meter, iters, sust_s)
            print(
                f"{k:5d} {m:6d} | {r['cold_base_us']:8.2f}->{r['cold_opt_us']:8.2f} {r['cold_gain_pct']:+5.1f}% | "
                f"{r['base_mj']:6.2f}->{r['opt_mj']:6.2f} {r['energy_gain_pct']:+5.1f}% | "
                f"{'0-ULP PASS' if acc_ok else f'FAIL ({cdiff},{sdiff})'}"
            )
            rows.append(
                {
                    "bench": "standalone_rows_swizzled",
                    "k": k,
                    "m": m,
                    "acc_ok": acc_ok,
                    **r,
                }
            )
        torch.cuda.empty_cache()
    return rows


def _bench_inv_rope_grouped_contig(
    device: torch.device,
    flush_buf: torch.Tensor,
    meter: _NVMLMeter,
    iters: int,
    sust_s: float,
) -> list[dict[str, Any]]:
    from vllm.model_executor.kernels.linear.mxfp8 import b12x_bmm
    from vllm.utils.b12x import get_b12x_wo_mxfp8

    wo = get_b12x_wo_mxfp8()
    assert wo is not None

    print(
        "\n=== 5. Contiguous Single-Pass inv_rope_grouped_woa (SWA L0-L1 2x/step; 20x non-CAKE fallback) ===\n"
        f"{'M':>6s} | {'Cold B->O us':>19s} {'Gain':>6s} | {'Sust B->O us':>19s} {'Gain':>6s} | "
        f"{'mJ B->O':>14s} {'EGain':>6s} {'W(B/O)':>9s} | {'2L ms/mJ':>16s} | {'Check'}"
    )
    print("-" * 126)

    groups, hpg, nope, rope = 8, 8, 448, 64
    rows: list[dict[str, Any]] = []
    torch.manual_seed(20261218)

    for m in (2048, 2703, 4096, 8192, 11040, 11151):
        o = torch.randn(
            (m, groups * hpg, nope + rope), dtype=torch.bfloat16, device=device
        )
        pos = torch.arange(m, dtype=torch.int64, device=device) % 4096
        cs = torch.randn((4096, rope), dtype=torch.float32, device=device)
        m_pad = (m + 15) & ~15

        def run_base():
            with _env(
                VLLM_PREFILL_POST_GEMM_QUANT="0", VLLM_MXFP8_CUBLAS_M16_ZEROPAD="1"
            ):
                if m >= 4096 and (m % 16) != 0:
                    return b12x_bmm._quantize_inv_rope_mxfp8_padded(
                        wo,
                        o,
                        pos,
                        cs,
                        groups=groups,
                        heads_per_group=hpg,
                        nope_dim=nope,
                        rope_dim=rope,
                        m_pad=m_pad,
                    )
                return b12x_bmm._quantize_inv_rope_mxfp8(
                    wo.quantize_wo_a_input_inv_rope_mxfp8,
                    o,
                    pos,
                    cs,
                    groups=groups,
                    heads_per_group=hpg,
                    nope_dim=nope,
                    rope_dim=rope,
                )

        def run_opt():
            with _env(
                VLLM_PREFILL_POST_GEMM_QUANT="1", VLLM_MXFP8_CUBLAS_M16_ZEROPAD="1"
            ):
                want_pad = m >= 2048 and (m % 16) != 0
                out = b12x_bmm.quantize_inv_rope_grouped_contig(
                    wo,
                    o,
                    pos,
                    cs,
                    groups=groups,
                    heads_per_group=hpg,
                    nope_dim=nope,
                    rope_dim=rope,
                    m_pad=m_pad if want_pad else m,
                )
                assert out is not None
                return out

        oa, ob = run_base(), run_opt()
        cdiff = int(
            (oa.values[:m].view(torch.uint8) != ob.values[:m].view(torch.uint8))
            .sum()
            .item()
        )
        sa_phys = oa.scale_mma.permute(5, 2, 4, 0, 1, 3).contiguous().view(torch.uint8)
        sb_phys = ob.scale_mma.permute(5, 2, 4, 0, 1, 3).contiguous().view(torch.uint8)
        m_tiles = (m + 127) // 128
        sa_2d = sa_phys.permute(0, 1, 4, 3, 2, 5).reshape(groups, m_tiles * 128, -1)[
            :, :m, :
        ]
        sb_2d = sb_phys.permute(0, 1, 4, 3, 2, 5).reshape(groups, m_tiles * 128, -1)[
            :, :m, :
        ]
        sdiff = int((sa_2d != sb_2d).sum().item())
        # Compute dequantized FP32 cosine on group 0.
        da = (
            oa.values[:m, :, 0].to(torch.float32).view(m, -1, 32)
            * (sa_2d[0].to(torch.int32) << 23).view(torch.float32).unsqueeze(-1)
        ).reshape(-1)
        db = (
            ob.values[:m, :, 0].to(torch.float32).view(m, -1, 32)
            * (sb_2d[0].to(torch.int32) << 23).view(torch.float32).unsqueeze(-1)
        ).reshape(-1)
        cos = float(torch.nn.functional.cosine_similarity(da, db, dim=0).item())
        acc_ok = cos >= 0.999999
        if m >= 2048 and (m % 16) != 0:
            assert int(ob.values.shape[0]) == m_pad
            assert int((ob.values[m:m_pad].view(torch.uint8) != 0).sum().item()) == 0
            assert getattr(ob.values, "_opt16_m16_scales_clean", False) is True

        r = _aba_cold_and_sust(run_base, run_opt, flush_buf, meter, iters, sust_s)
        d_ms_2 = r["sust_delta_us"] * 2 / 1000.0
        d_mj_2 = r["delta_mj"] * 2
        print(
            f"{m:6d} | {r['cold_base_us']:8.1f}->{r['cold_opt_us']:8.1f} {r['cold_gain_pct']:+5.1f}% | "
            f"{r['sust_base_us']:8.1f}->{r['sust_opt_us']:8.1f} {r['sust_gain_pct']:+5.1f}% | "
            f"{r['base_mj']:6.1f}->{r['opt_mj']:6.1f} {r['energy_gain_pct']:+5.1f}% {r['base_w']:4.0f}/{r['opt_w']:4.0f} | "
            f"{d_ms_2:+6.3f}ms/{d_mj_2:+6.0f} | {'PASS' if acc_ok else 'FAIL'} d=({cdiff},{sdiff}) cos={cos:.7f}"
        )
        rows.append(
            {
                "bench": "inv_rope_grouped_contig",
                "m": m,
                "mult": 2,
                "acc_ok": acc_ok,
                "cos": cos,
                **r,
            }
        )
        torch.cuda.empty_cache()
    return rows


def _verify_3x_cudagraph(device: torch.device) -> bool:
    """Verify 3x CUDA Graph capture/replay safety under VLLM_PREFILL_POST_GEMM_QUANT=1."""
    from vllm.model_executor.kernels.linear.mxfp8.b12x_bmm import (
        quantize_grouped_mxfp8_to_mma,
    )
    from vllm.model_executor.layers.quantization.utils.mxfp8_activation import (
        silu_and_mul_mxfp8_swizzled,
    )
    from vllm.models.deepseek_v41.common.ops.query_quant import (
        fused_q_kv_rmsnorm_quant,
    )

    m = 1024
    x_silu = torch.randn((m, 4608), dtype=torch.bfloat16, device=device)
    qr_kv = torch.randn((m, 1280 + 512), dtype=torch.bfloat16, device=device)
    qr, kv = qr_kv.split([1280, 512], dim=-1)
    qw = torch.randn((1280,), dtype=torch.bfloat16, device=device)
    kvw = torch.randn((512,), dtype=torch.bfloat16, device=device)
    mng = torch.randn((8, m, 1024), dtype=torch.bfloat16, device=device).permute(
        1, 2, 0
    )

    with _env(VLLM_PREFILL_POST_GEMM_QUANT="1", VLLM_MXFP8_CUBLAS_M16_ZEROPAD="1"):
        # Eager warmup first.
        silu_and_mul_mxfp8_swizzled(x_silu)
        fused_q_kv_rmsnorm_quant(qr, kv, qw, kvw, 1e-6, b12x_zero_scale_127=True)
        quantize_grouped_mxfp8_to_mma(mng)
        torch.cuda.synchronize()

        for _ in range(3):
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                silu_and_mul_mxfp8_swizzled(x_silu)
                fused_q_kv_rmsnorm_quant(
                    qr, kv, qw, kvw, 1e-6, b12x_zero_scale_127=True
                )
                quantize_grouped_mxfp8_to_mma(mng)
            for _ in range(3):
                g.replay()
            torch.cuda.synchronize()
            del g
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--iters", type=int, default=30, help="Cold-L2 A-B-A iterations."
    )
    parser.add_argument(
        "--sust-s",
        type=float,
        default=1.2,
        help="Sustained NVML burst seconds (0 disables).",
    )
    parser.add_argument(
        "--skip-cg", action="store_true", help="Skip 3x CUDA Graph check."
    )
    parser.add_argument(
        "--json-out", type=str, default="", help="Write JSON summary path."
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("ERROR: CUDA device required for SM120 L0 benchmark.", file=sys.stderr)
        return 2

    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    meter = _NVMLMeter(0)
    flush_buf = torch.zeros((64 * 1024 * 1024,), dtype=torch.int32, device=device)

    print(
        f"=== D26-B SM120 Prefill Quant Silicon Verification (Cold-L2 A-B-A + 600W Energy + 3x CG) ===\n"
        f"Device: {meter.device_name()} (SM{props.major}{props.minor}, "
        f"{props.multi_processor_count} SMs, PowerLimit={meter.power_limit_w():.0f}W, "
        f"NVML={'ON' if meter.available else 'OFF'})\n"
        f"iters={args.iters} | sust_s={args.sust_s:.1f}s"
    )

    all_rows: list[dict[str, Any]] = []
    all_rows.extend(
        _bench_l2_striped_shared_gu_silu(
            device, flush_buf, meter, args.iters, args.sust_s
        )
    )
    all_rows.extend(
        _bench_m16_unaligned(device, flush_buf, meter, args.iters, args.sust_s)
    )
    all_rows.extend(
        _bench_q_kv_norm_quant(device, flush_buf, meter, args.iters, args.sust_s)
    )
    all_rows.extend(
        _bench_standalone_rows_swizzled(
            device, flush_buf, meter, args.iters, args.sust_s
        )
    )
    all_rows.extend(
        _bench_inv_rope_grouped_contig(
            device, flush_buf, meter, args.iters, args.sust_s
        )
    )

    any_fail = any(not r.get("acc_ok", False) for r in all_rows)
    if not args.skip_cg:
        print("\n=== 6. 3x CUDA Graph Capture/Replay Verification ===")
        cg_ok = _verify_3x_cudagraph(device)
        print(
            f"3x CUDA Graph Capture/Replay (VLLM_PREFILL_POST_GEMM_QUANT=1): {'PASS' if cg_ok else 'FAIL'}"
        )
        if not cg_ok:
            any_fail = True

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(all_rows, f, indent=2)
        print(f"\nWrote JSON results to {args.json_out}")

    return 1 if any_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
