# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM120 L0 Cold-L2 A-B-A + Energy (mJ/call) + Accuracy + 3x CUDA Graph bench
for D26-A Prefill mHC prenorm & post-collapse (`VLLM_DSV41_PREFILL_MHC_PRENORM`).

Measures BOTH:
  1. Pure-GPU Cold-L2 Ring (CUDA Graph replay over >=640 MiB buffer ring with
     zero Python launch bubbles) + steady-state NVML energy (`mJ/call`,
     `avgW`, `600W_eq_us`) after a 400 ms thermal/NVML pre-heat window.
  2. Realistic Eager Prefill latency (no `os.environ` mutation inside hot loop)
     capturing real kernel-launch count savings (`3 -> 2` kernels/chunk).
  3. Optional CUPTI per-kernel breakdown (`--breakdown`) via `torch.profiler`.

Usage on SM120 (RTX PRO 6000 Blackwell):
  python3 benchmarks/kernels/benchmark_sm120_prefill_mhc_post_prenorm.py
  python3 benchmarks/kernels/benchmark_sm120_prefill_mhc_post_prenorm.py --verify-only
  python3 benchmarks/kernels/benchmark_sm120_prefill_mhc_post_prenorm.py \
      --shapes 256,512,768,1024,1408,2048,4096,11040,11151 \
      --modes base_post_v2_prefetch,fused,fused_hilo,tail_p2 \
      --mxfp8-mode 1 --breakdown --sweep-mtiles
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from typing import Any

import torch
import torch.nn.functional as F

PHYSICAL_GDDR7_GBPS = 1444.3
HIDDEN = 5120
HC = 4
MIXES = HC * (HC + 2)


def _fp64_reference(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_in: torch.Tensor,
    comb_in: torch.Tensor,
    pre_in: torch.Tensor | None,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    norm_weight: torch.Tensor,
    *,
    rms_eps: float = 1e-20,
    hc_eps: float = 1e-6,
    post_alpha: float = 2.0,
    sinkhorn_iters: int = 20,
    norm_eps: float = 1e-6,
) -> dict[str, torch.Tensor]:
    xf = x.float()
    rf = residual.float()
    pf = post_in.reshape(-1, HC, 1).float()
    cf = comb_in.float()
    r_next = (pf * xf.unsqueeze(1) + torch.einsum("mjk,mjd->mkd", cf, rf)).to(
        torch.bfloat16
    )
    if pre_in is None:
        collapsed = r_next[:, 0, :].float().to(torch.bfloat16)
    else:
        collapsed = torch.einsum("mj,mjd->md", pre_in.float(), r_next.float()).to(
            torch.bfloat16
        )
    cf64 = collapsed.double()
    inv_rms = torch.rsqrt((cf64 * cf64).mean(dim=-1, keepdim=True) + norm_eps)
    layer_input = (cf64 * inv_rms * norm_weight.double()).to(torch.bfloat16)

    flat = r_next.reshape(r_next.shape[0], HC * HIDDEN).double()
    mixes = flat @ fn.double().T
    sq = (flat * flat).sum(dim=-1, keepdim=True)
    hc_inv = torch.rsqrt(sq / (HC * HIDDEN) + rms_eps)
    normed = mixes * hc_inv
    sc = hc_scale.double()
    bs = hc_base.double()
    pre_out = (torch.sigmoid(normed[:, :HC] * sc[0] + bs[:HC]) + hc_eps).float()
    post_out = (
        torch.sigmoid(normed[:, HC : 2 * HC] * sc[1] + bs[HC : 2 * HC]) * post_alpha
    ).float()
    comb = (normed[:, 2 * HC :] * sc[2] + bs[2 * HC :]).reshape(-1, HC, HC)
    comb = torch.softmax(comb, dim=-1) + hc_eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + hc_eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + hc_eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + hc_eps)
    return {
        "residual": r_next,
        "layer_input": layer_input,
        "aux": r_next.float().mean(dim=1).to(torch.bfloat16),
        "post": post_out,
        "comb": comb.float(),
        "pre": pre_out,
    }


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(
        F.cosine_similarity(a.double().flatten(), b.double().flatten(), dim=0).item()
    )


class _EnergyMeter:
    """Read hardware energy in mJ via NVML (or nvidia-smi fallback)."""

    def __init__(self, device_index: int = 0) -> None:
        self.nvml = None
        self.handle = None
        self.has_total_energy = False
        self.physical_index = self._resolve_physical_index(device_index)
        try:
            import pynvml

            pynvml.nvmlInit()
            self.nvml = pynvml
            self.handle = pynvml.nvmlDeviceGetHandleByIndex(self.physical_index)
            _ = pynvml.nvmlDeviceGetTotalEnergyConsumption(self.handle)
            self.has_total_energy = True
        except Exception:
            self.has_total_energy = False

    @staticmethod
    def _resolve_physical_index(logical_index: int) -> int:
        vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        if not vis:
            return logical_index
        parts = [p.strip() for p in vis.split(",") if p.strip()]
        if logical_index < len(parts) and parts[logical_index].isdigit():
            return int(parts[logical_index])
        return logical_index

    def read_energy_mj(self) -> float | None:
        if self.nvml is not None and self.handle is not None and self.has_total_energy:
            return float(self.nvml.nvmlDeviceGetTotalEnergyConsumption(self.handle))
        return None

    def read_power_w(self) -> float | None:
        if self.nvml is not None and self.handle is not None:
            try:
                return float(self.nvml.nvmlDeviceGetPowerUsage(self.handle)) / 1000.0
            except Exception:
                pass
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    f"--id={self.physical_index}",
                    "--query-gpu=power.draw",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=2,
            ).strip()
            return float(out.splitlines()[0])
        except Exception:
            return None


def _make_inputs(
    rows: int,
    *,
    seed: int = 0,
    device: str = "cuda",
    bounded_inplace: bool = False,
) -> dict[str, torch.Tensor]:
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    x = torch.randn((rows, HIDDEN), generator=g, dtype=torch.bfloat16, device=device)
    res = torch.randn(
        (rows, HC, HIDDEN), generator=g, dtype=torch.bfloat16, device=device
    )
    if bounded_inplace:
        post_in = torch.full((rows, HC, 1), 0.02, dtype=torch.float32, device=device)
        comb_in = torch.full(
            (rows, HC, HC), 1.0 / HC, dtype=torch.float32, device=device
        )
    else:
        post_in = (
            torch.rand((rows, HC, 1), generator=g, dtype=torch.float32, device=device)
            * 0.5
        )
        comb_in = torch.softmax(
            torch.randn(
                (rows, HC, HC), generator=g, dtype=torch.float32, device=device
            ),
            dim=-1,
        )
    pre_in = torch.softmax(
        torch.randn((rows, HC), generator=g, dtype=torch.float32, device=device), dim=-1
    )
    fn = (
        torch.randn(
            (MIXES, HC * HIDDEN), generator=g, dtype=torch.float32, device=device
        )
        * 0.02
    )
    hc_scale = torch.tensor([0.01, 0.01, 0.01], dtype=torch.float32, device=device)
    hc_base = (
        torch.randn((MIXES,), generator=g, dtype=torch.float32, device=device) * 0.5
    )
    norm_w = (
        torch.randn((HIDDEN,), generator=g, dtype=torch.bfloat16, device=device) * 0.5
        + 1.0
    )
    return {
        "x": x,
        "residual": res,
        "post": post_in,
        "post_2d": post_in.reshape(rows, HC).contiguous(),
        "comb": comb_in,
        "pre": pre_in,
        "fn": fn,
        "hc_scale": hc_scale,
        "hc_base": hc_base,
        "norm_w": norm_w,
    }


def _set_mode_env(mode: str, m_tiles: int = -1) -> None:
    os.environ["VLLM_DSV41_MHC_POST_V2_PREFETCH"] = "1"
    os.environ["VLLM_DSV41_MHC_POST_V2_PREFETCH_FULL_M"] = "1"
    os.environ["VLLM_DSV41_MHC_INPLACE_RESIDUAL"] = "1"
    os.environ["VLLM_PREFILL_QUANT_FUSION"] = "1"
    os.environ["VLLM_DSV41_PREFILL_MHC_MXFP8"] = "1"
    os.environ["VLLM_DSV41_PREFILL_MHC_M_TILES"] = str(m_tiles)
    os.environ["VLLM_DSV41_PREFILL_MHC_PRENORM"] = (
        "0" if mode == "base_post_v2_prefetch" else mode
    )


def _run_boundary_hot(
    ops_mhc: Any,
    inp: dict[str, torch.Tensor],
    *,
    mxfp8_mode: int,
    capture_aux: bool = False,
    inplace: bool = True,
):
    """Invoke the production prefill mHC boundary (`_set_mode_env` already set)."""
    mxfp8_out: list[Any] | None = [] if mxfp8_mode != 0 else None
    out = ops_mhc._sm12x_prefill_shifted_post_pre(
        inp["x"],
        inp["residual"],
        inp["post"],
        inp["comb"],
        inp["fn"],
        inp["hc_scale"],
        inp["hc_base"],
        1e-20,
        1e-6,
        1e-6,
        2.0,
        20,
        inp["pre"],
        inp["norm_w"],
        1e-6,
        capture_aux=capture_aux,
        inplace_residual=inplace,
        mxfp8_mode=mxfp8_mode,
        mxfp8_out=mxfp8_out,
    )
    return out, (mxfp8_out or [])


def verify_accuracy_and_cudagraph(
    modes: list[str], mxfp8_modes: list[int]
) -> dict[str, Any]:
    from vllm.models.deepseek_v41.nvidia.ops import mhc as ops_mhc
    from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.mhc import (
        prefill_ops as ampere_mhc,
    )

    print("=== 1. Numerical Verification (0-ULP + cos >= 0.99999) ===")
    summary: dict[str, Any] = {}
    for rows in (128, 256, 512, 911, 1024, 1408, 1536, 2049, 2304):
        for qm in mxfp8_modes:
            for aux_flag in (False, True) if rows in (512, 1024) else (False,):
                src = _make_inputs(rows, seed=100 + rows + qm)
                fp64 = _fp64_reference(
                    src["x"],
                    src["residual"],
                    src["post"],
                    src["comb"],
                    src["pre"],
                    src["fn"],
                    src["hc_scale"],
                    src["hc_base"],
                    src["norm_w"],
                )
                base_in = {
                    k: (v.clone() if k == "residual" else v) for k, v in src.items()
                }
                _set_mode_env("base_post_v2_prefetch")
                base_out, base_mx = _run_boundary_hot(
                    ops_mhc, base_in, mxfp8_mode=qm, capture_aux=aux_flag
                )
                torch.accelerator.synchronize()
                for mode in modes:
                    if mode == "base_post_v2_prefetch":
                        continue
                    cand_in = {
                        k: (v.clone() if k == "residual" else v) for k, v in src.items()
                    }
                    _set_mode_env(mode)
                    cand_out, cand_mx = _run_boundary_hot(
                        ops_mhc, cand_in, mxfp8_mode=qm, capture_aux=aux_flag
                    )
                    torch.accelerator.synchronize()
                    res_ulp0 = torch.equal(cand_out[0], base_out[0])
                    li_ulp0 = torch.equal(cand_out[3], base_out[3])
                    aux_ulp0 = (not aux_flag) or torch.equal(cand_out[5], base_out[5])
                    mx_ok = True
                    if qm != 0:
                        assert len(cand_mx) == len(base_mx) == 1
                        c_codes, c_comp, c_swiz = cand_mx[0]
                        b_codes, b_comp, b_swiz = base_mx[0]
                        mx_ok = torch.equal(
                            c_codes.view(torch.uint8), b_codes.view(torch.uint8)
                        )
                        mx_ok = mx_ok and torch.equal(c_swiz, b_swiz)
                        if b_comp is not None:
                            mx_ok = (
                                mx_ok
                                and c_comp is not None
                                and torch.equal(c_comp, b_comp)
                            )
                    cos_post_dg = _cos(cand_out[1], base_out[1])
                    cos_comb_dg = _cos(cand_out[2], base_out[2])
                    cos_pre_dg = _cos(cand_out[4], base_out[4])
                    cos_comb_f64 = _cos(cand_out[2], fp64["comb"])
                    max_comb_f64 = float(
                        (cand_out[2].float() - fp64["comb"]).abs().max().item()
                    )
                    min_cos = min(cos_post_dg, cos_comb_dg, cos_pre_dg, cos_comb_f64)
                    passed = (
                        res_ulp0
                        and li_ulp0
                        and aux_ulp0
                        and mx_ok
                        and min_cos >= 0.99999
                    )
                    key = f"{mode}_M{rows}_q{qm}_aux{int(aux_flag)}"
                    summary[key] = {
                        "pass": passed,
                        "res_0ulp": res_ulp0,
                        "li_0ulp": li_ulp0,
                        "aux_0ulp": aux_ulp0,
                        "mxfp8_0ulp": mx_ok,
                        "min_cos": min_cos,
                        "comb_max_vs_f64": max_comb_f64,
                    }
                    status = "PASS" if passed else "FAIL"
                    print(
                        f"  [{status}] {key:32s} "
                        f"0ulp(res={int(res_ulp0)},li={int(li_ulp0)},"
                        f"aux={int(aux_ulp0)},mx={int(mx_ok)}) "
                        f"min_cos={min_cos:.7f} comb_max_f64={max_comb_f64:.2e}"
                    )
                    if not passed:
                        raise AssertionError(
                            f"Verification failed on {key}: {summary[key]}"
                        )

    print("\n=== 2. 3x CUDA Graph Capture & Replay Safety Check ===")
    for mode in ("fused", "fused_hilo", "tail_p2"):
        if mode not in modes:
            continue
        cg_shapes = (256, 911, 1024, 1408) if mode != "tail_p2" else (256, 512, 768)
        for rows in cg_shapes:
            inp = _make_inputs(rows, seed=777 + rows)
            _set_mode_env(mode)
            if mode in ("fused", "fused_hilo"):
                ref_out = ampere_mhc.mhc_post_pre_fused(
                    inp["x"],
                    inp["residual"].clone(),
                    inp["post"],
                    inp["comb"],
                    inp["fn"],
                    inp["hc_scale"],
                    inp["hc_base"],
                    1e-20,
                    1e-6,
                    1e-6,
                    2.0,
                    20,
                    inp["pre"],
                    inp["norm_w"],
                    1e-6,
                    bf16_1x=(mode == "fused"),
                    mxfp8_mode=1,
                )
                assert ref_out is not None
                g_res_in = inp["residual"].clone()
                g_res_out = torch.empty_like(inp["residual"])
                g_post_out = torch.empty((rows, HC), dtype=torch.float32, device="cuda")
                g_comb_out = torch.empty(
                    (rows, HC, HC), dtype=torch.float32, device="cuda"
                )
                g_li_out = torch.empty(
                    (rows, HIDDEN), dtype=torch.bfloat16, device="cuda"
                )
                g_pre_out = torch.empty((rows, HC), dtype=torch.float32, device="cuda")
                g_codes = torch.empty(
                    (rows, HIDDEN), dtype=torch.float8_e4m3fn, device="cuda"
                )
                g_swiz = torch.empty(
                    (ampere_mhc._mxfp8_scale_bytes(rows, HIDDEN),),
                    dtype=torch.uint8,
                    device="cuda",
                )
                torch.accelerator.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    cap_res = ampere_mhc.mhc_post_pre_fused(
                        inp["x"],
                        g_res_in,
                        inp["post"],
                        inp["comb"],
                        inp["fn"],
                        inp["hc_scale"],
                        inp["hc_base"],
                        1e-20,
                        1e-6,
                        1e-6,
                        2.0,
                        20,
                        inp["pre"],
                        inp["norm_w"],
                        1e-6,
                        bf16_1x=(mode == "fused"),
                        residual_out=g_res_out,
                        post_out=g_post_out,
                        comb_out=g_comb_out,
                        layer_out=g_li_out,
                        pre_out=g_pre_out,
                        mxfp8_mode=1,
                        mxfp8_codes_out=g_codes,
                        mxfp8_scales_swizzled_out=g_swiz,
                    )
                    assert cap_res is not None
                for _ in range(3):
                    g_res_out.zero_()
                    g_post_out.fill_(-99.0)
                    g_comb_out.fill_(-99.0)
                    g_li_out.zero_()
                    g_pre_out.fill_(-99.0)
                    graph.replay()
                    torch.accelerator.synchronize()
                    assert torch.equal(g_res_out, ref_out[0])
                    assert torch.equal(g_li_out, ref_out[3])
                    assert _cos(g_comb_out, ref_out[2]) >= 0.9999999
                    assert _cos(g_pre_out, ref_out[4]) >= 0.9999999
            else:
                ref_p = ampere_mhc.mhc_prenorm_mma_pdl(
                    inp["residual"],
                    inp["fn"],
                    inp["hc_scale"],
                    inp["hc_base"],
                    1e-20,
                    1e-6,
                    1e-6,
                    2.0,
                    20,
                )
                assert ref_p is not None
                g_post_out = torch.empty((rows, HC), dtype=torch.float32, device="cuda")
                g_comb_out = torch.empty(
                    (rows, HC, HC), dtype=torch.float32, device="cuda"
                )
                g_pre_out = torch.empty((rows, HC), dtype=torch.float32, device="cuda")
                torch.accelerator.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    cap_p = ampere_mhc.mhc_prenorm_mma_pdl(
                        inp["residual"],
                        inp["fn"],
                        inp["hc_scale"],
                        inp["hc_base"],
                        1e-20,
                        1e-6,
                        1e-6,
                        2.0,
                        20,
                        post=g_post_out,
                        comb=g_comb_out,
                        pre=g_pre_out,
                    )
                    assert cap_p is not None
                for _ in range(3):
                    g_post_out.fill_(-99.0)
                    g_comb_out.fill_(-99.0)
                    g_pre_out.fill_(-99.0)
                    graph.replay()
                    torch.accelerator.synchronize()
                    assert _cos(g_comb_out, ref_p[1]) >= 0.9999999
                    assert _cos(g_pre_out, ref_p[2]) >= 0.9999999
        print(f"  [PASS] 3x CUDA Graph replay ({mode}, M={cg_shapes}, 0 accum leak)")
    return summary


def _capture_cold_l2_ring_graph(
    ops_mhc: Any,
    ring: list[dict[str, torch.Tensor]],
    *,
    mode: str,
    mxfp8_mode: int,
    m_tiles: int,
) -> tuple[torch.cuda.CUDAGraph, list[Any]]:
    """Capture one full sweep of the Cold-L2 ring into a CUDA Graph (zero CPU gap)."""
    _set_mode_env(mode, m_tiles=m_tiles)
    # Warmup all slots eagerly (compiles kernels, packs fn weights, primes caches).
    for slot in ring:
        _run_boundary_hot(ops_mhc, slot, mxfp8_mode=mxfp8_mode)
    torch.accelerator.synchronize()

    keepalive: list[Any] = []
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for slot in ring:
            keepalive.append(_run_boundary_hot(ops_mhc, slot, mxfp8_mode=mxfp8_mode))
    torch.accelerator.synchronize()
    return graph, keepalive


def _measure_cg_window(
    graph: torch.cuda.CUDAGraph,
    ring: list[dict[str, torch.Tensor]],
    *,
    preheat_reps: int,
    meas_reps: int,
    meter: _EnergyMeter,
) -> dict[str, float]:
    n_slots = len(ring)
    calls = meas_reps * n_slots

    # Pre-heat so GPU clocks and NVML power integrator reach steady state.
    for _ in range(preheat_reps):
        graph.replay()
    torch.accelerator.synchronize()

    ev_start = torch.cuda.Event(enable_timing=True)
    ev_end = torch.cuda.Event(enable_timing=True)
    e0 = meter.read_energy_mj()
    t0 = time.perf_counter()
    ev_start.record()
    for _ in range(meas_reps):
        graph.replay()
    ev_end.record()
    torch.accelerator.synchronize()
    t1 = time.perf_counter()
    e1 = meter.read_energy_mj()

    assert torch.isfinite(ring[0]["residual"]).all(), "Non-finite residual in CG ring"
    gpu_ms = float(ev_start.elapsed_time(ev_end))
    wall_ms = (t1 - t0) * 1000.0
    us_per_call = (gpu_ms * 1000.0) / calls
    if e0 is not None and e1 is not None and e1 > e0:
        mj_total = e1 - e0
        mj_per_call = mj_total / calls
        avg_w = mj_total / max(wall_ms, 1e-6)
    else:
        pw = meter.read_power_w() or 0.0
        avg_w = pw
        mj_per_call = pw * (us_per_call / 1000.0)
    return {
        "us": us_per_call,
        "wall_us": (wall_ms * 1000.0) / calls,
        "mj": mj_per_call,
        "avg_w": avg_w,
        "eq600_us": mj_per_call / 0.600,
    }


def _measure_eager_window(
    ops_mhc: Any,
    ring: list[dict[str, torch.Tensor]],
    *,
    mode: str,
    mxfp8_mode: int,
    m_tiles: int,
    iters: int,
) -> float:
    """Measure realistic eager Prefill wall time per call (env already set)."""
    _set_mode_env(mode, m_tiles=m_tiles)
    n_slots = len(ring)
    _run_boundary_hot(ops_mhc, ring[0], mxfp8_mode=mxfp8_mode)
    torch.accelerator.synchronize()

    t0 = time.perf_counter()
    for i in range(iters):
        _run_boundary_hot(ops_mhc, ring[i % n_slots], mxfp8_mode=mxfp8_mode)
    torch.accelerator.synchronize()
    t1 = time.perf_counter()
    return ((t1 - t0) * 1e6) / iters


def print_cupti_breakdown(
    shapes: list[int],
    modes: list[str],
    *,
    mxfp8_mode: int,
    min_ring_mb: int,
) -> None:
    from vllm.models.deepseek_v41.nvidia.ops import mhc as ops_mhc

    print(
        f"\n=== 4. CUPTI Per-Kernel Breakdown (Cold-L2 CG Ring, mxfp8={mxfp8_mode}) ==="
    )
    for rows in shapes:
        slot_bytes = rows * (HC * HIDDEN * 2 + HIDDEN * 2)
        ring_slots = max(
            2, min(48, (min_ring_mb * 1024 * 1024 + slot_bytes - 1) // slot_bytes)
        )
        ring = [
            _make_inputs(rows, seed=9000 + s, bounded_inplace=True)
            for s in range(ring_slots)
        ]
        print(f"\n--- CUPTI Breakdown M={rows} (ring={ring_slots}x) ---")
        for mode in modes:
            graph, keep = _capture_cold_l2_ring_graph(
                ops_mhc, ring, mode=mode, mxfp8_mode=mxfp8_mode, m_tiles=-1
            )
            graph.replay()
            torch.accelerator.synchronize()
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CUDA],
                record_shapes=False,
            ) as prof:
                graph.replay()
                torch.accelerator.synchronize()
            evts = [
                e
                for e in prof.key_averages()
                if getattr(e, "device_time_total", 0.0) > 0
            ]
            evts.sort(key=lambda e: e.device_time_total, reverse=True)
            total_us = sum(e.device_time_total for e in evts) / ring_slots
            print(f"  [{mode}] sum_cupti={total_us:.2f} us/call:")
            for e in evts[:8]:
                name = e.key
                if len(name) > 72:
                    name = name[:69] + "..."
                print(
                    f"    {e.device_time_total / ring_slots:7.2f} us/call "
                    f"({e.count / ring_slots:4.1f} calls/M)  {name}"
                )
            del graph, keep
        del ring
        torch.accelerator.empty_cache()


def bench_cold_l2_aba(
    shapes: list[int],
    modes: list[str],
    *,
    mxfp8_mode: int,
    rounds: int,
    preheat_ms: float,
    target_window_ms: float,
    min_ring_mb: int,
    sweep_mtiles: bool,
) -> list[dict[str, Any]]:
    from vllm.models.deepseek_v41.nvidia.ops import mhc as ops_mhc

    meter = _EnergyMeter(0)
    print(
        f"\n=== 3. Pure-GPU Cold-L2 CG-Ring A-B-A + Steady-State Energy "
        f"(mxfp8={mxfp8_mode}, ring>={min_ring_mb} MiB, rounds={rounds}, "
        f"preheat={preheat_ms:.0f}ms, window={target_window_ms:.0f}ms, "
        f"nvml_total_energy={meter.has_total_energy}) ==="
    )
    results: list[dict[str, Any]] = []
    for rows in shapes:
        slot_bytes = rows * (HC * HIDDEN * 2 + HIDDEN * 2)
        ring_slots = max(
            2, min(48, (min_ring_mb * 1024 * 1024 + slot_bytes - 1) // slot_bytes)
        )
        ring_mb = (ring_slots * slot_bytes) / (1024 * 1024)
        min_dram_bytes = rows * (
            2 * HC * HIDDEN * 2
            + 2 * HIDDEN * 2
            + (
                HIDDEN + HIDDEN // 32 * (2 if mxfp8_mode == 2 else 1)
                if mxfp8_mode
                else 0
            )
        )
        phys_floor_us = (min_dram_bytes / 1e9) / PHYSICAL_GDDR7_GBPS * 1e6

        ring = [
            _make_inputs(rows, seed=5000 + s, bounded_inplace=True)
            for s in range(ring_slots)
        ]

        configs: list[tuple[str, int]] = [(m, -1) for m in modes]
        if sweep_mtiles:
            for mt in (8, 16, 24, 32):
                if "fused" in modes:
                    configs.append(("fused", mt))
                if "fused_hilo" in modes:
                    configs.append(("fused_hilo", mt))

        # Capture one Cold-L2 ring CUDA Graph per config (reusing same ring).
        graphs: dict[tuple[str, int], tuple[torch.cuda.CUDAGraph, list[Any]]] = {}
        for cfg in configs:
            graphs[cfg] = _capture_cold_l2_ring_graph(
                ops_mhc, ring, mode=cfg[0], mxfp8_mode=mxfp8_mode, m_tiles=cfg[1]
            )

        # Calibrate reps from base_post_v2_prefetch CG ring time.
        probe = _measure_cg_window(
            graphs[("base_post_v2_prefetch", -1)][0],
            ring,
            preheat_reps=1,
            meas_reps=2,
            meter=meter,
        )
        sweep_ms = max(probe["us"] * ring_slots / 1000.0, 0.05)
        preheat_reps = max(2, int(round(preheat_ms / sweep_ms)))
        meas_reps = max(4, int(round(target_window_ms / sweep_ms)))
        eager_iters = max(
            ring_slots * 2,
            min(400, int(round(100.0 / max(probe["us"] / 1000.0, 0.01)))),
        )

        samples: dict[tuple[str, int], list[dict[str, float]]] = {
            c: [] for c in configs
        }
        eager_us_map: dict[tuple[str, int], list[float]] = {c: [] for c in configs}
        for r in range(rounds):
            order = configs if (r % 2 == 0) else list(reversed(configs))
            for cfg in order:
                samples[cfg].append(
                    _measure_cg_window(
                        graphs[cfg][0],
                        ring,
                        preheat_reps=preheat_reps,
                        meas_reps=meas_reps,
                        meter=meter,
                    )
                )
            # Also sample eager latency in interleaved order.
            for cfg in order:
                eager_us_map[cfg].append(
                    _measure_eager_window(
                        ops_mhc,
                        ring,
                        mode=cfg[0],
                        mxfp8_mode=mxfp8_mode,
                        m_tiles=cfg[1],
                        iters=eager_iters,
                    )
                )

        base_med_us = statistics.median(
            s["us"] for s in samples[("base_post_v2_prefetch", -1)]
        )
        base_med_mj = statistics.median(
            s["mj"] for s in samples[("base_post_v2_prefetch", -1)]
        )
        base_med_eager = statistics.median(eager_us_map[("base_post_v2_prefetch", -1)])
        print(
            f"\n--- M={rows} (ring={ring_slots}x = {ring_mb:.0f} MiB, "
            f"meas={meas_reps}x{ring_slots} calls, "
            f"GDDR7 floor={phys_floor_us:.1f} us) ---"
        )
        print(
            f"  {'config':18s} | {'gpu_us':>8s} | {'d_gpu%':>8s} | {'GB/s':>7s} | "
            f"{'eager_us':>8s} | {'d_eag%':>7s} | {'mJ/call':>8s} | {'d_mJ%':>7s} | "
            f"{'avgW':>6s} | {'600W_eq':>8s}"
        )
        for cfg in configs:
            mode, mt = cfg
            label = mode if mt < 0 else f"{mode}_mt{mt}"
            med_us = statistics.median(s["us"] for s in samples[cfg])
            med_mj = statistics.median(s["mj"] for s in samples[cfg])
            med_w = statistics.median(s["avg_w"] for s in samples[cfg])
            med_eager = statistics.median(eager_us_map[cfg])
            eq600 = med_mj / 0.600
            d_us_pct = (med_us - base_med_us) / base_med_us * 100.0
            d_eag_pct = (med_eager - base_med_eager) / base_med_eager * 100.0
            d_mj_pct = (
                (med_mj - base_med_mj) / base_med_mj * 100.0 if base_med_mj > 0 else 0.0
            )
            eff_gbps = (min_dram_bytes / 1e9) / (med_us / 1e6)
            print(
                f"  {label:18s} | {med_us:8.2f} | {d_us_pct:+7.2f}% | "
                f"{eff_gbps:7.1f} | {med_eager:8.2f} | {d_eag_pct:+6.2f}% | "
                f"{med_mj:8.3f} | {d_mj_pct:+6.2f}% | "
                f"{med_w:6.1f} | {eq600:8.2f}"
            )
            results.append(
                {
                    "rows": rows,
                    "mxfp8_mode": mxfp8_mode,
                    "mode": mode,
                    "m_tiles": mt,
                    "label": label,
                    "ring_slots": ring_slots,
                    "phys_floor_us": phys_floor_us,
                    "gpu_us": med_us,
                    "delta_gpu_pct": d_us_pct,
                    "eff_gbps": eff_gbps,
                    "eager_us": med_eager,
                    "delta_eager_pct": d_eag_pct,
                    "mj": med_mj,
                    "delta_mj_pct": d_mj_pct,
                    "avg_w": med_w,
                    "eq600_us": eq600,
                }
            )
        graphs.clear()
        del ring
        torch.accelerator.empty_cache()
    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--shapes",
        default="256,512,768,1024,1408,2048,4096,11040,11151",
        help="Comma-separated M token counts.",
    )
    ap.add_argument(
        "--modes",
        default="base_post_v2_prefetch,fused,fused_hilo,tail_p2",
        help="Comma-separated modes to compare.",
    )
    ap.add_argument(
        "--mxfp8-mode",
        type=int,
        default=1,
        choices=(0, 1, 2),
        help=(
            "PostCollapse MXFP8 mode (0=BF16 only, 1=b12x swizzled, 2=Humming compact)."
        ),
    )
    ap.add_argument("--rounds", type=int, default=4, help="Interleaved A-B-A rounds.")
    ap.add_argument(
        "--preheat-ms",
        type=float,
        default=400.0,
        help="Thermal + NVML integrator pre-heat duration (ms) per window.",
    )
    ap.add_argument(
        "--window-ms",
        type=float,
        default=1200.0,
        help="Steady-state NVML energy integration window (ms) per round.",
    )
    ap.add_argument(
        "--min-ring-mb",
        type=int,
        default=640,
        help="Minimum cold-L2 multi-buffer ring size in MiB (>=5x 128 MiB L2).",
    )
    ap.add_argument("--sweep-mtiles", action="store_true")
    ap.add_argument("--breakdown", action="store_true")
    ap.add_argument("--skip-verify", action="store_true")
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        print("ERROR: CUDA device required.", file=sys.stderr)
        return 1
    props = torch.cuda.get_device_properties(0)
    print(
        f"GPU 0: {props.name} (SM{props.major}{props.minor}, "
        f"{props.multi_processor_count} SMs, "
        f"L2={props.L2_cache_size // (1024 * 1024)} MiB)"
    )

    shapes = [int(s.strip()) for s in args.shapes.split(",") if s.strip()]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    if "base_post_v2_prefetch" not in modes:
        modes.insert(0, "base_post_v2_prefetch")

    acc: dict[str, Any] = {}
    if not args.skip_verify:
        acc = verify_accuracy_and_cudagraph(modes, mxfp8_modes=[0, 1, 2])
    bench: list[dict[str, Any]] = []
    if not args.verify_only:
        bench = bench_cold_l2_aba(
            shapes,
            modes,
            mxfp8_mode=args.mxfp8_mode,
            rounds=args.rounds,
            preheat_ms=args.preheat_ms,
            target_window_ms=args.window_ms,
            min_ring_mb=args.min_ring_mb,
            sweep_mtiles=args.sweep_mtiles,
        )
        if args.breakdown:
            bd_shapes = [s for s in (256, 512, 1024, 1408, 11040) if s in shapes]
            if not bd_shapes:
                bd_shapes = shapes[:3]
            print_cupti_breakdown(
                bd_shapes,
                modes,
                mxfp8_mode=args.mxfp8_mode,
                min_ring_mb=args.min_ring_mb,
            )
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump({"accuracy": acc, "bench": bench}, f, indent=2)
        print(f"\nWrote JSON results to {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
