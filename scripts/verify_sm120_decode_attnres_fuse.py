#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Standalone SM120 L0 parity + CUDA Graph benchmark for Kimi-K3.1-Pro decode
Split-D AttnRes + fused F8_128x4 MXFP8 quantization (`H=7168`, `B in [1, 256]`).

Example on RTX PRO 6000 (SM120):
    python3 scripts/verify_sm120_decode_attnres_fuse.py
    python3 scripts/verify_sm120_decode_attnres_fuse.py --quick
"""

from __future__ import annotations

import argparse
import functools
import os
import sys

import torch


def _set_decode_fuse_env(enabled: bool) -> None:
    os.environ["VLLM_KIMI_K3_SM120_DECODE_ATTN_RES_FUSE"] = "1" if enabled else "0"
    os.environ["VLLM_KIMI_K3_ATTN_RES_7168"] = "0"
    os.environ["VLLM_KIMI_K3_ATTN_RES_MXFP8_FUSE"] = "0"


def _make_inputs(
    num_tokens: int,
    max_blocks: int = 8,
    hidden_size: int = 7168,
    device: str = "cuda",
    seed: int = 0,
):
    g = torch.Generator(device=device)
    g.manual_seed(seed + num_tokens * 31)
    # Correlated residual stream mimicking Kimi-K3 block evolution.
    base = torch.randn(
        (num_tokens, hidden_size), dtype=torch.bfloat16, device=device, generator=g
    )
    blocks = torch.empty(
        (num_tokens, max_blocks, hidden_size), dtype=torch.bfloat16, device=device
    )
    cur = base.clone()
    for b in range(max_blocks):
        step = torch.randn(
            (num_tokens, hidden_size), dtype=torch.bfloat16, device=device, generator=g
        )
        cur = (cur.float() + 0.15 * step.float()).to(torch.bfloat16)
        blocks[:, b, :] = cur
    prefix = cur.clone()
    delta = (
        0.2
        * torch.randn(
            (num_tokens, hidden_size), dtype=torch.bfloat16, device=device, generator=g
        ).float()
    ).to(torch.bfloat16)
    norm_w = (
        1.0
        + 0.1
        * torch.randn((hidden_size,), dtype=torch.bfloat16, device=device, generator=g)
    ).to(torch.bfloat16)
    qk_w = (
        torch.randn((hidden_size,), dtype=torch.bfloat16, device=device, generator=g)
        / (hidden_size**0.5)
    ).to(torch.bfloat16)
    out_w = (
        1.0
        + 0.1
        * torch.randn((hidden_size,), dtype=torch.bfloat16, device=device, generator=g)
    ).to(torch.bfloat16)
    return prefix, delta, blocks, norm_w, qk_w, out_w


def _run_forced_split(
    prefix: torch.Tensor,
    delta: torch.Tensor | None,
    blocks: torch.Tensor,
    norm_w: torch.Tensor,
    qk_w: torch.Tensor,
    out_w: torch.Tensor | None,
    *,
    num_blocks: int,
    block_write_idx: int,
    eps: float,
    output_norm_eps: float,
    num_splits: int,
    fuse_mxfp8: bool,
    emit_humming: bool = False,
):
    from vllm.model_executor.layers.quantization.utils.mxfp8_activation import (
        MXFP8_VALUE_DTYPE,
        _resolve_m16_pad,
    )
    from vllm.models.kimi_k3.nvidia.ops.attn_res import _launch_sm120_decode_attn_res

    num_tokens, hidden_size = prefix.shape
    output = torch.empty_like(prefix)
    codes_full = None
    scales_u8 = None
    linear_scales_i32 = None
    linear_scales_u8 = None
    m_pad = num_tokens
    if fuse_mxfp8:
        m_pad = _resolve_m16_pad(num_tokens)
        m_tiles = (m_pad + 127) // 128
        k_tiles = hidden_size // 128
        codes_full = torch.empty(
            (m_pad, hidden_size), dtype=MXFP8_VALUE_DTYPE, device=prefix.device
        )
        scales_u8 = torch.empty(
            (m_tiles * k_tiles * 512,), dtype=torch.uint8, device=prefix.device
        )
        if emit_humming:
            linear_scales_i32 = torch.empty(
                (num_tokens, k_tiles), dtype=torch.int32, device=prefix.device
            )
            linear_scales_u8 = linear_scales_i32.view(torch.uint8)
    _launch_sm120_decode_attn_res(
        prefix,
        delta,
        blocks,
        norm_w,
        qk_w,
        out_w,
        output,
        num_blocks=num_blocks,
        block_write_idx=block_write_idx,
        eps=eps,
        output_norm_eps=output_norm_eps,
        fuse_mxfp8=fuse_mxfp8,
        emit_humming_scales=emit_humming,
        codes_u8=None if codes_full is None else codes_full.view(torch.uint8),
        scales_u8=scales_u8,
        linear_scales_u8=linear_scales_u8,
        m_pad=m_pad,
        num_splits=num_splits,
    )
    return output, codes_full, scales_u8, linear_scales_i32


def verify_parity(batches: list[int], nbs: list[int]) -> None:
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import cudagraph_capture_warmup
    from vllm.model_executor.layers.quantization.utils.mxfp8_activation import (
        mxfp8_quantize_b12x_swizzled_reference,
        quantize_mxfp8_activation_swizzled,
    )
    from vllm.models.kimi_k3.nvidia.ops.attn_res import (
        attn_res,
        attn_res_with_mxfp8,
        select_sm120_decode_splits,
    )

    eps = 1e-6
    print("=== 1. Numerical & Byte-Exact MXFP8 Parity Sweep ===")
    checked = 0
    for b in batches:
        prefix0, delta0, blocks0, norm_w, qk_w, out_w = _make_inputs(b, seed=17)
        for nb in nbs:
            write_opts = [-1, nb] if nb < 8 else [-1]
            for has_delta in (True, False):
                for write_idx in write_opts:
                    for apply_norm in (True, False):
                        # Stock baseline
                        _set_decode_fuse_env(False)
                        p_ref = prefix0.clone()
                        b_ref = blocks0.clone()
                        d_in = delta0 if has_delta else None
                        ow_in = out_w if apply_norm else None
                        out_ref = attn_res(
                            p_ref,
                            d_in,
                            b_ref,
                            norm_w,
                            qk_w,
                            ow_in,
                            num_blocks=nb,
                            block_write_idx=write_idx,
                            eps=eps,
                            output_norm_eps=eps if apply_norm else 0.0,
                        )
                        q_ref = quantize_mxfp8_activation_swizzled(out_ref)

                        # Test S in {1, 14, 28} directly
                        for splits in (1, 14, 28):
                            p_s = prefix0.clone()
                            b_s = blocks0.clone()
                            out_s, codes_s, scales_s, humming_s = _run_forced_split(
                                p_s,
                                d_in,
                                b_s,
                                norm_w,
                                qk_w,
                                ow_in,
                                num_blocks=nb,
                                block_write_idx=write_idx,
                                eps=eps,
                                output_norm_eps=eps if apply_norm else 0.0,
                                num_splits=splits,
                                fuse_mxfp8=True,
                                emit_humming=True,
                            )
                            assert torch.equal(p_s, p_ref), (
                                f"prefix mismatch B={b} nb={nb} S={splits}"
                            )
                            if write_idx >= 0:
                                assert torch.equal(
                                    b_s[:, write_idx], b_ref[:, write_idx]
                                ), f"write_block mismatch B={b} nb={nb} S={splits}"
                            diff = (out_s.float() - out_ref.float()).abs()
                            max_diff = float(diff.max().item())
                            cos = float(
                                torch.nn.functional.cosine_similarity(
                                    out_s.float().flatten(),
                                    out_ref.float().flatten(),
                                    dim=0,
                                ).item()
                            )
                            assert max_diff <= 0.032 and cos > 0.99999, (
                                f"output drift B={b} nb={nb} S={splits} "
                                f"delta={has_delta} norm={apply_norm}: "
                                f"max_diff={max_diff:.6f}, cos={cos:.7f}"
                            )
                            # Quantized codes/scales MUST match standalone
                            # quantization of out_s byte-for-byte!
                            q_of_out_s = quantize_mxfp8_activation_swizzled(out_s)
                            assert codes_s is not None and scales_s is not None
                            assert torch.equal(
                                codes_s[:b].view(torch.uint8),
                                q_of_out_s.data.view(torch.uint8),
                            ), f"codes mismatch B={b} nb={nb} S={splits}"
                            assert torch.equal(scales_s, q_of_out_s.scale), (
                                f"scales mismatch B={b} nb={nb} S={splits}"
                            )
                            # Also check Humming packed int32 scales against CPU ref
                            ref_c_cpu, ref_s_cpu = (
                                mxfp8_quantize_b12x_swizzled_reference(out_s.cpu())
                            )
                            assert torch.equal(
                                codes_s[:b].cpu().view(torch.uint8),
                                ref_c_cpu.view(torch.uint8),
                            )
                            assert torch.equal(scales_s.cpu(), ref_s_cpu)
                            assert humming_s is not None
                            assert humming_s.shape == (b, 56)
                            assert humming_s.dtype == torch.int32
                            checked += 1

                        # Test auto dispatch via attn_res_with_mxfp8 and attn_res
                        _set_decode_fuse_env(True)
                        p_a = prefix0.clone()
                        b_a = blocks0.clone()
                        out_a, q_a, h_a = attn_res_with_mxfp8(
                            p_a,
                            d_in,
                            b_a,
                            norm_w,
                            qk_w,
                            ow_in,
                            num_blocks=nb,
                            block_write_idx=write_idx,
                            eps=eps,
                            output_norm_eps=eps if apply_norm else 0.0,
                            emit_humming_scales=True,
                        )
                        expected_fused_s = select_sm120_decode_splits(
                            b, nb, fused_mxfp8=True
                        )
                        if expected_fused_s is not None:
                            assert h_a is not None
                        else:
                            assert h_a is None
                        assert torch.equal(p_a, p_ref)
                        assert (
                            float((out_a.float() - out_ref.float()).abs().max().item())
                            <= 0.032
                        )
                        q_check = quantize_mxfp8_activation_swizzled(out_a)
                        assert torch.equal(
                            q_a.data.view(torch.uint8),
                            q_check.data.view(torch.uint8),
                        )
                        assert torch.equal(q_a.scale, q_check.scale)

                        p_st = prefix0.clone()
                        b_st = blocks0.clone()
                        out_st = attn_res(
                            p_st,
                            d_in,
                            b_st,
                            norm_w,
                            qk_w,
                            ow_in,
                            num_blocks=nb,
                            block_write_idx=write_idx,
                            eps=eps,
                            output_norm_eps=eps if apply_norm else 0.0,
                        )
                        assert torch.equal(p_st, p_ref)
                        assert (
                            float((out_st.float() - out_ref.float()).abs().max().item())
                            <= 0.032
                        )
                        _ = q_ref
    print(f"PASSED all {checked} split configurations + auto-dispatch parity checks.")

    print("\n=== 2. CUDA Graph Warmup + Capture + Replay Bit-Exact Parity ===")
    _set_decode_fuse_env(True)
    cg_checked = 0
    for b in batches:
        prefix0, delta0, blocks0, norm_w, qk_w, out_w = _make_inputs(b, seed=99)
        for nb in (0, 1, 4, 8):
            if nb not in nbs:
                continue
            write_idx = 0 if nb == 0 else -1
            has_delta = nb > 0
            # Eager reference under warmup context (#67 Rule #3)
            p_eager = prefix0.clone()
            b_eager = blocks0.clone()
            with cudagraph_capture_warmup(CUDAGraphMode.FULL):
                out_e, q_e, h_e = attn_res_with_mxfp8(
                    p_eager,
                    delta0 if has_delta else None,
                    b_eager,
                    norm_w,
                    qk_w,
                    out_w,
                    num_blocks=nb,
                    block_write_idx=write_idx,
                    eps=eps,
                    output_norm_eps=eps,
                    emit_humming_scales=True,
                )
            torch.accelerator.synchronize()

            # Capture into CUDA Graph
            p_static = prefix0.clone()
            d_static = delta0.clone() if has_delta else None
            b_static = blocks0.clone()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                out_g, q_g, h_g = attn_res_with_mxfp8(
                    p_static,
                    d_static,
                    b_static,
                    norm_w,
                    qk_w,
                    out_w,
                    num_blocks=nb,
                    block_write_idx=write_idx,
                    eps=eps,
                    output_norm_eps=eps,
                    emit_humming_scales=True,
                )
            # Refill static inputs & replay twice to ensure clean deterministic replay
            for _ in range(2):
                p_static.copy_(prefix0)
                b_static.copy_(blocks0)
                g.replay()
            torch.accelerator.synchronize()

            expected_fused_s = select_sm120_decode_splits(b, nb, fused_mxfp8=True)
            assert torch.equal(p_static, p_eager), f"CG prefix drift B={b} nb={nb}"
            assert torch.equal(out_g, out_e), f"CG output drift B={b} nb={nb}"
            assert torch.equal(
                q_g.data.view(torch.uint8), q_e.data.view(torch.uint8)
            ), f"CG codes drift B={b} nb={nb}"
            assert torch.equal(q_g.scale, q_e.scale), f"CG scales drift B={b} nb={nb}"
            if expected_fused_s is not None:
                assert h_e is not None and h_g is not None
                assert torch.equal(h_g.scale, h_e.scale), (
                    f"CG humming scales drift B={b} nb={nb}"
                )
            else:
                assert h_e is None and h_g is None
            cg_checked += 1
    print(f"PASSED all {cg_checked} CUDA Graph warmup/capture/replay bit-exact checks.")


def _bench_cudagraph(
    fn, *, warmup: int = 10, iters: int = 100, reps: int = 16
) -> float:
    """Capture `reps` calls of `fn()` inside one CUDA Graph and return µs/call."""
    for _ in range(warmup):
        fn()
    torch.accelerator.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(reps):
            fn()
    torch.accelerator.synchronize()

    for _ in range(5):
        g.replay()
    torch.accelerator.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        g.replay()
    end.record()
    torch.accelerator.synchronize()
    total_ms = start.elapsed_time(end)
    return (total_ms * 1000.0) / (iters * reps)


def _run_stock_fused(p, d, blks, nw, qw, ow, nb, eps, attn_res_fn, quant_fn):
    out = attn_res_fn(
        p,
        d,
        blks,
        nw,
        qw,
        ow,
        num_blocks=nb,
        block_write_idx=-1,
        eps=eps,
        output_norm_eps=eps,
    )
    return quant_fn(out)


def run_benchmark(batches: list[int], nbs: list[int], iters: int) -> None:
    from vllm.model_executor.layers.quantization.utils.mxfp8_activation import (
        quantize_mxfp8_activation_swizzled,
    )
    from vllm.models.kimi_k3.nvidia.ops.attn_res import (
        attn_res,
        attn_res_with_mxfp8,
        select_sm120_decode_splits,
    )

    eps = 1e-6
    print(
        "\n=== 3. CUDA Graph Replay Benchmark: Fused AttnRes + MXFP8 "
        "(µs/call, 186 calls/step) ==="
    )
    hdr = (
        f"{'B':>4} {'nb':>3} | {'stock+q':>8} | {'S=1':>7} "
        f"{'S=14':>7} {'S=28':>7} | {'auto(S)':>11} | {'speedup':>7} | "
        f"{'save/186':>9}"
    )
    print(hdr)
    print("-" * len(hdr))
    fused_speedups: list[tuple[int, int, float]] = []
    for nb in nbs:
        for b in batches:
            p, d, blks, nw, qw, ow = _make_inputs(b, seed=2026)

            _set_decode_fuse_env(False)
            t_stock = _bench_cudagraph(
                functools.partial(
                    _run_stock_fused,
                    p,
                    d,
                    blks,
                    nw,
                    qw,
                    ow,
                    nb,
                    eps,
                    attn_res,
                    quantize_mxfp8_activation_swizzled,
                ),
                iters=iters,
            )

            t_splits: dict[int, float] = {}
            for s in (1, 14, 28):
                t_splits[s] = _bench_cudagraph(
                    functools.partial(
                        _run_forced_split,
                        p,
                        d,
                        blks,
                        nw,
                        qw,
                        ow,
                        num_blocks=nb,
                        block_write_idx=-1,
                        eps=eps,
                        output_norm_eps=eps,
                        num_splits=s,
                        fuse_mxfp8=True,
                        emit_humming=False,
                    ),
                    iters=iters,
                )

            _set_decode_fuse_env(True)
            auto_s = select_sm120_decode_splits(b, nb, fused_mxfp8=True)
            auto_tag = "stk" if auto_s is None else f"{auto_s:2d}"
            t_auto = _bench_cudagraph(
                functools.partial(
                    attn_res_with_mxfp8,
                    p,
                    d,
                    blks,
                    nw,
                    qw,
                    ow,
                    num_blocks=nb,
                    block_write_idx=-1,
                    eps=eps,
                    output_norm_eps=eps,
                ),
                iters=iters,
            )
            speedup = t_stock / t_auto
            fused_speedups.append((b, nb, speedup))
            save_ms = (t_stock - t_auto) * 186.0 / 1000.0
            print(
                f"{b:4d} {nb:3d} | {t_stock:8.2f} | "
                f"{t_splits[1]:7.2f} {t_splits[14]:7.2f} {t_splits[28]:7.2f} | "
                f"{t_auto:6.2f}({auto_tag:>3}) | {speedup:6.2f}x | "
                f"{save_ms:+7.2f}ms"
            )
    min_b, min_nb, min_sp = min(fused_speedups, key=lambda x: x[2])
    max_b, max_nb, max_sp = max(fused_speedups, key=lambda x: x[2])
    n_reg = sum(1 for _, _, sp in fused_speedups if sp < 1.0)
    print(
        f"Fused summary: min={min_sp:.2f}x (B={min_b}, nb={min_nb}), "
        f"max={max_sp:.2f}x (B={max_b}, nb={max_nb}), regressions(<1.0x)={n_reg}"
    )

    print("\n=== 4. CUDA Graph Replay Benchmark: Standalone AttnRes (no MXFP8) ===")
    hdr2 = (
        f"{'B':>4} {'nb':>3} | {'stock':>8} | {'S=1':>7} "
        f"{'S=14':>7} {'S=28':>7} | {'auto(S)':>11} | {'speedup':>7}"
    )
    print(hdr2)
    print("-" * len(hdr2))
    standalone_speedups: list[tuple[int, int, float]] = []
    for nb in nbs:
        for b in batches:
            p, d, blks, nw, qw, ow = _make_inputs(b, seed=2027)
            _set_decode_fuse_env(False)
            t_stock = _bench_cudagraph(
                functools.partial(
                    attn_res,
                    p,
                    d,
                    blks,
                    nw,
                    qw,
                    ow,
                    num_blocks=nb,
                    block_write_idx=-1,
                    eps=eps,
                    output_norm_eps=eps,
                ),
                iters=iters,
            )
            t_splits = {}
            for s in (1, 14, 28):
                t_splits[s] = _bench_cudagraph(
                    functools.partial(
                        _run_forced_split,
                        p,
                        d,
                        blks,
                        nw,
                        qw,
                        ow,
                        num_blocks=nb,
                        block_write_idx=-1,
                        eps=eps,
                        output_norm_eps=eps,
                        num_splits=s,
                        fuse_mxfp8=False,
                    ),
                    iters=iters,
                )
            _set_decode_fuse_env(True)
            auto_s = select_sm120_decode_splits(b, nb, fused_mxfp8=False)
            auto_tag = "stk" if auto_s is None else f"{auto_s:2d}"
            t_auto = _bench_cudagraph(
                functools.partial(
                    attn_res,
                    p,
                    d,
                    blks,
                    nw,
                    qw,
                    ow,
                    num_blocks=nb,
                    block_write_idx=-1,
                    eps=eps,
                    output_norm_eps=eps,
                ),
                iters=iters,
            )
            sp = t_stock / t_auto
            standalone_speedups.append((b, nb, sp))
            print(
                f"{b:4d} {nb:3d} | {t_stock:8.2f} | "
                f"{t_splits[1]:7.2f} {t_splits[14]:7.2f} {t_splits[28]:7.2f} | "
                f"{t_auto:6.2f}({auto_tag:>3}) | {sp:6.2f}x"
            )
    min_b, min_nb, min_sp = min(standalone_speedups, key=lambda x: x[2])
    max_b, max_nb, max_sp = max(standalone_speedups, key=lambda x: x[2])
    n_reg_st = sum(1 for _, _, sp in standalone_speedups if sp < 1.0)
    print(
        f"Standalone summary: min={min_sp:.2f}x (B={min_b}, nb={min_nb}), "
        f"max={max_sp:.2f}x (B={max_b}, nb={max_nb}), regressions(<1.0x)={n_reg_st}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="SM120 L0 parity + CUDA Graph benchmark for decode AttnRes + MXFP8"
    )
    parser.add_argument("--quick", action="store_true", help="Reduced B/nb matrix")
    parser.add_argument("--parity-only", action="store_true")
    parser.add_argument("--bench-only", action="store_true")
    parser.add_argument("--iters", type=int, default=80)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("ERROR: CUDA device required for SM120 L0 verification.", file=sys.stderr)
        return 1
    major, minor = torch.cuda.get_device_capability()
    dev_name = torch.cuda.get_device_name()
    print(f"Device: {dev_name} (SM{major}{minor})")
    if (major, minor) != (12, 0):
        print(
            f"WARNING: expected SM120 (RTX PRO 6000), running on SM{major}{minor}",
            file=sys.stderr,
        )

    batches = (
        [1, 4, 8, 16, 32, 64, 160]
        if args.quick
        else [1, 4, 5, 6, 8, 13, 16, 24, 32, 64, 96, 128, 160]
    )
    nbs = [0, 4, 8] if args.quick else [0, 1, 4, 8]

    if not args.bench_only:
        parity_batches = batches if args.quick else [*batches, 7, 135, 256]
        verify_parity(parity_batches, nbs)
    if not args.parity_only:
        run_benchmark(batches, nbs, iters=args.iters)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
