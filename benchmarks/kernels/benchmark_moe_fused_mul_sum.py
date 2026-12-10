# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM120 verification and Roofline microbenchmark for `moe_fused_mul_sum`
and `ll_bf16` low-batch LM head (Refs #247).

Run on an idle SM120 GPU (e.g. RTX PRO 6000, 1792 GB/s peak GDDR7):
  python benchmarks/kernels/benchmark_moe_fused_mul_sum.py
  python benchmarks/kernels/benchmark_moe_fused_mul_sum.py --bench-lm-head
"""

from __future__ import annotations

import argparse
import statistics

import torch

from vllm.model_executor.layers.fused_moe.moe_fused_mul_sum import (
    moe_fused_mul_sum,
)
from vllm.triton_utils import tl, triton

_PRO6000_PEAK_GBPS = 1792.0
_PRO6000_DTOD_COLD_GBPS = 1451.2
_L2_FLUSH_BYTES = 256 * 1024 * 1024  # 2x RTX PRO 6000 128 MiB L2


@triton.jit(do_not_specialize=["num_tokens"])
def _legacy_mul_sum_kernel(
    inputs_ptr,
    topk_weights_ptr,
    outputs_ptr,
    top_ids_ptr,
    residual_ptr,
    num_tokens,
    stride_m,
    has_topk_ids: tl.constexpr,
    has_residual: tl.constexpr,
    top_k: tl.constexpr,
    hidden_size: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Pre-#247 baseline: 1D row grid, BLOCK_K=4096, num_warps=16, default L2."""
    pid_m = tl.program_id(0)
    n_tiles: tl.constexpr = (hidden_size + BLOCK_K - 1) // BLOCK_K
    out_row = outputs_ptr + pid_m.to(tl.int64) * hidden_size
    if pid_m >= num_tokens:
        for t in tl.range(0, n_tiles):
            offs_k = t * BLOCK_K + tl.arange(0, BLOCK_K)
            zeros = tl.zeros((BLOCK_K,), dtype=outputs_ptr.dtype.element_ty)
            tl.store(out_row + offs_k, zeros, mask=offs_k < hidden_size)
        return
    w_row = topk_weights_ptr + pid_m * top_k
    takes = ()
    weights = ()
    if has_topk_ids:
        any_valid = 0
        for n in tl.static_range(top_k):
            valid = tl.load(top_ids_ptr + pid_m * top_k + n) >= 0
            any_valid += valid.to(tl.int32)
            takes += (valid,)  # type: ignore[assignment]
            weights += (tl.load(w_row + n).to(tl.float32),)  # type: ignore[assignment]
        if not has_residual and any_valid == 0:
            return
    else:
        for n in tl.static_range(top_k):
            takes += (True,)  # type: ignore[assignment]
            weights += (tl.load(w_row + n).to(tl.float32),)  # type: ignore[assignment]
    a_row = inputs_ptr + pid_m.to(tl.int64) * stride_m
    for t in tl.range(0, n_tiles):
        offs_k = t * BLOCK_K + tl.arange(0, BLOCK_K)
        kmask = offs_k < hidden_size
        acc = tl.zeros((BLOCK_K,), dtype=tl.float32)
        for n in tl.static_range(top_k):
            if takes[n]:
                a = tl.load(a_row + n * hidden_size + offs_k, mask=kmask, other=0.0)
                acc += a.to(tl.float32) * weights[n]
        out = acc.to(outputs_ptr.dtype.element_ty)
        if has_residual:
            res_row = residual_ptr + pid_m.to(tl.int64) * hidden_size
            r = tl.load(res_row + offs_k, mask=kmask, other=0.0)
            out = (out.to(tl.float32) + r.to(tl.float32)).to(out.dtype)
        tl.store(out_row + offs_k, out, mask=kmask)


def _time_cold_us(fn, flush_buf: torch.Tensor, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        fn()
    torch.accelerator.synchronize()
    times_us: list[float] = []
    for _ in range(iters):
        flush_buf.zero_()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.accelerator.synchronize()
        times_us.append(start.elapsed_time(end) * 1000.0)
    return statistics.median(times_us)


def verify_moe_fused_mul_sum(hidden_size: int, top_k: int) -> None:
    torch.manual_seed(0)
    for num_tokens in (1, 12, 21, 256, 1024):
        rows = -(-num_tokens // 8) * 8
        inputs = torch.randn(
            num_tokens, top_k, hidden_size, dtype=torch.bfloat16, device="cuda"
        )
        weights = torch.rand(num_tokens, top_k, dtype=torch.float32, device="cuda")
        topk_ids = torch.randint(
            0, 64, (num_tokens, top_k), dtype=torch.int32, device="cuda"
        )
        if num_tokens >= 4:
            topk_ids[2, ::2] = -1
            topk_ids[3] = -1
            inputs[topk_ids < 0] = float("nan")
        residual = torch.randn(
            num_tokens, hidden_size, dtype=torch.bfloat16, device="cuda"
        )

        out_new = torch.full(
            (rows, hidden_size), float("nan"), dtype=torch.bfloat16, device="cuda"
        )
        out_old = torch.full_like(out_new, float("nan"))
        moe_fused_mul_sum(
            inputs, weights, out_new, topk_ids=topk_ids, residual=residual
        )
        _legacy_mul_sum_kernel[(rows,)](
            inputs,
            weights,
            out_old,
            topk_ids,
            residual,
            num_tokens,
            top_k * hidden_size,
            True,
            True,
            top_k,
            hidden_size,
            4096,
            num_warps=16,
            num_stages=3,
        )
        assert torch.equal(out_new, out_old), (
            f"bitwise mismatch at M={num_tokens}, top_k={top_k}, H={hidden_size}"
        )
    print(f"[PASS] Bitwise verification H={hidden_size}, top_k={top_k}")


def bench_moe_fused_mul_sum(
    ms: list[int], hidden_size: int, top_k: int, warmup: int, iters: int
) -> None:
    flush = torch.empty(_L2_FLUSH_BYTES // 4, dtype=torch.int32, device="cuda")
    print(
        f"\n=== moe_fused_mul_sum (H={hidden_size}, top_k={top_k}, BF16 + residual) ==="
    )
    print(
        f"{'M':>6} {'Bytes(MB)':>10} {'SOL(us)':>9} {'Old(us)':>9} {'New(us)':>9} "
        f"{'Old GB/s':>9} {'New GB/s':>9} {'Speedup':>8} "
        f"{'PostRdOld':>10} {'PostRdNew':>10}"
    )
    for m in ms:
        rows = -(-m // 8) * 8
        inputs = torch.randn(m, top_k, hidden_size, dtype=torch.bfloat16, device="cuda")
        weights = torch.rand(m, top_k, dtype=torch.float32, device="cuda")
        topk_ids = torch.randint(0, 64, (m, top_k), dtype=torch.int32, device="cuda")
        residual = torch.randn(m, hidden_size, dtype=torch.bfloat16, device="cuda")
        out = torch.empty(rows, hidden_size, dtype=torch.bfloat16, device="cuda")
        sink = torch.empty(rows, hidden_size, dtype=torch.bfloat16, device="cuda")

        def run_old(
            _rows: int = rows,
            _inputs: torch.Tensor = inputs,
            _weights: torch.Tensor = weights,
            _out: torch.Tensor = out,
            _topk_ids: torch.Tensor = topk_ids,
            _residual: torch.Tensor = residual,
            _m: int = m,
        ) -> None:
            _legacy_mul_sum_kernel[(_rows,)](
                _inputs,
                _weights,
                _out,
                _topk_ids,
                _residual,
                _m,
                top_k * hidden_size,
                True,
                True,
                top_k,
                hidden_size,
                4096,
                num_warps=16,
                num_stages=3,
            )

        def run_new(
            _inputs: torch.Tensor = inputs,
            _weights: torch.Tensor = weights,
            _out: torch.Tensor = out,
            _topk_ids: torch.Tensor = topk_ids,
            _residual: torch.Tensor = residual,
        ) -> None:
            moe_fused_mul_sum(
                _inputs, _weights, _out, topk_ids=_topk_ids, residual=_residual
            )

        t_old = _time_cold_us(run_old, flush, warmup, iters)
        t_new = _time_cold_us(run_new, flush, warmup, iters)
        # Measure producer + immediate downstream copy of `out` to capture L2 effect.
        t_chain_old = _time_cold_us(
            lambda _f=run_old, _s=sink, _o=out: (_f(), _s.copy_(_o)),
            flush,
            warmup,
            iters,
        )
        t_chain_new = _time_cold_us(
            lambda _f=run_new, _s=sink, _o=out: (_f(), _s.copy_(_o)),
            flush,
            warmup,
            iters,
        )
        total_bytes = m * (top_k + 2) * hidden_size * 2 + m * top_k * 8
        sol_us = (total_bytes / 1e6) / (_PRO6000_PEAK_GBPS / 1e3)
        bw_old = total_bytes / (t_old * 1e3)
        bw_new = total_bytes / (t_new * 1e3)
        print(
            f"{m:6d} {total_bytes / 1e6:10.2f} {sol_us:9.1f} {t_old:9.1f} "
            f"{t_new:9.1f} {bw_old:9.1f} {bw_new:9.1f} {t_old / t_new:7.3f}x "
            f"{t_chain_old - t_old:9.1f}u {t_chain_new - t_new:9.1f}u"
        )
    print(
        f"(Reference: RTX PRO 6000 peak={_PRO6000_PEAK_GBPS:.0f} GB/s, "
        f"cold-DRAM DtoD={_PRO6000_DTOD_COLD_GBPS:.1f} GB/s)"
    )


def bench_lm_head(ms: list[int], n: int, k: int, warmup: int, iters: int) -> None:
    from vllm.model_executor.kernels.linear.cute_dsl.ll_bf16 import (
        low_batch_bf16_lm_head,
    )

    flush = torch.empty(_L2_FLUSH_BYTES // 4, dtype=torch.int32, device="cuda")
    w = torch.randn(n, k, dtype=torch.bfloat16, device="cuda")
    print(f"\n=== SM120 LM Head (N={n}, K={k}, BF16 -> BF16) ===")
    print(
        f"{'M':>4} {'cuBLAS(us)':>11} {'ll_bf16(us)':>12} {'Speedup':>9} {'MaxErr':>9}"
    )
    for m in ms:
        x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
        ref = torch.nn.functional.linear(x, w)
        out = low_batch_bf16_lm_head(x, w, torch.bfloat16)
        t_cublas = _time_cold_us(
            lambda _x=x: torch.nn.functional.linear(_x, w), flush, warmup, iters
        )
        if out is None:
            print(
                f"{m:4d} {t_cublas:11.1f} {'(cuBLAS)':>12} {'1.00x':>9} {'0.0000':>9}"
            )
            continue
        max_err = (out.float() - ref.float()).abs().max().item()
        t_ll = _time_cold_us(
            lambda _x=x: low_batch_bf16_lm_head(_x, w, torch.bfloat16),
            flush,
            warmup,
            iters,
        )
        print(
            f"{m:4d} {t_cublas:11.1f} {t_ll:12.1f} "
            f"{t_cublas / t_ll:8.2f}x {max_err:9.4f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hidden-size", type=int, default=5120)
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument(
        "--ms", type=int, nargs="+", default=[256, 1024, 2032, 4096, 7146, 8192]
    )
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--bench-lm-head", action="store_true")
    args = parser.parse_args()

    verify_moe_fused_mul_sum(args.hidden_size, args.top_k)
    bench_moe_fused_mul_sum(
        args.ms, args.hidden_size, args.top_k, args.warmup, args.iters
    )
    if args.bench_lm_head:
        bench_lm_head([2, 4, 6, 12, 16], 16160, 5120, args.warmup, args.iters)


if __name__ == "__main__":
    main()
