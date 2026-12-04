# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Replay a traced dense FP8 shape in a cold-L2 graph, one process per policy."""

import argparse
import json
import os
import warnings

import torch
from benchmark_fp8_block_dense_gemm import native_fp8_operands

from vllm.utils.deep_gemm import (
    fp8_gemm_nt,
    get_sm120_fp8_calibration_policy,
    transform_sf_into_required_layout,
)


def run(m, n, k, stride, packed, rounds):
    from flashinfer.testing import bench_gpu_time_with_cupti

    props = torch.cuda.get_device_properties(0)
    if props.major != 12:
        raise ValueError("expected an SM12x GPU")
    expected = (
        int(os.getenv("DG_SM120_FP8_SWAP_AB_MAX_M", "16")),
        int(os.getenv("DG_SM120_FP8_SPLIT_K", "0")),
    )
    policy = get_sm120_fp8_calibration_policy(expected)
    torch.manual_seed(42)
    x, w = native_fp8_operands(
        torch.randn(m, k, device="cuda", dtype=torch.bfloat16),
        torch.randn(n, k, device="cuda", dtype=torch.bfloat16),
        use_ue8m0=True,
    )
    d = torch.empty_strided((m, n), (stride, 1), dtype=torch.bfloat16, device="cuda")
    # Sample columns across the whole output; dequantize the same FP8 inputs.
    cols = torch.linspace(0, n - 1, min(128, n), device="cuda").long()
    rows = min(32, m)
    a = x[0][:rows].double().view(rows, -1, 128) * x[1][:rows, :, None]
    b = (
        w[0].view(torch.uint8)[cols].view(w[0].dtype).double().view(len(cols), -1, 128)
        * w[1][cols // 128, :, None]
    )
    ref = a.flatten(1) @ b.flatten(1).T
    if packed:

        def pack(sf, mn, is_a):
            return transform_sf_into_required_layout(
                sf, mn, k, (1, 128, 128), is_sfa=is_a
            )

        x = (x[0], pack(x[1], m, True))
        w = (w[0], pack(w[1], n, False))
        if x[1].dtype != torch.int32 or w[1].dtype != torch.int32:
            raise RuntimeError("packed scales require VLLM_USE_DEEP_GEMM_E8M0=1")

    def gemm(a, b, out):
        fp8_gemm_nt(a, b, out, is_deep_gemm_e8m0_used=True)

    gemm(x, w, d)
    delta = d[:rows, cols].double() - ref
    rel_l2 = (delta.norm() / ref.norm()).item()
    if not rel_l2 < 0.01:
        raise ValueError(
            f"FP8 GEMM disagrees with dequantized inputs: relative L2={rel_l2}"
        )
    torch.accelerator.reset_peak_memory_stats()
    baseline = torch.accelerator.memory_allocated()
    gemm(x, w, d)
    torch.accelerator.synchronize()
    temp_bytes = torch.accelerator.max_memory_allocated() - baseline
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="(?i).*falling back to CUDA events.*")
        ms = bench_gpu_time_with_cupti(
            gemm,
            input_args=(x, w, d),
            use_cuda_graph=True,
            cold_l2_cache=True,
            dry_run_iters=5,
            repeat_iters=rounds,
        )
    p50, p95 = (
        torch.tensor(ms, dtype=torch.float64)
        .quantile(torch.tensor([0.5, 0.95], dtype=torch.float64))
        .tolist()
    )
    return dict(
        m=m,
        n=n,
        k=k,
        gpu=props.name,
        sms=props.multi_processor_count,
        d_stride=d.stride(),
        scale_dtype=str(w[1].dtype),
        scale_strides=[x[1].stride(), w[1].stride()],
        requested_swap_max_m=expected[0],
        requested_split_k=expected[1],
        native_policy=policy,
        swap_ab=(m <= policy[0]) if policy is not None else None,
        forced_split_k=(policy[1] or None) if policy is not None else None,
        temp_peak_bytes=temp_bytes,
        sampled_rel_l2=rel_l2,
        rounds=rounds,
        graph_cold_p50_us=p50 * 1000,
        graph_cold_p95_us=p95 * 1000,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shape", nargs=3, type=int, required=True, metavar=("M", "N", "K"))
    p.add_argument(
        "--out-stride", type=int, help="output row stride in elements (default N)"
    )
    p.add_argument("--scales", choices=("fp32", "packed"), required=True)
    p.add_argument("--rounds", type=int, default=30)
    args = p.parse_args()
    m, n, k = args.shape
    stride = n if args.out_stride is None else args.out_stride
    if min(m, n, k, args.rounds) <= 0 or k % 128 or stride < n:
        p.error(
            "expected positive dimensions and rounds, K divisible by 128, "
            "and output stride >= N"
        )
    print(json.dumps(run(m, n, k, stride, args.scales == "packed", args.rounds)))
