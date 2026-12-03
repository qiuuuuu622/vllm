# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM120 microbenchmark for `_engram_lookup_kernel` and concurrent-stream stall probe.

Run during a maintenance window on an idle GPU (e.g. RTX PRO 6000) to validate:
1. Isolated pinned-THP host-table lookup latency and effective PCIe read GB/s
   across `(grid, BLOCK_R, EVICT_FIRST, sorted, num_warps)`.
2. Concurrent main-stream collateral stall: measures a GDDR7 bandwidth-bound
   kernel on `stream_main` while `_engram_lookup_kernel` runs on `stream_prefetch`.

Example:
    python benchmarks/kernels/benchmark_engram_lookup_sm120.py \
        --table-gb 11.8 --tokens 8192 --heads 3 --dim 256

"""

from __future__ import annotations

import argparse
import statistics

import torch

from vllm.models.deepseek_v41.common.engram import (
    _allocate_huge_page_storage,
    _engram_lookup_kernel,
)
from vllm.triton_utils import tl, triton
from vllm.utils.host_memory import collapse_huge_pages, pin_tensor, unpin_tensor
from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor


@triton.jit
def _gddr7_probe_kernel(
    src_ptr,
    dst_ptr,
    n_elements,
    BLOCK: tl.constexpr,
):
    """Streaming GDDR7 copy-scale kernel mimicking Layer 0 mHC / expand pressure."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(src_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(
        dst_ptr + offs, (x * 1.0009765625 + 0.0009765625).to(tl.bfloat16), mask=mask
    )


def _alloc_host_table(
    num_rows: int, dim: int, block_size: int, use_thp: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    scale_dim = dim // block_size
    weight_bytes = num_rows * dim
    scale_bytes = num_rows * scale_dim
    if use_thp:
        allocated = _allocate_huge_page_storage(weight_bytes + scale_bytes)
        if allocated is not None:
            packed, huge, span = allocated
            if huge < span:
                unpin_tensor(packed)
                try:
                    huge, span = collapse_huge_pages(packed.data_ptr(), packed.nbytes)
                finally:
                    pin_tensor(packed)
            print(
                f"THP table: {packed.nbytes / (1 << 30):.2f} GiB "
                f"({100.0 * huge / packed.nbytes:.1f}% huge pages)"
            )
            weight = packed[:weight_bytes].view(torch.float8_e4m3fn).view(-1, dim)
            scales = packed[weight_bytes:].view(-1, scale_dim)
            weight.view(torch.uint8).fill_(0x38)
            scales.fill_(127)
            return weight, scales, packed
    weight = torch.empty(
        num_rows, dim, dtype=torch.float8_e4m3fn, device="cpu", pin_memory=True
    )
    scales = torch.empty(
        num_rows, scale_dim, dtype=torch.uint8, device="cpu", pin_memory=True
    )
    weight.view(torch.uint8).fill_(0x38)
    scales.fill_(127)
    return weight, scales, None


def _time_ms(fn, *, warmup: int, iters: int) -> tuple[float, float]:
    for _ in range(warmup):
        fn()
    torch.accelerator.synchronize()
    times: list[float] = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(iters):
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    times.sort()
    p99_idx = min(len(times) - 1, int(0.99 * len(times)))
    return statistics.median(times), times[p99_idx]


def _launch_lookup(
    w_uva: torch.Tensor,
    s_uva: torch.Tensor,
    ids: torch.Tensor,
    out: torch.Tensor,
    *,
    num_rows_table: int,
    heads: int,
    dim: int,
    block_size: int,
    grid: int,
    block_r: int,
    num_warps: int,
    evict_first: bool,
    sorted_mode: bool,
) -> None:
    rows = ids.shape[0] * heads
    dst = ids
    src_ids = ids
    if sorted_mode:
        src_ids, dst = ids.flatten().sort()
        dst = dst.int()
    _engram_lookup_kernel[(grid,)](
        w_uva,
        s_uva,
        src_ids,
        dst,
        out,
        0,
        num_rows_table,
        rows,
        ids.stride(0),
        ids.stride(1),
        HEAD_START=0,
        LOCAL_HEADS=heads,
        TOTAL_HEADS=heads,
        DIM=dim,
        QUANT_BLOCK=block_size,
        BLOCK_R=block_r,
        GRID=grid,
        SORTED=sorted_mode,
        PACKED=False,
        OUT_STRIDE=out.stride(0),
        EVICT_FIRST=evict_first,
        num_warps=num_warps,
    )


def _measure_collateral_stall(
    run_lookup,
    run_probe,
    *,
    warmup: int,
    iters: int,
) -> tuple[float, float, float]:
    """Measure main-stream probe latency alone vs concurrent with host lookup."""
    base_ms, _ = _time_ms(run_probe, warmup=warmup, iters=iters)
    stream_main = torch.cuda.Stream()
    stream_prefetch = torch.cuda.Stream()
    for _ in range(warmup):
        with torch.cuda.stream(stream_prefetch):
            run_lookup()
        with torch.cuda.stream(stream_main):
            run_probe()
    torch.accelerator.synchronize()

    probe_times: list[float] = []
    lookup_times: list[float] = []
    for _ in range(iters):
        gate = torch.cuda.Event()
        p_s, p_e = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        l_s, l_e = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        gate.record()
        stream_prefetch.wait_event(gate)
        stream_main.wait_event(gate)
        with torch.cuda.stream(stream_prefetch):
            l_s.record(stream_prefetch)
            run_lookup()
            l_e.record(stream_prefetch)
        with torch.cuda.stream(stream_main):
            p_s.record(stream_main)
            run_probe()
            p_e.record(stream_main)
        torch.accelerator.synchronize()
        probe_times.append(p_s.elapsed_time(p_e))
        lookup_times.append(l_s.elapsed_time(l_e))
    return base_ms, statistics.median(probe_times), statistics.median(lookup_times)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table-gb", type=float, default=2.0)
    parser.add_argument("--tokens", type=int, default=8192)
    parser.add_argument("--heads", type=int, default=3)
    parser.add_argument("--dim", type=int, default=256)
    parser.add_argument("--block-size", type=int, default=32)
    parser.add_argument("--no-thp", action="store_true")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    args = parser.parse_args()

    device = torch.device("cuda")
    props = torch.cuda.get_device_properties(device)
    num_sms = props.multi_processor_count
    row_bytes = args.dim + args.dim // args.block_size
    num_rows_table = int((args.table_gb * (1 << 30)) // row_bytes)
    print(
        f"GPU={props.name} SMs={num_sms} table_rows={num_rows_table:,} "
        f"M={args.tokens} heads={args.heads} useful_bytes="
        f"{args.tokens * args.heads * row_bytes / 1e6:.2f} MB"
    )

    weight, scales, _keepalive = _alloc_host_table(
        num_rows_table, args.dim, args.block_size, use_thp=not args.no_thp
    )
    w_uva = get_accelerator_view_from_cpu_tensor(weight)
    s_uva = get_accelerator_view_from_cpu_tensor(scales)
    ids = torch.randint(
        0, num_rows_table, (args.tokens, args.heads), dtype=torch.int32, device=device
    )
    out = torch.empty(
        args.tokens, args.heads, args.dim, dtype=torch.bfloat16, device=device
    )

    # Probe tensor ~80 MiB (8192 x 5120 BF16), representative of Layer 0 mHC traffic.
    probe_n = args.tokens * 5120
    probe_src = torch.randn(probe_n, dtype=torch.bfloat16, device=device)
    probe_dst = torch.empty_like(probe_src)

    def run_probe() -> None:
        _gddr7_probe_kernel[(triton.cdiv(probe_n, 1024),)](
            probe_src, probe_dst, probe_n, BLOCK=1024
        )

    configs = [
        ("legacy_94x128_evict0", num_sms // 2, 128, 8, False, False),
        ("opt_94x128_evict1", num_sms // 2, 128, 8, True, False),
        ("opt_32x16_evict1", min(32, num_sms // 2), 16, 4, True, False),
        ("opt_16x16_evict1", min(16, num_sms // 2), 16, 4, True, False),
        ("opt_8x16_evict1", min(8, num_sms // 2), 16, 4, True, False),
        ("opt_16x16_sorted", min(16, num_sms // 2), 16, 4, True, True),
    ]
    useful_mb = args.tokens * args.heads * row_bytes / 1e6
    header = (
        f"{'config':<22} {'iso_p50(ms)':>11} {'iso_p99(ms)':>11} {'BW(GB/s)':>9} "
        f"{'probe_base(ms)':>14} {'probe_conc(ms)':>14} "
        f"{'slowdown':>9} {'conc_lkp(ms)':>12}"
    )
    print(header)
    print("-" * len(header))
    for name, grid, block_r, warps, evict_first, sorted_mode in configs:
        run_lkp = lambda g=grid, br=block_r, w=warps, ef=evict_first, sm=sorted_mode: (  # noqa: E731
            _launch_lookup(
                w_uva,
                s_uva,
                ids,
                out,
                num_rows_table=num_rows_table,
                heads=args.heads,
                dim=args.dim,
                block_size=args.block_size,
                grid=g,
                block_r=br,
                num_warps=w,
                evict_first=ef,
                sorted_mode=sm,
            )
        )
        iso_p50, iso_p99 = _time_ms(run_lkp, warmup=args.warmup, iters=args.iters)
        base_ms, conc_probe_ms, conc_lkp_ms = _measure_collateral_stall(
            run_lkp, run_probe, warmup=args.warmup, iters=args.iters
        )
        bw = useful_mb / iso_p50
        slowdown = conc_probe_ms / max(base_ms, 1e-6)
        print(
            f"{name:<22} {iso_p50:11.3f} {iso_p99:11.3f} {bw:9.2f} "
            f"{base_ms:14.3f} {conc_probe_ms:14.3f} "
            f"{slowdown:8.2f}x {conc_lkp_ms:12.3f}"
        )


if __name__ == "__main__":
    main()
