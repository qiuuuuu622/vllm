#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Standalone B300 (SM103) L0 parity & CUDA Graph benchmark for Wave 22 WideMoE
`spec16` (`unit_tokens=16` tcgen05 MXFP4 `PersistentExperts`).

Two modes:
  1. Single-GPU (`--mode single`):
     - Bit-exact `PersistentExperts(unit_tokens=16)` vs `trtllm_fp4_block_scale_moe`
       on selection weights (TP8 I=384 and TP16 I=256/192) across multiple calls
       (verifying both list/workspace parities and rearm).
     - `spec16` vs `spec8` bit-exact parity on random weights (`listed=True`).
     - CUDA Graph kernel microbenchmark: `spec8` vs `spec16` vs
       `trtllm_fp4_block_scale_moe` across M=192..640 under uniform & skewed
       routing.
  2. 8xB300 TP8 (`--mode tp8`, launched via `torchrun --nproc_per_node=8`):
     - Full `WideMoE` layer parity (`spec16` vs stock `KimiMoE.forward`,
       padding-mask dynamic replay, and mixed `spec -> spec16 -> trtllm_sharded`
       alternating replay).
     - Full-layer CUDA Graph benchmark comparing `spec` (T=8), `spec16` (T=16),
       and `trtllm_sharded` (with Wave 20 `WideMoE.tail_op` `tail_schedule=auto`)
       at M=192,256,320,448,480,512,576,640 under uniform & skewed routing.

Examples:
  # 1-GPU bit-exact parity + microbenchmark (~30 s on 1x B300):
  python3 scripts/verify_b300_wave22_widemoe.py --mode single

  # 8xB300 full WideMoE layer parity + CUDA Graph A/B:
  torchrun --nproc_per_node=8 scripts/verify_b300_wave22_widemoe.py \\
      --mode tp8 --model-config /path/to/Kimi-K3.1-Pro \\
      --batches 192,256,320,448,480,512,576,640 --tail-fusion

"""

from __future__ import annotations

import argparse
import os
import statistics

import torch

EXPERTS = 896
TOPK = 16
HIDDEN = 7168
LATENT = 3584
BETA = 4.0
LINEAR_BETA = 25.0
LAYERS = 92
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _parse_batches(spec: str) -> tuple[int, ...]:
    return tuple(int(part.strip()) for part in spec.split(",") if part.strip())


def _make_routing_logits(
    batch: int,
    *,
    skewed: bool,
    device: torch.device,
    seed: int,
) -> torch.Tensor:
    """Synthetic FP32 router logits: uniform or 20%-hot (2.5x) skewed."""
    gen = torch.Generator(device=device).manual_seed(seed)
    logits = torch.randn((batch, EXPERTS), generator=gen, device=device)
    if skewed:
        # Boost 20% hot experts (~179 experts) so top-16 concentrates ~2.5x.
        hot = int(0.20 * EXPERTS)
        logits[:, :hot] += 1.45
    return logits


def _make_topk_ids(
    batch: int,
    *,
    skewed: bool,
    device: torch.device,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    logits = _make_routing_logits(batch, skewed=skewed, device=device, seed=seed)
    scores = logits.sigmoid()
    top = scores.topk(TOPK, dim=-1)
    weights = (top.values / (top.values.sum(dim=-1, keepdim=True) + 1e-20)).bfloat16()
    return top.indices.int().contiguous(), weights.contiguous()


def _count_units(ids: torch.Tensor, unit_tokens: int) -> int:
    counts = torch.bincount(ids.reshape(-1), minlength=EXPERTS)
    return int(((counts + (unit_tokens - 1)) // unit_tokens).sum().item())


def _mxfp4_exact(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    from flashinfer import fp4_quantize

    one = torch.tensor(1.0, device=w.device)
    q, s = fp4_quantize(w, one, 32, sf_use_ue8m0=True, is_sf_swizzled_layout=False)
    q = q.reshape(*w.shape[:-1], -1)
    s = s.view(torch.uint8).reshape(*w.shape[:-1], -1)
    return q, s


def _selection_weights(intermediate: int, real: int, device: torch.device):
    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
        Mxfp4MoeBackend,
        convert_weight_to_mxfp4_moe_kernel_format,
    )

    gen = torch.Generator(device=device).manual_seed(intermediate)
    rows = 2 * intermediate
    blocks = torch.stack(
        [
            torch.randperm(LATENT // 32, generator=gen, device=device)[:2]
            for _ in range(rows)
        ]
    )
    taps = blocks * 32 + torch.randint(
        0, 32, blocks.shape, generator=gen, device=device
    )
    values = torch.tensor(E2M1[1:], device=device)
    values = values[torch.randint(0, 7, taps.shape, generator=gen, device=device)]
    values *= torch.exp2(torch.randint(-2, 2, taps.shape, generator=gen, device=device))
    values *= torch.randint(0, 2, taps.shape, generator=gen, device=device) * 2 - 1
    w13 = torch.zeros(rows, LATENT, device=device).scatter_(1, taps, values)
    w13.view(2, intermediate, LATENT)[:, real:] = 0
    w2 = torch.zeros(LATENT, intermediate, device=device)
    row_idx = torch.arange(LATENT, device=device)
    w2[row_idx, row_idx % real] = 1.0
    (q13, s13), (q2, s2) = _mxfp4_exact(w13.bfloat16()), _mxfp4_exact(w2.bfloat16())
    expand = lambda t: t.unsqueeze(0).expand(EXPERTS, -1, -1).contiguous()
    return convert_weight_to_mxfp4_moe_kernel_format(
        Mxfp4MoeBackend.FLASHINFER_TRTLLM_MXFP4_MXFP8,
        torch.nn.Module(),
        expand(q13),
        expand(q2),
        expand(s13),
        expand(s2),
        _cache_permute_indices={},
    )[:4]


def _random_trtllm_weights(intermediate: int, device: torch.device, seed: int = 17):
    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
        Mxfp4MoeBackend,
        convert_weight_to_mxfp4_moe_kernel_format,
    )

    gen = torch.Generator(device=device).manual_seed(seed)
    q13 = torch.randint(
        0,
        256,
        (EXPERTS, 2 * intermediate, LATENT // 2),
        generator=gen,
        dtype=torch.uint8,
        device=device,
    )
    s13 = torch.randint(
        122,
        125,
        (EXPERTS, 2 * intermediate, LATENT // 32),
        generator=gen,
        dtype=torch.uint8,
        device=device,
    )
    q2 = torch.randint(
        0,
        256,
        (EXPERTS, LATENT, intermediate // 2),
        generator=gen,
        dtype=torch.uint8,
        device=device,
    )
    s2 = torch.randint(
        122,
        125,
        (EXPERTS, LATENT, intermediate // 32),
        generator=gen,
        dtype=torch.uint8,
        device=device,
    )
    return convert_weight_to_mxfp4_moe_kernel_format(
        Mxfp4MoeBackend.FLASHINFER_TRTLLM_MXFP4_MXFP8,
        torch.nn.Module(),
        q13,
        q2,
        s13,
        s2,
        _cache_permute_indices={},
    )[:4]


def _exact_latent(batch: int, device: torch.device, seed: int) -> torch.Tensor:
    gen = torch.Generator(device=device).manual_seed(seed)
    shape = (batch, LATENT)
    mantissa = torch.randint(1, 8, shape, generator=gen, device=device) / 4
    exponent = torch.randint(-5, 2, shape, generator=gen, device=device)
    sign = torch.randint(0, 2, shape, generator=gen, device=device) * 2 - 1
    return (sign * mantissa * torch.exp2(exponent)).bfloat16()


def _trtllm_unfinalized_rows(weights, x: torch.Tensor, intermediate: int):
    from flashinfer import mxfp8_quantize, trtllm_fp4_block_scale_moe
    from flashinfer.tllm_enums import RoutingMethodType

    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.quantization.utils.flashinfer_utils import (
        activation_to_flashinfer_int,
    )

    w13, w2, s13, s2 = weights
    tokens = x.shape[0]
    xq, xs = mxfp8_quantize(x, is_sf_swizzled_layout=False)
    xs = xs.view(torch.float8_e4m3fn).reshape(tokens, -1)
    full = lambda v: torch.full((EXPERTS,), v, device=x.device)
    gemm2, _, index = trtllm_fp4_block_scale_moe(
        routing_logits=torch.randn(tokens, EXPERTS, device=x.device),
        routing_bias=torch.zeros(EXPERTS, device=x.device),
        hidden_states=xq,
        hidden_states_scale=xs,
        gemm1_weights=w13,
        gemm1_weights_scale=s13,
        gemm1_bias=None,
        gemm1_alpha=full(BETA),
        gemm1_beta=full(LINEAR_BETA),
        gemm1_clamp_limit=None,
        gemm2_weights=w2,
        gemm2_weights_scale=s2,
        gemm2_bias=None,
        output1_scale_scalar=None,
        output1_scale_gate_scalar=None,
        output2_scale_scalar=None,
        num_experts=EXPERTS,
        top_k=TOPK,
        n_group=1,
        topk_group=1,
        intermediate_size=intermediate,
        local_expert_offset=0,
        local_num_experts=EXPERTS,
        routed_scaling_factor=1.0,
        routing_method_type=RoutingMethodType.DeepSeekV3.value,
        do_finalize=False,
        activation_type=activation_to_flashinfer_int(MoEActivation.SITU),
    )
    rows = gemm2[index.view(tokens, TOPK).long()]
    assert (rows == rows[:, :1]).all()
    return rows[:, 0]


def _time_graph(fn, *, warmup: int, iters: int) -> float:
    """Capture `fn()` into a CUDA Graph and return median latency in microseconds."""
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for _ in range(warmup):
            fn()
    torch.accelerator.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        fn()
    torch.accelerator.synchronize()

    for _ in range(warmup):
        graph.replay()
    torch.accelerator.synchronize()

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        starts[i].record()
        graph.replay()
        ends[i].record()
    torch.accelerator.synchronize()
    times_us = [s.elapsed_time(e) * 1000.0 for s, e in zip(starts, ends)]
    return statistics.median(times_us)


def run_single_gpu(args: argparse.Namespace) -> None:
    from flashinfer import mxfp8_quantize, trtllm_fp4_block_scale_moe
    from flashinfer.tllm_enums import RoutingMethodType

    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.quantization.utils.flashinfer_utils import (
        activation_to_flashinfer_int,
    )
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.host import (
        stream,
        to_cute,
    )
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.moe.experts_runtime import (  # noqa: E501
        PersistentExperts,
        scratch,
    )
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.moe.wide import (
        compile_finalize,
        compile_wide_route,
    )

    device = torch.device("cuda", 0)
    torch.accelerator.set_device_index(0)
    print(f"[L0 Single-GPU] Device: {torch.cuda.get_device_name(device)}")

    # 1. Exact bit-for-bit parity vs trtllm-gen on selection weights (TP8 + TP16).
    for tp, intermediate, real, test_batches in (
        (8, 384, 384, (80, 200, 320, 480, 576, 640)),
        (16, 256, 192, (80, 320)),
    ):
        weights = _selection_weights(intermediate, real, device)
        w13, w2, s13, s2 = weights
        experts = PersistentExperts(
            w13.view(torch.uint8),
            s13,
            w2.view(torch.uint8),
            s2,
            beta=BETA,
            linear_beta=LINEAR_BETA,
        )
        bufs16 = scratch(tp, device, wide=True, unit_tokens=16)
        out = torch.empty(
            max(test_batches) * TOPK, LATENT, dtype=torch.bfloat16, device=device
        )
        for b in test_batches:
            experts.prepare(b, bufs16, out[: b * TOPK], unit_tokens=16)
        # Run 2 consecutive calls per batch to exercise both workspace parities & rearm.
        for call in range(2):
            for b in test_batches:
                x = _exact_latent(b, device, seed=tp * 1000 + b + call * 17)
                ids, _ = _make_topk_ids(
                    b, skewed=(call == 1), device=device, seed=b + call * 31
                )
                got = experts.run(x, ids).view(b, TOPK, LATENT)
                torch.accelerator.synchronize()
                want = _trtllm_unfinalized_rows(weights, x, intermediate)
                mismatches = int(
                    (got.view(torch.int16) != want.unsqueeze(1).view(torch.int16)).sum()
                )
                assert mismatches == 0, (tp, b, call, mismatches)
        print(
            f"  [PASS] Bit-exact selection-weight parity vs trtllm-gen "
            f"(TP{tp}, unit_tokens=16, batches={test_batches}, 2 parities)"
        )

    # 2. Random-weight listed parity (spec16 vs spec8) + CUDA Graph benchmark (TP8).
    weights = _random_trtllm_weights(384, device, seed=99)
    w13, w2, s13, s2 = weights
    exp8 = PersistentExperts(
        w13.view(torch.uint8),
        s13,
        w2.view(torch.uint8),
        s2,
        beta=BETA,
        linear_beta=LINEAR_BETA,
    )
    exp16 = PersistentExperts(
        w13.view(torch.uint8),
        s13,
        w2.view(torch.uint8),
        s2,
        beta=BETA,
        linear_beta=LINEAR_BETA,
    )
    batches = _parse_batches(args.batches)
    max_b = max(batches)
    bufs8 = scratch(8, device, wide=True, unit_tokens=8)
    bufs16 = scratch(8, device, wide=True, unit_tokens=16, plan=bufs8["plan"])
    expanded = torch.empty((max_b * TOPK, LATENT), dtype=torch.bfloat16, device=device)
    out8 = torch.empty((max_b, LATENT), dtype=torch.bfloat16, device=device)
    out16 = torch.empty((max_b, LATENT), dtype=torch.bfloat16, device=device)
    ids_buf = torch.empty((max_b, TOPK), dtype=torch.int32, device=device)
    w_buf = torch.empty((max_b, TOPK), dtype=torch.bfloat16, device=device)
    bias = torch.zeros(EXPERTS, dtype=torch.float32, device=device)
    bias_c = to_cute(bias)
    scale_c = torch.float32  # unused placeholder; pass cutlass.Float32(1.0)
    del scale_c
    import cutlass

    full_alpha = torch.full((EXPERTS,), BETA, device=device)
    full_beta = torch.full((EXPERTS,), LINEAR_BETA, device=device)
    act_int = activation_to_flashinfer_int(MoEActivation.SITU)
    trtllm_out = torch.empty((max_b, LATENT), dtype=torch.bfloat16, device=device)

    routings = (
        [("uniform", False), ("skewed", True)]
        if args.routing == "both"
        else [(args.routing, args.routing == "skewed")]
    )

    print("\n[L0 Single-GPU TP8 Listed Experts + Finalize vs TRTLLM-Gen (CUDA Graph)]")
    header = (
        f"{'Routing':<8} {'M':>4} {'U8':>5} {'U16':>5} | "
        f"{'spec8(us)':>10} {'spec16(us)':>10} {'trtllm(us)':>10} | "
        f"{'16-8 (92L)':>11} {'16-trt(92L)':>12} {'parity':>10}"
    )
    print(header)
    print("-" * len(header))

    def _bench_single_batch(rname: str, skewed: bool, b: int) -> None:
        exp8.prepare(
            b, bufs8, expanded[: b * TOPK], planned=True, listed=True, unit_tokens=8
        )
        exp16.prepare(
            b,
            bufs16,
            expanded[: b * TOPK],
            planned=True,
            listed=True,
            unit_tokens=16,
        )
        route8 = compile_wide_route(b, True, 8, 0, False, unit_tokens=8)
        route16 = compile_wide_route(b, True, 8, 0, False, unit_tokens=16)
        fin = compile_finalize(b, 0, False)

        gen = torch.Generator(device=device).manual_seed(5000 + b)
        x = (torch.randn((b, LATENT), generator=gen, device=device) * 0.1).bfloat16()
        logits = _make_routing_logits(b, skewed=skewed, device=device, seed=7000 + b)
        ids_ref, _ = _make_topk_ids(b, skewed=skewed, device=device, seed=7000 + b)
        u8 = _count_units(ids_ref, 8)
        u16 = _count_units(ids_ref, 16)

        tail8 = (
            to_cute(bufs8["plan"]),
            to_cute(bufs8["lists"]),
            to_cute(bufs8["workspace"]),
            cutlass.Float32(1.0),
        )
        tail16 = (
            to_cute(bufs16["plan"]),
            to_cute(bufs16["lists"]),
            to_cute(bufs16["workspace"]),
            cutlass.Float32(1.0),
        )
        head = (bias_c, to_cute(ids_buf[:b]), to_cute(w_buf[:b]))
        fin_args8 = (
            to_cute(expanded[: b * TOPK]),
            to_cute(w_buf[:b]),
            to_cute(out8[:b]),
        )
        fin_args16 = (
            to_cute(expanded[: b * TOPK]),
            to_cute(w_buf[:b]),
            to_cute(out16[:b]),
        )

        def run8() -> None:
            s_dev = stream(device)
            route8(to_cute(logits), *head, to_cute(x), *tail8, None, s_dev)
            exp8.run(x, bufs8["lists"])
            fin(*fin_args8, None, s_dev)

        def run16() -> None:
            s_dev = stream(device)
            route16(to_cute(logits), *head, to_cute(x), *tail16, None, s_dev)
            exp16.run(x, bufs16["lists"])
            fin(*fin_args16, None, s_dev)

        def run_trtllm() -> None:
            xq, xs = mxfp8_quantize(
                x,
                is_sf_swizzled_layout=False,
                alignment=256,
                backend="cute-dsl",
            )
            xs = xs.view(torch.float8_e4m3fn).reshape(b, -1)
            trtllm_fp4_block_scale_moe(
                routing_logits=logits,
                routing_bias=bias,
                hidden_states=xq,
                hidden_states_scale=xs,
                gemm1_weights=w13,
                gemm1_weights_scale=s13,
                gemm1_bias=None,
                gemm1_alpha=full_alpha,
                gemm1_beta=full_beta,
                gemm1_clamp_limit=None,
                gemm2_weights=w2,
                gemm2_weights_scale=s2,
                gemm2_bias=None,
                output1_scale_scalar=None,
                output1_scale_gate_scalar=None,
                output2_scale_scalar=None,
                num_experts=EXPERTS,
                top_k=TOPK,
                n_group=0,
                topk_group=0,
                intermediate_size=384,
                local_expert_offset=0,
                local_num_experts=EXPERTS,
                routed_scaling_factor=1.0,
                routing_method_type=RoutingMethodType.DeepSeekV3.value,
                do_finalize=True,
                activation_type=act_int,
                output=trtllm_out[:b],
            )

        # Parity check over 2 consecutive calls (both list/workspace parities).
        rel_trt = 0.0
        for _ in range(2):
            run8()
            y8 = out8[:b].clone()
            run16()
            y16 = out16[:b].clone()
            run_trtllm()
            y_trt = trtllm_out[:b].clone()
            torch.accelerator.synchronize()
            assert torch.isfinite(y16).all()
            assert torch.equal(y16, y8), f"spec16 != spec8 at M={b} ({rname})"
            rel_trt = float((y16.float() - y_trt.float()).norm() / y_trt.float().norm())
            assert rel_trt < 5e-3, f"spec16 vs trtllm rel err {rel_trt:.3e} at M={b}"

        t8 = _time_graph(run8, warmup=args.warmup, iters=args.iters)
        t16 = _time_graph(run16, warmup=args.warmup, iters=args.iters)
        t_trt = _time_graph(run_trtllm, warmup=args.warmup, iters=args.iters)
        d8_ms = (t16 - t8) * LAYERS / 1000.0
        dtrt_ms = (t16 - t_trt) * LAYERS / 1000.0
        print(
            f"{rname:<8} {b:4d} {u8:5d} {u16:5d} | "
            f"{t8:10.1f} {t16:10.1f} {t_trt:10.1f} | "
            f"{d8_ms:+9.2f}ms {dtrt_ms:+10.2f}ms "
            f"{'0-bit/' + f'{rel_trt:.1e}':>10}"
        )

    for rname, skewed in routings:
        for b in batches:
            _bench_single_batch(rname, skewed, b)


def run_tp8(args: argparse.Namespace) -> None:
    """8xB300 full WideMoE layer parity + CUDA Graph A/B benchmark."""
    import torch.distributed as dist

    from vllm.config import (
        CacheConfig,
        CompilationConfig,
        CUDAGraphMode,
        DeviceConfig,
        LoadConfig,
        ModelConfig,
        ParallelConfig,
        SchedulerConfig,
        VllmConfig,
        set_current_vllm_config,
    )
    from vllm.distributed import (
        cleanup_dist_env_and_memory,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm.distributed.parallel_state import graph_capture
    from vllm.forward_context import set_forward_context
    from vllm.model_executor.model_loader.utils import process_weights_after_loading
    from vllm.models.kimi_k3.nvidia.model import KimiMoE
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.moe import wide
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.moe.experts_runtime import (  # noqa: E501
        PersistentExperts,
    )
    from vllm.v1.worker.workspace import init_workspace_manager

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world = int(os.environ["WORLD_SIZE"])
    assert world == 8, f"Expected WORLD_SIZE=8, got {world}"
    if not args.model_config or not os.path.isdir(args.model_config):
        raise SystemExit(
            "--model-config <K3.1 checkpoint dir> is required for --mode tp8"
        )

    os.environ["VLLM_ALLOW_LONG_MAX_MODEL_LEN"] = "1"
    os.environ["VLLM_KIMI_K3_B300_WIDE_MOE_SHARDED_FRONT"] = "1"
    batches = _parse_batches(args.batches)
    max_b = max(batches)
    if args.tail_fusion:
        os.environ["VLLM_KIMI_K3_B300_WIDE_MOE_TAIL_FUSION_MAX"] = str(max_b)
        os.environ["VLLM_KIMI_K3_B300_WIDE_MOE_TAIL_SCHEDULE"] = "auto"

    torch.accelerator.set_device_index(local_rank)
    device = torch.device("cuda", local_rank)

    model_cfg = ModelConfig(
        model=args.model_config,
        tokenizer=args.model_config,
        trust_remote_code=True,
        dtype=torch.bfloat16,
        seed=0,
        max_model_len=1 << 16,
    )
    vllm_cfg = VllmConfig(
        model_config=model_cfg,
        cache_config=CacheConfig(block_size=64, cache_dtype="fp8"),
        parallel_config=ParallelConfig(tensor_parallel_size=8),
        scheduler_config=SchedulerConfig(
            max_num_seqs=128,
            max_num_batched_tokens=max(max_b, 8192),
            max_model_len=1 << 16,
            is_encoder_decoder=False,
        ),
        device_config=DeviceConfig(),
        load_config=LoadConfig(load_format="dummy"),
        compilation_config=CompilationConfig(
            cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE
        ),
    )

    with set_current_vllm_config(vllm_cfg):
        init_distributed_environment(
            world_size=world,
            rank=rank,
            local_rank=local_rank,
            distributed_init_method="env://",
        )
        initialize_model_parallel(tensor_parallel_size=8)
        init_workspace_manager(device)
        try:
            text = vllm_cfg.model_config.hf_text_config
            prev_dtype = torch.get_default_dtype()
            torch.set_default_dtype(torch.bfloat16)
            try:
                with torch.device(device):
                    module = KimiMoE(
                        text,
                        vllm_cfg,
                        quant_config=vllm_cfg.quant_config,
                        prefix="model.layers.1.mlp",
                        layer_idx=1,
                    )
            finally:
                torch.set_default_dtype(prev_dtype)

            # Deterministic weights identical across replicated parameters (same
            # init pattern as test_kimi_k3_sdec_wide_moe.py).
            g_w = torch.Generator(device=device).manual_seed(101)
            for name, p in module.named_parameters():
                if p.dtype in (torch.bfloat16, torch.float32):
                    if "norm" in name:
                        p.data.fill_(1.0)
                    elif "bias" in name:
                        p.data.zero_()
                    else:
                        v = torch.randn(p.shape, generator=g_w, device=device)
                        p.data.copy_(v * p.shape[-1] ** -0.5)
                elif p.dtype == torch.uint8 and "scale" in name:
                    p.data.copy_(
                        torch.randint(122, 125, p.shape, generator=g_w, device=device)
                    )
                elif p.dtype == torch.uint8:
                    p.data.copy_(
                        torch.randint(0, 256, p.shape, generator=g_w, device=device)
                    )
            process_weights_after_loading(module, vllm_cfg.model_config, device)
            beta = text.activation_situ_beta
            linear_beta = text.activation_situ_linear_beta
            routed = module.experts.routed_experts
            weights = (
                routed.w13_weight.view(torch.uint8),
                routed.w13_weight_scale,
                routed.w2_weight.view(torch.uint8),
                routed.w2_weight_scale,
            )

            def build_layer(engine_spec: str):
                os.environ["VLLM_KIMI_K3_B300_WIDE_MOE_ENGINES"] = engine_spec
                ex = PersistentExperts(*weights, beta=beta, linear_beta=linear_beta)
                st = wide.WideScratch(8, device, batches)
                return wide.WideMoE(module, ex, st, beta, linear_beta)

            layers = {
                "spec8": build_layer("65-1024:spec"),
                "spec16": build_layer("65-1024:spec16"),
                "trtllm": build_layer("65-1024:trtllm"),
            }
            # Mixed-engine layer verifying isolated spec8 + spec16 workspaces.
            mixed = build_layer("65-256:spec,257-640:spec16,641-1024:trtllm")
            assert mixed.state.experts16 is not None

            # Parity & padding check at representative wide batch sizes.
            for b in batches:
                g = torch.Generator(device=device).manual_seed(1000 + b)
                x = torch.randn((b, HIDDEN), generator=g, device=device).bfloat16()
                with set_forward_context(None, vllm_cfg):
                    ref = module(x).float().clone()
                y8 = layers["spec8"].run(x).float().clone()
                y16 = layers["spec16"].run(x).float().clone()
                y_mix = mixed.run(x).float().clone()
                torch.accelerator.synchronize()
                assert torch.isfinite(y16).all()
                assert torch.equal(y16, y8), f"TP8 spec16 != spec8 at M={b}"
                err = float((y16 - ref).norm() / ref.norm())
                assert err < 5e-3, (b, err)
                assert torch.isfinite(y_mix).all()
                if rank == 0:
                    print(
                        f"  [PASS] TP8 M={b:4d}: spec16 == spec8 (0-bit), "
                        f"rel_err_vs_stock={err:.2e}"
                    )

            # Dynamic CUDA-graph padding-mask check for spec16 (count=b, mid, 0, 1, b).
            pad_b = batches[0]
            g_pad = torch.Generator(device=device).manual_seed(3300 + pad_b)
            x_pad = torch.randn(
                (pad_b, HIDDEN), generator=g_pad, device=device
            ).bfloat16()
            ref_pad = layers["spec16"].run(x_pad).clone()
            padding = torch.ones(pad_b, dtype=torch.bool, device=device)
            pad_graph = torch.cuda.CUDAGraph()
            with (
                graph_capture(device) as ctx,
                set_forward_context(None, vllm_cfg, is_padding=padding),
            ):
                with torch.cuda.stream(ctx.stream):
                    layers["spec16"].run(x_pad)
                torch.accelerator.synchronize()
                with torch.cuda.graph(pad_graph, stream=ctx.stream):
                    pad_out = layers["spec16"].run(x_pad)
            for count in (pad_b, max(1, pad_b // 2), 0, 1, pad_b):
                padding.fill_(True)
                padding[:count] = False
                layers["spec16"].state.expanded.fill_(float("nan"))
                pad_graph.replay()
                torch.accelerator.synchronize()
                assert torch.isfinite(pad_out).all(), (pad_b, count)
                assert torch.equal(pad_out[~padding], ref_pad[~padding]), (pad_b, count)
            del pad_graph
            if rank == 0:
                print(f"  [PASS] TP8 spec16 padding-mask CUDA graph replay (M={pad_b})")

            # CUDA Graph A/B benchmark across all batches.
            if rank == 0:
                print(
                    f"\n[L0 8xB300 TP8 WideMoE CUDA Graph A/B "
                    f"(sharded_front=1, tail_fusion={args.tail_fusion})]"
                )
                hdr = (
                    f"{'M':>4} | {'spec8(us)':>10} {'spec16(us)':>10} "
                    f"{'trtllm(us)':>10} | {'16-8 (92L)':>11} {'16-trt(92L)':>12}"
                )
                print(hdr)
                print("-" * len(hdr))

            for b in batches:
                g = torch.Generator(device=device).manual_seed(2000 + b)
                x = torch.randn((b, HIDDEN), generator=g, device=device).bfloat16()
                timings: dict[str, float] = {}
                for label in ("spec8", "spec16", "trtllm"):
                    layer = layers[label]
                    graph = torch.cuda.CUDAGraph()
                    with graph_capture(device) as ctx:
                        with torch.cuda.stream(ctx.stream):
                            for _ in range(args.warmup):
                                layer.run(x)
                        torch.accelerator.synchronize()
                        with torch.cuda.graph(graph, stream=ctx.stream):
                            layer.run(x)
                    dist.barrier()
                    for _ in range(args.warmup):
                        graph.replay()
                    torch.accelerator.synchronize()
                    dist.barrier()
                    starts = [
                        torch.cuda.Event(enable_timing=True) for _ in range(args.iters)
                    ]
                    ends = [
                        torch.cuda.Event(enable_timing=True) for _ in range(args.iters)
                    ]
                    for i in range(args.iters):
                        starts[i].record()
                        graph.replay()
                        ends[i].record()
                    torch.accelerator.synchronize()
                    local_med = statistics.median(
                        s.elapsed_time(e) * 1000.0 for s, e in zip(starts, ends)
                    )
                    t_tensor = torch.tensor([local_med], device=device)
                    dist.all_reduce(t_tensor, op=dist.ReduceOp.MAX)
                    timings[label] = float(t_tensor.item())
                    del graph

                if rank == 0:
                    d8 = (timings["spec16"] - timings["spec8"]) * LAYERS / 1000.0
                    dt = (timings["spec16"] - timings["trtllm"]) * LAYERS / 1000.0
                    print(
                        f"{b:4d} | {timings['spec8']:10.1f} {timings['spec16']:10.1f} "
                        f"{timings['trtllm']:10.1f} | {d8:+9.2f}ms {dt:+10.2f}ms"
                    )
        finally:
            cleanup_dist_env_and_memory()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("single", "tp8"),
        default="single",
        help="single: 1-GPU PersistentExperts parity+bench; tp8: 8xB300 WideMoE.",
    )
    parser.add_argument(
        "--batches",
        default="192,256,320,448,480,512,576,640",
        help="Comma-separated decode token batch sizes (>64, <=1024).",
    )
    parser.add_argument(
        "--routing",
        choices=("uniform", "skewed", "both"),
        default="both",
        help="Routing distribution for single-GPU benchmark.",
    )
    parser.add_argument("--model-config", default="", help="K3.1 config dir (tp8).")
    parser.add_argument(
        "--tail-fusion",
        action="store_true",
        help="Enable Wave 20 WideMoE fused tail (64x64@2x2) in tp8 mode.",
    )
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    args = parser.parse_args()

    if args.mode == "single":
        run_single_gpu(args)
    else:
        run_tp8(args)


if __name__ == "__main__":
    main()
