#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""8xB300 L0 parity + CUDA Graph benchmark for Wave 22 B300 #1 (WideAttnRes).

Validates and benchmarks:
  Part A — 148-CTA persistent multi-row Pre-PDL `WideAttnRes` across
           M in {256, 384, 480, 576, 768} and nb in {1, 4, 8}:
    (i)  92L WideMoE Tail (`KimiK3LatentMoETailOp` 64x64@2x2) -> `WideAttnRes`
         (Lamport mailbox `slots=1`) vs Stock unfused Tail + Stock `AttnRes`
         and vs `WideTail -> ClusterAttnRes` (`7*M` CTAs).
    (ii) 93L Post-Attn (`o_proj + AR + WideAttnRes`, ordinary `slots=0`)
         vs `Stock o_proj + AR + Stock AttnRes`.
  Part B — FP32-exact wide `o_proj` + `TwoShot` AR + `WideAttnRes` (`twoshot=True`,
           strictly zero NVLS `multimem.ld_reduce.bf16x2`) vs Stock Post-Attn.

Run on 8xB300 (TP=8):
  torchrun --standalone --nproc-per-node=8 \\
      scripts/verify_b300_wave22_wide_attnres.py \\
      --batches 256,384,480,576,768 --blocks 1,4,8
"""

from __future__ import annotations

import argparse
import os
from types import SimpleNamespace

import torch
import torch.distributed as dist

from vllm.distributed import (
    get_tp_group,
    init_distributed_environment,
    initialize_model_parallel,
    tensor_model_parallel_all_reduce,
)
from vllm.models.kimi_k3.nvidia.ops.attn_res import attn_res as stock_attn_res
from vllm.models.kimi_k3.nvidia.ops.latent_moe_tail import KimiK3LatentMoETailOp
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.attn_res.prepared import (
    PreparedAttnRes,
)
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.attn_res.wide import (
    PreparedWideAttnRes,
)
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.twoshot import (
    TwoShot,
)

HIDDEN = 7168
LATENT = 3584
OPROJ_FULL_IN = 12288
EPS = 1e-6
MOE_LAYERS = 92
POST_ATTN_LAYERS = 93


def bf16_ulp_diff(a: torch.Tensor, b: torch.Tensor) -> int:
    """Exact IEEE BF16 ULP distance (+0.0 and -0.0 have distance 0)."""

    def _ordered(x: torch.Tensor) -> torch.Tensor:
        bits = x.to(torch.bfloat16).view(torch.int16).to(torch.int32)
        return torch.where(bits < 0, -0x8000 - bits, bits)

    return int((_ordered(a) - _ordered(b)).abs().max().item())


def cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    return float(
        torch.nn.functional.cosine_similarity(af, bf, dim=0, eps=1e-12).item()
    )


def ref_attn_res_fp32(
    prefix: torch.Tensor,
    delta: torch.Tensor,
    blocks: torch.Tensor,
    norm_w: torch.Tensor,
    query_w: torch.Tensor,
    out_norm_w: torch.Tensor,
    *,
    nb: int,
    has_delta: bool = True,
    write: int = -1,
    final: bool = False,
    eps: float = EPS,
    out_eps: float = EPS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure FP32 reference matching Kimi-K3 AttnRes + output RMSNorm."""
    blocks_out = blocks.clone()
    if has_delta:
        new_prefix = (prefix.float() + delta.float()).to(torch.bfloat16)
    else:
        new_prefix = delta.to(torch.bfloat16).clone()
    if write >= 0:
        blocks_out[:, write, :] = new_prefix

    if nb == 0:
        mixed = new_prefix.float()
    else:
        qw = norm_w.float() * query_w.float()
        sources = [blocks[:, i, :].float() for i in range(nb)] + [new_prefix.float()]
        logits = []
        for src in sources:
            rstd = torch.rsqrt(src.pow(2).mean(dim=-1, keepdim=True) + eps)
            logits.append((src * qw).sum(dim=-1, keepdim=True) * rstd)
        scores = torch.cat(logits, dim=-1)
        weights = torch.softmax(scores, dim=-1)
        stacked = torch.stack(sources, dim=1)
        mixed = (weights.unsqueeze(-1) * stacked).sum(dim=1)

    if final:
        mixed = mixed.to(torch.bfloat16).float()
    out_rstd = torch.rsqrt(mixed.pow(2).mean(dim=-1, keepdim=True) + out_eps)
    output = (mixed * out_rstd * out_norm_w.float()).to(torch.bfloat16)
    return output, new_prefix, blocks_out


def check_parity(
    name: str,
    got: torch.Tensor,
    ref: torch.Tensor,
    *,
    min_cos: float = 0.99999,
    max_ulp: int = 2,
) -> tuple[float, float, int]:
    assert torch.isfinite(got).all(), f"{name}: non-finite values detected!"
    cos = cosine_sim(got, ref)
    max_abs = float((got.float() - ref.float()).abs().max().item())
    ulp = bf16_ulp_diff(got, ref)
    if cos < min_cos or ulp > max_ulp:
        raise AssertionError(
            f"{name} parity FAILED: cos={cos:.7f} (<{min_cos}), "
            f"max_abs={max_abs:.6f}, max_ulp={ulp} (>{max_ulp})"
        )
    return cos, max_abs, ulp


def make_dummy_target(
    device: torch.device,
    nb: int,
    *,
    write: int = -1,
    final: bool = False,
    has_delta: bool = True,
    seed: int = 123,
):
    g = torch.Generator(device=device).manual_seed(seed)
    norm_w = (1.0 + 0.1 * torch.randn(HIDDEN, device=device, generator=g)).to(
        torch.bfloat16
    )
    query_w = (0.1 * torch.randn(HIDDEN, device=device, generator=g)).to(torch.bfloat16)
    out_w = (1.0 + 0.1 * torch.randn(HIDDEN, device=device, generator=g)).to(
        torch.bfloat16
    )
    norm = SimpleNamespace(weight=norm_w, variance_epsilon=EPS)
    proj = SimpleNamespace(weight=query_w.unsqueeze(0))
    out_norm = SimpleNamespace(weight=out_w, variance_epsilon=EPS)
    if final:
        return SimpleNamespace(
            output_attn_res_norm=norm,
            output_attn_res_proj=proj,
            norm=out_norm,
            num_attn_res_blocks=nb,
        )
    is_write = write >= 0
    return SimpleNamespace(
        self_attention_res_norm=norm,
        self_attention_res_proj=proj,
        input_layernorm=out_norm,
        prev_valid_blocks=nb if has_delta or is_write else max(nb - 1, 0),
        is_block_write_layer=is_write if has_delta else (not has_delta),
        block_write_idx=write if is_write else 0,
        mlp_res_norm=norm,
        mlp_res_proj=proj,
        post_attention_layernorm=out_norm,
    )


def bench_cuda_graph(
    fn,
    *,
    warmup: int = 20,
    iters: int = 50,
    inner_reps: int = 4,
    group=None,
) -> float:
    """Capture `inner_reps` calls in a CUDA graph and return max-rank us/call."""
    torch.accelerator.synchronize()
    for _ in range(3):
        fn()
    torch.accelerator.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(inner_reps):
            fn()
    torch.accelerator.synchronize()
    if group is not None:
        dist.barrier(group=group)

    for _ in range(warmup):
        graph.replay()
    torch.accelerator.synchronize()
    if group is not None:
        dist.barrier(group=group)

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        graph.replay()
    end.record()
    torch.accelerator.synchronize()

    us_per_call = (start.elapsed_time(end) * 1000.0) / (iters * inner_reps)
    t = torch.tensor([us_per_call], device="cuda", dtype=torch.float64)
    if group is not None:
        dist.all_reduce(t, op=dist.ReduceOp.MAX, group=group)
    return float(t.item())


def run_parity_suite(
    rank: int,
    tp: int,
    device: torch.device,
    group,
    batches: list[int],
    block_counts: list[int],
    tail_op: KimiK3LatentMoETailOp,
    twoshot: TwoShot,
) -> None:
    g = torch.Generator(device=device).manual_seed(42)
    rms_w = (1.0 + 0.1 * torch.randn(LATENT, device=device, generator=g)).to(
        torch.bfloat16
    )
    up_w = (0.02 * torch.randn(HIDDEN, LATENT, device=device, generator=g)).to(
        torch.bfloat16
    )
    oproj_w = (
        0.02 * torch.randn(HIDDEN, OPROJ_FULL_IN // tp, device=device, generator=g)
    ).to(torch.bfloat16)

    if rank == 0:
        print("\n=== [1/3] Strict FP32/BF16 Numerical Parity Checks ===")

    for nb in block_counts:
        # Prepare consumers once per nb.
        target_pre = make_dummy_target(device, nb, write=-1, seed=100 + nb)
        target_write = make_dummy_target(
            device, nb, write=nb if nb < 8 else -1, seed=200 + nb
        )
        target_final = make_dummy_target(device, nb, final=True, seed=300 + nb)
        target_post_delta = make_dummy_target(
            device, nb, write=-1, has_delta=True, seed=400 + nb
        )
        target_post_reset = make_dummy_target(
            device, nb, write=-1, has_delta=False, seed=500 + nb
        )
        # Ensure exact nb on post targets.
        target_post_delta.prev_valid_blocks = nb
        target_post_delta.is_block_write_layer = False
        has_reset_case = nb >= 1
        if has_reset_case:
            target_post_reset.prev_valid_blocks = nb - 1
            target_post_reset.is_block_write_layer = True

        wide_ord = PreparedWideAttnRes.for_target(target_pre, has_delta=True)
        wide_write = PreparedWideAttnRes.for_target(target_write, has_delta=True)
        wide_write.bind_aux()
        wide_final = PreparedWideAttnRes.for_target(
            target_final, final=True, has_delta=True
        )
        wide_ring = PreparedAttnRes.for_target(target_pre, has_delta=True)
        wide_ring.bind_wide_ring(
            tail_op._up_projection._mailbox, use_wide_attn_res=True
        )
        wide_ts_p0 = PreparedWideAttnRes.for_post_attn(
            target_post_delta, compile_ordinary=False
        )
        wide_ts_p0.bind_twoshot(twoshot, parity=0)
        wide_ts_p1 = None
        if has_reset_case:
            wide_ts_p1 = PreparedWideAttnRes.for_post_attn(
                target_post_reset, compile_ordinary=False
            )
            wide_ts_p1.bind_twoshot(twoshot, parity=1)

        for m in batches:
            gm = torch.Generator(device=device).manual_seed(1000 + m * 17 + nb)
            prefix = (0.3 * torch.randn(m, HIDDEN, device=device, generator=gm)).to(
                torch.bfloat16
            )
            delta = (0.2 * torch.randn(m, HIDDEN, device=device, generator=gm)).to(
                torch.bfloat16
            )
            blocks = (
                0.3
                * torch.randn(m, max(8, nb + 1), HIDDEN, device=device, generator=gm)
            ).to(torch.bfloat16)

            # (A) Ordinary WideAttnRes (slots=0) vs FP32 reference & Stock CUDA.
            p_w = prefix.clone()
            b_w = blocks.clone()
            out_w = torch.empty_like(prefix)
            wide_ord.run(delta, p_w, b_w, out_w)
            ref_out, ref_p, _ = ref_attn_res_fp32(
                prefix,
                delta,
                blocks,
                target_pre.self_attention_res_norm.weight,
                target_pre.self_attention_res_proj.weight.squeeze(0),
                target_pre.input_layernorm.weight,
                nb=nb,
            )
            cos_a, abs_a, ulp_a = check_parity(
                f"WideOrd(M={m},nb={nb})", out_w, ref_out
            )
            check_parity(f"WideOrd.prefix(M={m},nb={nb})", p_w, ref_p, max_ulp=0)

            # (B) Block-write + aux + final checks on representative M.
            if m in (batches[0], batches[-1]):
                p_wr = prefix.clone()
                b_wr = blocks.clone()
                out_wr = torch.empty_like(prefix)
                aux_wr = torch.empty_like(prefix)
                wide_write.run(delta, p_wr, b_wr, out_wr, aux=aux_wr)
                w_idx = nb if nb < 8 else -1
                r_out, r_p, r_b = ref_attn_res_fp32(
                    prefix,
                    delta,
                    blocks,
                    target_write.self_attention_res_norm.weight,
                    target_write.self_attention_res_proj.weight.squeeze(0),
                    target_write.input_layernorm.weight,
                    nb=nb,
                    write=w_idx,
                )
                check_parity(f"WideWrite(M={m},nb={nb})", out_wr, r_out)
                check_parity(f"WideWrite.aux(M={m},nb={nb})", aux_wr, r_p, max_ulp=0)
                if w_idx >= 0:
                    check_parity(
                        f"WideWrite.block(M={m},nb={nb})",
                        b_wr[:, w_idx],
                        r_b[:, w_idx],
                        max_ulp=0,
                    )
                p_fn = prefix.clone()
                out_fn = torch.empty_like(prefix)
                wide_final.run(delta, p_fn, blocks.clone(), out_fn)
                rf_out, rf_p, _ = ref_attn_res_fp32(
                    prefix,
                    delta,
                    blocks,
                    target_final.output_attn_res_norm.weight,
                    target_final.output_attn_res_proj.weight.squeeze(0),
                    target_final.norm.weight,
                    nb=nb,
                    final=True,
                )
                check_parity(f"WideFinal(M={m},nb={nb})", out_fn, rf_out)
                check_parity(f"WideFinal.prefix(M={m},nb={nb})", p_fn, rf_p, max_ulp=0)

            # (C) WideMoE Tail -> Lamport mailbox -> WideAttnRes (slots=1) x2 replays.
            gr = torch.Generator(device=device).manual_seed(5000 + rank * 31 + m)
            routed = (0.15 * torch.randn(m, LATENT, device=device, generator=gr)).to(
                torch.bfloat16
            )
            shared = (0.15 * torch.randn(m, HIDDEN, device=device, generator=gr)).to(
                torch.bfloat16
            )
            # Reference tail delta via unfused tail_op (copy out).
            tail_delta = tail_op(routed, shared, rms_w, up_w)
            ref_tail_out, ref_tail_p, _ = ref_attn_res_fp32(
                prefix,
                tail_delta,
                blocks,
                target_pre.self_attention_res_norm.weight,
                target_pre.self_attention_res_proj.weight.squeeze(0),
                target_pre.input_layernorm.weight,
                nb=nb,
            )
            for replay in range(2):
                p_r = prefix.clone()
                out_r = torch.empty_like(prefix)
                tail_op.run_to_mailbox(routed, shared, rms_w, up_w)
                wide_ring.run_wide_ring(p_r, blocks, out_r)
                cos_r, abs_r, ulp_r = check_parity(
                    f"WideTailRing(M={m},nb={nb},rep={replay})", out_r, ref_tail_out
                )
                check_parity(
                    f"WideTailRing.prefix(M={m},nb={nb},rep={replay})",
                    p_r,
                    ref_tail_p,
                    max_ulp=0,
                )

            # (D) Part B: Local o_proj + WideTwoShotAttnRes (parity 0 & parity 1).
            local_in = (
                0.15
                * torch.randn(m, OPROJ_FULL_IN // tp, device=device, generator=gr)
            ).to(torch.bfloat16)
            local_partial = torch.mm(local_in, oproj_w.t())
            # Exact FP32 all-reduce reference (strictly no NVLS BF16 drift).
            ar_fp32 = local_partial.float()
            dist.all_reduce(ar_fp32, op=dist.ReduceOp.SUM, group=group)
            ar_ref = ar_fp32.to(torch.bfloat16)

            ref_ts0, ref_ts0_p, _ = ref_attn_res_fp32(
                prefix,
                ar_ref,
                blocks,
                target_post_delta.mlp_res_norm.weight,
                target_post_delta.mlp_res_proj.weight.squeeze(0),
                target_post_delta.post_attention_layernorm.weight,
                nb=nb,
                has_delta=True,
            )
            ref_ts1 = ref_ts1_p = None
            if has_reset_case:
                ref_ts1, ref_ts1_p, _ = ref_attn_res_fp32(
                    prefix,
                    ar_ref,
                    blocks,
                    target_post_reset.mlp_res_norm.weight,
                    target_post_reset.mlp_res_proj.weight.squeeze(0),
                    target_post_reset.post_attention_layernorm.weight,
                    nb=nb,
                    has_delta=False,
                )
            for rep in range(2):
                p0 = prefix.clone()
                o0 = torch.empty_like(prefix)
                wide_ts_p0.run_twoshot(local_partial, p0, blocks, o0)
                cos_ts0, abs_ts0, ulp_ts0 = check_parity(
                    f"WideTwoShotP0(M={m},nb={nb},rep={rep})", o0, ref_ts0
                )
                check_parity(
                    f"WideTwoShotP0.prefix(M={m},nb={nb},rep={rep})",
                    p0,
                    ref_ts0_p,
                    max_ulp=1,
                )
                # Verify bit-identical across all 8 TP ranks.
                o0_r0 = o0.clone()
                dist.broadcast(o0_r0, src=0, group=group)
                assert torch.equal(o0, o0_r0), (
                    f"WideTwoShotP0 cross-rank bit mismatch at M={m}, nb={nb}"
                )

                if (
                    wide_ts_p1 is not None
                    and ref_ts1 is not None
                    and ref_ts1_p is not None
                ):
                    p1 = prefix.clone()
                    o1 = torch.empty_like(prefix)
                    wide_ts_p1.run_twoshot(local_partial, p1, blocks, o1)
                    check_parity(f"WideTwoShotP1(M={m},nb={nb},rep={rep})", o1, ref_ts1)
                    check_parity(
                        f"WideTwoShotP1.prefix(M={m},nb={nb},rep={rep})",
                        p1,
                        ref_ts1_p,
                        max_ulp=1,
                    )

            if rank == 0:
                print(
                    f"  PASS M={m:3d} nb={nb}: "
                    f"Ord(cos={cos_a:.6f}, ulp={ulp_a}) "
                    f"TailRing(cos={cos_r:.6f}, ulp={ulp_r}) "
                    f"TwoShot(cos={cos_ts0:.6f}, ulp={ulp_ts0}, bit_eq_8ranks=OK)"
                )

    dist.barrier(group=group)


def _bench_case(
    *,
    m: int,
    nb: int,
    rank: int,
    shard_h: int,
    device: torch.device,
    group,
    tail_op: KimiK3LatentMoETailOp,
    twoshot: TwoShot,
    routed: torch.Tensor,
    shared_src: torch.Tensor,
    shared_work: torch.Tensor,
    local_in: torch.Tensor,
    partial_buf: torch.Tensor,
    prefix_init: torch.Tensor,
    prefix_work: torch.Tensor,
    blocks: torch.Tensor,
    out_buf: torch.Tensor,
    norm_latent: torch.Tensor,
    rms_w: torch.Tensor,
    up_w: torch.Tensor,
    up_shard_t: torch.Tensor,
    oproj_w_t: torch.Tensor,
    warmup: int,
    iters: int,
) -> tuple[float, float, float, float, float, float, float]:
    tgt = make_dummy_target(device, nb, write=-1, has_delta=True, seed=900 + nb)
    tgt.prev_valid_blocks = nb
    tgt.is_block_write_layer = False

    clust_ring = PreparedAttnRes.for_target(tgt, has_delta=True)
    clust_ring.bind_wide_ring(
        tail_op._up_projection._mailbox, use_wide_attn_res=False
    )
    wide_ring = PreparedAttnRes.for_target(tgt, has_delta=True)
    wide_ring.bind_wide_ring(tail_op._up_projection._mailbox, use_wide_attn_res=True)
    wide_post = PreparedWideAttnRes.for_post_attn(tgt, compile_ordinary=True)
    wide_ts0 = PreparedWideAttnRes.for_post_attn(tgt, compile_ordinary=False)
    wide_ts0.bind_twoshot(twoshot, parity=0)
    wide_ts1 = PreparedWideAttnRes.for_post_attn(tgt, compile_ordinary=False)
    wide_ts1.bind_twoshot(twoshot, parity=1)

    nw = tgt.self_attention_res_norm.weight
    qw = tgt.self_attention_res_proj.weight.squeeze(0)
    ow = tgt.input_layernorm.weight

    def _stock_tail_ar():
        r_ar = tensor_model_parallel_all_reduce(routed)
        rstd = torch.rsqrt(r_ar.float().pow(2).mean(-1, keepdim=True) + EPS)
        norm_latent.copy_((r_ar.float() * rstd * rms_w.float()).to(torch.bfloat16))
        shared_work.copy_(shared_src)
        shared_work.narrow(-1, rank * shard_h, shard_h).addmm_(
            norm_latent, up_shard_t
        )
        delta_ar = tensor_model_parallel_all_reduce(shared_work)
        stock_attn_res(prefix_work, delta_ar, blocks, nw, qw, ow, nb, -1, EPS, EPS)

    def _tail_copy_stock_ar():
        delta_t = tail_op(routed, shared_src, rms_w, up_w)
        stock_attn_res(prefix_work, delta_t, blocks, nw, qw, ow, nb, -1, EPS, EPS)

    def _tail_cluster_ar():
        tail_op.run_to_mailbox(routed, shared_src, rms_w, up_w)
        clust_ring.run_wide_ring(prefix_work, blocks, out_buf)

    def _tail_wide_ar():
        tail_op.run_to_mailbox(routed, shared_src, rms_w, up_w)
        wide_ring.run_wide_ring(prefix_work, blocks, out_buf)

    def _stock_post():
        torch.mm(local_in, oproj_w_t, out=partial_buf)
        ar_out = tensor_model_parallel_all_reduce(partial_buf)
        stock_attn_res(prefix_work, ar_out, blocks, nw, qw, ow, nb, -1, EPS, EPS)

    def _post_wide_ord():
        torch.mm(local_in, oproj_w_t, out=partial_buf)
        ar_out = tensor_model_parallel_all_reduce(partial_buf)
        wide_post.run(ar_out, prefix_work, blocks, out_buf)

    def _post_wide_twoshot_pair():
        torch.mm(local_in, oproj_w_t, out=partial_buf)
        wide_ts0.run_twoshot(partial_buf, prefix_work, blocks, out_buf)
        torch.mm(local_in, oproj_w_t, out=partial_buf)
        wide_ts1.run_twoshot(partial_buf, prefix_work, blocks, out_buf)

    prefix_work.copy_(prefix_init)
    us_stock_tail = bench_cuda_graph(
        _stock_tail_ar, warmup=warmup, iters=iters, inner_reps=2, group=group
    )
    prefix_work.copy_(prefix_init)
    us_tail_copy = bench_cuda_graph(
        _tail_copy_stock_ar, warmup=warmup, iters=iters, inner_reps=2, group=group
    )
    prefix_work.copy_(prefix_init)
    us_tail_clust = bench_cuda_graph(
        _tail_cluster_ar, warmup=warmup, iters=iters, inner_reps=2, group=group
    )
    prefix_work.copy_(prefix_init)
    us_tail_wide = bench_cuda_graph(
        _tail_wide_ar, warmup=warmup, iters=iters, inner_reps=2, group=group
    )
    prefix_work.copy_(prefix_init)
    us_stock_post = bench_cuda_graph(
        _stock_post, warmup=warmup, iters=iters, inner_reps=2, group=group
    )
    prefix_work.copy_(prefix_init)
    us_post_wide = bench_cuda_graph(
        _post_wide_ord, warmup=warmup, iters=iters, inner_reps=2, group=group
    )
    prefix_work.copy_(prefix_init)
    us_post_ts = (
        bench_cuda_graph(
            _post_wide_twoshot_pair,
            warmup=warmup,
            iters=iters,
            inner_reps=2,
            group=group,
        )
        / 2.0
    )
    return (
        us_stock_tail,
        us_tail_copy,
        us_tail_clust,
        us_tail_wide,
        us_stock_post,
        us_post_wide,
        us_post_ts,
    )


def run_benchmark_suite(
    rank: int,
    tp: int,
    device: torch.device,
    group,
    batches: list[int],
    block_counts: list[int],
    tail_op: KimiK3LatentMoETailOp,
    twoshot: TwoShot,
    warmup: int,
    iters: int,
) -> None:
    g = torch.Generator(device=device).manual_seed(777)
    rms_w = (1.0 + 0.05 * torch.randn(LATENT, device=device, generator=g)).to(
        torch.bfloat16
    )
    up_w = (0.01 * torch.randn(HIDDEN, LATENT, device=device, generator=g)).to(
        torch.bfloat16
    )
    shard_h = HIDDEN // tp
    up_shard_t = up_w.narrow(0, rank * shard_h, shard_h).t().contiguous()
    oproj_w_t = (
        0.01 * torch.randn(OPROJ_FULL_IN // tp, HIDDEN, device=device, generator=g)
    ).to(torch.bfloat16)

    if rank == 0:
        print(
            "\n=== [2/3] CUDA Graph Microbenchmarks "
            "(max over 8xB300 ranks, us/site) ==="
        )
        print(
            f"{'M':>4} {'nb':>2} | "
            f"{'StockTail+AR':>12} {'Tail+Copy+AR':>12} "
            f"{'Tail+Clust':>10} {'Tail+Wide':>10} | "
            f"{'StockPost':>10} {'Post+Wide':>10} {'Post+TS':>10} | "
            f"{'185L PartA':>10} {'185L A+B':>10}"
        )
        print("-" * 124)

    for m in batches:
        gm = torch.Generator(device=device).manual_seed(2000 + m)
        routed = (0.02 * torch.randn(m, LATENT, device=device, generator=gm)).to(
            torch.bfloat16
        )
        shared_src = (0.02 * torch.randn(m, HIDDEN, device=device, generator=gm)).to(
            torch.bfloat16
        )
        shared_work = shared_src.clone()
        local_in = (
            0.02 * torch.randn(m, OPROJ_FULL_IN // tp, device=device, generator=gm)
        ).to(torch.bfloat16)
        partial_buf = torch.empty((m, HIDDEN), dtype=torch.bfloat16, device=device)
        prefix_init = (0.05 * torch.randn(m, HIDDEN, device=device, generator=gm)).to(
            torch.bfloat16
        )
        prefix_work = prefix_init.clone()
        blocks = (0.05 * torch.randn(m, 8, HIDDEN, device=device, generator=gm)).to(
            torch.bfloat16
        )
        out_buf = torch.empty((m, HIDDEN), dtype=torch.bfloat16, device=device)
        norm_latent = torch.empty((m, LATENT), dtype=torch.bfloat16, device=device)

        for nb in block_counts:
            (
                us_stock_tail,
                us_tail_copy,
                us_tail_clust,
                us_tail_wide,
                us_stock_post,
                us_post_wide,
                us_post_ts,
            ) = _bench_case(
                m=m,
                nb=nb,
                rank=rank,
                shard_h=shard_h,
                device=device,
                group=group,
                tail_op=tail_op,
                twoshot=twoshot,
                routed=routed,
                shared_src=shared_src,
                shared_work=shared_work,
                local_in=local_in,
                partial_buf=partial_buf,
                prefix_init=prefix_init,
                prefix_work=prefix_work,
                blocks=blocks,
                out_buf=out_buf,
                norm_latent=norm_latent,
                rms_w=rms_w,
                up_w=up_w,
                up_shard_t=up_shard_t,
                oproj_w_t=oproj_w_t,
                warmup=warmup,
                iters=iters,
            )

            delta_part_a_ms = (
                MOE_LAYERS * (us_tail_wide - us_stock_tail)
                + POST_ATTN_LAYERS * (us_post_wide - us_stock_post)
            ) / 1000.0
            delta_ab_ms = (
                MOE_LAYERS * (us_tail_wide - us_stock_tail)
                + POST_ATTN_LAYERS * (us_post_ts - us_stock_post)
            ) / 1000.0

            if rank == 0:
                print(
                    f"{m:4d} {nb:2d} | "
                    f"{us_stock_tail:12.2f} {us_tail_copy:12.2f} "
                    f"{us_tail_clust:10.2f} {us_tail_wide:10.2f} | "
                    f"{us_stock_post:10.2f} {us_post_wide:10.2f} {us_post_ts:10.2f} | "
                    f"{delta_part_a_ms:+9.2f}ms {delta_ab_ms:+9.2f}ms"
                )

    if rank == 0:
        print("\n=== [3/3] Complete: Parity PASSED & 185-Site Timings Reported ===")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="8xB300 L0 parity + CUDA Graph bench for Wave 22 WideAttnRes."
    )
    parser.add_argument(
        "--batches",
        default="256,384,480,576,768",
        help="Comma-separated M token counts (default: 256,384,480,576,768)",
    )
    parser.add_argument(
        "--blocks",
        default="1,4,8",
        help="Comma-separated saved block counts nb (default: 1,4,8)",
    )
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--skip-bench", action="store_true")
    args = parser.parse_args()

    batches = [int(x) for x in args.batches.split(",") if x.strip()]
    block_counts = [int(x) for x in args.blocks.split(",") if x.strip()]

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.accelerator.set_device_index(local_rank)
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    assert world_size in (8, 16), f"Expected TP in (8, 16), got {world_size}"

    init_distributed_environment(
        world_size=world_size,
        rank=rank,
        local_rank=local_rank,
        distributed_init_method="env://",
        backend="nccl",
    )
    initialize_model_parallel(tensor_model_parallel_size=world_size)

    device = torch.device(f"cuda:{local_rank}")
    tp_group = get_tp_group()
    group = tp_group.device_group
    max_m = max(batches)

    tail_op = KimiK3LatentMoETailOp.initialize(
        hidden_size=HIDDEN,
        latent_size=LATENT,
        dtype=torch.bfloat16,
        device=device,
        rms_eps=EPS,
        experts_per_token=0,
        max_num_tokens=max_m,
        skinny_max_m=0,
        tail_schedule="auto",
    )
    tail_op._up_projection.compile_dynamic()
    twoshot = TwoShot(
        group,
        device,
        world_size,
        rank,
        width=HIDDEN,
        cap=max_m,
        parities=2,
    )

    try:
        run_parity_suite(
            rank, world_size, device, group, batches, block_counts, tail_op, twoshot
        )
        if not args.skip_bench:
            run_benchmark_suite(
                rank,
                world_size,
                device,
                group,
                batches,
                block_counts,
                tail_op,
                twoshot,
                args.warmup,
                args.iters,
            )
    finally:
        dist.barrier(group=group)
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
