# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Correctness tests for vocab-sharded sampling ops using in-process TP sim."""

import os
import threading
from unittest import mock

import numpy as np
import pytest
import torch

from vllm.model_executor.layers.logits_processor import _topk
from vllm.platforms import current_platform
from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch
from vllm.v1.worker.gpu.sample import (
    vocab_shard,
    vocab_shard_ops,
    vocab_shard_radix,
    vocab_shard_topk,
    vocab_shard_topp,
)
from vllm.v1.worker.gpu.sample.greedy_argmax import greedy_argmax
from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample
from vllm.v1.worker.gpu.sample.min_p import apply_min_p
from vllm.v1.worker.gpu.sample.vocab_shard import VocabShardInfo
from vllm.v1.worker.gpu.sample.vocab_shard_ops import (
    apply_sharded_min_p,
    sharded_greedy_argmax,
    sharded_gumbel_sample,
)
from vllm.v1.worker.gpu.sample.vocab_shard_topk import apply_sharded_top_k_top_p

requires_cuda = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="requires CUDA"
)
# Triton kernels also run on CPU tensors under the Triton interpreter.
requires_triton = pytest.mark.skipif(
    not (current_platform.is_cuda() or os.environ.get("TRITON_INTERPRET") == "1"),
    reason="requires CUDA or TRITON_INTERPRET=1",
)
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def make_shard_infos(
    org_vocab_size: int, tp_size: int, pad_to: int = 16
) -> tuple[list[VocabShardInfo], int]:
    align = pad_to * tp_size
    padded = ((org_vocab_size + align - 1) // align) * align
    sw = padded // tp_size
    infos = [
        VocabShardInfo(
            tp_rank=r,
            tp_size=tp_size,
            vocab_start=r * sw,
            shard_width=sw,
            valid_width=min(sw, max(0, org_vocab_size - r * sw)),
            org_vocab_size=org_vocab_size,
        )
        for r in range(tp_size)
    ]
    return infos, sw


def shard_logits(
    full: torch.Tensor, infos: list[VocabShardInfo], sw: int
) -> list[torch.Tensor]:
    shards = []
    for info in infos:
        s = torch.full(
            (*full.shape[:-1], sw), float("-inf"), dtype=full.dtype, device=full.device
        )
        if info.valid_width > 0:
            s[..., : info.valid_width] = full[
                ..., info.vocab_start : info.vocab_start + info.valid_width
            ]
        shards.append(s)
    return shards


def run_tp_sim(tp_size: int, fn, extra_modules=()):
    """Run `fn(rank)` for each simulated TP rank on its own thread. One rank
    runs at a time, switching at each all-gather, so kernel launches never
    overlap (the Triton interpreter is not thread-safe)."""
    barrier = threading.Barrier(tp_size)
    turn = threading.Lock()
    slots: list[torch.Tensor | None] = [None] * tp_size
    results: list[object] = [None] * tp_size
    errors: list[tuple[int, BaseException]] = []
    tls = threading.local()

    def fake_all_gather(x: torch.Tensor) -> torch.Tensor:
        slots[tls.rank] = x.contiguous().clone()
        turn.release()
        try:
            barrier.wait()
            out = torch.stack(slots, dim=0)  # type: ignore[arg-type]
            barrier.wait()
        finally:
            turn.acquire()
        return out

    modules = (
        vocab_shard,
        vocab_shard_ops,
        vocab_shard_topk,
        vocab_shard_radix,
        vocab_shard_topp,
        *extra_modules,
    )
    patches = [
        mock.patch.object(m, "all_gather_rank_major", side_effect=fake_all_gather)
        for m in modules
    ]
    for p in patches:
        p.start()
    try:

        def worker(r: int) -> None:
            with turn:
                try:
                    tls.rank = r
                    results[r] = fn(r)
                except BaseException as exc:
                    errors.append((r, exc))
                    barrier.abort()

        threads = [threading.Thread(target=worker, args=(r,)) for r in range(tp_size)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    finally:
        for p in patches:
            p.stop()
    if errors:
        raise errors[0][1]
    return results


@requires_cuda
@pytest.mark.parametrize("org_vocab,tp_size", [(154880, 4), (4103, 4), (50, 4)])
def test_sharded_greedy_argmax_exact(org_vocab: int, tp_size: int):
    torch.manual_seed(0)
    infos, sw = make_shard_infos(org_vocab, tp_size)
    logits = torch.randn(16, org_vocab, dtype=torch.bfloat16, device=DEVICE)
    # Cross-rank exact tie -> lowest global token index must win.
    if sw < org_vocab:
        logits[2, 3] = 42.0
        logits[2, sw + 3] = 42.0
    logits[4, 1] = float("nan")
    logits[5].fill_(float("-inf"))
    ref = greedy_argmax(logits)
    shards = shard_logits(logits, infos, sw)
    got = run_tp_sim(tp_size, lambda r: sharded_greedy_argmax(shards[r], infos[r]))
    for r in range(tp_size):
        assert torch.equal(got[r], ref)


@requires_cuda
@pytest.mark.parametrize("use_fp64", [False, True])
def test_sharded_gumbel_sample_bit_exact(use_fp64: bool):
    torch.manual_seed(1)
    org_vocab, tp_size = 12345, 4
    infos, sw = make_shard_infos(org_vocab, tp_size)
    logits = torch.randn(20, org_vocab, dtype=torch.bfloat16, device=DEVICE)
    idx_map = torch.arange(20, dtype=torch.int64, device=DEVICE)
    temp = torch.linspace(0.0, 1.5, 32, dtype=torch.float32, device=DEVICE)
    seeds = torch.arange(500, 532, dtype=torch.int64, device=DEVICE)
    pos = torch.arange(10, 30, dtype=torch.int64, device=DEVICE)
    col = torch.tensor(2, dtype=torch.int64, device=DEVICE)

    ref_cache = torch.zeros(32, 3, org_vocab, dtype=torch.bfloat16, device=DEVICE)
    ref = gumbel_sample(
        logits,
        idx_map,
        temp,
        seeds,
        pos,
        apply_temperature=True,
        is_drafting=True,
        logits_cache=ref_cache,
        logits_cache_col=col,
        use_fp64=use_fp64,
    )
    shards = shard_logits(logits, infos, sw)
    caches = [
        torch.zeros(32, 3, sw, dtype=torch.bfloat16, device=DEVICE)
        for _ in range(tp_size)
    ]
    got = run_tp_sim(
        tp_size,
        lambda r: sharded_gumbel_sample(
            shards[r],
            idx_map,
            temp,
            seeds,
            pos,
            shard_info=infos[r],
            apply_temperature=True,
            is_drafting=True,
            logits_cache=caches[r],
            logits_cache_col=col,
            use_fp64=use_fp64,
        ),
    )
    for r in range(tp_size):
        assert torch.equal(got[r], ref)
        if infos[r].valid_width > 0:
            s0, vw = infos[r].vocab_start, infos[r].valid_width
            assert torch.equal(
                caches[r][idx_map, 2, :vw], ref_cache[idx_map, 2, s0 : s0 + vw]
            )


@requires_cuda
def test_sharded_min_p_exact():
    torch.manual_seed(2)
    org_vocab, tp_size = 8201, 4
    infos, sw = make_shard_infos(org_vocab, tp_size)
    logits = torch.randn(10, org_vocab, dtype=torch.float32, device=DEVICE) * 3.0
    idx = torch.arange(10, dtype=torch.int32, device=DEVICE)
    min_p = torch.tensor(
        [0.0, 0.05, 0.1, 0.2, 0.5, 0.0, 0.01, 0.3, 0.8, 0.0],
        dtype=torch.float32,
        device=DEVICE,
    )
    ref = logits.clone()
    apply_min_p(ref, idx, min_p)
    shards = shard_logits(logits, infos, sw)
    run_tp_sim(tp_size, lambda r: apply_sharded_min_p(shards[r], idx, min_p, infos[r]))
    merged = torch.cat(shards, dim=-1)[:, :org_vocab]
    assert torch.equal(merged, ref)


@requires_cuda
@pytest.mark.parametrize(
    "org_vocab,k_list,p_list",
    [
        (8192, [1, 10, 50, 256, 8192, 64, 32, 128], None),
        (
            8192,
            [1, 10, 50, 256, 8192, 64, 32, 128],
            [0.9, 0.5, 0.95, 0.8, 1.0, 0.01, 0.99, 1.0],
        ),
        (8192, None, [1.0, 0.95, 0.5, 0.01, 0.99, 0.8, 0.2, 0.9]),
        (8192, [500, 1000, 2500, 8192, 300, 4096, 6000, 1], None),  # k > V/TP + radix
        (
            64,
            [40, 20, 64, 1, 50, 16, 33, 63],
            [0.9, 0.5, 0.95, 1.0, 0.8, 0.2, 0.99, 1.0],
        ),
    ],
)
def test_sharded_top_k_top_p_modes(org_vocab: int, k_list, p_list):
    _topk(
        torch.randn(2, 64, device=DEVICE), 2
    )  # warmup FlashInfer mempool on main thread
    torch.manual_seed(3)
    tp_size = 4
    infos, sw = make_shard_infos(org_vocab, tp_size)
    m = 8
    logits = torch.randn(m, org_vocab, dtype=torch.float32, device=DEVICE) * 2.5
    logits[:, :5] += torch.linspace(12.0, 8.0, 5, device=DEVICE)
    # Row 7: all-equal ties test.
    logits[7].fill_(1.25)
    kt = torch.tensor(k_list, dtype=torch.int32, device=DEVICE) if k_list else None
    pt = torch.tensor(p_list, dtype=torch.float32, device=DEVICE) if p_list else None
    ref = apply_top_k_top_p_pytorch(logits.clone(), kt, pt)
    shards = shard_logits(logits, infos, sw)
    max_active_k = max([x for x in k_list if x < org_vocab], default=0) if k_list else 0
    has_ponly = bool(
        pt is not None
        and (
            kt is None
            or any(kv >= org_vocab and pv < 1.0 for kv, pv in zip(k_list, p_list))
        )
    )
    run_tp_sim(
        tp_size,
        lambda r: apply_sharded_top_k_top_p(
            shards[r],
            kt,
            pt,
            infos[r],
            max_active_k=max_active_k,
            has_topp_only_rows=has_ponly,
        ),
    )
    merged = torch.cat(shards, dim=-1)[:, :org_vocab]
    probs = torch.softmax(logits, dim=-1)
    ref_mass = (probs * (ref > float("-inf"))).sum(dim=-1)
    got_mass = (probs * (merged > float("-inf"))).sum(dim=-1)
    assert torch.allclose(got_mass[:-1], ref_mass[:-1], atol=1e-4)
    # On row 7 (all-equal ties), sharded breaks ties deterministically to keep
    # exact k (or ceil(p*V) when p is stricter), whereas PyTorch `< thresh` keeps all V.
    got_cnt7 = int((merged[7] > float("-inf")).sum().item())
    if k_list is not None and k_list[7] < org_vocab:
        exp_k = k_list[7]
        if p_list is not None and p_list[7] < 1.0:
            exp_k = min(exp_k, max(1, int(np.ceil(p_list[7] * exp_k))))
        assert got_cnt7 == exp_k
    elif p_list is not None and p_list[7] < 1.0:
        assert got_cnt7 == int(np.ceil(p_list[7] * org_vocab))
