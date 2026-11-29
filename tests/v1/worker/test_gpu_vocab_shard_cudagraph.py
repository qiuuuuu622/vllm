# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CUDA graph capture and replay bit-exactness tests for vocab-sharded ops."""

from unittest import mock

import numpy as np
import pytest
import torch

from tests.v1.worker.test_gpu_vocab_shard import (
    DEVICE,
    make_shard_infos,
    requires_cuda,
    shard_logits,
)
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.sample import vocab_shard_ops
from vllm.v1.worker.gpu.sample.vocab_shard_ops import (
    sharded_greedy_argmax,
    sharded_gumbel_sample,
)
from vllm.v1.worker.gpu.spec_decode import vocab_shard_rejection
from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache
from vllm.v1.worker.gpu.spec_decode.vocab_shard_rejection import (
    sharded_rejection_sample,
)
from vllm.v1.worker.gpu.structured_outputs import StructuredOutputsWorker


def _repeat_ag_fn(tp_size: int):
    def _repeat_ag(x: torch.Tensor) -> torch.Tensor:
        return x.contiguous().unsqueeze(0).expand(tp_size, *x.shape).contiguous()

    return _repeat_ag


@requires_cuda
@pytest.mark.parametrize("capture_neg_idx", [False, True])
def test_cudagraph_sharded_gumbel_and_greedy(capture_neg_idx: bool):
    torch.manual_seed(41)
    org_vocab, tp_size, b = 4096, 4, 8
    infos, sw = make_shard_infos(org_vocab, tp_size)
    info = infos[0]
    logits_buf = torch.randn(b, sw, dtype=torch.bfloat16, device=DEVICE)
    idx_map = torch.full(
        (b,), -1 if capture_neg_idx else 0, dtype=torch.int64, device=DEVICE
    )
    if not capture_neg_idx:
        idx_map.copy_(torch.arange(b, device=DEVICE))
    temp = torch.full((16,), 0.85, dtype=torch.float32, device=DEVICE)
    seeds = torch.arange(10, 26, dtype=torch.int64, device=DEVICE)
    pos = torch.arange(b, dtype=torch.int64, device=DEVICE)
    col = torch.tensor(0, dtype=torch.int64, device=DEVICE)
    cache = torch.zeros(16, 3, sw, dtype=torch.bfloat16, device=DEVICE)

    with mock.patch.object(
        vocab_shard_ops, "all_gather_rank_major", side_effect=_repeat_ag_fn(tp_size)
    ):
        _ = sharded_gumbel_sample(
            logits_buf,
            idx_map,
            temp,
            seeds,
            pos,
            shard_info=info,
            apply_temperature=True,
            is_drafting=True,
            logits_cache=cache,
            logits_cache_col=col,
        )
        _ = sharded_greedy_argmax(logits_buf, info)
        torch.accelerator.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            cg_gumbel = sharded_gumbel_sample(
                logits_buf,
                idx_map,
                temp,
                seeds,
                pos,
                shard_info=info,
                apply_temperature=True,
                is_drafting=True,
                logits_cache=cache,
                logits_cache_col=col,
            )
            cg_greedy = sharded_greedy_argmax(logits_buf, info)
        for step in range(2):
            logits_buf.copy_(torch.randn(b, sw, dtype=torch.bfloat16, device=DEVICE))
            idx_map.copy_(torch.arange(b, dtype=torch.int64, device=DEVICE))
            pos.add_(1)
            col.fill_(step)
            g.replay()
            got_g, got_a = cg_gumbel.clone(), cg_greedy.clone()
            ref_g = sharded_gumbel_sample(
                logits_buf,
                idx_map,
                temp,
                seeds,
                pos,
                shard_info=info,
                apply_temperature=True,
                is_drafting=True,
                logits_cache=cache,
                logits_cache_col=col,
            )
            ref_a = sharded_greedy_argmax(logits_buf, info)
            assert torch.equal(got_g, ref_g)
            assert torch.equal(got_a, ref_a)


@requires_cuda
def test_cudagraph_sharded_block_rejection_replay():
    torch.manual_seed(42)
    org_vocab, tp_size, b, k_spec = 4096, 4, 6, 3
    m = b * (k_spec + 1)
    infos, sw = make_shard_infos(org_vocab, tp_size)
    info = infos[0]
    target_buf = torch.randn(m, sw, dtype=torch.float32, device=DEVICE) * 2.0
    draft_buf = torch.randn(b, k_spec, sw, dtype=torch.bfloat16, device=DEVICE)
    dc = DraftLogitsCache.__new__(DraftLogitsCache)
    dc.row_mapping = None
    dc.values = draft_buf
    dc.vocab_sharded = True
    dc.vocab_start = info.vocab_start
    dc.valid_vocab_width = info.valid_width
    dc.org_vocab_size = org_vocab

    idx_m = torch.arange(b, dtype=torch.int32, device=DEVICE)
    cu = torch.arange(0, m + 1, k_spec + 1, dtype=torch.int32, device=DEVICE)
    exp_idx = idx_m.repeat_interleave(k_spec + 1)
    exp_pos = torch.arange(k_spec + 1, dtype=torch.int32, device=DEVICE).repeat(b)
    pos = torch.arange(m, dtype=torch.int64, device=DEVICE) + 3
    temp = torch.full((b,), 0.8, dtype=torch.float32, device=DEVICE)
    seeds = torch.arange(100, 100 + b, dtype=torch.int64, device=DEVICE)
    draft_toks = torch.randint(0, sw, (m,), dtype=torch.int32, device=DEVICE)

    with (
        mock.patch.object(
            vocab_shard_rejection,
            "all_gather_rank_major",
            side_effect=_repeat_ag_fn(tp_size),
        ),
        mock.patch.object(
            vocab_shard_ops,
            "all_gather_rank_major",
            side_effect=_repeat_ag_fn(tp_size),
        ),
    ):
        _ = sharded_rejection_sample(
            target_buf,
            dc,
            draft_toks,
            cu,
            pos,
            idx_m,
            exp_idx,
            exp_pos,
            temp,
            seeds,
            k_spec,
            info,
            use_block_verification=True,
        )
        torch.accelerator.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            cg_s, cg_n = sharded_rejection_sample(
                target_buf,
                dc,
                draft_toks,
                cu,
                pos,
                idx_m,
                exp_idx,
                exp_pos,
                temp,
                seeds,
                k_spec,
                info,
                use_block_verification=True,
            )
        for _ in range(2):
            target_buf.copy_(
                torch.randn(m, sw, dtype=torch.float32, device=DEVICE) * 2.0
            )
            draft_buf.copy_(
                torch.randn(b, k_spec, sw, dtype=torch.bfloat16, device=DEVICE)
            )
            pos.add_(2)
            g.replay()
            got_s, got_n = cg_s.clone(), cg_n.clone()
            ref_s, ref_n = sharded_rejection_sample(
                target_buf,
                dc,
                draft_toks,
                cu,
                pos,
                idx_m,
                exp_idx,
                exp_pos,
                temp,
                seeds,
                k_spec,
                info,
                use_block_verification=True,
            )
            assert torch.equal(got_n, ref_n)
            for req in range(b):
                n = int(ref_n[req].item())
                assert torch.equal(got_s[req, :n], ref_s[req, :n])


@requires_cuda
@pytest.mark.parametrize("org_vocab,pad_to", [(4096, 64), (64, 16)])
def test_sharded_grammar_bitmask_exact(org_vocab: int, pad_to: int):
    torch.manual_seed(4)
    tp_size = 4
    infos, sw = make_shard_infos(org_vocab, tp_size, pad_to=pad_to)
    num_words = (org_vocab + 31) // 32
    rng = np.random.default_rng(7)
    bitmask = rng.integers(-(2**31), 2**31 - 1, size=(4, num_words), dtype=np.int32)
    cu = torch.tensor([0, 4, 8], dtype=torch.int32, device=DEVICE)
    batch = InputBatch.__new__(InputBatch)
    batch.req_ids = ["r0", "r1"]
    batch.cu_num_logits = cu

    logits = torch.randn(8, org_vocab, dtype=torch.bfloat16, device=DEVICE)
    ref = logits.clone()
    worker_full = StructuredOutputsWorker(16, org_vocab, DEVICE, mask_stride=4)
    worker_full.apply_grammar_bitmask(ref, batch, ["r0"], bitmask)

    shards = shard_logits(logits, infos, sw)
    for r in range(tp_size):
        worker_sh = StructuredOutputsWorker(16, org_vocab, DEVICE, mask_stride=4)
        worker_sh.apply_grammar_bitmask(
            shards[r], batch, ["r0"], bitmask, vocab_start=infos[r].vocab_start
        )
    merged = torch.cat(shards, dim=-1)[:, :org_vocab]
    assert torch.equal(merged, ref)


@requires_cuda
def test_pcie_ipc_all_gather_pack_unpack_and_width_selection(monkeypatch):
    from types import SimpleNamespace

    from vllm.v1.worker.gpu.sample import vocab_shard as vs

    used: list[str] = []

    def _ag(tag: str):
        def _fn(buf: torch.Tensor) -> torch.Tensor:
            used.append(f"{tag}:{buf.shape[1]}")
            return torch.cat([buf + r for r in range(4)], dim=0)

        return _fn

    ag_comm = SimpleNamespace(
        disabled=False,
        workspace=object(),
        dtype=torch.bfloat16,
        world_size=4,
        widths=frozenset({16, 128}),
        max_rows={16: 4, 128: 4},
        should_use=lambda b: (
            b.ndim == 2 and b.shape[1] in {16, 128} and b.shape[0] <= 4
        ),
        all_gather=_ag("ag"),
    )
    ar_comm = SimpleNamespace(
        disabled=False,
        ag_workspace=object(),
        hidden_dim=64,
        dtype=torch.bfloat16,
        world_size=4,
        should_use_all_gather=lambda b: b.ndim == 2 and b.shape[1] == 64,
        all_gather=_ag("ar"),
    )
    dev_comm = SimpleNamespace(fi_pcie_ipc_ag_comm=ag_comm, fi_pcie_ipc_ar_comm=ar_comm)
    monkeypatch.setattr(
        vs, "get_tp_group", lambda: SimpleNamespace(device_communicator=dev_comm)
    )

    # 40B -> ag width 16 (64B) beats ar width 64 (128B); 128B exact fit round-trips.
    x_small = torch.arange(10, dtype=torch.int32, device=DEVICE).view(5, 2)
    got = vs.all_gather_rank_major(x_small)
    assert (
        got.shape == (4, 5, 2) and torch.equal(got[0], x_small) and used[-1] == "ag:16"
    )
    x_exact = torch.arange(32, dtype=torch.float32, device=DEVICE)
    assert torch.equal(vs.all_gather_rank_major(x_exact)[0], x_exact)

    # Disabling ag_comm exercises fi_pcie_ipc_ar_comm fallback.
    dev_comm.fi_pcie_ipc_ag_comm = None
    x_ar = torch.arange(128, dtype=torch.float32, device=DEVICE)
    assert torch.equal(vs.all_gather_rank_major(x_ar)[0], x_ar) and used[-1] == "ar:64"
