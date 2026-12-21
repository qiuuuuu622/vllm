# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for ROCm gfx950 & DCP A2A startup warmup coverage.

Covers:
1. `MLADCPManager` registering `_dcp_a2a_pack_send` and `_dcp_a2a_unpack_combine`
   for both `output_head_dim` (latent) and `v_head_dim` (`v_first` combine).
2. `_dcp_a2a_pack_send_warmup_inputs` covering `has_mask=False`, `has_mask=True`
   across `NUM_SEQS_POW2` buckets, and ROCm `>2 GiB` `ptr_range_bytes` classes.
3. `kernel_warmup._warmup_dcp_a2a_pack_send` launching minimal dummy tensors on
   `decode_context_parallel_size > 1`.
4. `kernel_warmup._rocm_aiter_topk_warmup` pre-importing and exercising AITER
   `top_k_per_row_prefill` & `top_k_per_row_decode` across short and long row
   widths (eliminating inference-time `[aiter] import [module_top_k_per_row_sampled]`).
"""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from vllm.model_executor.warmup import kernel_warmup
from vllm.v1.attention.ops import dcp as dcp_ops


def test_dcp_a2a_pack_send_warmup_inputs_covers_unmasked_and_rocm_ptr_ranges(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(dcp_ops.current_platform, "is_rocm", lambda: False)
    cuda_cases = dcp_ops._dcp_a2a_pack_send_warmup_inputs(
        output_dtype=torch.bfloat16,
        num_heads=96,
        head_dim=128,
        world_size=8,
        max_num_seqs=32,
    )
    assert any(
        case["has_mask"] is False and case["seq_lens"] is None for case in cuda_cases
    )
    assert any(
        case["has_mask"] is True and case["seq_lens"].shape == (9,)
        for case in cuda_cases
    )
    assert {case["cp_attn_out"].ptr_range_bytes for case in cuda_cases} == {0}

    monkeypatch.setattr(dcp_ops.current_platform, "is_rocm", lambda: True)
    rocm_cases = dcp_ops._dcp_a2a_pack_send_warmup_inputs(
        output_dtype=torch.bfloat16,
        num_heads=96,
        head_dim=512,
        world_size=8,
        max_num_seqs=32,
    )
    assert {case["cp_attn_out"].ptr_range_bytes for case in rocm_cases} == {0, 1 << 32}
    assert {case["send_buffer"].ptr_range_bytes for case in rocm_cases} == {0, 1 << 32}


def test_mla_dcp_manager_registers_both_latent_and_v_first_head_dims(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pack_dims: list[int] = []
    unpack_dims: list[int] = []

    fake_group = SimpleNamespace(
        world_size=8,
        rank_in_group=0,
        device_group=None,
    )
    monkeypatch.setattr(dcp_ops, "get_dcp_group", lambda: fake_group)
    monkeypatch.setattr(dcp_ops, "get_direct_dcp_a2a_workspace", lambda *a, **kw: None)
    monkeypatch.setattr(
        dcp_ops, "get_direct_dcp_q_gather_workspace", lambda *a, **kw: None
    )
    monkeypatch.setattr(
        dcp_ops._dcp_a2a_pack_send,
        "register_warmup",
        lambda **kw: pack_dims.append(kw["head_dim"]),
    )
    monkeypatch.setattr(
        dcp_ops._dcp_a2a_unpack_combine,
        "register_warmup",
        lambda **kw: unpack_dims.append(kw["head_dim"]),
    )

    vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            num_ubatches=1,
            dcp_comm_backend="a2a",
        ),
        scheduler_config=SimpleNamespace(
            max_num_seqs=64,
            max_num_batched_tokens=8192,
        ),
        compilation_config=SimpleNamespace(max_cudagraph_capture_size=64),
        kernel_config=SimpleNamespace(enable_jit_warmup=True),
        num_speculative_tokens=0,
        speculative_config=None,
    )

    mgr = dcp_ops.MLADCPManager(
        vllm_config=vllm_config,
        device=torch.device("cpu"),
        num_heads=12,
        query_head_dim=576,
        output_head_dim=512,
        query_dtype=torch.bfloat16,
        output_dtype=torch.bfloat16,
        padded_num_heads=None,
        is_lse_base_on_e=True,
        use_pcp=False,
        v_head_dim=128,
    )
    assert mgr.v_up_proj_combine is not None
    assert pack_dims == [512, 128]
    assert unpack_dims == [512, 128]


def test_kernel_warmup_dcp_a2a_pack_send_dummy_launches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import vllm.triton_utils as triton_utils

    monkeypatch.setattr(triton_utils, "HAS_TRITON", True)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda *a, **kw: None)

    launches: list[tuple[int, bool, int]] = []

    def fake_pack_send(
        cp_out,
        cp_lse,
        send_buf,
        seq_lens,
        qsl,
        *,
        has_mask: bool,
        world_size: int,
        h_per_rank: int,
        head_dim: int,
        lse_pack_dim: int,
    ) -> None:
        num_seqs = 0 if seq_lens is None else int(seq_lens.shape[0])
        launches.append((head_dim, has_mask, num_seqs))

    monkeypatch.setattr(dcp_ops, "_dcp_a2a_pack_send", fake_pack_send)

    mgr = dcp_ops.MLADCPManager.__new__(dcp_ops.MLADCPManager)
    mgr.use_a2a = True
    mgr.group = SimpleNamespace(world_size=8)
    mgr.num_heads = 12
    mgr.output_dtype = torch.bfloat16
    mgr.output_head_dim = 512
    mgr.v_head_dim = 128
    mgr.v_up_proj_combine = lambda *a, **kw: None

    gqa_layer = SimpleNamespace(
        dcp_manager=None,
        num_heads=4,
        head_size=64,
        impl=SimpleNamespace(dcp_world_size=8),
    )

    worker = SimpleNamespace(
        device=torch.device("cpu"),
        model_config=SimpleNamespace(dtype=torch.bfloat16),
        vllm_config=SimpleNamespace(
            kernel_config=SimpleNamespace(enable_jit_warmup=True),
            parallel_config=SimpleNamespace(
                decode_context_parallel_size=8,
                dcp_comm_backend="a2a",
            ),
            scheduler_config=SimpleNamespace(max_num_seqs=16),
            compilation_config=SimpleNamespace(
                static_forward_context={
                    "mla_0": SimpleNamespace(dcp_manager=mgr),
                    "gqa_0": gqa_layer,
                }
            ),
        ),
    )

    kernel_warmup._warmup_dcp_a2a_pack_send(worker)

    seen_head_dims = {hd for hd, _, _ in launches}
    assert seen_head_dims == {64, 128, 512}
    for hd in (64, 128, 512):
        assert (hd, False, 0) in launches
        assert (hd, True, 9) in launches  # NUM_SEQS_POW2=16 bucket


def test_rocm_aiter_topk_warmup_triggers_short_and_long_sampled_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm import _aiter_ops

    monkeypatch.setattr(
        _aiter_ops.rocm_aiter_ops, "is_indexer_top_k_enabled", lambda: True
    )
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda *a, **kw: None)

    prefill_calls: list[tuple[int, int, bool]] = []
    decode_calls: list[tuple[int, int, bool, bool]] = []

    def fake_top_k_per_row_prefill(
        logits,
        row_starts,
        row_ends,
        indices,
        values,
        num_rows,
        stride0,
        stride1,
        k: int = 2048,
        stable: bool = False,
    ) -> None:
        prefill_calls.append((int(logits.shape[1]), k, stable))

    def fake_top_k_per_row_decode(
        logits,
        next_n,
        seq_lens,
        indices,
        num_rows,
        stride0,
        stride1,
        k: int = 2048,
        stable: bool = False,
        values=None,
    ) -> None:
        decode_calls.append((int(logits.shape[1]), k, stable, values is not None))

    fake_aiter = ModuleType("aiter")
    fake_aiter_ops = ModuleType("aiter.ops")
    fake_aiter_topk = ModuleType("aiter.ops.topk")
    fake_aiter_topk.top_k_per_row_prefill = fake_top_k_per_row_prefill  # type: ignore[attr-defined]
    fake_aiter_topk.top_k_per_row_decode = fake_top_k_per_row_decode  # type: ignore[attr-defined]
    fake_aiter_ops.topk = fake_aiter_topk  # type: ignore[attr-defined]
    fake_aiter.ops = fake_aiter_ops  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "aiter", fake_aiter)
    monkeypatch.setitem(sys.modules, "aiter.ops", fake_aiter_ops)
    monkeypatch.setitem(sys.modules, "aiter.ops.topk", fake_aiter_topk)

    worker = SimpleNamespace(
        device=torch.device("cpu"),
        vllm_config=SimpleNamespace(
            kernel_config=SimpleNamespace(enable_jit_warmup=True),
        ),
    )

    kernel_warmup._rocm_aiter_topk_warmup(worker)

    # Both short (4096 -> module_top_k_per_row) and long (65536, 262144 ->
    # module_top_k_per_row_sampled) row widths must be exercised.
    assert {w for w, _, _ in prefill_calls} == {4096, 65536, 262144}
    assert {s for _, _, s in prefill_calls} == {False, True}
    assert {w for w, _, _, _ in decode_calls} == {4096, 65536, 262144}
    assert {(s, has_v) for _, _, s, has_v in decode_calls} == {
        (False, False),
        (False, True),
        (True, False),
        (True, True),
    }

    # Disabled when enable_jit_warmup=False.
    prefill_calls.clear()
    decode_calls.clear()
    worker.vllm_config.kernel_config.enable_jit_warmup = False
    kernel_warmup._rocm_aiter_topk_warmup(worker)
    assert prefill_calls == []
    assert decode_calls == []
