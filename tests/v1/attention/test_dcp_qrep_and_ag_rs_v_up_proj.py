# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for DeepseekV32Attention dcp_q_replicate and ag_rs v_up_proj_combine."""

from __future__ import annotations

import functools
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch

from vllm.config import KVTransferConfig
from vllm.distributed.device_communicators import (
    flashinfer_pcie_ipc_all_reduce as pcie_ipc,
)
from vllm.model_executor.layers.attention.sparse_mla_attention import DCPPrefillGather
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    DCPGroupColumnParallelLinear,
)
from vllm.models.deepseek_v32 import attention as v32_attn_mod
from vllm.models.deepseek_v32.amd.rocm import DeepseekV32MLAAttention
from vllm.models.deepseek_v32.attention import DeepseekV32Attention
from vllm.v1.attention.ops import dcp


def _cpu_correct_attn_out(
    out: torch.Tensor,
    lses: torch.Tensor,
    cp_rank: int,
    ctx: object,
    is_lse_base_on_e: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact CPU mirror of `CorrectAttnCPOutKernel` for multi-rank simulation."""
    del ctx
    lses_f32 = lses.float()
    lses_clean = torch.where(
        torch.isnan(lses_f32) | (lses_f32 == float("inf")),
        torch.full_like(lses_f32, float("-inf")),
        lses_f32,
    )
    lse_max = lses_clean.max(dim=0).values
    lse_max = torch.where(lse_max == float("-inf"), torch.zeros_like(lse_max), lse_max)
    shifted = lses_clean - lse_max.unsqueeze(0)
    if is_lse_base_on_e:
        global_lse = torch.log(torch.exp(shifted).sum(dim=0)) + lse_max
    else:
        global_lse = torch.log2(torch.exp2(shifted).sum(dim=0)) + lse_max

    diff = lses_f32[cp_rank] - global_lse
    diff = torch.where(
        torch.isnan(diff) | (diff == float("inf")),
        torch.full_like(diff, float("-inf")),
        diff,
    )
    factor = torch.exp(diff) if is_lse_base_on_e else torch.exp2(diff)
    scaled = out.float() * factor.unsqueeze(-1)
    scaled = torch.where(factor.unsqueeze(-1) == 0.0, 0.0, scaled)
    out.copy_(scaled.to(out.dtype))
    return out, global_lse


class _SimulatedDCPMesh:
    """In-process multi-rank DCP group that executes real AG+RS collectives on CPU."""

    def __init__(self, world_size: int) -> None:
        self.world_size = world_size
        self._lse_all_ranks: list[torch.Tensor] = []
        self._rs_inputs: list[torch.Tensor] = []
        self.rs_head_dims: list[int] = []

    def run_all_ranks(
        self,
        outs_per_rank: list[torch.Tensor],
        lses_per_rank: list[torch.Tensor],
        fn,
    ) -> list[torch.Tensor]:
        """Run a two-phase AG(lse) -> RS(out) collective across all ranks."""
        # Phase 1: mask and collect every rank's LSE before all-gather.
        self._lse_all_ranks = []
        prepared_lses: list[torch.Tensor] = []
        for rank in range(self.world_size):
            lse = lses_per_rank[rank].clone()
            prepared_lses.append(lse)

        # Evaluate rank 0..N-1 in lockstep at the two collective barriers by
        # capturing all-gathered LSE first and then running reduce-scatter.
        gathered_lses: list[torch.Tensor | None] = [None] * self.world_size
        rs_buffers: list[torch.Tensor | None] = [None] * self.world_size

        class _BarrierGroup:
            def __init__(self, rank: int, phase: int) -> None:
                self.world_size = mesh.world_size
                self.rank_in_group = rank
                self._phase = phase

            def all_gather(self, tensor: torch.Tensor, dim: int = 0) -> torch.Tensor:
                assert dim == 0
                if self._phase == 0:
                    gathered_lses[self.rank_in_group] = tensor.clone()
                    # Return dummy shaped tensor during phase 0 capture.
                    return tensor.repeat(self.world_size, *([1] * (tensor.ndim - 1)))
                assert all(t is not None for t in gathered_lses)
                return torch.cat([t for t in gathered_lses if t is not None], dim=0)

            def reduce_scatter(
                self, tensor: torch.Tensor, dim: int = 1
            ) -> torch.Tensor:
                assert dim == 1
                if self._phase == 0:
                    return tensor.narrow(
                        dim, 0, tensor.shape[dim] // self.world_size
                    ).contiguous()
                if self._phase == 1:
                    rs_buffers[self.rank_in_group] = tensor.clone()
                    return tensor.narrow(
                        dim, 0, tensor.shape[dim] // self.world_size
                    ).contiguous()
                mesh.rs_head_dims.append(tensor.shape[-1])
                assert all(t is not None for t in rs_buffers)
                total = sum(t.float() for t in rs_buffers if t is not None).to(
                    tensor.dtype
                )
                heads = total.shape[dim] // self.world_size
                return total.narrow(dim, self.rank_in_group * heads, heads).contiguous()

        mesh = self
        # Phase 0: collect masked LSE from every rank.
        for r in range(self.world_size):
            fn(
                r,
                _BarrierGroup(r, 0),
                outs_per_rank[r].clone(),
                prepared_lses[r].clone(),
            )
        # Phase 1: collect weighted partial outputs from every rank.
        for r in range(self.world_size):
            fn(
                r,
                _BarrierGroup(r, 1),
                outs_per_rank[r].clone(),
                prepared_lses[r].clone(),
            )
        # Phase 2: perform exact reduce-scatter and return every rank's output.
        return [
            fn(
                r,
                _BarrierGroup(r, 2),
                outs_per_rank[r].clone(),
                prepared_lses[r].clone(),
            )
            for r in range(self.world_size)
        ]


@pytest.mark.parametrize("batch_tokens", [1, 8, 15, 16, 24])
@pytest.mark.parametrize("is_base_e", [True, False])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("with_empty_shards", [False, True])
def test_cp_lse_ag_out_rs_v_up_proj_matches_reference(
    monkeypatch: pytest.MonkeyPatch,
    batch_tokens: int,
    is_base_e: bool,
    dtype: torch.dtype,
    with_empty_shards: bool,
) -> None:
    monkeypatch.setattr(dcp, "correct_attn_out", _cpu_correct_attn_out)
    monkeypatch.setattr(
        dcp, "dbo_comm_handoff", lambda fn, *args, **kwargs: fn(*args, **kwargs)
    )

    world_size = 4
    heads_per_rank = 4
    total_heads = world_size * heads_per_rank
    kv_lora_rank = 512
    v_head_dim = 256

    gen = torch.Generator().manual_seed(
        100
        + batch_tokens
        + (1000 if is_base_e else 0)
        + (50 if with_empty_shards else 0)
    )
    outs_per_rank = [
        torch.randn(
            (batch_tokens, total_heads, kv_lora_rank),
            generator=gen,
            dtype=dtype,
        )
        * 0.1
        for _ in range(world_size)
    ]
    lses_per_rank = [
        torch.randn((batch_tokens, total_heads), generator=gen, dtype=torch.float32)
        for _ in range(world_size)
    ]
    w_uv = (
        torch.randn((total_heads, kv_lora_rank, v_head_dim), generator=gen, dtype=dtype)
        * 0.05
    )

    seq_lens_per_rank: list[torch.Tensor | None] = [None] * world_size
    query_start_loc: torch.Tensor | None = None
    if with_empty_shards:
        # Treat each token as one request; mark rank 0 empty on even rows and
        # ranks 1..2 empty on row 0 so empty-shard masking is exercised across
        # both partial and single-surviving-rank cases.
        query_start_loc = torch.arange(batch_tokens + 1, dtype=torch.int32)
        for r in range(world_size):
            sl = torch.full((batch_tokens,), 10 + r, dtype=torch.int32)
            if r == 0:
                sl[::2] = 0
            elif r in (1, 2):
                sl[0] = 0
            seq_lens_per_rank[r] = sl

    # Reference: cp_lse_ag_out_rs over L=512, then local W_UV BMM.
    ref_mesh = _SimulatedDCPMesh(world_size)

    def _run_ref(rank: int, group: Any, attn_out: torch.Tensor, lse: torch.Tensor):
        latent = dcp.cp_lse_ag_out_rs(
            attn_out,
            lse,
            cp_group=group,
            is_lse_base_on_e=is_base_e,
            seq_lens=seq_lens_per_rank[rank],
            query_start_loc=query_start_loc,
        )
        assert isinstance(latent, torch.Tensor)
        out = torch.empty((batch_tokens, heads_per_rank * v_head_dim), dtype=dtype)
        w_local = w_uv[rank * heads_per_rank : (rank + 1) * heads_per_rank]
        torch.bmm(
            latent.transpose(0, 1),
            w_local,
            out=out.view(batch_tokens, heads_per_rank, v_head_dim).transpose(0, 1),
        )
        return out

    ref_outputs = ref_mesh.run_all_ranks(outs_per_rank, lses_per_rank, _run_ref)

    # Candidate: cp_lse_ag_out_rs_v_up_proj with custom combine_fn tracking.
    cand_mesh = _SimulatedDCPMesh(world_size)
    combine_fn_calls = 0

    def _run_cand(rank: int, group: Any, attn_out: torch.Tensor, lse: torch.Tensor):
        nonlocal combine_fn_calls

        def _tracked_combine(
            partial_out: torch.Tensor,
            partial_lse: torch.Tensor,
            *,
            seq_lens: torch.Tensor | None = None,
            query_start_loc: torch.Tensor | None = None,
        ) -> torch.Tensor:
            nonlocal combine_fn_calls
            combine_fn_calls += 1
            res = dcp.cp_lse_ag_out_rs(
                partial_out,
                partial_lse,
                cp_group=group,
                is_lse_base_on_e=is_base_e,
                seq_lens=seq_lens,
                query_start_loc=query_start_loc,
            )
            assert isinstance(res, torch.Tensor)
            return res

        out = torch.empty((batch_tokens, heads_per_rank * v_head_dim), dtype=dtype)
        dcp.cp_lse_ag_out_rs_v_up_proj(
            attn_out,
            lse,
            w_uv,
            out,
            cp_group=group,
            is_lse_base_on_e=is_base_e,
            seq_lens=seq_lens_per_rank[rank],
            query_start_loc=query_start_loc,
            combine_fn=_tracked_combine,
        )
        return out

    cand_outputs = cand_mesh.run_all_ranks(outs_per_rank, lses_per_rank, _run_cand)

    if batch_tokens < dcp._AG_RS_V_UP_PROJ_MIN_TOKENS:
        assert combine_fn_calls > 0
        assert cand_mesh.rs_head_dims == [kv_lora_rank] * world_size
    else:
        assert combine_fn_calls == 0
        assert cand_mesh.rs_head_dims == [v_head_dim] * world_size

    atol = 1e-5 if dtype == torch.float32 else 2e-2
    rtol = 1e-4 if dtype == torch.float32 else 2e-2
    for rank in range(world_size):
        torch.testing.assert_close(
            cand_outputs[rank], ref_outputs[rank], atol=atol, rtol=rtol
        )


def _make_manager_vllm_config(
    *,
    dcp_comm_backend: str = "ag_rs",
    enable_jit_warmup: bool = False,
    kv_transfer_config: KVTransferConfig | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            num_ubatches=1,
            dcp_comm_backend=dcp_comm_backend,
        ),
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=128,
            max_num_seqs=16,
        ),
        num_speculative_tokens=3,
        speculative_config=None,
        compilation_config=SimpleNamespace(max_cudagraph_capture_size=128),
        kernel_config=SimpleNamespace(enable_jit_warmup=enable_jit_warmup),
        kv_transfer_config=kv_transfer_config,
    )


def test_mla_dcp_manager_widths_v_up_proj_and_jit_warmup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    group = SimpleNamespace(world_size=8, rank_in_group=0, device_group=object())
    monkeypatch.setattr(dcp, "get_dcp_group", lambda: group)
    monkeypatch.setattr(dcp, "get_direct_dcp_a2a_workspace", lambda *a, **k: None)
    monkeypatch.setattr(dcp, "get_direct_dcp_q_gather_workspace", lambda *a, **k: None)
    warmup_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        dcp._CORRECT_ATTN_CP_OUT_KERNEL,
        "register_warmup",
        lambda cfg, **kwargs: warmup_calls.append(kwargs),
    )

    # ag_rs + dcp_q_replicate=True + v_head_dim=256 < output_head_dim=512
    mgr_qrep = dcp.MLADCPManager(
        vllm_config=_make_manager_vllm_config(
            dcp_comm_backend="ag_rs", enable_jit_warmup=True
        ),  # type: ignore[arg-type]
        device=torch.device("cpu"),
        num_heads=8,
        query_head_dim=576,
        output_head_dim=512,
        query_dtype=torch.bfloat16,
        output_dtype=torch.bfloat16,
        padded_num_heads=None,
        is_lse_base_on_e=False,
        use_pcp=False,
        dcp_q_replicate=True,
        v_head_dim=256,
    )
    # Query gather width (8 * 576 = 4608) is omitted; LSE width (64, fp32) stays.
    assert mgr_qrep.dcp_all_gather_widths == ((64, torch.float32),)
    # Both L=512 (4096) and V=256 (2048) RS widths are registered.
    assert mgr_qrep.dcp_reduce_scatter_widths == (
        (4096, torch.bfloat16),
        (2048, torch.bfloat16),
    )
    assert isinstance(mgr_qrep.v_up_proj_combine, functools.partial)
    assert mgr_qrep.v_up_proj_combine.func is dcp.cp_lse_ag_out_rs_v_up_proj
    assert mgr_qrep.v_up_proj_combine.keywords["combine_fn"] is mgr_qrep.combine
    # JIT warmup registers both 512 and 256 head dims.
    assert [c["head_dim"] for c in warmup_calls] == [512, 256]

    # ag_rs + dcp_q_replicate=False keeps query width in AG widths.
    mgr_no_qrep = dcp.MLADCPManager(
        vllm_config=_make_manager_vllm_config(dcp_comm_backend="ag_rs"),  # type: ignore[arg-type]
        device=torch.device("cpu"),
        num_heads=8,
        query_head_dim=576,
        output_head_dim=512,
        query_dtype=torch.bfloat16,
        output_dtype=torch.bfloat16,
        padded_num_heads=None,
        is_lse_base_on_e=False,
        use_pcp=False,
        dcp_q_replicate=False,
        v_head_dim=256,
    )
    assert mgr_no_qrep.dcp_all_gather_widths == (
        (4608, torch.bfloat16),
        (64, torch.float32),
    )
    assert mgr_no_qrep.v_up_proj_combine is not None

    # Pure kv_producer disables ag_rs v_up_proj_combine (avoids 1.25 GiB W_UV_dcp).
    warmup_calls.clear()
    mgr_producer = dcp.MLADCPManager(
        vllm_config=_make_manager_vllm_config(
            dcp_comm_backend="ag_rs",
            enable_jit_warmup=True,
            kv_transfer_config=KVTransferConfig(
                kv_connector="NixlConnector", kv_role="kv_producer"
            ),
        ),  # type: ignore[arg-type]
        device=torch.device("cpu"),
        num_heads=8,
        query_head_dim=576,
        output_head_dim=512,
        query_dtype=torch.bfloat16,
        output_dtype=torch.bfloat16,
        padded_num_heads=None,
        is_lse_base_on_e=False,
        use_pcp=False,
        dcp_q_replicate=False,
        v_head_dim=256,
    )
    assert mgr_producer.v_up_proj_combine is None
    assert mgr_producer.dcp_reduce_scatter_widths == ((4096, torch.bfloat16),)
    assert [c["head_dim"] for c in warmup_calls] == [512]

    # kv_consumer and kv_both keep ag_rs v_up_proj_combine enabled.
    for role in ("kv_consumer", "kv_both"):
        mgr_role = dcp.MLADCPManager(
            vllm_config=_make_manager_vllm_config(
                dcp_comm_backend="ag_rs",
                kv_transfer_config=KVTransferConfig(
                    kv_connector="NixlConnector", kv_role=role
                ),
            ),  # type: ignore[arg-type]
            device=torch.device("cpu"),
            num_heads=8,
            query_head_dim=576,
            output_head_dim=512,
            query_dtype=torch.bfloat16,
            output_dtype=torch.bfloat16,
            padded_num_heads=None,
            is_lse_base_on_e=False,
            use_pcp=False,
            dcp_q_replicate=True,
            v_head_dim=256,
        )
        assert isinstance(mgr_role.v_up_proj_combine, functools.partial)
        assert mgr_role.v_up_proj_combine.func is dcp.cp_lse_ag_out_rs_v_up_proj

    # a2a keeps dcp_a2a_v_up_proj_lse_reduce untouched and omits AG/RS widths.
    mgr_a2a = dcp.MLADCPManager(
        vllm_config=_make_manager_vllm_config(dcp_comm_backend="a2a"),  # type: ignore[arg-type]
        device=torch.device("cpu"),
        num_heads=8,
        query_head_dim=576,
        output_head_dim=512,
        query_dtype=torch.bfloat16,
        output_dtype=torch.bfloat16,
        padded_num_heads=None,
        is_lse_base_on_e=True,
        use_pcp=False,
        dcp_q_replicate=True,
        v_head_dim=256,
    )
    assert isinstance(mgr_a2a.v_up_proj_combine, functools.partial)
    assert mgr_a2a.v_up_proj_combine.func is dcp.dcp_a2a_v_up_proj_lse_reduce
    assert mgr_a2a.dcp_all_gather_widths == ()
    assert mgr_a2a.dcp_reduce_scatter_widths == ()


def test_pcie_ipc_reduce_scatter_multi_width_2048_and_4096(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    group = SimpleNamespace(world_size=8, rank_in_group=0, device_group=object())
    monkeypatch.setattr(dcp, "get_dcp_group", lambda: group)
    monkeypatch.setattr(dcp, "get_direct_dcp_q_gather_workspace", lambda *a, **k: None)

    mgr = dcp.MLADCPManager(
        vllm_config=_make_manager_vllm_config(dcp_comm_backend="ag_rs"),  # type: ignore[arg-type]
        device=torch.device("cpu"),
        num_heads=8,
        query_head_dim=576,
        output_head_dim=512,
        query_dtype=torch.bfloat16,
        output_dtype=torch.bfloat16,
        padded_num_heads=None,
        is_lse_base_on_e=False,
        use_pcp=False,
        dcp_q_replicate=True,
        v_head_dim=256,
    )

    class _FakeLayer(torch.nn.Module):
        dcp_manager = mgr

    discovered_rs = pcie_ipc.dcp_reduce_scatter_widths([_FakeLayer()], torch.bfloat16)
    discovered_ag = pcie_ipc.all_gather_widths(
        [_FakeLayer()], torch.bfloat16, include_dcp=True
    )
    assert discovered_rs == {2048, 4096}
    # LSE width (64 * fp32 = 128 * bf16); query width 4608 omitted.
    assert discovered_ag == {128}

    rs_ws = Mock()
    rs_ws.supports.return_value = True
    rs_factory = Mock(return_value=rs_ws)
    monkeypatch.setattr(pcie_ipc, "_pcie_ipc_ag_rs_available", True)
    monkeypatch.setattr(
        pcie_ipc,
        "flashinfer_comm",
        SimpleNamespace(
            PcieIpcAllReduceWorkspace=Mock(return_value=Mock()),
            PcieIpcReduceScatterWorkspace=rs_factory,
            PcieIpcAllGatherWorkspace=Mock(return_value=Mock()),
        ),
    )
    monkeypatch.setattr(torch.accelerator, "synchronize", Mock())

    ar = pcie_ipc.FlashInferPcieIpcAllReduce.__new__(
        pcie_ipc.FlashInferPcieIpcAllReduce
    )
    ar.__dict__.update(
        disabled=False,
        group=object(),
        tune_group=object(),
        device=torch.device("cuda:0"),
        world_size=8,
        rank=0,
        workspace=None,
        ag_rs_requested=True,
        ag_workspace=None,
        rs_workspace=None,
        hidden_dim=0,
        widths=frozenset(),
        rs_widths=frozenset(),
        rs_max_rows={},
        dtype=None,
        max_bytes=None,
    )
    ar.setup(
        hidden_dim=6144,
        dtype=torch.bfloat16,
        capture_sizes=[8, 16, 64, 80, 128, 256, 512],
        tune_cache=tmp_path / "pcie_ipc_allreduce_tp8.json",
        rs_widths=discovered_rs,
    )
    assert ar.rs_max_rows == {2048: 128, 4096: 64, 6144: 42}
    assert rs_factory.call_args.kwargs["max_numel"] == 128 * 2048
    rs_ws.tune.assert_called_once()
    assert rs_ws.tune.call_args.args[0] == [2048, 4096, 6144]

    def _fake_cuda_2d(rows: int, cols: int) -> SimpleNamespace:
        return SimpleNamespace(
            is_cuda=True,
            is_contiguous=lambda: True,
            dim=lambda: 2,
            shape=(rows, cols),
            dtype=torch.bfloat16,
            device=torch.device("cuda:0"),
            numel=lambda: rows * cols,
            element_size=lambda: 2,
            data_ptr=lambda: 256,
        )

    assert ar.should_use_reduce_scatter(_fake_cuda_2d(8 * 80, 2048))
    assert ar.should_use_reduce_scatter(_fake_cuda_2d(8 * 128, 2048))
    assert not ar.should_use_reduce_scatter(_fake_cuda_2d(8 * 129, 2048))
    assert ar.should_use_reduce_scatter(_fake_cuda_2d(8 * 64, 4096))
    assert not ar.should_use_reduce_scatter(_fake_cuda_2d(8 * 80, 4096))


@pytest.mark.parametrize(
    ("cls", "cfg_qrep", "env_qrep", "dcp_size", "pcp_size", "expected_qrep"),
    [
        (DeepseekV32Attention, True, None, 8, 1, True),
        (DeepseekV32Attention, False, None, 8, 1, False),
        (DeepseekV32Attention, False, True, 8, 1, True),
        (DeepseekV32Attention, True, False, 8, 1, False),
        (DeepseekV32Attention, True, None, 1, 1, False),
        (DeepseekV32Attention, True, None, 8, 2, False),
        (DeepseekV32MLAAttention, True, None, 8, 1, False),
    ],
)
def test_deepseek_v32_attention_init_qrep_selection(
    monkeypatch: pytest.MonkeyPatch,
    cls: type[DeepseekV32Attention],
    cfg_qrep: bool,
    env_qrep: bool | None,
    dcp_size: int,
    pcp_size: int,
    expected_qrep: bool,
) -> None:
    from vllm.model_executor.layers import linear as linear_mod
    from vllm.model_executor.layers.attention import mla_attention as mla_mod
    from vllm.models.deepseek_v32.amd import rocm as rocm_mod

    vllm_config = SimpleNamespace(
        quant_config=None,
        cache_config=SimpleNamespace(cache_dtype="auto"),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=8,
            decode_context_parallel_size=dcp_size,
            prefill_context_parallel_size=pcp_size,
            dcp_q_replicate=cfg_qrep,
            use_sequence_parallel_moe=False,
        ),
        model_config=SimpleNamespace(max_model_len=1024),
    )
    hf_config = SimpleNamespace(
        hidden_size=64,
        qk_nope_head_dim=8,
        qk_rope_head_dim=4,
        v_head_dim=8,
        q_lora_rank=16,
        kv_lora_rank=16,
        num_attention_heads=16,
        max_position_embeddings=1024,
        rms_norm_eps=1e-6,
        rope_parameters={"rope_type": "default"},
        index_topk=4,
        index_n_heads=2,
        index_head_dim=8,
        num_hidden_layers=2,
    )

    monkeypatch.setattr(v32_attn_mod, "get_tensor_model_parallel_world_size", lambda: 8)
    monkeypatch.setattr(linear_mod, "get_tensor_model_parallel_world_size", lambda: 8)
    monkeypatch.setattr(linear_mod, "get_tensor_model_parallel_rank", lambda: 3)
    monkeypatch.setattr(linear_mod, "get_current_vllm_config", lambda: vllm_config)
    monkeypatch.setattr(v32_attn_mod, "compute_skip_topk_layers", lambda _cfg: {0})
    monkeypatch.setattr(v32_attn_mod, "get_rope", lambda *a, **k: torch.nn.Identity())
    monkeypatch.setattr(
        v32_attn_mod,
        "DeepSeekV2FusedQkvAProjLinear",
        lambda *a, **k: torch.nn.Identity(),
    )
    monkeypatch.setattr(v32_attn_mod, "RMSNorm", lambda *a, **k: torch.nn.Identity())
    monkeypatch.setattr(
        v32_attn_mod, "RowParallelLinear", lambda *a, **k: torch.nn.Identity()
    )
    monkeypatch.setattr(
        v32_attn_mod,
        "ColumnParallelLinear",
        type(
            "_StubColLinear",
            (ColumnParallelLinear,),
            {
                "__init__": lambda self, *a, **k: torch.nn.Module.__init__(self),
            },
        ),
    )

    class _StubDCPColLinear(DCPGroupColumnParallelLinear):
        def __init__(self, *args, **kwargs):
            torch.nn.Module.__init__(self)
            self.group_size = max(dcp_size, 1)
            self.qrep_active = self.group_size > 1
            self.rank_in_group = 3 % self.group_size

    monkeypatch.setattr(v32_attn_mod, "DCPGroupColumnParallelLinear", _StubDCPColLinear)
    monkeypatch.setattr(
        rocm_mod, "ROCMAiterMLASparseBackend", SimpleNamespace(get_name=lambda: "ROCM")
    )

    seen_super_kwargs: dict[str, Any] = {}

    def _fake_mla_init(self, **kwargs):
        torch.nn.Module.__init__(self)
        seen_super_kwargs.update(kwargs)
        self.dcp_q_replicate = kwargs.get("dcp_q_replicate", False)
        self.use_pcp = pcp_size > 1
        self.layer_name = kwargs["prefix"]
        self.kv_cache_dtype = "auto"
        self.impl = SimpleNamespace(supports_quant_query_input=False)
        self.hisparse_cache = None
        self.attn_backend = SimpleNamespace(
            uses_standard_mla_cache_layout=lambda _dt: True
        )

    monkeypatch.setattr(mla_mod.MLAAttention, "__init__", _fake_mla_init)

    if env_qrep is None:
        monkeypatch.delenv("VLLM_DCP_Q_REPLICATE", raising=False)
    else:
        monkeypatch.setenv("VLLM_DCP_Q_REPLICATE", "1" if env_qrep else "0")

    layer = cls(vllm_config, hf_config, prefix="model.layers.0.self_attn")
    assert seen_super_kwargs["dcp_q_replicate"] is expected_qrep
    assert layer.dcp_q_replicate is expected_qrep
    assert isinstance(layer.q_b_proj, _StubDCPColLinear) is expected_qrep


def test_deepseek_v32_attention_qrep_forward_and_v_up_proj_combine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dcp_world_size = 4
    rank_in_group = 1
    num_local_heads = 2
    q_heads = num_local_heads * dcp_world_size
    qk_nope_dim = 4
    qk_rope_dim = 2
    qk_head_dim = qk_nope_dim + qk_rope_dim
    kv_lora_rank = 8
    v_head_dim = 4
    q_lora_rank = 6
    num_tokens = 3

    attn = DeepseekV32Attention.__new__(DeepseekV32Attention)
    torch.nn.Module.__init__(attn)
    attn.layer_name = "layer0.self_attn.attn"
    attn.num_heads = num_local_heads
    attn.num_local_heads = num_local_heads
    attn.qk_nope_head_dim = qk_nope_dim
    attn.qk_rope_head_dim = qk_rope_dim
    attn.qk_head_dim = qk_head_dim
    attn.q_lora_rank = q_lora_rank
    attn.kv_lora_rank = kv_lora_rank
    attn.v_head_dim = v_head_dim
    attn.use_pcp = False
    attn.pcp_shard_decode_requests = False
    attn.dcp_q_replicate = True
    attn.sequence_parallel_moe = False
    attn.skip_topk = True
    attn.indexer = None
    attn.topk_indices_buffer = torch.full((16, 4), -1, dtype=torch.int32)
    attn.kv_cache_dtype = "fp8_ds_mla"
    attn._k_scale = torch.ones(1)
    attn._k_scale_float = 1.0
    attn._q_scale = torch.ones(1)
    attn._fp8_query = False
    attn._fp8_kv_needs_view = False
    attn._fuse_mla_cache_write = True
    attn._index_rope_interleave = False
    attn._dense_mha_metadata_layer_name = ""
    attn.kv_cache = torch.empty(0)
    attn.kv_b_proj = SimpleNamespace()  # type: ignore[assignment]
    attn.q_a_layernorm = SimpleNamespace(
        weight=torch.ones(q_lora_rank), variance_epsilon=1e-6
    )  # type: ignore[assignment]
    attn.kv_a_layernorm = SimpleNamespace(
        weight=torch.ones(kv_lora_rank), variance_epsilon=1e-6
    )  # type: ignore[assignment]
    attn.rotary_emb = Mock(
        side_effect=lambda _pos, x: (x + 10.0, None),
        cos_sin_cache=torch.ones(16, qk_rope_dim),
    )

    class _FakeQProj(torch.nn.Module):
        group_size = dcp_world_size
        qrep_active = True

        def __call__(self, q_c: torch.Tensor):
            return (
                torch.arange(
                    q_c.shape[0] * q_heads * qk_head_dim, dtype=q_c.dtype
                ).view(q_c.shape[0], q_heads * qk_head_dim)
                * 0.01,
                None,
            )

        def _local_view(self, out: torch.Tensor) -> torch.Tensor:
            n = out.shape[-2] // self.group_size
            start = rank_in_group * n
            return out[..., start : start + n, :].contiguous()

    attn.q_b_proj = _FakeQProj()  # type: ignore[assignment]
    attn.fused_qkv_a_proj = lambda h: (
        torch.ones(h.shape[0], q_lora_rank + kv_lora_rank + qk_rope_dim),
        None,
    )  # type: ignore[assignment]
    attn.o_proj = lambda x: (x, None)  # type: ignore[assignment]

    # Distinct sentinel weights to prove W_UK_T_dcp_qrep is used (not W_UK_T)
    # and W_UV_dcp via v_up_proj_combine skips the redundant W_UV BMM.
    attn.register_parameter(
        "W_UK_T",
        torch.nn.Parameter(
            torch.full((num_local_heads, qk_nope_dim, kv_lora_rank), 999.0),
            requires_grad=False,
        ),
    )
    attn.register_parameter(
        "W_UK_T_dcp_qrep",
        torch.nn.Parameter(
            torch.ones(q_heads, qk_nope_dim, kv_lora_rank),
            requires_grad=False,
        ),
    )
    attn.register_parameter(
        "W_UV",
        torch.nn.Parameter(
            torch.full((num_local_heads, kv_lora_rank, v_head_dim), -777.0),
            requires_grad=False,
        ),
    )
    attn.register_parameter(
        "W_UV_dcp",
        torch.nn.Parameter(
            torch.ones(q_heads, kv_lora_rank, v_head_dim),
            requires_grad=False,
        ),
    )

    recorded: dict[str, Any] = {
        "fused_q_shapes": [],
        "query_gather_calls": 0,
        "forward_mqa_inputs": [],
        "forward_mqa_dcp_gathered_calls": 0,
        "combine_calls": 0,
        "v_up_proj_combine_calls": [],
    }

    class _StubImpl:
        def __init__(self) -> None:
            self.dcp_world_size = dcp_world_size
            self.pcp_world_size = 1

        def prepare_for_batch(self, _meta):
            return None

        def record_logical_topk_ready(self):
            return None

        def forward_mqa(self, q, kv_cache, metadata, layer):
            # Must receive a single tensor (not tuple) with all q_heads.
            assert isinstance(q, torch.Tensor)
            recorded["forward_mqa_inputs"].append(tuple(q.shape))
            out = torch.full((q.shape[0], q.shape[1], kv_lora_rank), 2.0)
            lse = torch.zeros((q.shape[0], q.shape[1]))
            return out, lse

        def forward_mqa_dcp_gathered(self, *args, **kwargs):
            recorded["forward_mqa_dcp_gathered_calls"] += 1
            raise AssertionError(
                "dcp_gather must be disabled when dcp_q_replicate=True"
            )

    attn.impl = _StubImpl()  # type: ignore[assignment]

    def _query_gather(_q):
        recorded["query_gather_calls"] += 1
        raise AssertionError("query_gather must be skipped when dcp_q_replicate=True")

    def _combine(out, lse, *, seq_lens=None, query_start_loc=None):
        recorded["combine_calls"] += 1
        return out[:, :num_local_heads, :]

    def _v_up_proj_combine(out, lse, w_uv, dst, *, seq_lens=None, query_start_loc=None):
        recorded["v_up_proj_combine_calls"].append(
            (
                tuple(out.shape),
                tuple(lse.shape),
                w_uv is attn.W_UV_dcp,
                tuple(dst.shape),
            )
        )
        dst.fill_(42.0)

    attn.dcp_manager = SimpleNamespace(
        group=SimpleNamespace(rank_in_group=rank_in_group),
        query_gather=_query_gather,
        combine=_combine,
        v_up_proj_combine=_v_up_proj_combine,
    )  # type: ignore[assignment]

    gather_stub = DCPPrefillGather(
        workspace_starts=torch.tensor([0], dtype=torch.int32),
        local_blocks=torch.zeros(4, dtype=torch.int32),
        local_offsets=torch.arange(4, dtype=torch.int32),
        num_rows=4,
        shard_rows=4,
    )
    attn_metadata = SimpleNamespace(
        num_actual_tokens=num_tokens,
        num_decodes=num_tokens,
        num_decode_tokens=num_tokens,
        shardq=None,
        dcp_prefill_gather=gather_stub,
        prefill=None,
    )
    fwd_ctx = SimpleNamespace(
        slot_mapping={},
        attn_metadata={attn.layer_name: attn_metadata},
        cudagraph_runtime_mode=None,
    )
    monkeypatch.setattr(v32_attn_mod, "get_forward_context", lambda: fwd_ctx)
    monkeypatch.setattr(
        v32_attn_mod,
        "get_attention_context",
        lambda _name: (attn_metadata, attn, torch.empty(0), None),
    )
    monkeypatch.setattr(
        v32_attn_mod,
        "fused_norm_rope",
        lambda pos, q_c, *a, **k: q_c,
    )

    def _fake_fused_q(pos, q_pe, cos_sin, idx_q, idx_cs, ql_nope, *a, **k):
        recorded["fused_q_shapes"].append((tuple(q_pe.shape), tuple(ql_nope.shape)))
        return None, None, q_pe + 1.0

    monkeypatch.setattr(v32_attn_mod, "fused_q", _fake_fused_q)

    @contextmanager
    def _noop_slot(*_a, **_k):
        yield

    monkeypatch.setattr(v32_attn_mod, "dbo_handoff_slot", _noop_slot)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    out = attn.forward(
        torch.arange(num_tokens, dtype=torch.int64),
        torch.ones((num_tokens, 16)),
    )
    assert recorded["fused_q_shapes"] == [
        ((num_tokens, q_heads, qk_rope_dim), (num_tokens, q_heads, kv_lora_rank))
    ]
    assert recorded["query_gather_calls"] == 0
    assert recorded["forward_mqa_dcp_gathered_calls"] == 0
    assert recorded["forward_mqa_inputs"] == [
        (num_tokens, q_heads, kv_lora_rank + qk_rope_dim)
    ]
    assert recorded["combine_calls"] == 0
    assert recorded["v_up_proj_combine_calls"] == [
        (
            (num_tokens, q_heads, kv_lora_rank),
            (num_tokens, q_heads),
            True,
            (num_tokens, num_local_heads * v_head_dim),
        )
    ]
    # Output came from v_up_proj_combine (42.0), NOT from W_UV (-777.0).
    assert torch.all(out == 42.0)

    # With LoRA attached to kv_b_proj, falls back to combine + W_UV BMM.
    attn.kv_b_proj = SimpleNamespace(apply_mla_absorbed_kv_b_lora=lambda *a, **k: None)  # type: ignore[assignment]
    out_lora = attn.forward(
        torch.arange(num_tokens, dtype=torch.int64),
        torch.ones((num_tokens, 16)),
    )
    assert recorded["combine_calls"] == 1
    assert torch.all(out_lora == 2.0 * kv_lora_rank * (-777.0))


@pytest.mark.parametrize("fp8_mqa_q", [False, True])
def test_deepseek_v32_attention_qrep_mha_prefill_uses_local_view(
    monkeypatch: pytest.MonkeyPatch,
    fp8_mqa_q: bool,
) -> None:
    dcp_world_size = 4
    rank_in_group = 2
    num_local_heads = 2
    q_heads = num_local_heads * dcp_world_size
    qk_nope_dim = 4
    qk_rope_dim = 2
    num_tokens = 3

    attn = DeepseekV32Attention.__new__(DeepseekV32Attention)
    torch.nn.Module.__init__(attn)
    attn.layer_name = "layer0.self_attn.attn"
    attn.num_local_heads = num_local_heads
    attn.qk_nope_head_dim = qk_nope_dim
    attn.qk_rope_head_dim = qk_rope_dim
    attn.use_pcp = False
    attn.dcp_q_replicate = True
    attn.indexer = None
    attn.skip_topk = True
    attn.impl = SimpleNamespace(
        dcp_world_size=dcp_world_size,
        record_logical_topk_ready=lambda: None,
        prepare_for_batch=lambda _m: None,
    )  # type: ignore[assignment]
    attn.rotary_emb = lambda _pos, x: (x + 100.0, None)  # type: ignore[assignment]

    class _LocalViewProj:
        group_size = dcp_world_size

        def _local_view(self, t: torch.Tensor) -> torch.Tensor:
            n = t.shape[-2] // self.group_size
            start = rank_in_group * n
            return t[..., start : start + n, :].contiguous()

    attn.q_b_proj = _LocalViewProj()  # type: ignore[assignment]

    captured_mha_q: list[torch.Tensor] = []
    attn.forward_impl = (  # type: ignore[assignment]
        lambda mha_q, *a, **k: captured_mha_q.append(mha_q)
    )
    monkeypatch.setattr(attn, "_use_sparse_mha", lambda _m: True)
    attn_metadata = SimpleNamespace(num_actual_tokens=num_tokens)
    monkeypatch.setattr(
        v32_attn_mod,
        "get_attention_context",
        lambda _name: (attn_metadata, attn, torch.empty(0), None),
    )

    q_nope = torch.arange(
        num_tokens * q_heads * qk_nope_dim, dtype=torch.bfloat16
    ).view(num_tokens, q_heads, qk_nope_dim)
    q_pe = (
        torch.arange(num_tokens * q_heads * qk_rope_dim, dtype=torch.bfloat16).view(
            num_tokens, q_heads, qk_rope_dim
        )
        + 1000
    )
    mqa_q = (
        torch.zeros(num_tokens, q_heads, 10, dtype=torch.float8_e4m3fn)
        if fp8_mqa_q
        else q_pe + 5.0
    )
    attn._sparse_indexer_and_attn(
        torch.arange(num_tokens, dtype=torch.int64),
        torch.empty(num_tokens, 4),
        q_nope,
        q_pe,
        None,
        None,
        None,
        torch.empty(num_tokens, 8),
        torch.empty(num_tokens, qk_rope_dim),
        torch.empty(num_tokens, q_heads, 8),
        mqa_q,
        torch.empty(num_tokens, num_local_heads * 4),
    )

    assert len(captured_mha_q) == 1
    actual_mha_q = captured_mha_q[0]
    assert actual_mha_q.shape == (
        num_tokens,
        num_local_heads,
        qk_nope_dim + qk_rope_dim,
    )
    local_slice = slice(
        rank_in_group * num_local_heads, (rank_in_group + 1) * num_local_heads
    )
    expected_nope = q_nope[:, local_slice, :]
    expected_pe = (
        (q_pe[:, local_slice, :] + 100.0)
        if fp8_mqa_q
        else (q_pe[:, local_slice, :] + 5.0)
    )
    torch.testing.assert_close(
        actual_mha_q, torch.cat((expected_nope, expected_pe), dim=-1)
    )
