# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for Wave 28 SM120 4P Prefill zero-sync & overlap fixes:
1. `VLLM_HUMMING_COMPACT_ROW_CAP_DEVICE_GUARD` (zero-sync 1-thread GPU device
   assert in `BatchedHummingGroupedExperts.resolve_compact_exec_rows`)
2. `VLLM_KIMI_K3_RING_HOP_MIN_SHARD_ROWS` (opt-in tail-step ring-hop threshold
   and 128-row MXFP8 swizzle alignment guard in `ring_hop_overlap.py`)
3. `VLLM_DCP_ASYNC_LSE_AG` (opt-in eager side-stream `mla_bmm` || main-stream
   DCP LSE `all_gather` overlap in `cp_lse_ag_out_rs_v_up_proj`, guarded by
   `in_cudagraph_capture_or_warmup()` per #67 Rule #3)
"""

from __future__ import annotations

import ast
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import pytest
import torch

import vllm.envs as envs
from vllm.config import CUDAGraphMode
from vllm.envs_compile_factors import COMPILE_FACTORS, NOT_COMPILE_FACTORS
from vllm.forward_context import cudagraph_capture_warmup
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import FUSED_MOE_UNQUANTIZED_CONFIG
from vllm.model_executor.layers.fused_moe.experts import fused_humming_moe
from vllm.models.kimi_k3.nvidia import ring_hop_overlap as rho
from vllm.v1.attention.ops import dcp

_VLLM_ROOT = Path(__file__).resolve().parents[3]


def _make_batched_humming_stub() -> fused_humming_moe.BatchedHummingGroupedExperts:
    inst = object.__new__(fused_humming_moe.BatchedHummingGroupedExperts)
    inst.num_experts = 28
    inst.global_num_experts = 896
    inst.max_num_tokens = 1024
    inst.num_dispatchers = 32
    inst._ep_size = 32
    inst._gate_up_dim = 6144
    inst._intermediate_dim = 3072
    inst._hidden_dim = 3584
    inst._indexed_input = False
    inst._gate_up_input_width = 3584
    inst._down_input_width = 3072
    inst._a_torch_dtype = torch.float8_e4m3fn
    inst._c_torch_dtype = torch.bfloat16
    inst._down_a_torch_dtype = torch.float8_e4m3fn
    inst._w13_group_scale = (28, torch.int32)
    inst._w2_group_scale = (24, torch.int32)
    inst._w13_fused_silu_mxfp8 = True
    inst._w13_fused_can_bypass = False
    inst._w13_fused_auto_gate = False
    inst._w13_fused_activation = MoEActivation.SILU
    inst._w13_fused_compute_config_str = '{"gemm_type":"grouped_contiguous"}'
    inst.compute_config_str = '{"gemm_type":"grouped_contiguous"}'
    inst.w13_fused_tuning_config = []
    inst.w13_unfused_tuning_config = []
    inst.w2_tuning_config = []
    inst.w13_fused_tuning_config_str = "[]"
    inst.w13_unfused_tuning_config_str = "[]"
    inst.w2_tuning_config_str = "[]"
    inst._sliced_tuning_config_strs = {}
    inst.skip_w13_input_quant_workspace = True
    inst._compact_grouped_contiguous = False
    inst._compact_max_rows = None
    inst._compact_full_max_rows = None
    inst._active_compact_exec_rows = None
    inst._active_chunk_global_num_tokens = None
    inst.moe_config = SimpleNamespace(in_dtype=torch.bfloat16, experts_per_token=16)
    inst.quant_config = FUSED_MOE_UNQUANTIZED_CONFIG
    inst.humming_configs = {
        "w13": SimpleNamespace(num_experts=28, shape_k=3584, pad_shape_k=0),
        "w2": SimpleNamespace(num_experts=28, shape_k=3072, pad_shape_k=0),
    }
    return inst


def test_wave28_env_defaults_and_compile_factors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in (
        "VLLM_HUMMING_COMPACT_ROW_CAP_DEVICE_GUARD",
        "VLLM_KIMI_K3_RING_HOP_MIN_SHARD_ROWS",
        "VLLM_DCP_ASYNC_LSE_AG",
    ):
        monkeypatch.delenv(name, raising=False)
        assert name in envs.environment_variables
        assert name in NOT_COMPILE_FACTORS
        assert name not in COMPILE_FACTORS

    assert envs.VLLM_HUMMING_COMPACT_ROW_CAP_DEVICE_GUARD is False
    assert envs.VLLM_KIMI_K3_RING_HOP_MIN_SHARD_ROWS == 1024
    assert envs.VLLM_DCP_ASYNC_LSE_AG is False

    monkeypatch.setenv("VLLM_HUMMING_COMPACT_ROW_CAP_DEVICE_GUARD", "1")
    monkeypatch.setenv("VLLM_KIMI_K3_RING_HOP_MIN_SHARD_ROWS", "256")
    monkeypatch.setenv("VLLM_DCP_ASYNC_LSE_AG", "1")
    assert envs.VLLM_HUMMING_COMPACT_ROW_CAP_DEVICE_GUARD is True
    assert envs.VLLM_KIMI_K3_RING_HOP_MIN_SHARD_ROWS == 256
    assert envs.VLLM_DCP_ASYNC_LSE_AG is True

    # Empty string falls back to default 1024 cleanly.
    monkeypatch.setenv("VLLM_KIMI_K3_RING_HOP_MIN_SHARD_ROWS", "")
    assert envs.VLLM_KIMI_K3_RING_HOP_MIN_SHARD_ROWS == 1024


# ---------------------------------------------------------------------------
# Change 1: VLLM_HUMMING_COMPACT_ROW_CAP_DEVICE_GUARD
# ---------------------------------------------------------------------------


def test_compact_row_cap_device_guard_zero_sync_and_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_HUMMING_COMPACT_ROW_CAP", "131072")
    inst = _make_batched_humming_stub()
    with mock.patch.object(inst, "init_humming_moe"):
        inst.enable_compact_grouped_contiguous(524_288)
    assert inst.compact_row_cap_is_active() is True

    class _FakeCudaNoItemTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:  # type: ignore[override]
            return True

        def item(self):
            raise AssertionError("Unexpected host .item() sync with device guard!")

    cuda_poison_offsets = torch.tensor([0, 16_384], dtype=torch.int32).as_subclass(
        _FakeCudaNoItemTensor
    )
    topk_ids = torch.zeros((1024, 16), dtype=torch.int32)

    guard_calls: list[tuple[torch.Tensor, int]] = []

    def _spy_guard(offsets: torch.Tensor, cap: int) -> None:
        guard_calls.append((offsets, cap))

    monkeypatch.setattr(
        fused_humming_moe, "_launch_compact_row_cap_device_guard", _spy_guard
    )
    monkeypatch.setattr(fused_humming_moe, "HAS_TRITON", True)

    # 1. Default OFF (=0): preserves exact host .item() + dynamic fallback.
    monkeypatch.setenv("VLLM_HUMMING_COMPACT_ROW_CAP_DEVICE_GUARD", "0")
    with inst._chunk_global_tokens_override(32768):
        with pytest.raises(AssertionError, match="Unexpected host .item\\(\\) sync"):
            inst.resolve_compact_exec_rows(
                expert_offsets=cuda_poison_offsets,
                topk_ids=topk_ids,
                full_input_rows=524_288,
            )
        ovf_cpu = torch.tensor([0, 131_073], dtype=torch.int32)
        assert (
            inst.resolve_compact_exec_rows(
                expert_offsets=ovf_cpu,
                topk_ids=topk_ids,
                full_input_rows=524_288,
            )
            == 135_168
        )
    assert guard_calls == []

    # 2. Opt-in ON (=1) on CUDA tensor when G * top_k > cap: ZERO .item() sync,
    #    launches 1-thread GPU device guard once, returns cap directly.
    monkeypatch.setenv("VLLM_HUMMING_COMPACT_ROW_CAP_DEVICE_GUARD", "1")
    with inst._chunk_global_tokens_override(32768):
        rows = inst.resolve_compact_exec_rows(
            expert_offsets=cuda_poison_offsets,
            topk_ids=topk_ids,
            full_input_rows=524_288,
        )
    assert rows == 131_072
    assert len(guard_calls) == 1
    assert guard_calls[0][0] is cuda_poison_offsets
    assert guard_calls[0][1] == 131_072
    guard_calls.clear()

    # 3. CPU upper bound <= cap fast-path: neither .item() nor device guard!
    with inst._chunk_global_tokens_override(8192):
        rows = inst.resolve_compact_exec_rows(
            expert_offsets=cuda_poison_offsets,
            topk_ids=topk_ids,
            full_input_rows=524_288,
        )
    assert rows == 131_072
    assert guard_calls == []

    # 4. #67 Rule #3: FULL_DECODE_ONLY CUDA Graph eager warmup skips both .item()
    #    and device guard launch.
    with (
        inst._chunk_global_tokens_override(32768),
        cudagraph_capture_warmup(CUDAGraphMode.FULL_DECODE_ONLY),
    ):
        rows = inst.resolve_compact_exec_rows(
            expert_offsets=cuda_poison_offsets,
            topk_ids=topk_ids,
            full_input_rows=524_288,
        )
    assert rows == 131_072
    assert guard_calls == []

    # 5. CPU expert_offsets tensor cleanly keeps host .item() check.
    cpu_ovf = torch.tensor([0, 131_073], dtype=torch.int32)
    with inst._chunk_global_tokens_override(32768):
        rows = inst.resolve_compact_exec_rows(
            expert_offsets=cpu_ovf,
            topk_ids=topk_ids,
            full_input_rows=524_288,
        )
    assert rows == 135_168
    assert guard_calls == []


def test_compact_row_cap_guard_kernel_compiles_with_debug_true() -> None:
    """AST contract: `_compact_row_cap_guard_kernel` MUST set `debug=True` on
    `@triton.jit` so `tl.device_assert` is never silently compiled away when
    `TRITON_DEBUG` is unset."""
    src = (
        _VLLM_ROOT
        / "vllm/model_executor/layers/fused_moe/experts/fused_humming_moe.py"
    ).read_text()
    tree = ast.parse(src)
    fn = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_compact_row_cap_guard_kernel"
    )
    jit_decs = [
        d
        for d in fn.decorator_list
        if isinstance(d, ast.Call) and ast.unparse(d.func).endswith("triton.jit")
    ]
    assert len(jit_decs) == 1
    kw = {k.arg: k.value for k in jit_decs[0].keywords}
    assert "debug" in kw
    assert isinstance(kw["debug"], ast.Constant) and kw["debug"].value is True
    assert any(
        isinstance(n, ast.Call) and ast.unparse(n.func) == "tl.device_assert"
        for n in ast.walk(fn)
    )


# ---------------------------------------------------------------------------
# Change 2: VLLM_KIMI_K3_RING_HOP_MIN_SHARD_ROWS
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_val", ["-128", "0", "64", "127", "192", "255", "300"])
def test_ring_hop_min_shard_rows_rejects_invalid_values(
    monkeypatch: pytest.MonkeyPatch, bad_val: str
) -> None:
    monkeypatch.setenv("VLLM_KIMI_K3_RING_HOP_MIN_SHARD_ROWS", bad_val)
    with pytest.raises(ValueError, match="VLLM_KIMI_K3_RING_HOP_MIN_SHARD_ROWS"):
        rho._min_streamed_shard_rows()


@pytest.mark.parametrize("good_val", [128, 256, 512, 1024, 2048])
def test_ring_hop_min_shard_rows_accepts_valid_multiples_of_128(
    monkeypatch: pytest.MonkeyPatch, good_val: int
) -> None:
    monkeypatch.setenv("VLLM_KIMI_K3_RING_HOP_MIN_SHARD_ROWS", str(good_val))
    assert rho._min_streamed_shard_rows() == good_val


def test_ring_hop_min_shard_rows_gates_tail_steps_and_mxfp8_alignment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.models.kimi_k3.nvidia.kda import KimiK3DeltaAttention

    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:  # type: ignore[override]
            return True

    seen_min_rows: list[tuple[str, bool, int]] = []

    class _FakeRing:
        world_size = 8
        disabled = False
        sharded_min_bytes = 1024
        curves: dict[str, Any] = {}
        runtime = SimpleNamespace(bidir_ring_enabled=False)

        def can_stream_ring_hop_ag(
            self,
            inp: torch.Tensor,
            *,
            mxfp8_direct: bool = False,
            mxfp8_bf16_dual: bool = False,
            min_shard_rows: int = 1024,
        ) -> bool:
            seen_min_rows.append(("ag", mxfp8_direct, min_shard_rows))
            return int(inp.shape[0]) >= min_shard_rows

        def can_stream_ring_hop_rs(
            self,
            shard_rows: int,
            cols: int,
            *,
            dtype: torch.dtype = torch.bfloat16,
            device: torch.device | None = None,
            min_shard_rows: int = 1024,
        ) -> bool:
            seen_min_rows.append(("rs", False, min_shard_rows))
            return shard_rows >= min_shard_rows

    fake_ring = _FakeRing()
    monkeypatch.setattr(rho, "_get_tp_comm_and_ring", lambda: (None, fake_ring))
    monkeypatch.setattr(rho, "_ensure_dma_aligned", lambda x: x)
    monkeypatch.setenv("VLLM_KIMI_K3_RING_HOP_OVERLAP", "1")
    monkeypatch.setenv("VLLM_PREFILL_QUANT_FUSION", "1")

    fake_kda = object.__new__(KimiK3DeltaAttention)
    fake_kda.hidden_size = 3584
    fake_kda.gemm_rs_ar = None
    fake_kda._can_fuse_in_proj_mxfp8 = True
    fake_kda.o_proj = SimpleNamespace(reduce_results=False)
    fake_layer = SimpleNamespace(use_sequence_parallel=True, self_attn=fake_kda)

    sentinel = torch.zeros((256, 3584), dtype=torch.bfloat16)
    kda_runs: list[tuple[int, bool]] = []

    def _fake_alloc_tail(
        attn,
        hidden_states,
        ring,
        shard_rows,
        gathered_rows,
        num_tokens,
        *,
        use_mxfp8_direct,
        can_stream_rs,
        allow_ws,
    ):
        kda_runs.append((shard_rows, use_mxfp8_direct))
        return sentinel, sentinel, None, 0, 3

    monkeypatch.setattr(rho, "_alloc_kda_ring_hop_tail", _fake_alloc_tail)
    monkeypatch.setattr(
        rho, "_stream_kda_ag_proj", lambda *a, **kw: (sentinel, sentinel)
    )
    monkeypatch.setattr(rho, "_finish_kda_ring_hop_after_ag", lambda *a, **kw: sentinel)

    x_256 = torch.zeros((256, 3584), dtype=torch.bfloat16).as_subclass(_FakeCudaTensor)
    pos_2048 = torch.zeros((2048,), dtype=torch.int64)

    # 1. Default 1024: T=2048 (shard_rows=256) returns None (no ring-hop).
    monkeypatch.delenv("VLLM_KIMI_K3_RING_HOP_MIN_SHARD_ROWS", raising=False)
    assert rho.try_run_ring_hop_attention(fake_layer, x_256, pos_2048) is None
    assert seen_min_rows == []
    assert kda_runs == []

    # 2. Opt-in 256: T=2048 (shard_rows=256, 128-aligned) runs ring-hop WITH
    #    mxfp8_direct=True and passes min_shard_rows=256 to ring predicates.
    monkeypatch.setenv("VLLM_KIMI_K3_RING_HOP_MIN_SHARD_ROWS", "256")
    out = rho.try_run_ring_hop_attention(fake_layer, x_256, pos_2048)
    assert out is sentinel
    assert kda_runs == [(256, True)]
    assert ("ag", True, 256) in seen_min_rows
    assert ("rs", False, 256) in seen_min_rows

    # 3. Non-128-multiple tail step (shard_rows=300, T=2400): stays on ring-hop
    #    but disables mxfp8_direct to avoid truncating (300 // 128) scale tiles.
    seen_min_rows.clear()
    kda_runs.clear()
    x_300 = torch.zeros((300, 3584), dtype=torch.bfloat16).as_subclass(_FakeCudaTensor)
    pos_2400 = torch.zeros((2400,), dtype=torch.int64)
    out_300 = rho.try_run_ring_hop_attention(fake_layer, x_300, pos_2400)
    assert out_300 is sentinel
    assert kda_runs == [(300, False)]
    assert ("ag", False, 256) in seen_min_rows

    # 4. #67 Rule #3: FULL_DECODE_ONLY CUDA Graph eager warmup still bypasses.
    kda_runs.clear()
    with cudagraph_capture_warmup(CUDAGraphMode.FULL_DECODE_ONLY):
        assert rho.try_run_ring_hop_attention(fake_layer, x_256, pos_2048) is None
    assert kda_runs == []


# ---------------------------------------------------------------------------
# Change 3: VLLM_DCP_ASYNC_LSE_AG
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("is_base_e", [True, False])
def test_dcp_async_lse_ag_stream_order_exactness_and_cg_warmup_guard(
    monkeypatch: pytest.MonkeyPatch,
    is_base_e: bool,
) -> None:
    world = 4
    h_local = 3
    h_total = world * h_local
    num_tokens = 32  # triggers v_first strategy (V=128 < L=512)
    dim_l, dim_v = 512, 128

    torch.manual_seed(42)
    partials = torch.randn(world, num_tokens, h_total, dim_l, dtype=torch.float32) * 0.5
    lses_all = torch.randn(world, num_tokens, h_total, dtype=torch.float32) * 2.0
    w_uv = torch.randn(h_total, dim_l, dim_v, dtype=torch.float32) * 0.05

    seq_lens_per_rank = [
        torch.tensor([16, 0], dtype=torch.int32)
        if r == 0
        else torch.tensor([0, 0], dtype=torch.int32)
        if r == 1
        else torch.tensor([24, 0], dtype=torch.int32)
        for r in range(world)
    ]
    qsl = torch.tensor([0, num_tokens - 1, num_tokens], dtype=torch.int32)
    partials[1, : num_tokens - 1] = float("nan")
    partials[:, num_tokens - 1 :] = float("inf")

    # CPU stand-in for Triton `correct_attn_out`.
    events_log: list[str] = []
    cur_stream_name = ["main"]

    def _cpu_correct_attn_out(out, lses, cp_rank, ctx, is_lse_base_on_e=True):
        events_log.append(f"correct_attn_out@{cur_stream_name[0]}")
        lse_clean = torch.where(
            torch.isnan(lses) | torch.isinf(lses),
            torch.tensor(float("-inf"), dtype=lses.dtype),
            lses,
        )
        lse_max = lse_clean.max(dim=0).values
        lse_max = torch.where(
            lse_max == float("-inf"), torch.zeros_like(lse_max), lse_max
        )
        shifted = lse_clean - lse_max.unsqueeze(0)
        if is_lse_base_on_e:
            global_lse = torch.log(torch.exp(shifted).sum(dim=0)) + lse_max
        else:
            global_lse = torch.log2(torch.pow(2.0, shifted).sum(dim=0)) + lse_max
        diff = lse_clean[cp_rank] - global_lse
        diff = torch.where(
            torch.isnan(diff) | (diff == float("inf")),
            torch.tensor(float("-inf"), dtype=diff.dtype),
            diff,
        )
        factor = torch.exp(diff) if is_lse_base_on_e else torch.pow(2.0, diff)
        scaled = out * factor.unsqueeze(-1)
        scaled = torch.where(
            factor.unsqueeze(-1) == 0.0, torch.zeros_like(scaled), scaled
        )
        out.copy_(scaled)
        return out, global_lse

    monkeypatch.setattr(dcp, "correct_attn_out", _cpu_correct_attn_out)

    orig_mask = dcp.mask_dcp_empty_shards_

    def _spy_mask(lse, sl, q):
        events_log.append(f"mask_lse@{cur_stream_name[0]}")
        return orig_mask(lse, sl, q)

    monkeypatch.setattr(dcp, "mask_dcp_empty_shards_", _spy_mask)
    monkeypatch.setattr(
        dcp,
        "_transpose_dim0_dim1_into",
        lambda src, dst: dst.copy_(src.transpose(0, 1)),
    )

    class _FakeStream:
        def __init__(self, name: str):
            self.name = name

        def wait_event(self, ev: Any) -> None:
            events_log.append(f"{self.name}.wait_event({ev.name})")

    class _FakeEvent:
        def __init__(self, name: str):
            self.name = name

        def record(self, stream: _FakeStream) -> None:
            events_log.append(f"{self.name}.record({stream.name})")

    main_stream = _FakeStream("main")
    bmm_stream = _FakeStream("bmm")
    ev_fork = _FakeEvent("ev_fork")
    ev_join = _FakeEvent("ev_join")

    @contextmanager
    def _fake_cuda_stream(s: _FakeStream):
        prev = cur_stream_name[0]
        cur_stream_name[0] = s.name
        try:
            yield
        finally:
            cur_stream_name[0] = prev

    record_stream_calls: list[tuple[str, str]] = []

    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:  # type: ignore[override]
            return True

        def record_stream(self, stream: Any) -> None:  # type: ignore[override]
            record_stream_calls.append((str(tuple(self.shape)), stream.name))

    def _as_fake_cuda(t: torch.Tensor) -> torch.Tensor:
        return t.as_subclass(_FakeCudaTensor)

    bmm_mod = dcp._get_b12x_mla_bmm()
    orig_mla_bmm = bmm_mod.mla_bmm

    def _spy_mla_bmm(lhs, weight, *, out=None):
        events_log.append(f"mla_bmm@{cur_stream_name[0]}")
        # Use plain torch.bmm on CPU tensor views.
        res = torch.bmm(lhs.as_subclass(torch.Tensor), weight.as_subclass(torch.Tensor))
        if out is not None:
            out.as_subclass(torch.Tensor).copy_(res)
            return out
        return res

    monkeypatch.setattr(bmm_mod, "mla_bmm", _spy_mla_bmm)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev=None: main_stream)
    monkeypatch.setattr(torch.cuda, "stream", _fake_cuda_stream)
    overlap_getter_calls = 0

    def _spy_get_overlap_stream(dev):
        nonlocal overlap_getter_calls
        overlap_getter_calls += 1
        return bmm_stream, ev_fork, ev_join

    monkeypatch.setattr(dcp, "_get_dcp_lse_overlap_stream", _spy_get_overlap_stream)

    masked_lses = []
    for r in range(world):
        lse_r = lses_all[r].clone()
        orig_mask(lse_r, seq_lens_per_rank[r], qsl)
        masked_lses.append(lse_r)
    gathered_lses = torch.cat(masked_lses, dim=0)

    ref_latent = dcp._lse_weighted_combine(
        partials, torch.stack(masked_lses, dim=0), is_lse_base_on_e=is_base_e
    )
    assert isinstance(ref_latent, torch.Tensor)
    ref_full = torch.bmm(ref_latent.transpose(0, 1), w_uv).transpose(0, 1)

    rs_inputs: list[torch.Tensor] = []

    class _SimGroup:
        def __init__(self, r: int, summed: torch.Tensor | None = None):
            self.world_size = world
            self.rank_in_group = r
            self._summed = summed

        def all_gather(self, x: torch.Tensor, dim: int = 0) -> torch.Tensor:
            events_log.append(f"all_gather@{cur_stream_name[0]}")
            assert dim == 0
            return _as_fake_cuda(gathered_lses.clone())

        def reduce_scatter(self, x: torch.Tensor, dim: int = 0) -> torch.Tensor:
            events_log.append(f"reduce_scatter@{cur_stream_name[0]}")
            assert dim == 0
            plain = x.as_subclass(torch.Tensor)
            if self._summed is None:
                rs_inputs.append(plain.clone())
                src = plain
            else:
                src = self._summed
            chunk = src.shape[0] // self.world_size
            return _as_fake_cuda(
                src[self.rank_in_group * chunk : (self.rank_in_group + 1) * chunk].clone()
            )

    w_uv_cuda = _as_fake_cuda(w_uv.clone())

    # 1. Default OFF (=0): sequential on main stream, never calls overlap stream.
    monkeypatch.setenv("VLLM_DCP_ASYNC_LSE_AG", "0")
    events_log.clear()
    overlap_getter_calls = 0
    out_off = _as_fake_cuda(torch.empty((num_tokens, h_local * dim_v)))
    dcp.cp_lse_ag_out_rs_v_up_proj(
        _as_fake_cuda(partials[0].clone()),
        _as_fake_cuda(lses_all[0].clone()),
        w_uv_cuda,
        out_off,
        cp_group=_SimGroup(0),  # type: ignore[arg-type]
        is_lse_base_on_e=is_base_e,
        seq_lens=seq_lens_per_rank[0],
        query_start_loc=qsl,
    )
    assert overlap_getter_calls == 0
    assert events_log == [
        "mla_bmm@main",
        "mask_lse@main",
        "all_gather@main",
        "correct_attn_out@main",
        "reduce_scatter@main",
    ]
    rs_inputs.clear()

    # 2. Opt-in ON (=1): verifies exact fork -> AG(main) -> BMM(bmm) -> join order
    #    and exact multi-rank numerical parity with NaN/Inf empty-shard safety.
    monkeypatch.setenv("VLLM_DCP_ASYNC_LSE_AG", "1")
    for r in range(world):
        events_log.clear()
        record_stream_calls.clear()
        out_dummy = _as_fake_cuda(torch.empty((num_tokens, h_local * dim_v)))
        dcp.cp_lse_ag_out_rs_v_up_proj(
            _as_fake_cuda(partials[r].clone()),
            _as_fake_cuda(lses_all[r].clone()),
            w_uv_cuda,
            out_dummy,
            cp_group=_SimGroup(r),  # type: ignore[arg-type]
            is_lse_base_on_e=is_base_e,
            seq_lens=seq_lens_per_rank[r],
            query_start_loc=qsl,
        )
        assert events_log == [
            "mask_lse@main",
            "ev_fork.record(main)",
            "all_gather@main",
            "bmm.wait_event(ev_fork)",
            "mla_bmm@bmm",
            "ev_join.record(bmm)",
            "main.wait_event(ev_join)",
            "correct_attn_out@main",
            "reduce_scatter@main",
        ]
        # cp_attn_out, w_uv, v_hm all recorded on bmm_stream.
        assert len(record_stream_calls) == 3
        assert all(s == "bmm" for _, s in record_stream_calls)

    summed = torch.stack(rs_inputs, dim=0).sum(dim=0)
    for r in range(world):
        out_r = _as_fake_cuda(torch.full((num_tokens, h_local * dim_v), -99.0))
        dcp.cp_lse_ag_out_rs_v_up_proj(
            _as_fake_cuda(partials[r].clone()),
            _as_fake_cuda(lses_all[r].clone()),
            w_uv_cuda,
            out_r,
            cp_group=_SimGroup(r, summed=summed),  # type: ignore[arg-type]
            is_lse_base_on_e=is_base_e,
            seq_lens=seq_lens_per_rank[r],
            query_start_loc=qsl,
        )
        plain_out = out_r.as_subclass(torch.Tensor)
        assert not torch.isnan(plain_out).any()
        assert not torch.isinf(plain_out).any()
        assert torch.equal(plain_out[-1], torch.zeros_like(plain_out[-1]))
        expected_r = ref_full[:, r * h_local : (r + 1) * h_local, :].reshape(
            num_tokens, h_local * dim_v
        )
        torch.testing.assert_close(plain_out, expected_r, atol=1e-4, rtol=1e-4)

    # 3. #67 Rule #3: inside FULL_DECODE_ONLY CUDA Graph eager warmup, MUST NOT
    #    touch side stream even with VLLM_DCP_ASYNC_LSE_AG=1.
    events_log.clear()
    overlap_getter_calls = 0
    with cudagraph_capture_warmup(CUDAGraphMode.FULL_DECODE_ONLY):
        out_cg = _as_fake_cuda(torch.empty((num_tokens, h_local * dim_v)))
        dcp.cp_lse_ag_out_rs_v_up_proj(
            _as_fake_cuda(partials[0].clone()),
            _as_fake_cuda(lses_all[0].clone()),
            w_uv_cuda,
            out_cg,
            cp_group=_SimGroup(0, summed=summed),  # type: ignore[arg-type]
            is_lse_base_on_e=is_base_e,
            seq_lens=seq_lens_per_rank[0],
            query_start_loc=qsl,
        )
    assert overlap_getter_calls == 0
    assert events_log == [
        "mla_bmm@main",
        "mask_lse@main",
        "all_gather@main",
        "correct_attn_out@main",
        "reduce_scatter@main",
    ]

    # 4. DBO enabled -> stays on single-stream path.
    events_log.clear()
    overlap_getter_calls = 0
    monkeypatch.setattr(dcp, "dbo_enabled", lambda: True)
    out_dbo = _as_fake_cuda(torch.empty((num_tokens, h_local * dim_v)))
    dcp.cp_lse_ag_out_rs_v_up_proj(
        _as_fake_cuda(partials[0].clone()),
        _as_fake_cuda(lses_all[0].clone()),
        w_uv_cuda,
        out_dbo,
        cp_group=_SimGroup(0, summed=summed),  # type: ignore[arg-type]
        is_lse_base_on_e=is_base_e,
        seq_lens=seq_lens_per_rank[0],
        query_start_loc=qsl,
    )
    assert overlap_getter_calls == 0
    assert events_log[0] == "mla_bmm@main"

    # Keep orig_mla_bmm referenced cleanly (unused warning guard).
    assert callable(orig_mla_bmm)


def test_rule3_source_contract_no_bare_stream_capturing() -> None:
    """#67 Rule #3: SM120 Prefill eager-only guards in our touched functions
    must use `in_cudagraph_capture_or_warmup()`, never bare
    `is_current_stream_capturing()`."""
    dcp_src = (_VLLM_ROOT / "vllm/v1/attention/ops/dcp.py").read_text()
    tree = ast.parse(dcp_src)
    fn = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "cp_lse_ag_out_rs_v_up_proj"
    )
    seg = ast.get_source_segment(dcp_src, fn)
    assert seg is not None
    assert "in_cudagraph_capture_or_warmup()" in seg
    assert "is_current_stream_capturing" not in seg
