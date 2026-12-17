# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for the SM120 Low-C & Decode-CG super-patch:
1. b12x `apply_cublas_mxfp8_packed_linear_out` FULL Decode CG `use_4band` gate.
2. Track B dynamic low-M 1-wave monolithic RDMA bypass inside expert pipeline.
3. Dynamic low-M SM120 Engram lookup launch config (`block_r=8`, `cap>=16`).
4. Opt-in non-blocking `AsyncOutput.copy_event`.
5. `LayerWeightPrefetch` `MAX_ROWS=288` + `engram.wkv` + packed MXFP8 tables,
   and `VLLM_PCIE_IPC_TP8_UNSTAGED_MAX_BYTES` tuning cap override.
"""

from __future__ import annotations

import contextlib
import inspect
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch
from torch import nn

import vllm.envs as envs
from vllm.distributed.device_communicators import (
    flashinfer_pcie_ipc_all_reduce as pcie_ipc_mod,
)
from vllm.envs_compile_factors import COMPILE_FACTORS, NOT_COMPILE_FACTORS
from vllm.model_executor.kernels.linear.mxfp8 import b12x as b12x_mod
from vllm.model_executor.layers.fused_moe import all2all_utils as a2a_utils
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
    BatchedHummingGroupedExperts,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize import (
    flashinfer_rdma as rdma_mod,
)
from vllm.model_executor.layers.fused_moe.runner.shared_experts import (
    SharedExpertsOrder,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceDelegate,
)
from vllm.models.deepseek_v41.common import engram as engram_mod
from vllm.models.deepseek_v41.nvidia.ops import weight_prefetch as wp_mod
from vllm.v1.worker.gpu import async_utils as async_utils_mod


class _FakeCudaTensor(torch.Tensor):
    """CPU-backed tensor reporting `is_cuda=True` for host-only dispatch tests."""

    @staticmethod
    def __new__(cls, base: torch.Tensor) -> _FakeCudaTensor:
        return torch.Tensor._make_subclass(cls, base)

    @property
    def is_cuda(self) -> bool:  # type: ignore[override]
        return True


# ---------------------------------------------------------------------------
# Env registration & parsing
# ---------------------------------------------------------------------------


@pytest.mark.cpu_test
def test_lowc_super_patch_envs(monkeypatch: pytest.MonkeyPatch) -> None:
    compile_env_defaults: dict[str, Any] = {
        "VLLM_FLASHINFER_RDMA_LOW_M_SINGLE_WAVE_MAX_TOKENS": 0,
        "VLLM_FLASHINFER_RDMA_LOW_M_SMS": 16,
        "VLLM_ENGRAM_LOW_M_MLP_OPT": True,
        "VLLM_DSV41_L2_PREFETCH_MAX_ROWS": 288,
        "VLLM_PCIE_IPC_TP8_UNSTAGED_MAX_BYTES": 40960,
    }
    for name, default_val in compile_env_defaults.items():
        assert name in envs.environment_variables
        assert name in COMPILE_FACTORS
        monkeypatch.delenv(name, raising=False)
        assert getattr(envs, name) == default_val

    assert "VLLM_ASYNC_OUTPUT_NONBLOCKING_EVENT" in envs.environment_variables
    assert "VLLM_ASYNC_OUTPUT_NONBLOCKING_EVENT" in NOT_COMPILE_FACTORS
    monkeypatch.delenv("VLLM_ASYNC_OUTPUT_NONBLOCKING_EVENT", raising=False)
    assert envs.VLLM_ASYNC_OUTPUT_NONBLOCKING_EVENT is False
    monkeypatch.setenv("VLLM_ASYNC_OUTPUT_NONBLOCKING_EVENT", "1")
    assert envs.VLLM_ASYNC_OUTPUT_NONBLOCKING_EVENT is True

    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_LOW_M_SINGLE_WAVE_MAX_TOKENS", "48")
    assert envs.VLLM_FLASHINFER_RDMA_LOW_M_SINGLE_WAVE_MAX_TOKENS == 48
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_LOW_M_SINGLE_WAVE_MAX_TOKENS", "-5")
    assert envs.VLLM_FLASHINFER_RDMA_LOW_M_SINGLE_WAVE_MAX_TOKENS == 0

    monkeypatch.setenv("VLLM_DSV41_L2_PREFETCH_MAX_ROWS", "0")
    assert envs.VLLM_DSV41_L2_PREFETCH_MAX_ROWS == 0
    monkeypatch.setenv("VLLM_DSV41_L2_PREFETCH_MAX_ROWS", "-10")
    assert envs.VLLM_DSV41_L2_PREFETCH_MAX_ROWS == 0

    monkeypatch.setenv("VLLM_PCIE_IPC_TP8_UNSTAGED_MAX_BYTES", "65536")
    assert envs.VLLM_PCIE_IPC_TP8_UNSTAGED_MAX_BYTES == 65536
    monkeypatch.setenv("VLLM_PCIE_IPC_TP8_UNSTAGED_MAX_BYTES", "-1")
    assert envs.VLLM_PCIE_IPC_TP8_UNSTAGED_MAX_BYTES == 0

    monkeypatch.setenv("VLLM_ENGRAM_PREFETCH_BLOCK_R", "auto")
    assert envs.VLLM_ENGRAM_PREFETCH_BLOCK_R is None
    monkeypatch.setenv("VLLM_ENGRAM_PREFETCH_BLOCK_R", "AUTO")
    assert envs.VLLM_ENGRAM_PREFETCH_BLOCK_R is None
    monkeypatch.setenv("VLLM_ENGRAM_PREFETCH_BLOCK_R", "16")
    assert envs.VLLM_ENGRAM_PREFETCH_BLOCK_R == 16


# ---------------------------------------------------------------------------
# Item 1: b12x FULL Decode CG `use_4band` gate
# ---------------------------------------------------------------------------


@pytest.mark.cpu_test
def test_b12x_cublas_use_4band_capture_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    """Under CUDA Graph capture, `use_4band` must require `m >= _CUBLAS_MXFP8_MIN_M`
    (1024) so FULL Decode CGs (M=64..256) stay on the low-CTA b12x quantizer while
    Piecewise Prefill CGs (M>=1024) and eager calls (M>=64) keep 4-band Triton."""
    from vllm.model_executor.layers.quantization.utils import mxfp8_activation

    monkeypatch.setattr(b12x_mod, "_CUBLAS_MXFP8_AVAILABLE", True)
    monkeypatch.setattr(b12x_mod, "_E8M0_DTYPE", torch.uint8)
    monkeypatch.setattr(
        b12x_mod,
        "_SCALING_TYPE",
        SimpleNamespace(BlockWise1x32=SimpleNamespace(value=1)),
    )
    monkeypatch.setattr(
        b12x_mod,
        "_SWIZZLE_TYPE",
        SimpleNamespace(SWIZZLE_32_4_4=SimpleNamespace(value=2)),
    )
    monkeypatch.setenv("VLLM_PREFILL_POST_GEMM_QUANT", "1")
    monkeypatch.setenv("VLLM_MXFP8_CUBLAS_IN_CUDAGRAPH", "1")
    monkeypatch.setattr(b12x_mod.envs, "VLLM_BATCH_INVARIANT", False)
    monkeypatch.setattr(
        mxfp8_activation, "is_quantize_mxfp8_rows_swizzled_warmed", lambda *a: True
    )

    calls: list[str] = []

    def _fake_4band(x: torch.Tensor, *, m_pad: int):
        calls.append(f"4band:{x.shape[0]}")
        m_tiles = (m_pad + 127) // 128
        k_tiles = x.shape[1] // 128
        vals = torch.zeros((m_pad, x.shape[1]), dtype=torch.uint8)
        scales = torch.zeros((m_tiles * k_tiles * 512,), dtype=torch.uint8)
        return vals, scales

    def _empty_b12x_rows(rows: int, cols: int, device: torch.device):
        m_tiles = (rows + 127) // 128
        base = torch.zeros((1, m_tiles, cols // 128, 32, 4, 4), dtype=torch.uint8)
        return SimpleNamespace(
            values=torch.zeros((rows, cols), dtype=torch.uint8),
            scale_rows=torch.zeros((rows, cols // 32), dtype=torch.uint8),
            scale_mma=base.permute(3, 4, 1, 5, 2, 0),
        )

    def _fake_b12x_quant(x, values, scale_rows, scale_mma, *, expected_m=None):
        del values, scale_rows, scale_mma, expected_m
        calls.append(f"b12x:{x.shape[0]}")

    monkeypatch.setattr(mxfp8_activation, "quantize_mxfp8_rows_swizzled", _fake_4band)
    monkeypatch.setattr(
        b12x_mod,
        "_get_b12x_row_quantizers",
        lambda: (_empty_b12x_rows, _fake_b12x_quant),
    )
    monkeypatch.setattr(b12x_mod, "_ATEN_SCALED_MM_V2_OUT", lambda *a, **kw: None)
    monkeypatch.setattr(b12x_mod, "_CUBLAS_MXFP8_WARMED_DEVICES", {0})

    k, n = 128, 128
    layer = nn.Module()
    pw = SimpleNamespace(out_features=n, in_features=k, padded_in_features=k)
    w_val = _FakeCudaTensor(torch.ones((n, k), dtype=torch.uint8))
    w_sf = _FakeCudaTensor(torch.ones((n * k // 32,), dtype=torch.uint8))
    layer.b12x_mxfp8_packed_weight = pw  # type: ignore[assignment]
    layer._cublas_mxfp8_weight_cache = (id(pw), w_val, w_sf)  # type: ignore[assignment]

    def _run(m: int, capturing: bool) -> str:
        calls.clear()
        monkeypatch.setattr(
            torch.cuda, "is_current_stream_capturing", lambda: capturing
        )
        x = _FakeCudaTensor(torch.zeros((m, k), dtype=torch.bfloat16))
        out = _FakeCudaTensor(torch.zeros((m, n), dtype=torch.bfloat16))
        ok = b12x_mod.apply_cublas_mxfp8_packed_linear_out(
            layer, x, out, allow_capture=True
        )
        assert ok is True
        assert len(calls) == 1
        return calls[0]

    # FULL Decode CG sizes (< 1024): stay on b12x quantizer, never 4-band Triton.
    assert _run(64, capturing=True) == "b12x:64"
    assert _run(128, capturing=True) == "b12x:128"
    assert _run(256, capturing=True) == "b12x:256"
    assert _run(512, capturing=True) == "b12x:512"

    # Piecewise Prefill CG sizes (>= 1024): keep 4-band Triton.
    assert _run(1024, capturing=True) == "4band:1024"
    assert _run(1536, capturing=True) == "4band:1536"

    # Eager (not capturing): m >= 64 keeps 4-band Triton.
    assert _run(64, capturing=False) == "4band:64"
    assert _run(256, capturing=False) == "4band:256"


# ---------------------------------------------------------------------------
# Item 2: Track B Dynamic Low-M 1-Wave Monolithic RDMA Gate
# ---------------------------------------------------------------------------


class _FakeRdmaBuffer:
    def __init__(
        self,
        *,
        num_experts: int,
        num_ranks: int,
        capacity: int,
        hidden: int,
        dispatch_dtype: str = "bf16",
    ) -> None:
        self.num_experts = num_experts
        self.num_ranks = num_ranks
        self.num_max_dispatch_tokens_per_rank = capacity
        self.hidden = hidden
        self.dispatch_dtype = dispatch_dtype
        self.dispatch_layout = None
        self.communication_dtype = "bf16"
        self.combine_reduction = "fp32"
        self.dispatch_calls: list[dict[str, Any]] = []
        self.combine_calls: list[dict[str, Any]] = []

    def dispatch(
        self,
        x: torch.Tensor,
        topk_ids: torch.Tensor,
        *,
        output_dtype: str = "bf16",
        out: tuple[torch.Tensor, ...] | None = None,
        return_recv_hook: bool = False,
        **kwargs: Any,
    ):
        del output_dtype, return_recv_hook
        local_e = self.num_experts // self.num_ranks
        cap = self.num_ranks * self.num_max_dispatch_tokens_per_rank
        self.dispatch_calls.append(
            {
                "num_tokens": x.shape[0],
                "topk_ids": topk_ids.clone(),
                "kwargs": dict(kwargs),
            }
        )
        if out is not None:
            recv_x, recv_scales, counts, recv_src, recv_rank_counts = out
            recv_x.zero_()
            counts.zero_()
        else:
            recv_x = torch.zeros((local_e, cap, self.hidden), dtype=x.dtype)
            recv_scales = torch.empty((local_e, cap, 0), dtype=torch.uint8)
            counts = torch.zeros((local_e,), dtype=torch.int32)
            recv_src = torch.zeros((local_e, cap), dtype=torch.int32)
            recv_rank_counts = torch.zeros((local_e, self.num_ranks), dtype=torch.int64)

        # Single-rank local simulation: scatter routes hitting rank 0's local
        # experts [0..local_e) into recv_x[e, slot].
        slots: list[tuple[int, int, int, int]] = []
        for t in range(topk_ids.shape[0]):
            for k_i in range(topk_ids.shape[1]):
                eid = int(topk_ids[t, k_i].item())
                if 0 <= eid < local_e:
                    slot = int(counts[eid].item())
                    recv_x[eid, slot].copy_(x[t])
                    counts[eid] = slot + 1
                    slots.append((t, k_i, eid, slot))
        handle = SimpleNamespace(slots=slots)
        return SimpleNamespace(
            data=recv_x,
            scales=recv_scales,
            counts=counts,
            recv_src=recv_src,
            recv_rank_counts=recv_rank_counts,
            handle=handle,
            recv_hook=None,
        )

    def combine(
        self,
        expert_out: torch.Tensor,
        handle: Any,
        *,
        out: torch.Tensor,
        topk_idx: torch.Tensor | None = None,
        topk_weights: torch.Tensor | None = None,
        accumulate: bool = False,
        return_recv_hook: bool = False,
        **kwargs: Any,
    ):
        del topk_idx, return_recv_hook, kwargs
        assert topk_weights is not None
        self.combine_calls.append(
            {
                "expert_out_shape": tuple(expert_out.shape),
                "accumulate": accumulate,
            }
        )
        if not accumulate:
            out.zero_()
        for t, k_i, eid, slot in handle.slots:
            w = float(topk_weights[t, k_i].item())
            out[t] = (out[t].float() + w * expert_out[eid, slot].float()).to(out.dtype)
        return SimpleNamespace(data=out, recv_hook=None)


class _FakeSliceExperts:
    """Minimal modular experts with `apply_expert_slice` & `max_tokens_per_expert`."""

    def __init__(self, hidden: int, local_experts: int, full_stride: int) -> None:
        self.hidden = hidden
        self.local_experts = local_experts
        self.full_stride = full_stride
        self.quant_config = None
        self.expects_unquantized_inputs = True
        self.a2_scale = None
        self.calls: list[dict[str, Any]] = []

    def finalize_weight_and_reduce_impl(self):
        return TopKWeightAndReduceDelegate()

    def workspace_dtype(self, in_dtype: torch.dtype) -> torch.dtype:
        return in_dtype

    def workspace_shapes_for_expert_slice(
        self,
        M: int,
        topk: int,
        activation: MoEActivation,
        num_slice_experts: int,
        *,
        max_tokens_per_expert: int | None = None,
    ):
        del M, topk, activation
        stride = (
            max_tokens_per_expert
            if max_tokens_per_expert is not None
            else self.full_stride
        )
        shape = (num_slice_experts, stride, self.hidden)
        return shape, shape, shape

    def apply_expert_slice(
        self,
        *,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: Any,
        apply_router_weight_on_input: bool,
        expert_start: int,
        expert_end: int,
        num_sms: int | None = None,
    ) -> None:
        del (
            w2,
            topk_weights,
            topk_ids,
            activation,
            expert_map,
            a1q_scale,
            a2_scale,
            workspace13,
            workspace2,
            apply_router_weight_on_input,
        )
        self.calls.append(
            {
                "expert_start": expert_start,
                "expert_end": expert_end,
                "global_num_experts": global_num_experts,
                "output_shape": tuple(output.shape),
                "hidden_shape": tuple(hidden_states.shape),
                "num_sms": num_sms,
            }
        )
        counts = expert_tokens_meta.expert_num_tokens
        output.zero_()
        for e in range(expert_end - expert_start):
            scale = float(w1[expert_start + e, 0, 0].item())
            n_tok = int(counts[e].item())
            if n_tok > 0:
                output[e, :n_tok] = hidden_states[e, :n_tok] * scale


class _FakeSharedExperts:
    def __init__(self, hidden: int, *, split: bool = False) -> None:
        self.hidden = hidden
        self.split = split
        self._ready: torch.Tensor | None = None
        self.events: list[str] = []

    def supports_split_forward(self, se_input: Any) -> bool:
        del se_input
        return self.split

    def __call__(self, se_input: torch.Tensor, order: SharedExpertsOrder) -> None:
        assert order == SharedExpertsOrder.MK_INTERNAL_OVERLAPPED
        self.events.append("full")
        self._ready = se_input * 0.25

    def forward_gate_up_act(
        self, se_input: torch.Tensor, order: SharedExpertsOrder
    ) -> torch.Tensor:
        assert order == SharedExpertsOrder.MK_INTERNAL_OVERLAPPED
        self.events.append("w13")
        return se_input * 0.5

    def forward_down_proj(
        self, mid: torch.Tensor, *, store_output: bool = True
    ) -> torch.Tensor:
        self.events.append("w2")
        out = mid * 0.5
        if store_output:
            self._ready = out
        return out

    def pop_ready_output(self) -> torch.Tensor | None:
        out, self._ready = self._ready, None
        return out

    def restore_output(self, out: torch.Tensor) -> None:
        self._ready = out


@pytest.mark.cpu_test
def test_all2all_utils_allocates_low_m_single_wave_handle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`VLLM_FLASHINFER_RDMA_LOW_M_SINGLE_WAVE_MAX_TOKENS > 0` allocates one
    monolithic full-E handle sized to `align_capacity(low_m_max, world_size)`
    with `VLLM_FLASHINFER_RDMA_PIPELINE_FULL_SMS` (unaffected by C_LAST_SPLIT_SMS)."""
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE", "1")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_WAVES", "2")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_GREEN_CTX", "0")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_PIPELINE_FULL_SMS", "64")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_SPLIT_SHARED_EXPERTS", "1")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_C_LAST_SPLIT_SMS", "24")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_DISPATCH_DTYPE", "bf16")
    monkeypatch.setattr(
        rdma_mod.FlashInferRdmaPrepareAndFinalize,
        "supports_combine_accumulate",
        staticmethod(lambda: True),
    )
    monkeypatch.setattr(
        a2a_utils,
        "get_current_vllm_config",
        lambda: SimpleNamespace(parallel_config=SimpleNamespace(use_ubatching=False)),
    )

    handle_reqs: list[dict[str, Any]] = []

    class _FakeMgr:
        world_size = 8

        def get_handle(self, kwargs: dict[str, Any]) -> Any:
            handle_reqs.append(dict(kwargs))
            return _FakeRdmaBuffer(
                num_experts=int(kwargs["num_experts"]),
                num_ranks=self.world_size,
                capacity=int(kwargs["num_max_dispatch_tokens_per_rank"]),
                hidden=int(kwargs["hidden"]),
            )

        def get_pipeline_comm_stream(self, priority: int = -1, slot: int = 0):
            return f"stream_{priority}_{slot}"

    moe = SimpleNamespace(
        use_all2all_kernels=True,
        use_deepep_ht_kernels=False,
        use_deepep_ll_kernels=False,
        use_deepep_v2_kernels=False,
        use_moonep_kernels=False,
        use_mori_epv2_kernels=False,
        use_mori_epv1_kernels=False,
        use_fi_nvl_two_sided_kernels=False,
        use_fi_nvl_one_sided_kernels=False,
        use_fi_ep_ll_kernels=False,
        use_fi_rdma_kernels=True,
        max_num_tokens=1536,
        hidden_dim=5120,
        num_experts=256,
        num_local_experts=32,
        experts_per_token=6,
        moe_parallel_config=SimpleNamespace(
            use_passthrough_all2all=False,
            use_all2all_kernels=True,
            sp_size=1,
            all2all_backend="flashinfer_rdma",
            dp_size=8,
            ep_size=8,
        ),
    )

    # Disabled when 0.
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_LOW_M_SINGLE_WAVE_MAX_TOKENS", "0")
    handle_reqs.clear()
    pf_off = a2a_utils.maybe_make_prepare_finalize(
        cast(Any, moe),
        quant_config=None,
        all2all_manager=cast(Any, _FakeMgr()),
    )
    assert isinstance(pf_off, rdma_mod.FlashInferRdmaPrepareAndFinalize)
    assert len(handle_reqs) == 2
    assert pf_off._low_m_single_wave_buffer is None
    assert pf_off._low_m_single_wave_max_tokens == 0

    # Enabled with 32 (bf16): 2 wave handles + 1 low-M handle (cap=32, 16 SMs, 8 ctxs).
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_LOW_M_SINGLE_WAVE_MAX_TOKENS", "32")
    monkeypatch.delenv("VLLM_FLASHINFER_RDMA_LOW_M_SMS", raising=False)
    handle_reqs.clear()
    pf_on = a2a_utils.maybe_make_prepare_finalize(
        cast(Any, moe),
        quant_config=None,
        all2all_manager=cast(Any, _FakeMgr()),
    )
    assert isinstance(pf_on, rdma_mod.FlashInferRdmaPrepareAndFinalize)
    assert len(handle_reqs) == 3
    low_m_req = handle_reqs[2]
    assert low_m_req["num_experts"] == 256
    assert low_m_req["num_max_dispatch_tokens_per_rank"] == 32
    assert low_m_req["slot_id"] == 3
    assert low_m_req["dispatch_num_sms"] == 16
    assert low_m_req["combine_num_sms"] == 16
    assert low_m_req["dispatch_num_contexts"] == 8
    assert low_m_req["combine_num_contexts"] == 8
    assert pf_on._low_m_single_wave_buffer is not None
    assert pf_on._low_m_single_wave_max_tokens == 32
    assert pf_on._pipeline_last_combine_stream == "stream_-1_2"

    # Silicon pro6000-222 config: E=400 (local_e=50), dispatch=mxfp8, comm_mode=legacy,
    # combine=nvfp4_local_partial_planned, low_m_req=32 -> capacity floored to 36 (>32
    # for opaque legacy rank-packet dispatch), GIN contexts capped at 8 (not 50), and
    # explicit VLLM_FLASHINFER_RDMA_LOW_M_SMS=24 respected.
    from vllm.distributed.device_communicators.all2all import (
        FlashInferRdmaAll2AllManager,
    )

    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_DISPATCH_DTYPE", "fp8")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_COMM_MODE", "legacy")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_COMBINE_DTYPE", "nvfp4")
    monkeypatch.setenv(
        "VLLM_FLASHINFER_RDMA_COMBINE_REDUCTION", "nvfp4_local_partial_planned"
    )
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_LOW_M_SMS", "24")
    monkeypatch.setattr(rdma_mod, "_has_rdma_dispatch_layout", lambda: True)
    monkeypatch.setattr(rdma_mod, "_takes_humming_mxfp8_input", lambda _qc: True)

    moe_400 = SimpleNamespace(**vars(moe))
    moe_400.num_experts = 400
    moe_400.num_local_experts = 50
    handle_reqs.clear()
    pf_400 = a2a_utils.maybe_make_prepare_finalize(
        cast(Any, moe_400),
        quant_config=None,
        all2all_manager=cast(Any, _FakeMgr()),
    )
    assert isinstance(pf_400, rdma_mod.FlashInferRdmaPrepareAndFinalize)
    assert len(handle_reqs) == 3
    req_400 = handle_reqs[2]
    assert req_400["dispatch_dtype"] == "mxfp8"
    assert req_400["num_experts"] == 400
    assert req_400["num_max_dispatch_tokens_per_rank"] == 36
    assert req_400["dispatch_num_sms"] == 24
    assert req_400["combine_num_sms"] == 24
    assert req_400["dispatch_num_contexts"] == 8
    assert req_400["combine_num_contexts"] == 8
    assert pf_400._low_m_single_wave_max_tokens == 32

    # Verify FlashInferRdmaAll2AllManager._build_config propagates per-handle contexts.
    captured_cfg: dict[str, Any] = {}

    class _FakeCfg:
        def __init__(
            self,
            *,
            communication_dtype="nvfp4",
            communication_mode="auto",
            traffic_class=None,
            combine_reduction="fp32",
            dispatch_dtype=None,
            dispatch_layout=None,
            dispatch_mode=None,
            combine_mode=None,
            dispatch_num_sms=None,
            combine_num_sms=None,
            dispatch_num_contexts=None,
            combine_num_contexts=None,
        ):
            captured_cfg.update(locals())
            captured_cfg.pop("self", None)

    class _FakeLayout:
        def __init__(self, data_bytes: int, scale_bytes: int):
            self.data_bytes = data_bytes
            self.scale_bytes = scale_bytes

    fake_comm = types.ModuleType("flashinfer.comm")
    fake_comm.RdmaMoeAlltoAllConfig = _FakeCfg  # type: ignore[attr-defined]
    fake_comm.RdmaDispatchLayout = _FakeLayout  # type: ignore[attr-defined]
    fake_fi = types.ModuleType("flashinfer")
    fake_fi.comm = fake_comm  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "flashinfer", fake_fi)
    monkeypatch.setitem(sys.modules, "flashinfer.comm", fake_comm)

    FlashInferRdmaAll2AllManager._build_config(
        req_400["dispatch_dtype"],
        hidden=5120,
        num_local_experts=50,
        num_experts=400,
        capacity=req_400["num_max_dispatch_tokens_per_rank"],
        use_ubatching=False,
        dispatch_num_sms=req_400["dispatch_num_sms"],
        combine_num_sms=req_400["combine_num_sms"],
        dispatch_num_contexts=req_400["dispatch_num_contexts"],
        combine_num_contexts=req_400["combine_num_contexts"],
        device_num_sms=188,
    )
    assert captured_cfg["communication_mode"] == "legacy"
    assert captured_cfg["dispatch_mode"] is None
    assert captured_cfg["dispatch_num_sms"] == 24
    assert captured_cfg["combine_num_sms"] == 24
    assert captured_cfg["dispatch_num_contexts"] == 8
    assert captured_cfg["combine_num_contexts"] == 8


@pytest.mark.cpu_test
def test_rdma_low_m_single_wave_collective_agreement_and_cg_capture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All DP/EP ranks must agree deterministically on 1-wave vs N-wave."""
    hidden = 5120
    world = 8
    low_m_buf = _FakeRdmaBuffer(
        num_experts=64, num_ranks=world, capacity=32, hidden=hidden
    )
    wave_bufs = (
        _FakeRdmaBuffer(num_experts=32, num_ranks=world, capacity=128, hidden=hidden),
        _FakeRdmaBuffer(num_experts=32, num_ranks=world, capacity=128, hidden=hidden),
    )
    pf = rdma_mod.FlashInferRdmaPrepareAndFinalize(
        buffers=wave_bufs,
        max_tokens_per_rank=128,
        num_dispatchers=world,
        expert_pipeline=True,
        low_m_single_wave_buffer=low_m_buf,
        low_m_single_wave_max_tokens=32,
    )

    # Eager DP with max <= 32 -> every rank agrees True.
    monkeypatch.setattr(rdma_mod, "_is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(rdma_mod, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(
        rdma_mod,
        "get_forward_context",
        lambda: SimpleNamespace(
            dp_metadata=SimpleNamespace(
                num_tokens_across_dp_cpu=torch.tensor([5, 32, 8, 16, 1, 24, 12, 6])
            )
        ),
    )
    assert pf._should_use_low_m_single_wave(5) is True
    assert pf._should_use_low_m_single_wave(32) is True
    assert pf._should_use_low_m_single_wave(33) is False
    # Partial multi-chunk tail with defer_ready_rows > 0 never switches mid-batch.
    assert pf._should_use_low_m_single_wave(16, defer_ready_rows=64) is False

    # Eager DP with any peer > 32 -> even a rank with 5 tokens agrees False.
    monkeypatch.setattr(
        rdma_mod,
        "get_forward_context",
        lambda: SimpleNamespace(
            dp_metadata=SimpleNamespace(
                num_tokens_across_dp_cpu=torch.tensor([5, 64, 8, 16, 1, 24, 12, 6])
            )
        ),
    )
    assert pf._should_use_low_m_single_wave(5) is False

    # Under CUDA Graph capture: every rank captures the same static bucket size.
    monkeypatch.setattr(rdma_mod, "_is_current_stream_capturing", lambda: True)
    assert pf._should_use_low_m_single_wave(5) is True
    assert pf._should_use_low_m_single_wave(32) is True
    assert pf._should_use_low_m_single_wave(48) is False


@pytest.mark.cpu_test
def test_rdma_low_m_single_wave_numerical_equivalence_eplb_shared_and_hooks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """1-wave low-M execution skips `split_wave_counts_topk_ids`, matches 2-wave
    output numerically with EPLB remapping, -1 padding routes, and shared_experts
    accumulation, and consumes all pending per-layer overlap hooks."""
    torch.manual_seed(0)
    hidden = 5120
    world = 2
    local_e = 8
    global_e = world * local_e
    cap = 64
    low_m_cap = 32
    top_k = 4

    # Non-trivial EPLB global->physical permutation across local & remote experts.
    g2p = torch.tensor(
        [7, 0, 5, 2, 11, 3, 1, 6, 4, 9, 8, 10, 13, 12, 15, 14], dtype=torch.int32
    )
    w1 = torch.arange(1, local_e + 1, dtype=torch.bfloat16).view(local_e, 1, 1) * 0.1
    w2 = torch.ones((local_e, 1, 1), dtype=torch.bfloat16)

    def _make_pf(*, low_m_max: int):
        wave_bufs = (
            _FakeRdmaBuffer(
                num_experts=global_e // 2, num_ranks=world, capacity=cap, hidden=hidden
            ),
            _FakeRdmaBuffer(
                num_experts=global_e // 2, num_ranks=world, capacity=cap, hidden=hidden
            ),
        )
        low_buf = (
            _FakeRdmaBuffer(
                num_experts=global_e,
                num_ranks=world,
                capacity=low_m_cap,
                hidden=hidden,
            )
            if low_m_max > 0
            else None
        )
        pf = rdma_mod.FlashInferRdmaPrepareAndFinalize(
            buffers=wave_bufs,
            max_tokens_per_rank=cap,
            num_dispatchers=world,
            global_to_physical=g2p,
            expert_pipeline=True,
            low_m_single_wave_buffer=low_buf,
            low_m_single_wave_max_tokens=low_m_max,
        )
        pf._expert_pipeline_accumulate_shared_output = True
        return pf, wave_bufs, low_buf

    monkeypatch.setattr(rdma_mod, "_is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(rdma_mod, "is_forward_context_available", lambda: False)
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_ACCUMULATE_SHARED", "1")

    m_low = 16
    a1 = torch.randn((m_low, hidden), dtype=torch.bfloat16)
    topk_ids = torch.randint(0, global_e, (m_low, top_k), dtype=torch.int32)
    topk_ids[-2:] = -1  # Masked padding rows.
    topk_weights = torch.rand((m_low, top_k), dtype=torch.float32)
    topk_weights[-2:] = 0.0

    # Reference: 2-wave expert pipeline (low_m_max=0).
    pf_ref, wave_ref, _ = _make_pf(low_m_max=0)
    experts_ref = _FakeSliceExperts(hidden, local_e, world * cap)
    shared_ref = _FakeSharedExperts(hidden)
    out_ref = pf_ref.run_expert_pipeline(
        output=torch.empty_like(a1),
        a1=a1,
        w1=w1,
        w2=w2,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        activation=MoEActivation.SILU,
        global_num_experts=global_e,
        local_num_experts=local_e,
        expert_map=None,
        fused_experts=cast(Any, experts_ref),
        shared_experts=cast(Any, shared_ref),
        shared_experts_input=a1,
    )
    assert len(wave_ref[0].dispatch_calls) == 1
    assert len(wave_ref[1].dispatch_calls) == 1
    assert len(experts_ref.calls) == 2

    # 1-wave low-M bypass (low_m_max=32): verify split_wave_counts_topk_ids is skipped.
    pf_low, wave_low, low_buf = _make_pf(low_m_max=32)
    assert low_buf is not None
    experts_low = _FakeSliceExperts(hidden, local_e, world * cap)
    shared_low = _FakeSharedExperts(hidden)

    hook_events: list[str] = []
    rdma_mod.register_pending_engram_moe_sms_reserve(8)
    rdma_mod.register_pending_mhc_coefficients(
        lambda ev: hook_events.append(f"mhc:{ev}")
    )
    rdma_mod.register_pending_post_moe1_overlap(lambda: hook_events.append("post_moe1"))

    def _forbid_split(*args: Any, **kwargs: Any):
        raise AssertionError("split_wave_counts_topk_ids must be skipped at low M")

    monkeypatch.setattr(rdma_mod, "split_wave_counts_topk_ids", _forbid_split)

    out_low = pf_low.run_expert_pipeline(
        output=torch.empty_like(a1),
        a1=a1,
        w1=w1,
        w2=w2,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        activation=MoEActivation.SILU,
        global_num_experts=global_e,
        local_num_experts=local_e,
        expert_map=None,
        fused_experts=cast(Any, experts_low),
        shared_experts=cast(Any, shared_low),
        shared_experts_input=a1,
    )

    assert len(wave_low[0].dispatch_calls) == 0
    assert len(wave_low[1].dispatch_calls) == 0
    assert len(low_buf.dispatch_calls) == 1
    assert len(low_buf.combine_calls) == 1
    assert low_buf.combine_calls[0]["accumulate"] is True
    assert low_buf.combine_calls[0]["expert_out_shape"] == (
        local_e,
        world * low_m_cap,
        hidden,
    )
    assert len(experts_low.calls) == 1
    assert experts_low.calls[0]["expert_start"] == 0
    assert experts_low.calls[0]["expert_end"] == local_e
    assert experts_low.calls[0]["global_num_experts"] == global_e
    assert experts_low.calls[0]["output_shape"] == (local_e, world * low_m_cap, hidden)
    assert hook_events == ["mhc:None", "post_moe1"]
    assert rdma_mod.pop_pending_engram_moe_sms_reserve() == 0
    assert rdma_mod.pop_pending_mhc_coefficients() is None
    assert rdma_mod.pop_pending_post_moe1_overlap() is None
    torch.testing.assert_close(out_low, out_ref, rtol=1e-2, atol=1e-2)

    # Above threshold (M=48 > 32): falls back to 2-wave without touching low_buf.
    monkeypatch.undo()
    monkeypatch.setattr(rdma_mod, "_is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(rdma_mod, "is_forward_context_available", lambda: False)
    a1_hi = torch.randn((48, hidden), dtype=torch.bfloat16)
    ids_hi = torch.randint(0, global_e, (48, top_k), dtype=torch.int32)
    w_hi = torch.rand((48, top_k), dtype=torch.float32)
    experts_hi = _FakeSliceExperts(hidden, local_e, world * cap)
    pf_low.run_expert_pipeline(
        output=torch.empty_like(a1_hi),
        a1=a1_hi,
        w1=w1,
        w2=w2,
        topk_weights=w_hi,
        topk_ids=ids_hi,
        activation=MoEActivation.SILU,
        global_num_experts=global_e,
        local_num_experts=local_e,
        expert_map=None,
        fused_experts=cast(Any, experts_hi),
        shared_experts=None,
        shared_experts_input=None,
    )
    assert len(low_buf.dispatch_calls) == 1  # unchanged
    assert len(wave_low[0].dispatch_calls) == 1
    assert len(wave_low[1].dispatch_calls) == 1
    assert len(experts_hi.calls) == 2


@pytest.mark.cpu_test
def test_rdma_low_m_single_wave_cuda_streams_split_shared_and_decode_defer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Under mocked CUDA streams, 1-wave runs D/C on `_pipeline_last_combine_stream`
    (never on GreenCtx comm stream), supports `SPLIT_SHARED_EXPERTS=1`, and defers C
    via `PendingChunkCombine` when `VLLM_DSV41_DECODE_OVERLAP_QKV_COMBINE > 0`."""
    stream_log: list[str] = []

    class _FakeStream:
        def __init__(self, name: str) -> None:
            self.name = name

        def wait_event(self, ev: Any) -> None:
            stream_log.append(f"{self.name}.wait({ev.name})")

    class _FakeEvent:
        _next_id = 0

        def __init__(self, enable_timing: bool = False) -> None:
            del enable_timing
            _FakeEvent._next_id += 1
            self.name = f"ev{_FakeEvent._next_id}"

        def record(self, s: Any) -> None:
            stream_log.append(f"{s.name}.record({self.name})")

    main_s = _FakeStream("main")
    green_comm_s = _FakeStream("green_comm_16sm")
    primary_comm_s = _FakeStream("primary_comm_64sm")
    active_stream = [main_s]

    @contextlib.contextmanager
    def _stream_ctx(s: Any):
        prev = active_stream[0]
        active_stream[0] = s
        stream_log.append(f"enter:{s.name}")
        try:
            yield
        finally:
            active_stream[0] = prev

    def _cpu_add_outputs(out: torch.Tensor, extras: tuple[torch.Tensor, ...]):
        acc = out.float()
        for t in extras:
            acc = acc + t.float()
        out.copy_(acc.to(out.dtype))
        return out

    monkeypatch.setattr(rdma_mod, "_add_wave_combine_outputs", _cpu_add_outputs)
    monkeypatch.setattr(rdma_mod, "current_stream", lambda: active_stream[0])
    monkeypatch.setattr(torch.cuda, "stream", _stream_ctx)
    monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)
    monkeypatch.setattr(rdma_mod, "_is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(rdma_mod, "is_forward_context_available", lambda: False)
    monkeypatch.setattr(rdma_mod.current_platform, "is_cpu", lambda: True)
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_SPLIT_SHARED_EXPERTS", "1")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_ACCUMULATE_SHARED", "1")
    monkeypatch.setenv("VLLM_DSV41_DECODE_OVERLAP_QKV_COMBINE", "1")

    hidden, world, local_e = 5120, 2, 4
    global_e = world * local_e
    wave_bufs = (
        _FakeRdmaBuffer(
            num_experts=global_e // 2, num_ranks=world, capacity=64, hidden=hidden
        ),
        _FakeRdmaBuffer(
            num_experts=global_e // 2, num_ranks=world, capacity=64, hidden=hidden
        ),
    )
    low_buf = _FakeRdmaBuffer(
        num_experts=global_e, num_ranks=world, capacity=32, hidden=hidden
    )
    pf = rdma_mod.FlashInferRdmaPrepareAndFinalize(
        buffers=wave_bufs,
        max_tokens_per_rank=64,
        num_dispatchers=world,
        expert_pipeline=True,
        pipeline_comm_stream=cast(Any, green_comm_s),
        pipeline_combine_stream=cast(Any, green_comm_s),
        pipeline_last_combine_stream=cast(Any, primary_comm_s),
        low_m_single_wave_buffer=low_buf,
        low_m_single_wave_max_tokens=32,
    )
    pf._expert_pipeline_accumulate_shared_output = True
    pf._expert_pipeline_defer_last_combine = True

    a1 = _FakeCudaTensor(torch.ones((8, hidden), dtype=torch.bfloat16))
    out = _FakeCudaTensor(torch.zeros((8, hidden), dtype=torch.bfloat16))
    topk_ids = torch.zeros((8, 2), dtype=torch.int32)
    topk_weights = torch.full((8, 2), 0.5, dtype=torch.float32)
    w1 = torch.ones((local_e, 1, 1), dtype=torch.bfloat16)
    w2 = torch.ones((local_e, 1, 1), dtype=torch.bfloat16)
    experts = _FakeSliceExperts(hidden, local_e, world * 64)
    shared = _FakeSharedExperts(hidden, split=True)

    res = pf.run_expert_pipeline(
        output=out,
        a1=a1,
        w1=w1,
        w2=w2,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        activation=MoEActivation.SILU,
        global_num_experts=global_e,
        local_num_experts=local_e,
        expert_map=None,
        fused_experts=cast(Any, experts),
        shared_experts=cast(Any, shared),
        shared_experts_input=a1,
    )
    assert "enter:primary_comm_64sm" in stream_log
    assert "enter:green_comm_16sm" not in stream_log
    assert shared.events == ["w13", "w2"]
    assert rdma_mod.has_pending_chunk_combine() is True
    # Before flush, res holds routed output (= 1.0); flush merges split shared (= 0.25).
    torch.testing.assert_close(res, torch.ones_like(res))
    rdma_mod.flush_pending_chunk_combine()
    assert rdma_mod.has_pending_chunk_combine() is False
    torch.testing.assert_close(res, torch.full_like(res, 1.25))


@pytest.mark.cpu_test
def test_batched_humming_grouped_experts_low_m_stride_matching() -> None:
    """`BatchedHummingGroupedExperts.workspace_shapes_for_expert_slice` respects
    `max_tokens_per_expert` so low-M 1-wave RDMA buffers (stride=256) never mismatch
    the full-capacity stride (e.g. 1536 * 8 = 12288)."""
    obj = object.__new__(BatchedHummingGroupedExperts)
    obj.moe_config = SimpleNamespace(in_dtype=torch.bfloat16)  # type: ignore[assignment]
    obj.num_experts = 32
    obj.max_num_tokens = 1536
    obj.num_dispatchers = 8
    obj._compact_grouped_contiguous = False
    obj._compact_max_rows = None
    obj._hidden_dim = 5120
    obj._intermediate_dim = 1536
    obj._gate_up_dim = 3072
    obj._gate_up_input_width = 5120
    obj._down_input_width = 1536
    obj._a_torch_dtype = torch.float8_e4m3fn
    obj._down_a_torch_dtype = torch.float8_e4m3fn
    obj._c_torch_dtype = torch.bfloat16
    obj._w13_group_scale = (5120 // 128, torch.int32)
    obj._w2_group_scale = (1536 // 128, torch.int32)
    obj._w13_fused_silu_mxfp8 = True
    obj._w13_fused_can_bypass = False
    obj.skip_w13_input_quant_workspace = True
    obj.adjust_N_for_activation = lambda n, act: n // 2  # type: ignore[assignment]

    metas_full, _ = obj.get_buffer_metas(16, 6, MoEActivation.SILU, num_experts=32)
    assert metas_full["output"]["shape"] == (32, 1536 * 8, 5120)

    metas_low, _ = obj.get_buffer_metas(
        16, 6, MoEActivation.SILU, num_experts=32, max_tokens_per_expert=256
    )
    assert metas_low["output"]["shape"] == (32, 256, 5120)
    assert metas_low["quanted_down_input"]["shape"] == (32 * 256, 1536)
    assert metas_low["w2_group_scales"]["shape"] == (32 * 256, 1536 // 128)

    _, _, out_shape = obj.workspace_shapes_for_expert_slice(
        16, 6, MoEActivation.SILU, 32, max_tokens_per_expert=256
    )
    assert out_shape == (32, 256, 5120)


# ---------------------------------------------------------------------------
# Item 3: Dynamic Low-M `_engram_lookup_launch_config`
# ---------------------------------------------------------------------------


@pytest.mark.cpu_test
def test_engram_low_m_mlp_launch_config(monkeypatch: pytest.MonkeyPatch) -> None:
    """SM120 background host-offload Engram lookups adapt `block_r` and CTA cap at
    low M (`rows <= 256` -> `block_r=8, cap>=16`; `256 < rows <= 512` -> `block_r=16`;
    `rows > 512` -> `block_r=32` single-node / `16` multi-node)."""
    is_multinode = [False]
    monkeypatch.setattr(
        engram_mod,
        "current_platform",
        SimpleNamespace(
            is_cuda=lambda: True,
            is_rocm=lambda: False,
            is_device_capability_family=lambda fam, *_a: fam == 120,
        ),
    )
    monkeypatch.setattr(
        engram_mod, "_is_multinode_distributed", lambda: is_multinode[0]
    )
    monkeypatch.delenv("VLLM_ENGRAM_PREFETCH_MAX_CTAS", raising=False)
    monkeypatch.delenv("VLLM_ENGRAM_PREFETCH_BLOCK_R", raising=False)
    monkeypatch.setenv("VLLM_ENGRAM_LOW_M_MLP_OPT", "1")

    # Ultra-low-M (rows<=16 -> block_r=1; 17<=rows<=32 -> block_r=2;
    # 33<=rows<=256 -> block_r=8), all lifting cap>=16 for single-RTT PCIe MLP.
    assert engram_mod._engram_lookup_launch_config(
        rows=0, num_sms=188, cpu_offload=True, background=True
    ) == (0, 1, 4)
    assert engram_mod._engram_lookup_launch_config(
        rows=1, num_sms=188, cpu_offload=True, background=True
    ) == (1, 1, 4)
    assert engram_mod._engram_lookup_launch_config(
        rows=6, num_sms=188, cpu_offload=True, background=True
    ) == (6, 1, 4)
    assert engram_mod._engram_lookup_launch_config(
        rows=16, num_sms=188, cpu_offload=True, background=True
    ) == (16, 1, 4)
    assert engram_mod._engram_lookup_launch_config(
        rows=17, num_sms=188, cpu_offload=True, background=True
    ) == (9, 2, 4)
    assert engram_mod._engram_lookup_launch_config(
        rows=24, num_sms=188, cpu_offload=True, background=True
    ) == (12, 2, 4)
    assert engram_mod._engram_lookup_launch_config(
        rows=32, num_sms=188, cpu_offload=True, background=True
    ) == (16, 2, 4)
    assert engram_mod._engram_lookup_launch_config(
        rows=64, num_sms=188, cpu_offload=True, background=True
    ) == (8, 8, 4)
    assert engram_mod._engram_lookup_launch_config(
        rows=160, num_sms=188, cpu_offload=True, background=True
    ) == (16, 8, 4)
    assert engram_mod._engram_lookup_launch_config(
        rows=256, num_sms=188, cpu_offload=True, background=True
    ) == (16, 8, 4)

    # Mid-range (256 < rows <= 512): block_r=16, cap=8.
    assert engram_mod._engram_lookup_launch_config(
        rows=384, num_sms=188, cpu_offload=True, background=True
    ) == (8, 16, 4)
    assert engram_mod._engram_lookup_launch_config(
        rows=512, num_sms=188, cpu_offload=True, background=True
    ) == (8, 16, 4)

    # Large prefill (> 512): single-node (8, 32, 8), multi-node (8, 16, 4).
    assert engram_mod._engram_lookup_launch_config(
        rows=2048, num_sms=188, cpu_offload=True, background=True
    ) == (8, 32, 8)
    is_multinode[0] = True
    assert engram_mod._engram_lookup_launch_config(
        rows=2048, num_sms=188, cpu_offload=True, background=True
    ) == (8, 16, 4)
    is_multinode[0] = False

    # Explicit "auto" / "0" keeps adaptive sizing; explicit "32" overrides.
    monkeypatch.setenv("VLLM_ENGRAM_PREFETCH_BLOCK_R", "auto")
    assert engram_mod._engram_lookup_launch_config(
        rows=160, num_sms=188, cpu_offload=True, background=True
    ) == (16, 8, 4)
    monkeypatch.setenv("VLLM_ENGRAM_PREFETCH_BLOCK_R", "0")
    assert engram_mod._engram_lookup_launch_config(
        rows=160, num_sms=188, cpu_offload=True, background=True
    ) == (16, 8, 4)
    monkeypatch.setenv("VLLM_ENGRAM_PREFETCH_BLOCK_R", "32")
    assert engram_mod._engram_lookup_launch_config(
        rows=160, num_sms=188, cpu_offload=True, background=True
    ) == (5, 32, 8)
    monkeypatch.delenv("VLLM_ENGRAM_PREFETCH_BLOCK_R", raising=False)

    # Explicit MAX_CTAS override is respected.
    monkeypatch.setenv("VLLM_ENGRAM_PREFETCH_MAX_CTAS", "4")
    assert engram_mod._engram_lookup_launch_config(
        rows=160, num_sms=188, cpu_offload=True, background=True
    ) == (4, 8, 4)
    monkeypatch.delenv("VLLM_ENGRAM_PREFETCH_MAX_CTAS", raising=False)

    # Opt-out VLLM_ENGRAM_LOW_M_MLP_OPT=0 restores legacy block_r=32.
    monkeypatch.setenv("VLLM_ENGRAM_LOW_M_MLP_OPT", "0")
    assert engram_mod._engram_lookup_launch_config(
        rows=160, num_sms=188, cpu_offload=True, background=True
    ) == (5, 32, 8)
    assert engram_mod._engram_lookup_launch_config(
        rows=24, num_sms=188, cpu_offload=True, background=True
    ) == (1, 32, 8)


# ---------------------------------------------------------------------------
# Item 4: Opt-in Non-Blocking `AsyncOutput.copy_event`
# ---------------------------------------------------------------------------


@pytest.mark.cpu_test
def test_async_output_nonblocking_event_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """`VLLM_ASYNC_OUTPUT_NONBLOCKING_EVENT=1` switches `AsyncOutput.copy_event`
    from `torch.Event(blocking=True)` to `torch.Event(blocking=False)`."""
    recorded_blocking: list[bool] = []

    class _FakeEvent:
        def __init__(self, *, blocking: bool = False) -> None:
            recorded_blocking.append(blocking)

        def record(self, s: Any) -> None:
            del s

    class _FakeStream:
        def wait_stream(self, other: Any) -> None:
            del other

    @contextlib.contextmanager
    def _fake_stream_ctx(*_args: Any):
        yield

    monkeypatch.setattr(torch, "Event", _FakeEvent)
    monkeypatch.setattr(async_utils_mod, "stream", _fake_stream_ctx)
    monkeypatch.setattr(async_utils_mod, "async_copy_to_np", lambda t: t.numpy())

    def _build() -> None:
        mro = SimpleNamespace(
            prompt_logprobs_dict={},
            prompt_token_id_logprobs_dict={},
        )
        sampler = SimpleNamespace(
            sampled_token_ids=torch.zeros((1,), dtype=torch.int32),
            logprobs_tensors=None,
            num_nans=None,
            sampling_mask_tensors=None,
        )
        async_utils_mod.AsyncOutput(
            model_runner_output=cast(Any, mro),
            sampler_output=cast(Any, sampler),
            num_sampled_tokens=torch.ones((1,), dtype=torch.int32),
            main_stream=cast(Any, _FakeStream()),
            copy_stream=cast(Any, _FakeStream()),
            check_ep_fault=False,
            pending_aux_output=None,
        )

    monkeypatch.delenv("VLLM_ASYNC_OUTPUT_NONBLOCKING_EVENT", raising=False)
    _build()
    monkeypatch.setenv("VLLM_ASYNC_OUTPUT_NONBLOCKING_EVENT", "1")
    _build()
    assert recorded_blocking == [True, False]


# ---------------------------------------------------------------------------
# Item 5: LayerWeightPrefetch MAX_ROWS=288 + engram.wkv & TP8 UNSTAGED cap
# ---------------------------------------------------------------------------


@pytest.mark.cpu_test
def test_layer_weight_prefetch_max_rows_and_packed_tables(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`LayerWeightPrefetch` defaults to `MAX_ROWS=288`, builds both GEMV and
    b12x MXFP8 packed tables, and selects the matching table by `num_tokens`."""
    assert wp_mod.MAX_ROWS == 288

    gemv_blocks = _FakeCudaTensor(torch.zeros((16, 16), dtype=torch.uint8))
    gemv_scales = _FakeCudaTensor(torch.zeros((16, 4), dtype=torch.uint8))
    packed_vals = _FakeCudaTensor(torch.zeros((32, 32), dtype=torch.uint8))
    packed_scales = _FakeCudaTensor(torch.zeros((32, 8), dtype=torch.uint8))

    mod = nn.Module()
    mod.decode_gemv = SimpleNamespace(blocks=gemv_blocks, scales=gemv_scales)  # type: ignore[assignment]
    mod.b12x_mxfp8_packed_weight = SimpleNamespace(  # type: ignore[assignment]
        weight=SimpleNamespace(values=packed_vals, scale_mma=packed_scales)
    )
    monkeypatch.setattr(wp_mod, "_in_device_memory", lambda _addr: True)

    gemv_tensors = list(wp_mod._module_weights(mod, use_gemv=True))
    packed_tensors = list(wp_mod._module_weights(mod, use_gemv=False))
    assert [t.data_ptr() for t in gemv_tensors] == [
        gemv_blocks.data_ptr(),
        gemv_scales.data_ptr(),
    ]
    assert [t.data_ptr() for t in packed_tensors] == [
        packed_vals.data_ptr(),
        packed_scales.data_ptr(),
    ]

    launched: list[tuple[str, int]] = []

    class _FakeL2Table:
        def __init__(self, tensors, _dev):
            tlist = list(tensors)
            self.nbytes = sum(t.numel() * t.element_size() for t in tlist)
            self.num_chunks = len(tlist)
            self.tag = (
                "gemv"
                if tlist and tlist[0].data_ptr() == gemv_blocks.data_ptr()
                else "packed"
            )

        def launch(self) -> None:
            launched.append((self.tag, self.num_chunks))

    class _FakeStream:
        def wait_stream(self, _other: Any) -> None:
            pass

    @contextlib.contextmanager
    def _stream_ctx(_s: Any):
        yield

    monkeypatch.setattr(wp_mod, "L2Prefetch", _FakeL2Table)
    monkeypatch.setattr(wp_mod, "_side_stream", lambda _dev: _FakeStream())
    monkeypatch.setattr(wp_mod, "current_stream", lambda: _FakeStream())
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "stream", _stream_ctx)

    pf = wp_mod.LayerWeightPrefetch([mod], [mod], max_rows=288)
    assert pf.max_rows == 288
    pf.launch("attention", num_tokens=6)
    pf.launch("attention", num_tokens=96)
    assert launched == [("gemv", 2), ("packed", 2)]

    # Verify DeepseekV4DecoderLayer wires env & engram.wkv into LayerWeightPrefetch.
    model_src = Path(
        inspect.getfile(wp_mod)
    ).parents[1] / "model.py"
    src = model_src.read_text()
    assert "VLLM_DSV41_L2_PREFETCH_MAX_ROWS" in src
    assert 'getattr(self.engram, "wkv", None)' in src


@pytest.mark.cpu_test
def test_pcie_ipc_tp8_unstaged_max_bytes_override(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """`VLLM_PCIE_IPC_TP8_UNSTAGED_MAX_BYTES` defaults to 40960, clamps to buffer
    bounds, updates tune batch anchors, propagates into FlashInfer's tuning screen
    with cache clearing, and namespaces the tune cache file when overridden."""
    monkeypatch.delenv("VLLM_PCIE_IPC_TP8_UNSTAGED_MAX_BYTES", raising=False)
    assert pcie_ipc_mod._tp8_unstaged_max_bytes() == 40960

    monkeypatch.setenv("VLLM_PCIE_IPC_TP8_UNSTAGED_MAX_BYTES", "65536")
    assert pcie_ipc_mod._tp8_unstaged_max_bytes() == 65536
    # Bounds clamping against staged screen (256 KiB) and workspace cap.
    monkeypatch.setenv("VLLM_PCIE_IPC_TP8_UNSTAGED_MAX_BYTES", "9999999")
    assert pcie_ipc_mod._tp8_unstaged_max_bytes() == 256 * 1024
    assert pcie_ipc_mod._tp8_unstaged_max_bytes(max_ar_bytes=32 * 1024) == 32 * 1024

    # Batch ladder pins the 64 KiB boundary (M=7 @ hidden=5120 bf16 = 70 KiB >= 65536).
    monkeypatch.setenv("VLLM_PCIE_IPC_TP8_UNSTAGED_MAX_BYTES", "65536")
    batches = list(range(1, 65))
    selected_64k = pcie_ipc_mod._select_pcie_ipc_tune_batches(
        batches, hidden_dim=5120, dtype=torch.bfloat16, world_size=8
    )
    assert 7 in selected_64k

    # Propagates into flashinfer.comm.pcie_ipc_tuning and clears lru_cache.
    cache_clears = [0]

    class _CachedFn:
        def cache_clear(self) -> None:
            cache_clears[0] += 1

    fake_tuning = types.ModuleType("flashinfer.comm.pcie_ipc_tuning")
    fake_tuning.UNSTAGED_TP8_MAX_BYTES = 40960  # type: ignore[attr-defined]
    fake_tuning._candidate_tactics_cached = _CachedFn()  # type: ignore[attr-defined]
    fake_comm = types.ModuleType("flashinfer.comm")
    fake_comm.pcie_ipc_tuning = fake_tuning  # type: ignore[attr-defined]
    fake_fi = types.ModuleType("flashinfer")
    fake_fi.comm = fake_comm  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "flashinfer", fake_fi)
    monkeypatch.setitem(sys.modules, "flashinfer.comm", fake_comm)
    monkeypatch.setitem(sys.modules, "flashinfer.comm.pcie_ipc_tuning", fake_tuning)

    pcie_ipc_mod._apply_flashinfer_tp8_unstaged_max_bytes(65536)
    assert fake_tuning.UNSTAGED_TP8_MAX_BYTES == 65536
    assert cache_clears[0] == 1
    # Repeated call with identical limit is a no-op.
    pcie_ipc_mod._apply_flashinfer_tp8_unstaged_max_bytes(65536)
    assert cache_clears[0] == 1

    # Verify FlashInferPcieIpcAllReduce.setup namespaces tune_cache on override.
    created_caches: list[str] = []

    class _FakeWorkspace:
        def __init__(self, **kw: Any) -> None:
            created_caches.append(kw["tune_cache"])

        def rebind_stream(self) -> None:
            pass

        def tune(self, *a: Any, **kw: Any) -> None:
            pass

        def prepare(self, *a: Any, **kw: Any) -> None:
            pass

    monkeypatch.setattr(
        pcie_ipc_mod,
        "flashinfer_comm",
        SimpleNamespace(PcieIpcAllReduceWorkspace=_FakeWorkspace),
    )
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda *_a: None)

    def _make_comm() -> pcie_ipc_mod.FlashInferPcieIpcAllReduce:
        c = object.__new__(pcie_ipc_mod.FlashInferPcieIpcAllReduce)
        c.disabled = False
        c.workspace = None
        c.world_size = 8
        c.rank = 0
        c.device = torch.device("cpu")
        c.group = object()
        c.tune_group = object()
        c.ag_rs_requested = False
        c._requested_ar_codec = "bf16"
        return c

    base_cache = tmp_path / "pcie_ipc_allreduce_tp_8.json"
    monkeypatch.setenv("VLLM_PCIE_IPC_TP8_UNSTAGED_MAX_BYTES", "40960")
    _make_comm().setup(
        hidden_dim=5120,
        dtype=torch.bfloat16,
        capture_sizes=[1, 6, 16],
        tune_cache=base_cache,
    )
    monkeypatch.setenv("VLLM_PCIE_IPC_TP8_UNSTAGED_MAX_BYTES", "65536")
    _make_comm().setup(
        hidden_dim=5120,
        dtype=torch.bfloat16,
        capture_sizes=[1, 6, 16],
        tune_cache=base_cache,
    )
    assert created_caches == [
        str(base_cache),
        str(tmp_path / "pcie_ipc_allreduce_tp_8_unstaged65536.json"),
    ]
