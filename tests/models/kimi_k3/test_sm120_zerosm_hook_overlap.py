# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for Zero-SM RDMA hook flush-deferral 1-wave hybrid overlap
(`VLLM_FLASHINFER_RDMA_1WAVE_SHARED_OVERLAP_MODE` in {hook_split, hook_combine})
and automatic DBO `return_recv_hook=True` zero-SM benefit.

Verifies:
1. Env normalization/validation, strict default OFF zero-drift, COMPILE_FACTORS
   registration, and `#67` Rule #3 AST audit (zero bare
   `is_current_stream_capturing()`).
2. `all2all_utils.py` wiring for `hook_split` & `hook_combine`: full primary
   SMs (NO auto-cap to 48/64 SMs, NO comm stream, NO GreenCtx), backend_info
   `gin_hook_defer_flush` warning check, and pipeline/DBO mutual exclusion.
3. Exact single-stream temporal execution timeline & 0-ULP bit-exact parity for
   `hook_split` (with `shard_sequence_parallel=True`, both BF16 `sp_all_gather`
   and `!71` `VLLM_KIMI_K3_SM120_SP_AG_MXFP8=1`, plus `!66` pre-quantized MXFP8
   routed input and `cudagraph_capture_warmup()`).
4. Exact single-stream temporal timeline & 0-ULP parity for `hook_combine`.
5. Graceful fallback (non-splittable shared expert, storage aliasing,
   `recv_hook=None`) and `try/finally` exception safety (always drains
   outstanding `recv_hook()` and clears `buf._pending` before propagating).
6. DBO `_prepare` / `_finalize` automatic `return_recv_hook=True` wiring.
"""

from __future__ import annotations

import ast
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn

import vllm.envs as envs
import vllm.logger as vllm_logger
from vllm.config import (
    CUDAGraphMode,
    DeviceConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.envs_compile_factors import COMPILE_FACTORS, NOT_COMPILE_FACTORS
from vllm.forward_context import cudagraph_capture_warmup
from vllm.model_executor.layers.activation import SituAndMul
from vllm.model_executor.layers.fused_moe import all2all_utils
from vllm.model_executor.layers.fused_moe import modular_kernel as mk
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FUSED_MOE_UNQUANTIZED_CONFIG,
    FusedMoEConfig,
    FusedMoEParallelConfig,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize import (
    flashinfer_rdma as rdma_mod,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize.flashinfer_rdma import (
    FlashInferRdmaPrepareAndFinalize,
    resolve_1wave_shared_overlap_mode,
)
from vllm.model_executor.layers.fused_moe.runner.shared_experts import (
    SharedExperts,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceDelegate,
)
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.models.kimi_k3.nvidia import model as kimi_model_mod
from vllm.models.kimi_k3.nvidia.model import KimiMLP
from vllm.models.kimi_k3.nvidia.ops import sp_ag_mxfp8 as sp_ag_mod
from vllm.utils import cuda_green_ctx

_REPO_ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture(autouse=True)
def _vllm_config_ctx():
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu"))):
        yield


class _MockLinear(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        dtype: torch.dtype = torch.bfloat16,
        tp_size: int = 1,
        reduce_results: bool = False,
        seed: int = 17,
        on_forward: Any = None,
    ) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.weight = nn.Parameter(
            (torch.randn((out_features, in_features), generator=gen) * 0.04).to(dtype),
            requires_grad=False,
        )
        self.tp_size = tp_size
        self.reduce_results = reduce_results
        self.quant_method = UnquantizedLinearMethod()
        self._on_forward = on_forward

    def forward(
        self, x: torch.Tensor | QuantizedActivation
    ) -> tuple[torch.Tensor, None]:
        if callable(self._on_forward):
            self._on_forward(x)
        x_t = x.data.to(self.weight.dtype) if isinstance(x, QuantizedActivation) else x
        return x_t @ self.weight.t(), None


def _make_kimi_mlp(
    *,
    hidden_size: int = 256,
    intermediate_size: int = 64,
    dtype: torch.dtype = torch.bfloat16,
    shard_sequence_parallel: bool = True,
    tp_size: int = 8,
    can_sp_ag_mxfp8: bool = False,
    gemm_rs_ar: Any = None,
    on_gate_up: Any = None,
    on_down: Any = None,
) -> KimiMLP:
    mlp = KimiMLP.__new__(KimiMLP)
    nn.Module.__init__(mlp)
    mlp.shard_sequence_parallel = shard_sequence_parallel
    mlp.gemm_rs_ar = gemm_rs_ar
    mlp.gate_up_proj = _MockLinear(
        hidden_size,
        intermediate_size * 2,
        dtype=dtype,
        tp_size=tp_size if shard_sequence_parallel else 1,
        reduce_results=False,
        seed=101,
        on_forward=on_gate_up,
    )
    mlp.down_proj = _MockLinear(
        intermediate_size,
        hidden_size,
        dtype=dtype,
        tp_size=tp_size if shard_sequence_parallel else 1,
        reduce_results=False,
        seed=202,
        on_forward=on_down,
    )
    mlp.act_fn = SituAndMul(beta=1.0, linear_beta=7.0)
    mlp._down_proj_padded_k = 0
    mlp._can_fuse_down_proj_mxfp8 = False
    mlp._can_fuse_down_proj_humming_mxfp8 = False
    mlp._humming_down_act_params = None
    mlp._can_fuse_gate_up_mxfp8_input = False
    mlp._can_sp_ag_gate_up_mxfp8 = can_sp_ag_mxfp8
    return mlp


def _make_moe_config(
    *,
    num_experts: int = 896,
    local_experts: int = 28,
    hidden_dim: int = 3584,
    top_k: int = 16,
    ep_size: int = 32,
    tp_size: int = 8,
) -> FusedMoEConfig:
    parallel = FusedMoEParallelConfig(
        tp_size=tp_size,
        tp_rank=0,
        pcp_size=1,
        pcp_rank=0,
        dp_size=4,
        dp_rank=0,
        ep_size=ep_size,
        ep_rank=0,
        sp_size=tp_size,
        use_ep=True,
        all2all_backend="flashinfer_rdma",
        enable_eplb=False,
    )
    return SimpleNamespace(  # type: ignore[return-value]
        num_experts=num_experts,
        num_local_experts=local_experts,
        hidden_dim=hidden_dim,
        experts_per_token=top_k,
        moe_parallel_config=parallel,
        swiglu_limit=None,
        swiglu_alpha=None,
        swiglu_beta=None,
        activation_situ_beta=None,
        activation_situ_linear_beta=None,
        in_dtype=torch.bfloat16,
    )


class _StrictHookRdmaBuffer:
    """Mock RdmaMoeAlltoAll enforcing real `_pending` + `_slot` state machine."""

    def __init__(
        self,
        *,
        num_experts: int = 8,
        num_ranks: int = 2,
        hidden: int = 3584,
        capacity: int = 16,
        dispatch_dtype: str = "bf16",
        dispatch_layout: Any = None,
        combine_reduction: str = "fp32",
        timeline: list[str] | None = None,
        return_none_hook: bool = False,
    ) -> None:
        self.num_experts = num_experts
        self.num_ranks = num_ranks
        self.hidden = hidden
        self.num_max_dispatch_tokens_per_rank = capacity
        self.dispatch_dtype = dispatch_dtype
        self.dispatch_layout = dispatch_layout
        self.communication_dtype = "bf16"
        self.combine_reduction = combine_reduction
        self.device = torch.device("cpu")
        self.config = SimpleNamespace(dispatch_num_sms=None, combine_num_sms=None)
        self.timeline = timeline if timeline is not None else []
        self._return_none_hook = return_none_hook
        self._pending: object | None = None
        self._slot = 0
        self.dispatch_recv_hook_flags: list[bool] = []
        self.combine_recv_hook_flags: list[bool] = []

    def _assert_no_pending(self) -> None:
        if self._pending is not None:
            raise RuntimeError(
                "invoke the outstanding receive hook before another operation"
            )

    def dispatch(
        self,
        x: torch.Tensor,
        topk_idx: torch.Tensor,
        *,
        x_scales: torch.Tensor | None = None,
        return_recv_hook: bool = False,
        **kwargs: Any,
    ) -> Any:
        self._assert_no_pending()
        self.dispatch_recv_hook_flags.append(bool(return_recv_hook))
        slot = self._slot
        self._slot ^= 1
        local_e = self.num_experts // self.num_ranks
        cap = self.num_ranks * self.num_max_dispatch_tokens_per_rank
        t_rows = x.size(0)
        data = torch.zeros((local_e, cap, x.size(1)), dtype=x.dtype, device=x.device)
        scales = (
            torch.zeros(
                (local_e, cap, x_scales.size(1)),
                dtype=x_scales.dtype,
                device=x.device,
            )
            if x_scales is not None
            else torch.empty((local_e, cap, 0), dtype=torch.uint8, device=x.device)
        )
        counts = torch.zeros((local_e,), dtype=torch.int32, device=x.device)
        handle = SimpleNamespace(
            slot=slot,
            tokens=t_rows,
            x_snapshot=x.clone(),
            expert_offsets=None,
            compact_rows=None,
        )

        def _populate() -> None:
            data[0, :t_rows].copy_(x)
            if x_scales is not None:
                scales[0, :t_rows].copy_(x_scales)
            counts[0] = t_rows

        if not return_recv_hook:
            self.timeline.append(f"dispatch_full(slot={slot})")
            _populate()
            return SimpleNamespace(
                data=data, scales=scales, counts=counts, handle=handle, recv_hook=None
            )

        self.timeline.append(f"dispatch_send(slot={slot})")
        if self._return_none_hook:
            _populate()
            return SimpleNamespace(
                data=data, scales=scales, counts=counts, handle=handle, recv_hook=None
            )

        marker = object()
        self._pending = marker
        called = False

        def _recv_hook() -> None:
            nonlocal called
            if called:
                raise RuntimeError("receive hook may only be invoked once")
            assert self._pending is marker
            self.timeline.append(f"dispatch_recv(slot={slot})")
            _populate()
            called = True
            self._pending = None

        return SimpleNamespace(
            data=data, scales=scales, counts=counts, handle=handle, recv_hook=_recv_hook
        )

    def combine(
        self,
        expert_out: torch.Tensor,
        handle: Any,
        *,
        out: torch.Tensor,
        topk_weights: torch.Tensor | None = None,
        return_recv_hook: bool = False,
        **kwargs: Any,
    ) -> Any:
        self._assert_no_pending()
        self.combine_recv_hook_flags.append(bool(return_recv_hook))
        slot = self._slot
        self._slot ^= 1
        t_rows = handle.tokens
        w = (
            topk_weights[:, :1].to(expert_out.dtype)
            if topk_weights is not None
            else torch.ones((t_rows, 1), dtype=expert_out.dtype)
        )
        reduced = (expert_out[0, :t_rows] * w).to(out.dtype)

        if not return_recv_hook:
            self.timeline.append(f"combine_full(slot={slot})")
            out.copy_(reduced)
            return SimpleNamespace(data=out, recv_hook=None)

        self.timeline.append(f"combine_send(slot={slot})")
        if self._return_none_hook:
            out.copy_(reduced)
            return SimpleNamespace(data=out, recv_hook=None)

        marker = object()
        self._pending = marker
        called = False

        def _recv_hook() -> None:
            nonlocal called
            if called:
                raise RuntimeError("receive hook may only be invoked once")
            assert self._pending is marker
            self.timeline.append(f"combine_recv(slot={slot})")
            out.copy_(reduced)
            called = True
            self._pending = None

        return SimpleNamespace(data=out, recv_hook=_recv_hook)


# ---------------------------------------------------------------------------
# 1. Env normalization, COMPILE_FACTORS, and #67 Rule #3 AST compliance
# ---------------------------------------------------------------------------


def test_hook_mode_env_parsing_compile_factors_and_rule3_ast(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("VLLM_FLASHINFER_RDMA_1WAVE_SHARED_OVERLAP_MODE", raising=False)
    assert (
        "VLLM_FLASHINFER_RDMA_1WAVE_SHARED_OVERLAP_MODE" in envs.environment_variables
    )
    assert "VLLM_FLASHINFER_RDMA_1WAVE_SHARED_OVERLAP_MODE" in COMPILE_FACTORS
    assert "VLLM_FLASHINFER_RDMA_1WAVE_SHARED_OVERLAP_MODE" not in NOT_COMPILE_FACTORS
    assert resolve_1wave_shared_overlap_mode() == "off"

    for raw, expected in (
        ("hook_split", "hook_split"),
        ("HOOK_SPLIT", "hook_split"),
        ("hook", "hook_split"),
        ("zero_sm_split", "hook_split"),
        ("hook_combine", "hook_combine"),
        ("hook_combine_only", "hook_combine"),
        ("zero_sm_combine", "hook_combine"),
    ):
        monkeypatch.setenv("VLLM_FLASHINFER_RDMA_1WAVE_SHARED_OVERLAP_MODE", raw)
        assert resolve_1wave_shared_overlap_mode() == expected

    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_1WAVE_SHARED_OVERLAP_MODE", "bad_hook")
    with pytest.raises(ValueError, match="1WAVE_SHARED_OVERLAP_MODE"):
        resolve_1wave_shared_overlap_mode()

    # #67 Rule #3 AST check: zero bare is_current_stream_capturing() in touched funcs.
    src = (
        _REPO_ROOT
        / "vllm/model_executor/layers/fused_moe/prepare_finalize/flashinfer_rdma.py"
    ).read_text(encoding="utf-8")
    tree = ast.parse(src)
    targets = {
        "resolve_1wave_shared_overlap_mode",
        "run_single_wave_split_shared",
        "_run_single_wave_hook_overlap",
    }
    seen: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in targets:
            seen.add(node.name)
            for sub in ast.walk(node):
                if isinstance(sub, ast.Attribute):
                    assert sub.attr != "is_current_stream_capturing"
                if isinstance(sub, ast.Name):
                    assert sub.id != "_is_current_stream_capturing"
    assert seen == targets


# ---------------------------------------------------------------------------
# 2. all2all_utils.py wiring: full primary SMs, zero comm stream / GreenCtx
# ---------------------------------------------------------------------------


def _make_fake_moe_for_all2all(
    *,
    num_experts: int = 896,
    world_size: int = 32,
    hidden_dim: int = 3584,
    max_num_tokens: int = 160,
    top_k: int = 16,
) -> Any:
    return SimpleNamespace(
        use_deepep_ht_kernels=False,
        use_deepep_ll_kernels=False,
        use_deepep_v2_kernels=False,
        use_moonep_kernels=False,
        use_mooncake_ep_kernels=False,
        use_nixl_ep_kernels=False,
        use_pplx_kernels=False,
        use_mori_epv2_kernels=False,
        use_mori_epv1_kernels=False,
        use_mori_kernels=False,
        use_fi_nvl_two_sided_kernels=False,
        use_fi_nvl_one_sided_kernels=False,
        use_fi_ep_ll_kernels=False,
        use_fi_rdma_kernels=True,
        use_alltoall_batched_kernels=False,
        use_ag_rs_all2all_kernels=False,
        max_num_tokens=max_num_tokens,
        hidden_dim=hidden_dim,
        num_experts=num_experts,
        num_local_experts=num_experts // world_size,
        experts_per_token=top_k,
        moe_parallel_config=SimpleNamespace(
            use_passthrough_all2all=False,
            use_all2all_kernels=True,
            sp_size=8,
            dp_size=4,
            ep_size=world_size,
            is_sequence_parallel=True,
        ),
    )


@pytest.mark.parametrize("mode_env", ["hook_split", "hook_combine"])
def test_all2all_utils_hook_modes_keep_full_sms_and_no_extra_streams(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    mode_env: str,
) -> None:
    for k in (
        "VLLM_FLASHINFER_RDMA_1WAVE_SHARED_OVERLAP_MODE",
        "VLLM_FLASHINFER_RDMA_1WAVE_SPLIT_SHARED_COMBINE",
        "VLLM_FLASHINFER_RDMA_1WAVE_DISPATCH_SMS",
        "VLLM_FLASHINFER_RDMA_1WAVE_COMBINE_SMS",
        "VLLM_FLASHINFER_RDMA_1WAVE_COMBINE_GREEN_CTX",
        "VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE",
        "VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE",
        "VLLM_FLASHINFER_RDMA_DISPATCH_NUM_SMS",
        "VLLM_FLASHINFER_RDMA_COMBINE_NUM_SMS",
        "VLLM_FLASHINFER_RDMA_COMM_MODE",
        "VLLM_FLASHINFER_RDMA_COMBINE_REDUCTION",
        "VLLM_FLASHINFER_RDMA_MAX_TOP_K",
    ):
        monkeypatch.delenv(k, raising=False)

    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_COMM_MODE", "legacy")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_COMBINE_REDUCTION", "fp32")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_MAX_TOP_K", "16")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_1WAVE_SHARED_OVERLAP_MODE", mode_env)
    # Even if user leaves multi-stream SM caps set, hook modes keep full primary SMs.
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_1WAVE_DISPATCH_SMS", "48")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_1WAVE_COMBINE_SMS", "64")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_1WAVE_COMBINE_GREEN_CTX", "1")

    captured_handles: list[dict[str, Any]] = []
    stream_calls: list[Any] = []
    green_calls: list[Any] = []

    class _FakeA2A:
        world_size = 32

        def get_handle(self, kw: dict[str, Any]) -> Any:
            captured_handles.append(dict(kw))
            return SimpleNamespace(
                num_experts=kw["num_experts"],
                num_ranks=32,
                hidden=kw["hidden"],
                num_max_dispatch_tokens_per_rank=kw["num_max_dispatch_tokens_per_rank"],
                dispatch_dtype="fp8",
                dispatch_layout=None,
                communication_dtype="nvfp4",
                combine_reduction="fp32",
                config=SimpleNamespace(dispatch_num_sms=None, combine_num_sms=None),
                backend_info=lambda: {"gin_hook_defer_flush": True},
            )

        def get_pipeline_comm_stream(self, **kw: Any) -> Any:
            stream_calls.append(kw)
            return object()

    monkeypatch.setattr(
        cuda_green_ctx,
        "maybe_create_comm_only_green_stream",
        lambda **kw: green_calls.append(kw),
    )

    vllm_logger._print_warning_once.cache_clear()
    with caplog.at_level(logging.WARNING):
        pf = all2all_utils.maybe_make_prepare_finalize(
            _make_fake_moe_for_all2all(),
            quant_config=None,
            all2all_manager=_FakeA2A(),
        )

    assert isinstance(pf, FlashInferRdmaPrepareAndFinalize)
    assert pf._one_wave_split_shared is True
    assert pf._one_wave_shared_overlap_mode == mode_env
    assert pf._one_wave_allow_sp_sharded_shared is True
    assert pf.supports_single_wave_split_shared() is True
    assert pf.supports_sp_sharded_shared_overlap() is True
    assert pf.prefers_multi_stream_shared_experts() is False
    # Zero SM capping, zero comm stream allocation, zero comm GreenCtx!
    assert len(captured_handles) == 1
    assert captured_handles[0].get("dispatch_num_sms") is None
    assert captured_handles[0].get("combine_num_sms") is None
    assert stream_calls == []
    assert green_calls == []
    assert pf._one_wave_dispatch_stream is None
    assert pf._one_wave_combine_stream is None
    assert pf._one_wave_combine_green_sms is None
    assert "FLASHINFER_RDMA_HOOK_DEFER_FLUSH" not in caplog.text


def test_all2all_utils_hook_mode_warns_when_flashinfer_defer_flush_off(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_1WAVE_SHARED_OVERLAP_MODE", "hook_split")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_COMM_MODE", "legacy")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_COMBINE_REDUCTION", "fp32")
    monkeypatch.delenv("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE", raising=False)
    monkeypatch.delenv("VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE", raising=False)

    class _FakeA2A:
        world_size = 32

        def get_handle(self, kw: dict[str, Any]) -> Any:
            return SimpleNamespace(
                num_experts=kw["num_experts"],
                num_ranks=32,
                hidden=kw["hidden"],
                num_max_dispatch_tokens_per_rank=kw["num_max_dispatch_tokens_per_rank"],
                dispatch_dtype="fp8",
                dispatch_layout=None,
                communication_dtype="nvfp4",
                combine_reduction="fp32",
                config=SimpleNamespace(dispatch_num_sms=None, combine_num_sms=None),
                backend_info=lambda: {"gin_hook_defer_flush": False},
            )

    vllm_logger._print_warning_once.cache_clear()
    with caplog.at_level(logging.WARNING):
        all2all_utils.maybe_make_prepare_finalize(
            _make_fake_moe_for_all2all(),
            quant_config=None,
            all2all_manager=_FakeA2A(),
        )
    assert "FLASHINFER_RDMA_HOOK_DEFER_FLUSH=1" in caplog.text


# ---------------------------------------------------------------------------
# 3. hook_split & hook_combine execution timelines + 0-ULP bit-exact parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_sp_ag_mxfp8", [False, True])
def test_hook_split_sp_sharded_timeline_and_0ulp_parity(
    monkeypatch: pytest.MonkeyPatch,
    use_sp_ag_mxfp8: bool,
) -> None:
    """Verify exact single-stream timeline, strict `_pending` compliance,
    `!71` SP-AG MXFP8 compatibility, CG warmup safety, and 0-ULP bit-exact
    parity for both routed and shared outputs."""
    hidden = 3584
    tokens = 8
    top_k = 2
    timeline: list[str] = []

    def _fake_sp_ag(t: torch.Tensor) -> torch.Tensor:
        timeline.append("sp_all_gather")
        return t

    def _fake_sp_rs(t: torch.Tensor) -> torch.Tensor:
        timeline.append("sp_reduce_scatter")
        return t

    def _fake_pack_i32(x: torch.Tensor) -> torch.Tensor:
        timeline.append("sp_ag_mxfp8_pack")
        return x

    def _fake_sp_ag_mxfp8(
        packed: torch.Tensor, full_rows: int, h: int, dtype: torch.dtype
    ) -> tuple[torch.Tensor, None]:
        timeline.append("sp_ag_mxfp8_ag_unpack")
        return packed, None

    monkeypatch.setattr(kimi_model_mod, "sp_all_gather", _fake_sp_ag)
    monkeypatch.setattr(kimi_model_mod, "sp_reduce_scatter", _fake_sp_rs)
    monkeypatch.setattr(
        kimi_model_mod, "get_tensor_model_parallel_world_size", lambda: 1
    )
    monkeypatch.setattr(sp_ag_mod, "pack_mxfp8_rows_i32", _fake_pack_i32)
    monkeypatch.setattr(sp_ag_mod, "sp_all_gather_packed_mxfp8", _fake_sp_ag_mxfp8)

    mlp = _make_kimi_mlp(
        hidden_size=hidden,
        intermediate_size=128,
        shard_sequence_parallel=True,
        can_sp_ag_mxfp8=use_sp_ag_mxfp8,
        on_gate_up=lambda _x: timeline.append("shared_gate_up"),
        on_down=lambda _x: timeline.append("shared_down"),
    )
    if use_sp_ag_mxfp8:
        monkeypatch.setattr(mlp, "_can_sp_ag_mxfp8", lambda _x: True)

    buf = _StrictHookRdmaBuffer(hidden=hidden, capacity=16, timeline=timeline)
    pf = FlashInferRdmaPrepareAndFinalize(
        buffers=buf,
        max_tokens_per_rank=16,
        num_dispatchers=2,
        one_wave_split_shared=True,
        one_wave_shared_overlap_mode="hook_split",
        one_wave_allow_sp_sharded_shared=True,
    )
    moe_cfg = _make_moe_config(
        num_experts=8, local_experts=4, hidden_dim=hidden, top_k=top_k, ep_size=2
    )
    shared = SharedExperts(
        layer=mlp,
        moe_config=moe_cfg,
        enable_dbo=False,
        mk_can_overlap_shared_experts=lambda: True,
        mk_prefers_multi_stream_shared_experts=pf.prefers_multi_stream_shared_experts,
        mk_supports_sp_sharded_shared_overlap=pf.supports_sp_sharded_shared_overlap,
    )

    gen = torch.Generator().manual_seed(42)
    a1 = (torch.randn((tokens, hidden), generator=gen) * 0.1).to(torch.bfloat16)
    topk_ids = torch.zeros((tokens, top_k), dtype=torch.int32)
    topk_weights = torch.full((tokens, top_k), 0.5, dtype=torch.float32)
    w1 = torch.empty((1,), dtype=torch.bfloat16)
    w2 = torch.empty((1,), dtype=torch.bfloat16)

    # Reference serial baseline (routed + shared)
    ref_shared = mlp(a1)
    ref_routed = (a1 * 1.5 * 0.5).to(torch.bfloat16)
    timeline.clear()

    class _FakeFusedExperts:
        quant_config = FUSED_MOE_UNQUANTIZED_CONFIG
        expects_unquantized_inputs = False

        def finalize_weight_and_reduce_impl(self) -> TopKWeightAndReduceDelegate:
            return TopKWeightAndReduceDelegate()

    def _run_routed(
        a1q: torch.Tensor, a1q_scale: Any, meta: mk.ExpertTokensMetadata
    ) -> torch.Tensor:
        timeline.append("routed_experts")
        return (a1q * 1.5).to(torch.bfloat16)

    out = torch.empty((tokens, hidden), dtype=torch.bfloat16)
    # Run inside cudagraph_capture_warmup() to verify FULL_DECODE_ONLY CG safety.
    with cudagraph_capture_warmup(CUDAGraphMode.FULL_DECODE_ONLY):
        res = pf.run_single_wave_split_shared(
            output=out,
            a1=a1,
            w1=w1,
            w2=w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=MoEActivation.SILU,
            global_num_experts=8,
            local_num_experts=4,
            expert_map=None,
            fused_experts=_FakeFusedExperts(),  # type: ignore[arg-type]
            run_fused_experts=_run_routed,
            shared_experts=shared,
            shared_experts_input=a1,
        )

    assert res is out
    assert buf._pending is None
    assert buf._slot == 0  # Even dispatch(0) + combine(1) pair returns slot to 0!
    assert buf.dispatch_recv_hook_flags == [True]
    assert buf.combine_recv_hook_flags == [True]

    expected_phase1 = (
        ["sp_ag_mxfp8_pack", "sp_ag_mxfp8_ag_unpack", "shared_gate_up"]
        if use_sp_ag_mxfp8
        else ["sp_all_gather", "shared_gate_up"]
    )
    assert timeline == [
        "dispatch_send(slot=0)",
        *expected_phase1,
        "dispatch_recv(slot=0)",
        "routed_experts",
        "combine_send(slot=1)",
        "shared_down",
        "sp_reduce_scatter",
        "combine_recv(slot=1)",
    ]
    assert torch.equal(out, ref_routed)
    assert torch.equal(shared.output, ref_shared)


def test_hook_combine_sp_sharded_timeline_and_0ulp_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hidden = 3584
    tokens = 6
    top_k = 2
    timeline: list[str] = []

    monkeypatch.setattr(
        kimi_model_mod, "sp_all_gather", lambda t: (timeline.append("sp_ag"), t)[1]
    )
    monkeypatch.setattr(
        kimi_model_mod, "sp_reduce_scatter", lambda t: (timeline.append("sp_rs"), t)[1]
    )

    mlp = _make_kimi_mlp(
        hidden_size=hidden,
        intermediate_size=128,
        shard_sequence_parallel=True,
        on_gate_up=lambda _x: timeline.append("shared_gate_up"),
        on_down=lambda _x: timeline.append("shared_down"),
    )
    buf = _StrictHookRdmaBuffer(hidden=hidden, capacity=16, timeline=timeline)
    pf = FlashInferRdmaPrepareAndFinalize(
        buffers=buf,
        max_tokens_per_rank=16,
        num_dispatchers=2,
        one_wave_split_shared=True,
        one_wave_shared_overlap_mode="hook_combine",
        one_wave_allow_sp_sharded_shared=True,
    )
    shared = SharedExperts(
        layer=mlp,
        moe_config=_make_moe_config(
            num_experts=8, local_experts=4, hidden_dim=hidden, top_k=top_k, ep_size=2
        ),
        enable_dbo=False,
        mk_can_overlap_shared_experts=lambda: True,
        mk_prefers_multi_stream_shared_experts=pf.prefers_multi_stream_shared_experts,
        mk_supports_sp_sharded_shared_overlap=pf.supports_sp_sharded_shared_overlap,
    )

    gen = torch.Generator().manual_seed(77)
    a1 = (torch.randn((tokens, hidden), generator=gen) * 0.1).to(torch.bfloat16)
    topk_ids = torch.zeros((tokens, top_k), dtype=torch.int32)
    topk_weights = torch.full((tokens, top_k), 0.25, dtype=torch.float32)

    ref_shared = mlp(a1)
    ref_routed = (a1 * 2.0 * 0.25).to(torch.bfloat16)
    timeline.clear()

    class _FakeFusedExperts:
        quant_config = FUSED_MOE_UNQUANTIZED_CONFIG
        expects_unquantized_inputs = False

        def finalize_weight_and_reduce_impl(self) -> TopKWeightAndReduceDelegate:
            return TopKWeightAndReduceDelegate()

    out = torch.empty((tokens, hidden), dtype=torch.bfloat16)
    pf.run_single_wave_split_shared(
        output=out,
        a1=a1,
        w1=torch.empty((1,), dtype=torch.bfloat16),
        w2=torch.empty((1,), dtype=torch.bfloat16),
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        activation=MoEActivation.SILU,
        global_num_experts=8,
        local_num_experts=4,
        expert_map=None,
        fused_experts=_FakeFusedExperts(),  # type: ignore[arg-type]
        run_fused_experts=lambda x, _s, _m: (
            timeline.append("routed_experts"),
            (x * 2.0).to(torch.bfloat16),
        )[1],
        shared_experts=shared,
        shared_experts_input=a1,
    )

    assert buf._pending is None
    assert buf._slot == 0
    assert buf.dispatch_recv_hook_flags == [False]
    assert buf.combine_recv_hook_flags == [True]
    assert timeline == [
        "dispatch_full(slot=0)",
        "routed_experts",
        "combine_send(slot=1)",
        "sp_ag",
        "shared_gate_up",
        "shared_down",
        "sp_rs",
        "combine_recv(slot=1)",
    ]
    assert torch.equal(out, ref_routed)
    assert torch.equal(shared.output, ref_shared)


# ---------------------------------------------------------------------------
# 4. Graceful fallbacks, storage-alias guard, and try/finally exception safety
# ---------------------------------------------------------------------------


def test_hook_split_degrades_to_hook_combine_when_shared_not_splittable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hidden = 3584
    tokens = 4
    timeline: list[str] = []
    monkeypatch.setattr(kimi_model_mod, "sp_all_gather", lambda t: t)
    monkeypatch.setattr(kimi_model_mod, "sp_reduce_scatter", lambda t: t)

    # gemm_rs_ar != None disables KimiMLP.supports_split_forward().
    fake_gemm_rs_ar = SimpleNamespace(should_run=lambda _x: False)
    mlp = _make_kimi_mlp(
        hidden_size=hidden,
        intermediate_size=64,
        shard_sequence_parallel=True,
        gemm_rs_ar=fake_gemm_rs_ar,
        on_gate_up=lambda _x: timeline.append("shared_whole"),
    )
    buf = _StrictHookRdmaBuffer(hidden=hidden, capacity=16, timeline=timeline)
    pf = FlashInferRdmaPrepareAndFinalize(
        buffers=buf,
        max_tokens_per_rank=16,
        num_dispatchers=2,
        one_wave_split_shared=True,
        one_wave_shared_overlap_mode="hook_split",
        one_wave_allow_sp_sharded_shared=True,
    )
    shared = SharedExperts(
        layer=mlp,
        moe_config=_make_moe_config(
            num_experts=8, local_experts=4, hidden_dim=hidden, top_k=2, ep_size=2
        ),
        enable_dbo=False,
        mk_can_overlap_shared_experts=lambda: True,
        mk_prefers_multi_stream_shared_experts=pf.prefers_multi_stream_shared_experts,
        mk_supports_sp_sharded_shared_overlap=pf.supports_sp_sharded_shared_overlap,
    )

    class _FakeFusedExperts:
        quant_config = FUSED_MOE_UNQUANTIZED_CONFIG
        expects_unquantized_inputs = False

        def finalize_weight_and_reduce_impl(self) -> TopKWeightAndReduceDelegate:
            return TopKWeightAndReduceDelegate()

    a1 = torch.randn((tokens, hidden), dtype=torch.bfloat16)
    out = torch.empty_like(a1)
    pf.run_single_wave_split_shared(
        output=out,
        a1=a1,
        w1=torch.empty((1,), dtype=torch.bfloat16),
        w2=torch.empty((1,), dtype=torch.bfloat16),
        topk_weights=torch.ones((tokens, 2), dtype=torch.float32),
        topk_ids=torch.zeros((tokens, 2), dtype=torch.int32),
        activation=MoEActivation.SILU,
        global_num_experts=8,
        local_num_experts=4,
        expert_map=None,
        fused_experts=_FakeFusedExperts(),  # type: ignore[arg-type]
        run_fused_experts=lambda x, _s, _m: (timeline.append("routed"), x)[1],
        shared_experts=shared,
        shared_experts_input=a1,
    )
    assert timeline == [
        "dispatch_full(slot=0)",
        "routed",
        "combine_send(slot=1)",
        "shared_whole",
        "combine_recv(slot=1)",
    ]
    assert buf._pending is None


def test_hook_combine_storage_alias_guard_falls_back_safely(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When `output` aliases `se_input`, hook_combine runs `shared_experts`
    before `combine` so `combine_recv_hook()` never clobbers `se_input`."""
    hidden = 3584
    tokens = 4
    timeline: list[str] = []
    monkeypatch.setattr(kimi_model_mod, "sp_all_gather", lambda t: t)
    monkeypatch.setattr(kimi_model_mod, "sp_reduce_scatter", lambda t: t)

    mlp = _make_kimi_mlp(
        hidden_size=hidden,
        intermediate_size=64,
        shard_sequence_parallel=True,
        on_gate_up=lambda _x: timeline.append("shared"),
    )
    buf = _StrictHookRdmaBuffer(hidden=hidden, capacity=16, timeline=timeline)
    pf = FlashInferRdmaPrepareAndFinalize(
        buffers=buf,
        max_tokens_per_rank=16,
        num_dispatchers=2,
        one_wave_split_shared=True,
        one_wave_shared_overlap_mode="hook_combine",
        one_wave_allow_sp_sharded_shared=True,
    )
    shared = SharedExperts(
        layer=mlp,
        moe_config=_make_moe_config(
            num_experts=8, local_experts=4, hidden_dim=hidden, top_k=2, ep_size=2
        ),
        enable_dbo=False,
        mk_can_overlap_shared_experts=lambda: True,
        mk_prefers_multi_stream_shared_experts=pf.prefers_multi_stream_shared_experts,
        mk_supports_sp_sharded_shared_overlap=pf.supports_sp_sharded_shared_overlap,
    )

    class _FakeFusedExperts:
        quant_config = FUSED_MOE_UNQUANTIZED_CONFIG
        expects_unquantized_inputs = False

        def finalize_weight_and_reduce_impl(self) -> TopKWeightAndReduceDelegate:
            return TopKWeightAndReduceDelegate()

    a1 = torch.randn((tokens, hidden), dtype=torch.bfloat16)
    ref_shared = mlp(a1)
    timeline.clear()
    # Alias output == a1 == se_input!
    pf.run_single_wave_split_shared(
        output=a1,
        a1=a1,
        w1=torch.empty((1,), dtype=torch.bfloat16),
        w2=torch.empty((1,), dtype=torch.bfloat16),
        topk_weights=torch.ones((tokens, 2), dtype=torch.float32),
        topk_ids=torch.zeros((tokens, 2), dtype=torch.int32),
        activation=MoEActivation.SILU,
        global_num_experts=8,
        local_num_experts=4,
        expert_map=None,
        fused_experts=_FakeFusedExperts(),  # type: ignore[arg-type]
        run_fused_experts=lambda x, _s, _m: (timeline.append("routed"), x * 3.0)[1],
        shared_experts=shared,
        shared_experts_input=a1,
    )
    assert timeline == [
        "dispatch_full(slot=0)",
        "shared",
        "routed",
        "combine_full(slot=1)",
    ]
    assert torch.equal(shared.output, ref_shared)


@pytest.mark.parametrize("fail_stage", ["phase1", "phase2", "hook_combine_shared"])
def test_hook_overlap_try_finally_drains_pending_recv_hook_on_exception(
    monkeypatch: pytest.MonkeyPatch,
    fail_stage: str,
) -> None:
    """If shared_experts raises while a recv_hook is pending, `finally:` MUST
    still drain the hook (and join L2Prefetcher) so `buf._pending` is cleared."""
    hidden = 3584
    tokens = 4
    timeline: list[str] = []
    monkeypatch.setattr(kimi_model_mod, "sp_all_gather", lambda t: t)
    monkeypatch.setattr(kimi_model_mod, "sp_reduce_scatter", lambda t: t)

    def _on_gate_up(_x: Any) -> None:
        timeline.append("gate_up")
        if fail_stage in ("phase1", "hook_combine_shared"):
            raise RuntimeError(f"boom_{fail_stage}")

    def _on_down(_x: Any) -> None:
        timeline.append("down")
        if fail_stage == "phase2":
            raise RuntimeError("boom_phase2")

    mlp = _make_kimi_mlp(
        hidden_size=hidden,
        intermediate_size=64,
        shard_sequence_parallel=True,
        on_gate_up=_on_gate_up,
        on_down=_on_down,
    )
    buf = _StrictHookRdmaBuffer(hidden=hidden, capacity=16, timeline=timeline)
    mode = "hook_combine" if fail_stage == "hook_combine_shared" else "hook_split"
    pf = FlashInferRdmaPrepareAndFinalize(
        buffers=buf,
        max_tokens_per_rank=16,
        num_dispatchers=2,
        one_wave_split_shared=True,
        one_wave_shared_overlap_mode=mode,
        one_wave_allow_sp_sharded_shared=True,
    )
    shared = SharedExperts(
        layer=mlp,
        moe_config=_make_moe_config(
            num_experts=8, local_experts=4, hidden_dim=hidden, top_k=2, ep_size=2
        ),
        enable_dbo=False,
        mk_can_overlap_shared_experts=lambda: True,
        mk_prefers_multi_stream_shared_experts=pf.prefers_multi_stream_shared_experts,
        mk_supports_sp_sharded_shared_overlap=pf.supports_sp_sharded_shared_overlap,
    )

    prefetch_joins = 0

    class _FakePrefetcher:
        def fork(self, *args: Any) -> bool:
            return True

        def join(self) -> None:
            nonlocal prefetch_joins
            prefetch_joins += 1

    class _FakeFusedExperts:
        quant_config = FUSED_MOE_UNQUANTIZED_CONFIG
        expects_unquantized_inputs = False

        def finalize_weight_and_reduce_impl(self) -> TopKWeightAndReduceDelegate:
            return TopKWeightAndReduceDelegate()

    a1 = torch.randn((tokens, hidden), dtype=torch.bfloat16)
    out = torch.empty_like(a1)
    with pytest.raises(RuntimeError, match=f"boom_{fail_stage}"):
        pf.run_single_wave_split_shared(
            output=out,
            a1=a1,
            w1=torch.empty((1,), dtype=torch.bfloat16),
            w2=torch.empty((1,), dtype=torch.bfloat16),
            topk_weights=torch.ones((tokens, 2), dtype=torch.float32),
            topk_ids=torch.zeros((tokens, 2), dtype=torch.int32),
            activation=MoEActivation.SILU,
            global_num_experts=8,
            local_num_experts=4,
            expert_map=None,
            fused_experts=_FakeFusedExperts(),  # type: ignore[arg-type]
            run_fused_experts=lambda x, _s, _m: x,
            shared_experts=shared,
            shared_experts_input=a1,
            l2_prefetcher=_FakePrefetcher(),  # type: ignore[arg-type]
        )

    # Critical invariant: outstanding recv_hook was drained and buf._pending is None!
    assert buf._pending is None
    assert prefetch_joins >= 1
    if fail_stage == "phase1":
        assert "dispatch_recv(slot=0)" in timeline
    else:
        assert "combine_recv(slot=1)" in timeline


def test_hook_split_graceful_fallback_when_backend_returns_none_hook(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hidden = 3584
    tokens = 4
    monkeypatch.setattr(kimi_model_mod, "sp_all_gather", lambda t: t)
    monkeypatch.setattr(kimi_model_mod, "sp_reduce_scatter", lambda t: t)

    mlp = _make_kimi_mlp(
        hidden_size=hidden, intermediate_size=64, shard_sequence_parallel=True
    )
    buf = _StrictHookRdmaBuffer(hidden=hidden, capacity=16, return_none_hook=True)
    pf = FlashInferRdmaPrepareAndFinalize(
        buffers=buf,
        max_tokens_per_rank=16,
        num_dispatchers=2,
        one_wave_split_shared=True,
        one_wave_shared_overlap_mode="hook_split",
        one_wave_allow_sp_sharded_shared=True,
    )
    shared = SharedExperts(
        layer=mlp,
        moe_config=_make_moe_config(
            num_experts=8, local_experts=4, hidden_dim=hidden, top_k=2, ep_size=2
        ),
        enable_dbo=False,
        mk_can_overlap_shared_experts=lambda: True,
        mk_prefers_multi_stream_shared_experts=pf.prefers_multi_stream_shared_experts,
        mk_supports_sp_sharded_shared_overlap=pf.supports_sp_sharded_shared_overlap,
    )

    class _FakeFusedExperts:
        quant_config = FUSED_MOE_UNQUANTIZED_CONFIG
        expects_unquantized_inputs = False

        def finalize_weight_and_reduce_impl(self) -> TopKWeightAndReduceDelegate:
            return TopKWeightAndReduceDelegate()

    a1 = torch.randn((tokens, hidden), dtype=torch.bfloat16)
    ref_shared = mlp(a1)
    out = torch.empty_like(a1)
    pf.run_single_wave_split_shared(
        output=out,
        a1=a1,
        w1=torch.empty((1,), dtype=torch.bfloat16),
        w2=torch.empty((1,), dtype=torch.bfloat16),
        topk_weights=torch.ones((tokens, 2), dtype=torch.float32),
        topk_ids=torch.zeros((tokens, 2), dtype=torch.int32),
        activation=MoEActivation.SILU,
        global_num_experts=8,
        local_num_experts=4,
        expert_map=None,
        fused_experts=_FakeFusedExperts(),  # type: ignore[arg-type]
        run_fused_experts=lambda x, _s, _m: x,
        shared_experts=shared,
        shared_experts_input=a1,
    )
    assert torch.equal(out, a1)
    assert torch.equal(shared.output, ref_shared)


def test_hook_split_with_prequantized_mxfp8_routed_input(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `!66` pre-quantized MXFP8 routed input (`a1` FP8 + `a1_scale`
    UE8M0) with separate BF16 `shared_experts_input` executes cleanly on the
    `hook_split` single-stream zero-SM timeline with 0-ULP parity."""
    hidden = 3584
    tokens = 6
    top_k = 2
    timeline: list[str] = []

    monkeypatch.setattr(kimi_model_mod, "sp_all_gather", lambda t: t)
    monkeypatch.setattr(kimi_model_mod, "sp_reduce_scatter", lambda t: t)
    monkeypatch.setattr(
        kimi_model_mod, "get_tensor_model_parallel_world_size", lambda: 1
    )

    mlp = _make_kimi_mlp(
        hidden_size=hidden,
        intermediate_size=64,
        shard_sequence_parallel=True,
        on_gate_up=lambda _x: timeline.append("shared_gate_up"),
        on_down=lambda _x: timeline.append("shared_down"),
    )
    buf = _StrictHookRdmaBuffer(
        hidden=hidden,
        capacity=16,
        dispatch_dtype="raw",
        dispatch_layout=SimpleNamespace(group_size=32),
        timeline=timeline,
    )
    pf = FlashInferRdmaPrepareAndFinalize(
        buffers=buf,
        max_tokens_per_rank=16,
        num_dispatchers=2,
        one_wave_split_shared=True,
        one_wave_shared_overlap_mode="hook_split",
        one_wave_allow_sp_sharded_shared=True,
    )
    shared = SharedExperts(
        layer=mlp,
        moe_config=_make_moe_config(
            num_experts=8, local_experts=4, hidden_dim=hidden, top_k=top_k, ep_size=2
        ),
        enable_dbo=False,
        mk_can_overlap_shared_experts=lambda: True,
        mk_prefers_multi_stream_shared_experts=pf.prefers_multi_stream_shared_experts,
        mk_supports_sp_sharded_shared_overlap=pf.supports_sp_sharded_shared_overlap,
    )

    gen = torch.Generator().manual_seed(99)
    se_bf16 = (torch.randn((tokens, hidden), generator=gen) * 0.1).to(torch.bfloat16)
    a1_fp8 = se_bf16.to(torch.float8_e4m3fn)
    a1_scale = torch.full(
        (tokens, hidden // 32), 127, dtype=torch.uint8
    )  # 2^(127-127)=1.0
    topk_ids = torch.zeros((tokens, top_k), dtype=torch.int32)
    topk_weights = torch.full((tokens, top_k), 0.5, dtype=torch.float32)

    ref_shared = mlp(se_bf16)
    ref_routed = (a1_fp8.to(torch.bfloat16) * 0.5).to(torch.bfloat16)
    timeline.clear()

    class _FakeFusedExperts:
        quant_config = FUSED_MOE_UNQUANTIZED_CONFIG
        expects_unquantized_inputs = False

        def finalize_weight_and_reduce_impl(self) -> TopKWeightAndReduceDelegate:
            return TopKWeightAndReduceDelegate()

    def _run_routed(
        a1q: torch.Tensor, a1q_scale: Any, meta: mk.ExpertTokensMetadata
    ) -> torch.Tensor:
        timeline.append("routed_experts")
        assert a1q.dtype == torch.float8_e4m3fn
        assert a1q_scale is not None
        return a1q.to(torch.bfloat16)

    out = torch.empty((tokens, hidden), dtype=torch.bfloat16)
    res = pf.run_single_wave_split_shared(
        output=out,
        a1=a1_fp8,
        w1=torch.empty((1,), dtype=torch.bfloat16),
        w2=torch.empty((1,), dtype=torch.bfloat16),
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        activation=MoEActivation.SILU,
        global_num_experts=8,
        local_num_experts=4,
        expert_map=None,
        fused_experts=_FakeFusedExperts(),  # type: ignore[arg-type]
        run_fused_experts=_run_routed,
        shared_experts=shared,
        shared_experts_input=se_bf16,
        a1_scale=a1_scale,
        in_dtype=torch.bfloat16,
    )
    assert res is out
    assert buf._pending is None
    assert timeline == [
        "dispatch_send(slot=0)",
        "shared_gate_up",
        "dispatch_recv(slot=0)",
        "routed_experts",
        "combine_send(slot=1)",
        "shared_down",
        "combine_recv(slot=1)",
    ]
    assert torch.equal(out, ref_routed)
    assert torch.equal(shared.output, ref_shared)


# ---------------------------------------------------------------------------
# 5. DBO automatic zero-SM benefit verification (zero extra wiring required)
# ---------------------------------------------------------------------------


def test_dbo_prepare_and_finalize_automatically_use_recv_hooks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify standard DBO (`VLLM_DBO_GREEN_CTX=0`, `DBO_COMM_STREAM=0`)
    automatically passes `return_recv_hook=True` to both `dispatch` and
    `combine` on independent ubatch buffers, gaining Zero-SM overlap with
    `FLASHINFER_RDMA_HOOK_DEFER_FLUSH=1` without any extra vLLM wiring."""
    monkeypatch.setenv("VLLM_DBO_GREEN_CTX", "0")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_DBO_COMM_STREAM", "0")
    monkeypatch.setattr(rdma_mod, "dbo_enabled", lambda: True)
    monkeypatch.setattr(rdma_mod, "dbo_current_ubatch_id", lambda: 0)
    monkeypatch.setattr(rdma_mod, "dbo_maybe_run_recv_hook", lambda: None)

    hidden = 3584
    tokens = 4
    buf0 = _StrictHookRdmaBuffer(hidden=hidden, capacity=16)
    buf1 = _StrictHookRdmaBuffer(hidden=hidden, capacity=16)
    pf = FlashInferRdmaPrepareAndFinalize(
        buffers=(buf0, buf1),
        max_tokens_per_rank=16,
        num_dispatchers=2,
    )

    a1 = torch.randn((tokens, hidden), dtype=torch.bfloat16)
    topk_ids = torch.zeros((tokens, 2), dtype=torch.int32)
    topk_weights = torch.ones((tokens, 2), dtype=torch.float32)

    prep_ret = pf.prepare_async(
        a1,
        topk_weights,
        topk_ids,
        num_experts=8,
        expert_map=None,
        apply_router_weight_on_input=False,
        quant_config=FUSED_MOE_UNQUANTIZED_CONFIG,
    )
    assert isinstance(prep_ret, tuple)
    d_hook, d_receiver = prep_ret
    assert callable(d_hook)
    assert buf0.dispatch_recv_hook_flags == [True]
    assert buf0._pending is not None  # SEND_PHASE exited SMs; RECV deferred to d_hook!
    d_hook()
    assert buf0._pending is None
    expert_x, _, _, _, _ = d_receiver()

    out = torch.empty_like(a1)
    fin_ret = pf.finalize_async(
        out,
        expert_x,
        topk_weights,
        topk_ids,
        apply_router_weight_on_input=False,
        weight_and_reduce_impl=TopKWeightAndReduceDelegate(),
    )
    assert isinstance(fin_ret, tuple)
    c_hook, c_receiver = fin_ret
    assert callable(c_hook)
    assert buf0.combine_recv_hook_flags == [True]
    assert buf0._pending is not None  # SEND_PHASE exited SMs; RECV deferred to c_hook!
    c_hook()
    assert buf0._pending is None
    c_receiver()
    assert torch.equal(out, a1)
