# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for 1-Wave Monolithic FlashInfer RDMA Split-Shared-Combine
(`VLLM_FLASHINFER_RDMA_1WAVE_SPLIT_SHARED_COMBINE`,
`VLLM_FLASHINFER_RDMA_1WAVE_COMBINE_SMS`,
`VLLM_FLASHINFER_RDMA_1WAVE_COMBINE_GREEN_CTX`).

Covers:
1. Env registration (`vllm/envs.py` + `vllm/envs_compile_factors.py`), default
   OFF zero-drift semantics, and `#67` Rule #3 AST audit (zero bare
   `is_current_stream_capturing` in newly added 1-wave split-shared / comm-only
   GreenCtx paths).
2. `all2all_utils.py` 1-wave handle & stream wiring:
   - OFF -> zero drift (`prefers_multi_stream_shared_experts() == True`,
     `supports_single_wave_split_shared() == False`, untouched handle args).
   - ON + `COMBINE_SMS=0` -> 180-CTA starvation warning, dispatch untouched.
   - ON + `COMBINE_SMS=64|80|32` (E=896 legacy clamp -> 64) -> caps only
     `combine_num_sms`, never cuts `dispatch_num_sms` or routed/dense 188 SMs.
   - ON + `COMBINE_SMS>0` + `COMBINE_GREEN_CTX=1` -> comm-only GreenCtx for
     combine stream only, zero pollution of global `_COMM_COMPUTE_GREEN_CTXS`,
     fail-open when post-clamp `combine_num_sms` exceeds GreenCtx SMs.
   - Mutual exclusion with `EXPERT_PIPELINE`, `CHUNK_PIPELINE`, and DBO.
3. `cuda_green_ctx.maybe_create_comm_only_green_stream`: alignment, caching,
   primary-context preservation, and fail-open cleanup.
4. End-to-end `FusedMoEKernelModularImpl` + `FlashInferRdmaPrepareAndFinalize`
   + `KimiMLP` + `KimiRoutedOutputTransform` timeline & 0-ULP parity:
   - `dispatch || forward_gate_up_act` -> full-SM `routed_experts` ->
     `combine || forward_down_proj` (combine strictly enqueued before
     `down_proj` and joined after `down_proj`).
   - 0-ULP bit-exact parity vs OFF baseline across `SituAndMul`/`SiluAndMul`,
     `Tensor` & `QuantizedActivation`, pre-quantized MXFP8 `a1` + `a1_scale`,
     Latent MoE (`7168 -> 3584`) & non-Latent MoE, shared vs comm-only GreenCtx
     combine stream.
   - Safe fallback for unsplittable shared experts (`shard_sequence_parallel`,
     TP `reduce_results=True`, plain MLP without split hooks, non-CUDA CPU).
   - CUDA Graph `in_cudagraph_capture_or_warmup()` safety: zero `record_stream`,
     zero dynamic `Event`/`Stream` creation, persistent `dispatch_out` reuse,
     identical warmup/capture timeline.
   - Exception safety: in-flight `combine` / `dispatch` events joined before
     exception propagation.
"""

from __future__ import annotations

import ast
import logging
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn

import vllm.envs as envs
from vllm.config import (
    CUDAGraphMode,
    DeviceConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.distributed.device_communicators.all2all import (
    FlashInferRdmaAll2AllManager,
)
from vllm.envs_compile_factors import COMPILE_FACTORS, NOT_COMPILE_FACTORS
from vllm.forward_context import cudagraph_capture_warmup
from vllm.model_executor.layers.activation import SiluAndMul, SituAndMul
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
)
from vllm.model_executor.layers.fused_moe.runner.shared_experts import (
    SharedExperts,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceDelegate,
)
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.models.kimi_k3.nvidia.model import KimiMLP, KimiRoutedOutputTransform
from vllm.utils import cuda_green_ctx

_REPO_ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture(autouse=True)
def _vllm_config_ctx():
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu"))):
        yield


class _CudaLikeTensor(torch.Tensor):
    """CPU-backed tensor reporting `is_cuda=True` for stream-DAG unit tests."""

    record_stream_calls: list[Any] = []

    @property
    def is_cuda(self) -> bool:  # type: ignore[override]
        return True

    def record_stream(self, stream: Any) -> None:  # type: ignore[override]
        type(self).record_stream_calls.append(stream)


def _as_cuda_like(t: torch.Tensor) -> torch.Tensor:
    return t.as_subclass(_CudaLikeTensor)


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
        self.call_count = 0
        self.last_input: Any = None
        self._on_forward = on_forward

    def forward(
        self, x: torch.Tensor | QuantizedActivation
    ) -> tuple[torch.Tensor, None]:
        self.call_count += 1
        self.last_input = x
        if callable(self._on_forward):
            self._on_forward(x)
        if isinstance(x, QuantizedActivation):
            x_t = x.data.as_subclass(torch.Tensor).to(self.weight.dtype)
        else:
            x_t = x.as_subclass(torch.Tensor)
        out = x_t @ self.weight.t()
        return out, None


def _make_kimi_mlp(
    *,
    hidden_size: int = 128,
    intermediate_size: int = 64,
    dtype: torch.dtype = torch.bfloat16,
    hidden_act: str = "situ",
    situ_beta: float = 1.0,
    situ_linear_beta: float | None = 7.0,
    shard_sequence_parallel: bool = False,
    tp_size: int = 1,
    reduce_results: bool = False,
    on_gate_up: Any = None,
    on_down: Any = None,
) -> KimiMLP:
    mlp = KimiMLP.__new__(KimiMLP)
    nn.Module.__init__(mlp)
    mlp.shard_sequence_parallel = shard_sequence_parallel
    mlp.gemm_rs_ar = None
    mlp.gate_up_proj = _MockLinear(
        hidden_size,
        intermediate_size * 2,
        dtype=dtype,
        tp_size=tp_size,
        reduce_results=False,
        seed=101,
        on_forward=on_gate_up,
    )
    mlp.down_proj = _MockLinear(
        intermediate_size,
        hidden_size,
        dtype=dtype,
        tp_size=tp_size,
        reduce_results=reduce_results,
        seed=202,
        on_forward=on_down,
    )
    mlp.act_fn = (
        SituAndMul(beta=situ_beta, linear_beta=situ_linear_beta)
        if hidden_act == "situ"
        else SiluAndMul()
    )
    mlp._down_proj_padded_k = 0
    mlp._can_fuse_down_proj_mxfp8 = False
    mlp._can_fuse_down_proj_humming_mxfp8 = False
    mlp._humming_down_act_params = None
    mlp._can_fuse_gate_up_mxfp8_input = False
    return mlp


def _make_moe_config(
    *,
    num_experts: int = 896,
    local_experts: int = 28,
    hidden_dim: int = 3584,
    top_k: int = 16,
    ep_size: int = 32,
) -> FusedMoEConfig:
    parallel = FusedMoEParallelConfig(
        tp_size=1,
        tp_rank=0,
        pcp_size=1,
        pcp_rank=0,
        dp_size=4,
        dp_rank=0,
        ep_size=ep_size,
        ep_rank=0,
        sp_size=1,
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
    )


# ---------------------------------------------------------------------------
# 1. Env registration, compile factors, and #67 Rule #3 AST audit
# ---------------------------------------------------------------------------


def test_env_registration_compile_factors_and_rule3_ast(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    new_envs = (
        "VLLM_FLASHINFER_RDMA_1WAVE_SPLIT_SHARED_COMBINE",
        "VLLM_FLASHINFER_RDMA_1WAVE_COMBINE_SMS",
        "VLLM_FLASHINFER_RDMA_1WAVE_COMBINE_GREEN_CTX",
    )
    for name in new_envs:
        monkeypatch.delenv(name, raising=False)
        assert name in envs.environment_variables, f"{name} missing from envs.py"
        assert name in COMPILE_FACTORS, f"{name} missing from COMPILE_FACTORS"
        assert name not in NOT_COMPILE_FACTORS

    # Strict opt-in defaults: all OFF / 0.
    assert envs.VLLM_FLASHINFER_RDMA_1WAVE_SPLIT_SHARED_COMBINE is False
    assert envs.VLLM_FLASHINFER_RDMA_1WAVE_COMBINE_SMS == 0
    assert envs.VLLM_FLASHINFER_RDMA_1WAVE_COMBINE_GREEN_CTX is False

    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_1WAVE_SPLIT_SHARED_COMBINE", "1")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_1WAVE_COMBINE_SMS", "80")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_1WAVE_COMBINE_GREEN_CTX", "true")
    assert envs.VLLM_FLASHINFER_RDMA_1WAVE_SPLIT_SHARED_COMBINE is True
    assert envs.VLLM_FLASHINFER_RDMA_1WAVE_COMBINE_SMS == 80
    assert envs.VLLM_FLASHINFER_RDMA_1WAVE_COMBINE_GREEN_CTX is True

    # Negative or blank SMS clamps to 0.
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_1WAVE_COMBINE_SMS", "-16")
    assert envs.VLLM_FLASHINFER_RDMA_1WAVE_COMBINE_SMS == 0
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_1WAVE_COMBINE_SMS", "")
    assert envs.VLLM_FLASHINFER_RDMA_1WAVE_COMBINE_SMS == 0

    # #67 Rule #3 AST audit: zero bare is_current_stream_capturing() in new
    # 1-wave split-shared / comm-only GreenCtx functions.
    rdma_src = (
        _REPO_ROOT
        / "vllm/model_executor/layers/fused_moe/prepare_finalize/flashinfer_rdma.py"
    ).read_text(encoding="utf-8")
    rdma_tree = ast.parse(rdma_src)
    checked_funcs: set[str] = set()
    for node in ast.walk(rdma_tree):
        if isinstance(node, ast.FunctionDef) and node.name in {
            "_record_stream_cg_safe",
            "supports_single_wave_split_shared",
            "run_single_wave_split_shared",
        }:
            checked_funcs.add(node.name)
            for sub in ast.walk(node):
                if isinstance(sub, ast.Attribute):
                    assert sub.attr != "is_current_stream_capturing", (
                        f"Rule #3 violation in {node.name}"
                    )
                if isinstance(sub, ast.Name):
                    assert sub.id != "_is_current_stream_capturing", (
                        f"Rule #3 violation in {node.name}"
                    )
    assert checked_funcs == {
        "_record_stream_cg_safe",
        "supports_single_wave_split_shared",
        "run_single_wave_split_shared",
    }

    green_src = (_REPO_ROOT / "vllm/utils/cuda_green_ctx.py").read_text(
        encoding="utf-8"
    )
    green_tree = ast.parse(green_src)
    found_comm_only = False
    for node in ast.walk(green_tree):
        if (
            isinstance(node, ast.FunctionDef)
            and node.name == "maybe_create_comm_only_green_stream"
        ):
            found_comm_only = True
            for sub in ast.walk(node):
                if isinstance(sub, ast.Attribute):
                    assert sub.attr != "is_current_stream_capturing"
    assert found_comm_only


# ---------------------------------------------------------------------------
# 2. all2all_utils 1-wave wiring, SM clamping, starvation warning & GreenCtx
# ---------------------------------------------------------------------------


def _run_all2all_utils_1wave(
    monkeypatch: pytest.MonkeyPatch,
    *,
    split_combine_env: str | None = None,
    combine_sms_env: str | None = None,
    combine_green_ctx_env: str | None = None,
    expert_pipeline_env: str | None = None,
    comm_only_green_return: tuple[Any, int] | None = None,
    device_num_sms: int = 188,
    num_experts: int = 896,
    world_size: int = 32,
) -> tuple[FlashInferRdmaPrepareAndFinalize, list[dict[str, Any]], dict[str, Any]]:
    for k in (
        "VLLM_FLASHINFER_RDMA_1WAVE_SPLIT_SHARED_COMBINE",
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
    if split_combine_env is not None:
        monkeypatch.setenv(
            "VLLM_FLASHINFER_RDMA_1WAVE_SPLIT_SHARED_COMBINE", split_combine_env
        )
    if combine_sms_env is not None:
        monkeypatch.setenv("VLLM_FLASHINFER_RDMA_1WAVE_COMBINE_SMS", combine_sms_env)
    if combine_green_ctx_env is not None:
        monkeypatch.setenv(
            "VLLM_FLASHINFER_RDMA_1WAVE_COMBINE_GREEN_CTX", combine_green_ctx_env
        )
    if expert_pipeline_env is not None:
        monkeypatch.setenv("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE", expert_pipeline_env)

    captured_handles: list[dict[str, Any]] = []
    meta: dict[str, Any] = {"green_calls": [], "stream_calls": [], "cache_calls": 0}
    shared_out_cache: dict[tuple[Any, ...], tuple[torch.Tensor, ...]] = {}

    class _FakeStream:
        def __init__(self, name: str) -> None:
            self.name = name

    class _FakeA2A:
        def __init__(self) -> None:
            self.world_size = world_size

        def get_handle(self, kw: dict[str, Any]) -> Any:
            captured_handles.append(dict(kw))
            req_c = kw.get("combine_num_sms")
            eff_c = (
                FlashInferRdmaAll2AllManager.clamp_num_sms(
                    req_c,
                    num_experts=kw["num_experts"],
                    comm_mode="legacy",
                    device_num_sms=device_num_sms,
                    expert_tiled=True,
                )
                if req_c is not None
                else None
            )
            eff_d = kw.get("dispatch_num_sms")
            return SimpleNamespace(
                num_experts=kw["num_experts"],
                num_ranks=world_size,
                hidden=kw["hidden"],
                num_max_dispatch_tokens_per_rank=kw["num_max_dispatch_tokens_per_rank"],
                dispatch_dtype="fp8",
                dispatch_layout=None,
                communication_dtype="bf16",
                combine_reduction="fp32",
                config=SimpleNamespace(
                    dispatch_num_sms=eff_d,
                    combine_num_sms=eff_c,
                ),
            )

        def get_pipeline_comm_stream(self, *, priority: int = 0, slot: int = 0) -> Any:
            meta["stream_calls"].append((priority, slot))
            return _FakeStream(f"primary_prio{priority}_slot{slot}")

        def get_dispatch_out_cache(self) -> Any:
            meta["cache_calls"] += 1
            return shared_out_cache

    def _fake_comm_only(*, comm_sms: int, comm_priority: int = -1, **kw: Any) -> Any:
        meta["green_calls"].append((comm_sms, comm_priority))
        return comm_only_green_return

    monkeypatch.setattr(
        cuda_green_ctx, "maybe_create_comm_only_green_stream", _fake_comm_only
    )
    monkeypatch.setattr(
        FlashInferRdmaPrepareAndFinalize,
        "supports_combine_accumulate",
        staticmethod(lambda: True),
    )

    _num_experts = num_experts
    _world_size = world_size

    class _FakeMoe:
        use_deepep_ht_kernels = False
        use_deepep_ll_kernels = False
        use_deepep_v2_kernels = False
        use_moonep_kernels = False
        use_mooncake_ep_kernels = False
        use_nixl_ep_kernels = False
        use_pplx_kernels = False
        use_mori_epv2_kernels = False
        use_mori_epv1_kernels = False
        use_mori_kernels = False
        use_fi_nvl_two_sided_kernels = False
        use_fi_nvl_one_sided_kernels = False
        use_fi_ep_ll_kernels = False
        use_fi_rdma_kernels = True
        use_alltoall_batched_kernels = False
        use_ag_rs_all2all_kernels = False
        hidden_dim = 3584
        num_experts = _num_experts
        num_local_experts = _num_experts // _world_size
        experts_per_token = 16
        max_num_tokens = 1280
        moe_parallel_config = SimpleNamespace(
            use_passthrough_all2all=False,
            use_all2all_kernels=True,
            sp_size=8,
            is_sequence_parallel=True,
        )

    pf = all2all_utils.maybe_make_prepare_finalize(
        moe=_FakeMoe(),  # type: ignore[arg-type]
        quant_config=None,
        all2all_manager=_FakeA2A(),
    )
    assert isinstance(pf, FlashInferRdmaPrepareAndFinalize)
    return pf, captured_handles, meta


def test_all2all_utils_1wave_off_zero_drift(monkeypatch: pytest.MonkeyPatch) -> None:
    pf, handles, meta = _run_all2all_utils_1wave(monkeypatch, split_combine_env=None)
    assert pf.supports_single_wave_split_shared() is False
    assert pf.prefers_multi_stream_shared_experts() is True
    assert len(handles) == 1
    assert "combine_num_sms" not in handles[0]
    assert "dispatch_num_sms" not in handles[0]
    assert meta["stream_calls"] == []
    assert meta["green_calls"] == []
    assert meta["cache_calls"] == 0


def test_all2all_utils_1wave_on_combine_sms_clamping_and_green_ctx(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # 1. ON + COMBINE_SMS=0: emits 180-CTA starvation warning,
    #    leaves dispatch and combine uncapped.
    with caplog.at_level(logging.WARNING):
        pf0, handles0, meta0 = _run_all2all_utils_1wave(
            monkeypatch, split_combine_env="1", combine_sms_env="0"
        )
    assert pf0.supports_single_wave_split_shared() is True
    assert pf0.prefers_multi_stream_shared_experts() is False
    assert "combine_num_sms" not in handles0[0]
    assert "dispatch_num_sms" not in handles0[0]
    assert meta0["stream_calls"] == [(-1, 0)]
    assert meta0["green_calls"] == []
    assert meta0["cache_calls"] == 1
    assert pf0._one_wave_dispatch_stream is pf0._one_wave_combine_stream
    assert pf0._one_wave_combine_green_sms is None
    assert pf0._pipeline_moe_stream is None  # 188 SM compute untouched
    assert any(
        "VLLM_FLASHINFER_RDMA_1WAVE_COMBINE_SMS" in rec.getMessage()
        for rec in caplog.records
    )

    # 2. ON + COMBINE_SMS=32 with E=896 legacy -> clamped to 64 SMs (ceil(896/14)),
    #    dispatch_num_sms untouched (full speed).
    pf32, handles32, _ = _run_all2all_utils_1wave(
        monkeypatch, split_combine_env="1", combine_sms_env="32"
    )
    assert handles32[0]["combine_num_sms"] == 32
    assert "dispatch_num_sms" not in handles32[0]
    assert pf32.buffers[0].config.combine_num_sms == 64
    assert pf32.buffers[0].config.dispatch_num_sms is None

    # 3. ON + COMBINE_SMS=80 + COMBINE_GREEN_CTX=1 -> isolate combine stream to
    #    comm-only GreenCtx; dispatch stays primary, global cache stays empty.
    green_s = SimpleNamespace(name="comm_only_green_80")
    cuda_green_ctx.reset_comm_compute_green_ctx_cache()
    pf_g, handles_g, meta_g = _run_all2all_utils_1wave(
        monkeypatch,
        split_combine_env="1",
        combine_sms_env="80",
        combine_green_ctx_env="1",
        comm_only_green_return=(green_s, 80),
    )
    assert handles_g[0]["combine_num_sms"] == 80
    assert meta_g["green_calls"] == [(80, -1)]
    assert pf_g._one_wave_dispatch_stream.name == "primary_prio-1_slot0"
    assert pf_g._one_wave_combine_stream is green_s
    assert pf_g._one_wave_combine_green_sms == 80
    assert pf_g._pipeline_moe_stream is None
    assert cuda_green_ctx.get_comm_compute_green_ctx() is None

    # 4. Undersized comm-only GreenCtx (returns 32 < post-clamp 64 SMs) ->
    #    fail-open to primary stream to avoid cudaErrorCooperativeLaunchTooLarge.
    undersized_s = SimpleNamespace(name="undersized_green_32")
    pf_failopen, _, meta_fo = _run_all2all_utils_1wave(
        monkeypatch,
        split_combine_env="1",
        combine_sms_env="32",
        combine_green_ctx_env="1",
        comm_only_green_return=(undersized_s, 32),
    )
    # Requested GreenCtx SM uses post-clamp 64, not raw 32!
    assert meta_fo["green_calls"] == [(64, -1)]
    assert pf_failopen._one_wave_combine_stream is pf_failopen._one_wave_dispatch_stream
    assert pf_failopen._one_wave_combine_green_sms is None

    # 5. Expert pipeline takes precedence when both envs are set.
    pf_ep, handles_ep, _ = _run_all2all_utils_1wave(
        monkeypatch,
        split_combine_env="1",
        combine_sms_env="80",
        expert_pipeline_env="1",
    )
    assert pf_ep.supports_expert_pipeline() is True
    assert pf_ep.supports_single_wave_split_shared() is False
    assert len(handles_ep) == 2


# ---------------------------------------------------------------------------
# 3. cuda_green_ctx.maybe_create_comm_only_green_stream
# ---------------------------------------------------------------------------


def test_cuda_green_ctx_comm_only_green_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cuda_green_ctx.reset_comm_compute_green_ctx_cache()
    monkeypatch.setattr(cuda_green_ctx.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev: SimpleNamespace(multi_processor_count=188, major=12, minor=0),
    )

    driver_calls: list[str] = []

    class _FakeRes:
        def __init__(self, count: int) -> None:
            self.sm = SimpleNamespace(smCount=count)

    class _FakeDriver:
        CUdevResourceType = SimpleNamespace(CU_DEV_RESOURCE_TYPE_SM=1)
        CUgreenCtxCreate_flags = SimpleNamespace(CU_GREEN_CTX_DEFAULT_STREAM=1)
        CUstream_flags = SimpleNamespace(CU_STREAM_NON_BLOCKING=1)

        @staticmethod
        def cuDeviceGet(idx: int):
            driver_calls.append(f"cuDeviceGet:{idx}")
            return (0, 100 + idx)

        @staticmethod
        def cuDeviceGetDevResource(_dev, _rtype):
            driver_calls.append("cuDeviceGetDevResource")
            return (0, _FakeRes(188))

        @staticmethod
        def cuDevSmResourceSplitByCount(nb, _res, _flags, min_count):
            driver_calls.append(f"split:{nb}:{min_count}")
            return (0, [_FakeRes(min_count)], 1, _FakeRes(188 - min_count))

        @staticmethod
        def cuDevResourceGenerateDesc(_res_list, _cnt):
            driver_calls.append("gen_desc")
            return (0, "desc")

        @staticmethod
        def cuGreenCtxCreate(_desc, _dev, _flags):
            driver_calls.append("ctx_create")
            return (0, 777)

        @staticmethod
        def cuGreenCtxStreamCreate(_ctx, _flags, prio):
            driver_calls.append(f"stream_create:{prio}")
            return (0, 888)

        @staticmethod
        def cuStreamDestroy(_s):
            driver_calls.append("stream_destroy")
            return (0,)

        @staticmethod
        def cuGreenCtxDestroy(_c):
            driver_calls.append("ctx_destroy")
            return (0,)

    import sys
    import types

    fake_cuda_mod = types.ModuleType("cuda")
    fake_bindings_mod = types.ModuleType("cuda.bindings")
    fake_bindings_mod.driver = _FakeDriver  # type: ignore[attr-defined]
    fake_cuda_mod.bindings = fake_bindings_mod  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "cuda", fake_cuda_mod)
    monkeypatch.setitem(sys.modules, "cuda.bindings", fake_bindings_mod)
    monkeypatch.setitem(sys.modules, "cuda.bindings.driver", _FakeDriver)  # type: ignore[arg-type]

    class _FakeExtStream:
        def __init__(self, ptr: int, device: Any) -> None:
            self.ptr = ptr
            self.device = device

    monkeypatch.setattr(torch.cuda, "ExternalStream", _FakeExtStream)

    # Request 60 SMs on SM120 -> aligned up to 64 SMs (multiple of 8).
    res1 = cuda_green_ctx.maybe_create_comm_only_green_stream(
        60, device=0, comm_priority=-1
    )
    assert res1 is not None
    stream1, sms1 = res1
    assert sms1 == 64
    assert stream1.ptr == 888
    assert "split:1:64" in driver_calls
    assert "stream_create:-1" in driver_calls
    # Global compute/comm GreenCtx cache MUST remain untouched!
    assert cuda_green_ctx.get_comm_compute_green_ctx(0) is None

    # Second call hits cache with zero driver calls.
    before_len = len(driver_calls)
    res2 = cuda_green_ctx.maybe_create_comm_only_green_stream(
        64, device=0, comm_priority=-1
    )
    assert res2 == (stream1, 64)
    assert len(driver_calls) == before_len

    # Driver error during stream creation cleans up green_ctx and fails open to None.
    def _fail_stream(_ctx, _flags, _prio):
        return (915, 0)

    monkeypatch.setattr(
        _FakeDriver, "cuGreenCtxStreamCreate", staticmethod(_fail_stream)
    )
    res3 = cuda_green_ctx.maybe_create_comm_only_green_stream(
        72, device=0, comm_priority=-1
    )
    assert res3 is None
    assert "ctx_destroy" in driver_calls
    cuda_green_ctx.reset_comm_compute_green_ctx_cache()


# ---------------------------------------------------------------------------
# 4. End-to-end 1-Wave split-shared-combine timeline, 0-ULP parity, fallback & CG
# ---------------------------------------------------------------------------


def _build_1wave_e2e_harness(
    monkeypatch: pytest.MonkeyPatch,
    *,
    num_tokens: int = 12,
    hidden_size: int = 128,
    routed_hidden: int = 128,
    shared_intermediate: int = 64,
    top_k: int = 16,
    local_num_experts: int = 4,
    num_ranks: int = 2,
    hidden_act: str = "situ",
    raw_mxfp8_dispatch: bool = False,
    one_wave_split_shared: bool = True,
    separate_combine_stream: bool = False,
    shard_sequence_parallel: bool = False,
    tp_reduce_shared: bool = False,
    plain_unsplittable_shared: bool = False,
    down_proj_raises: Exception | None = None,
    use_cuda_like: bool = True,
) -> SimpleNamespace:
    timeline: list[tuple[str, str]] = []
    cur_stream = ["compute"]
    dispatch_seen_out: list[Any] = []
    created_events: list[Any] = []
    created_streams: list[Any] = []
    _CudaLikeTensor.record_stream_calls = []

    class _FakeStream:
        def __init__(self, name: str) -> None:
            self.name = name

        def wait_event(self, ev: Any) -> None:
            timeline.append((self.name, f"wait:{ev.name}"))

    class _FakeEvent:
        def __init__(self, name: str) -> None:
            self.name = name

        def record(self, stream: Any) -> None:
            timeline.append((stream.name, f"record:{self.name}"))

    @contextmanager
    def _fake_stream_ctx(stream: Any):
        prev = cur_stream[0]
        cur_stream[0] = stream.name
        try:
            yield
        finally:
            cur_stream[0] = prev

    def _track_event(*args: Any, **kwargs: Any) -> Any:
        ev = _FakeEvent(f"dyn_ev_{len(created_events)}")
        created_events.append(ev)
        return ev

    def _track_stream(*args: Any, **kwargs: Any) -> Any:
        s = _FakeStream(f"dyn_stream_{len(created_streams)}")
        created_streams.append(s)
        return s

    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_MAX_TOP_K", str(max(8, top_k)))
    monkeypatch.setattr(rdma_mod, "current_stream", lambda: compute_s)
    monkeypatch.setattr(rdma_mod, "_is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "stream", _fake_stream_ctx)
    monkeypatch.setattr(torch.cuda, "Event", _track_event)
    monkeypatch.setattr(torch.cuda, "Stream", _track_stream)
    monkeypatch.setattr(rdma_mod.current_platform, "is_cuda", lambda: False)
    monkeypatch.setattr(
        rdma_mod,
        "_quantize_mxfp8_packed",
        lambda x: (
            x.as_subclass(torch.Tensor).to(torch.float8_e4m3fn),
            torch.ones(
                (x.shape[0], x.shape[1] // 128), dtype=torch.int32, device=x.device
            ),
        ),
    )

    compute_s = _FakeStream("compute")
    disp_s = _FakeStream("dispatch_comm")
    comb_s = _FakeStream("combine_green") if separate_combine_stream else disp_s

    # Make isinstance(fake_stream, torch.cuda.Stream) True so _record_stream_cg_safe
    # exercises its in_cudagraph_capture_or_warmup() gate.
    monkeypatch.setattr(torch.cuda, "Stream", _FakeStream)

    cap = 32
    total_experts = local_num_experts * num_ranks

    class _FakeBuf:
        def __init__(self) -> None:
            self.communication_dtype = "bf16"
            self.dispatch_dtype = "raw" if raw_mxfp8_dispatch else "bf16"
            self.dispatch_layout = (
                SimpleNamespace(
                    data_bytes=routed_hidden, scale_bytes=routed_hidden // 32
                )
                if raw_mxfp8_dispatch
                else None
            )
            self.combine_reduction = "fp32"
            self.num_max_dispatch_tokens_per_rank = cap
            self.num_experts = total_experts
            self.num_ranks = num_ranks
            self.hidden = routed_hidden
            self.device = torch.device("cpu")

        def dispatch(
            self,
            x: torch.Tensor,
            topk_ids: torch.Tensor,
            *,
            out: Any = None,
            return_recv_hook: bool = False,
            **kw: Any,
        ) -> Any:
            timeline.append((cur_stream[0], "dispatch"))
            dispatch_seen_out.append(out)
            x_base = x.as_subclass(torch.Tensor)
            # Deterministic synthetic routed buffer keyed by x_base.
            if out is not None:
                data, scales, counts = out[0], out[1], out[2]
                data.zero_()
                data[0, : x_base.shape[0]].copy_(x_base.to(data.dtype))
                counts.zero_()
                counts[0] = x_base.shape[0]
            else:
                data = torch.zeros(
                    (local_num_experts, num_ranks * cap, routed_hidden),
                    dtype=x_base.dtype,
                )
                data[0, : x_base.shape[0]].copy_(x_base)
                scales = None
                counts = torch.zeros(local_num_experts, dtype=torch.int32)
                counts[0] = x_base.shape[0]
            return SimpleNamespace(
                data=_as_cuda_like(data) if use_cuda_like else data,
                scales=(
                    (_as_cuda_like(scales) if use_cuda_like else scales)
                    if scales is not None
                    else None
                ),
                counts=_as_cuda_like(counts) if use_cuda_like else counts,
                handle=SimpleNamespace(
                    tag="h0", _combine_plan=SimpleNamespace(tensors=())
                ),
                recv_hook=(lambda: None) if return_recv_hook else None,
            )

        def combine(
            self,
            expert_out: torch.Tensor,
            handle: Any,
            *,
            out: torch.Tensor,
            topk_idx: torch.Tensor | None = None,
            topk_weights: torch.Tensor | None = None,
            return_recv_hook: bool = False,
            accumulate: bool = False,
            **kw: Any,
        ) -> Any:
            timeline.append((cur_stream[0], "combine"))
            eo = expert_out.as_subclass(torch.Tensor)
            m = out.shape[0]
            w_sum = (
                topk_weights.as_subclass(torch.Tensor).sum(dim=-1, keepdim=True)
                if topk_weights is not None
                else torch.ones((m, 1), dtype=torch.float32)
            )
            val = (eo[0, :m].to(torch.float32) * w_sum).to(out.dtype)
            if accumulate:
                out.as_subclass(torch.Tensor).add_(val)
            else:
                out.as_subclass(torch.Tensor).copy_(val)
            return SimpleNamespace(
                recv_hook=(lambda: None) if return_recv_hook else None
            )

    class _FakeFusedExperts(mk.FusedMoEExpertsModular):
        @staticmethod
        def _supports_current_device() -> bool:
            return True

        @staticmethod
        def _supports_no_act_and_mul() -> bool:
            return True

        @staticmethod
        def _supports_quant_scheme(
            *args: Any, **kwargs: Any
        ) -> tuple[bool, str | None]:
            return True, None

        @staticmethod
        def _supports_activation(activation: MoEActivation) -> bool:
            return True

        @staticmethod
        def _supports_parallel_config(
            moe_parallel_config: FusedMoEParallelConfig,
        ) -> bool:
            return True

        def __init__(self) -> None:
            self.moe_config = _make_moe_config(
                num_experts=total_experts,
                local_experts=local_num_experts,
                hidden_dim=routed_hidden,
                top_k=top_k,
                ep_size=num_ranks,
            )
            self.quant_config = FUSED_MOE_UNQUANTIZED_CONFIG
            self._expects_unq = True

        @property
        def expects_unquantized_inputs(self) -> bool:
            return self._expects_unq

        def activation_format(self) -> mk.FusedMoEActivationFormat:
            return mk.FusedMoEActivationFormat.BatchedExperts

        def supports_expert_map(self) -> bool:
            return False

        def supports_chunking(self) -> bool:
            return True

        def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
            return TopKWeightAndReduceDelegate()

        def workspace_shapes(
            self,
            M: int,
            N: int,
            K: int,
            topk: int,
            global_num_experts: int,
            local_num_experts: int,
            expert_tokens_meta: mk.ExpertTokensMetadata | None,
            activation: MoEActivation,
        ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
            shape = (local_num_experts, num_ranks * cap, routed_hidden)
            return (shape, shape, shape)

        def apply(
            self,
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
            expert_tokens_meta: mk.ExpertTokensMetadata | None,
            apply_router_weight_on_input: bool,
        ) -> None:
            timeline.append((cur_stream[0], "routed_experts"))
            hs = hidden_states.as_subclass(torch.Tensor).to(output.dtype)
            # Deterministic non-trivial transform on expert 0 rows.
            scale = w1[0, 0, 0].to(torch.float32) + w2[0, 0, 0].to(torch.float32)
            transformed = (hs.to(torch.float32) * (1.0 + scale * 0.1)).to(output.dtype)
            output.as_subclass(torch.Tensor).copy_(transformed)

    def _on_gate_up(_x: Any) -> None:
        timeline.append((cur_stream[0], "shared_gate_up_act"))

    def _on_down(_x: Any) -> None:
        timeline.append((cur_stream[0], "shared_down_proj"))
        if down_proj_raises is not None:
            raise down_proj_raises

    if plain_unsplittable_shared:

        class _PlainShared(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.inner = _make_kimi_mlp(
                    hidden_size=hidden_size,
                    intermediate_size=shared_intermediate,
                    hidden_act=hidden_act,
                    on_gate_up=_on_gate_up,
                    on_down=_on_down,
                )

            def forward(self, x: Any) -> torch.Tensor:
                return self.inner(x)

        shared_layer: nn.Module = _PlainShared()
    else:
        shared_layer = _make_kimi_mlp(
            hidden_size=hidden_size,
            intermediate_size=shared_intermediate,
            hidden_act=hidden_act,
            shard_sequence_parallel=shard_sequence_parallel,
            tp_size=8 if tp_reduce_shared else 1,
            reduce_results=tp_reduce_shared,
            on_gate_up=_on_gate_up,
            on_down=_on_down,
        )

    buf = _FakeBuf()
    # Allow test routed_hidden (e.g. 128) in SUPPORTED_HIDDEN_SIZES.
    monkeypatch.setattr(
        FlashInferRdmaPrepareAndFinalize,
        "SUPPORTED_HIDDEN_SIZES",
        (routed_hidden, *FlashInferRdmaPrepareAndFinalize.SUPPORTED_HIDDEN_SIZES),
    )

    pf = FlashInferRdmaPrepareAndFinalize(
        buffers=buf,
        max_tokens_per_rank=cap,
        num_dispatchers=num_ranks,
        one_wave_split_shared=one_wave_split_shared,
        one_wave_dispatch_stream=disp_s if one_wave_split_shared else None,  # type: ignore[arg-type]
        one_wave_combine_stream=comb_s if one_wave_split_shared else None,  # type: ignore[arg-type]
        one_wave_combine_green_sms=80 if separate_combine_stream else None,
        dispatch_out_cache={},
    )
    # Pre-install named fake events (simulating __init__ CUDA pre-allocation).
    pf._ev_prep_done = _FakeEvent("ev_prep_done")  # type: ignore[assignment]
    pf._ev_wave_d = [_FakeEvent("ev_d0")]  # type: ignore[list-item]
    pf._ev_wave_moe = [_FakeEvent("ev_moe0")]  # type: ignore[list-item]
    pf._ev_wave_c = [_FakeEvent("ev_c0")]  # type: ignore[list-item]

    experts = _FakeFusedExperts()
    kernel = mk.FusedMoEKernelModularImpl(pf, experts)

    # Disable aux stream so SharedExperts runs MK_INTERNAL_OVERLAPPED when
    # prefers_multi_stream_shared_experts() is False (or in OFF baseline).
    monkeypatch.setenv("VLLM_DISABLE_SHARED_EXPERTS_STREAM", "1")
    shared_wrapper = SharedExperts(
        layer=shared_layer,
        moe_config=experts.moe_config,
        enable_dbo=False,
        mk_can_overlap_shared_experts=lambda: pf.supports_async(),
        mk_prefers_multi_stream_shared_experts=lambda: (
            pf.prefers_multi_stream_shared_experts()
        ),
    )

    return SimpleNamespace(
        pf=pf,
        kernel=kernel,
        shared_wrapper=shared_wrapper,
        shared_layer=shared_layer,
        timeline=timeline,
        dispatch_seen_out=dispatch_seen_out,
        created_events=created_events,
        created_streams=created_streams,
        compute_s=compute_s,
        disp_s=disp_s,
        comb_s=comb_s,
    )


@pytest.mark.parametrize("hidden_act", ["situ", "silu"])
@pytest.mark.parametrize("use_quant_shared_in", [False, True])
@pytest.mark.parametrize("separate_combine_stream", [False, True])
@pytest.mark.parametrize("latent_moe", [True, False])
def test_1wave_split_shared_timeline_and_0ulp_parity(
    monkeypatch: pytest.MonkeyPatch,
    hidden_act: str,
    use_quant_shared_in: bool,
    separate_combine_stream: bool,
    latent_moe: bool,
) -> None:
    num_tokens = 12
    hidden_size = 256 if latent_moe else 128
    routed_hidden = 128
    top_k = 16
    local_experts = 4
    num_ranks = 2

    gen = torch.Generator().manual_seed(4242)
    a1_cpu = (torch.randn((num_tokens, routed_hidden), generator=gen) * 0.25).to(
        torch.bfloat16
    )
    shared_bf16 = (
        (torch.randn((num_tokens, hidden_size), generator=gen) * 0.25).to(
            torch.bfloat16
        )
        if latent_moe
        else a1_cpu
    )
    w1 = torch.full((local_experts, 16, routed_hidden), 0.5, dtype=torch.bfloat16)
    w2 = torch.full((local_experts, routed_hidden, 8), 0.25, dtype=torch.bfloat16)
    topk_ids = torch.randint(
        0,
        local_experts * num_ranks,
        (num_tokens, top_k),
        generator=gen,
        dtype=torch.int32,
    )
    topk_weights = torch.softmax(
        torch.randn((num_tokens, top_k), generator=gen), dim=-1
    ).to(torch.float32)

    shared_in_base: torch.Tensor | QuantizedActivation
    if use_quant_shared_in:
        q_data = shared_bf16.to(torch.float8_e4m3fn)
        q_scale = torch.ones((num_tokens, hidden_size // 32), dtype=torch.uint8)
        shared_in_base = QuantizedActivation(
            data=q_data,
            scale=q_scale,
            orig_dtype=torch.bfloat16,
            orig_shape=shared_bf16.shape,
            quant_key=kMxfp8Dynamic,
        )
    else:
        shared_in_base = shared_bf16

    # --- Reference baseline (one_wave_split_shared=False) ---
    ref = _build_1wave_e2e_harness(
        monkeypatch,
        num_tokens=num_tokens,
        hidden_size=hidden_size,
        routed_hidden=routed_hidden,
        top_k=top_k,
        local_num_experts=local_experts,
        num_ranks=num_ranks,
        hidden_act=hidden_act,
        one_wave_split_shared=False,
    )
    ref_routed = ref.kernel.apply(
        hidden_states=_as_cuda_like(a1_cpu.clone()),
        w1=w1,
        w2=w2,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        activation=MoEActivation.SILU,
        global_num_experts=local_experts * num_ranks,
        shared_experts=ref.shared_wrapper,
        shared_experts_input=shared_in_base,
    )
    ref_shared = ref.shared_wrapper.output

    # --- Candidate (one_wave_split_shared=True) ---
    cand = _build_1wave_e2e_harness(
        monkeypatch,
        num_tokens=num_tokens,
        hidden_size=hidden_size,
        routed_hidden=routed_hidden,
        top_k=top_k,
        local_num_experts=local_experts,
        num_ranks=num_ranks,
        hidden_act=hidden_act,
        one_wave_split_shared=True,
        separate_combine_stream=separate_combine_stream,
    )
    cand_routed = cand.kernel.apply(
        hidden_states=_as_cuda_like(a1_cpu.clone()),
        w1=w1,
        w2=w2,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        activation=MoEActivation.SILU,
        global_num_experts=local_experts * num_ranks,
        shared_experts=cand.shared_wrapper,
        shared_experts_input=shared_in_base,
    )
    cand_shared = cand.shared_wrapper.output

    # 1. Exact 0-ULP bit-for-bit parity (routed, shared, and transform merge).
    assert torch.equal(
        cand_routed.as_subclass(torch.Tensor), ref_routed.as_subclass(torch.Tensor)
    )
    assert torch.equal(
        cand_shared.as_subclass(torch.Tensor), ref_shared.as_subclass(torch.Tensor)
    )
    if latent_moe:
        up_proj = _MockLinear(routed_hidden, hidden_size, seed=777)
        xform = KimiRoutedOutputTransform(norm=None, up_proj=up_proj)  # type: ignore[arg-type]
        ref_merged = xform(
            ref_routed.as_subclass(torch.Tensor),
            residual=ref_shared.as_subclass(torch.Tensor).clone(),
        )
        cand_merged = xform(
            cand_routed.as_subclass(torch.Tensor),
            residual=cand_shared.as_subclass(torch.Tensor).clone(),
        )
        assert torch.equal(cand_merged, ref_merged)

    # 2. Exact stream/event timeline order:
    #    dispatch || shared_gate_up_act -> wait(ev_d0) -> routed_experts
    #    (full SM on compute) -> record(ev_moe0) ->
    #    combine_stream(wait(ev_moe0), combine, record(ev_c0)) ->
    #    compute(shared_down_proj) -> compute(wait(ev_c0))
    comb_name = "combine_green" if separate_combine_stream else "dispatch_comm"
    tl = cand.timeline
    assert tl == [
        ("compute", "record:ev_prep_done"),
        ("dispatch_comm", "wait:ev_prep_done"),
        ("dispatch_comm", "dispatch"),
        ("dispatch_comm", "record:ev_d0"),
        ("compute", "shared_gate_up_act"),
        ("compute", "wait:ev_d0"),
        ("compute", "routed_experts"),
        ("compute", "record:ev_moe0"),
        (comb_name, "wait:ev_moe0"),
        (comb_name, "combine"),
        (comb_name, "record:ev_c0"),
        ("compute", "shared_down_proj"),
        ("compute", "wait:ev_c0"),
    ]
    # Persistent dispatch_out must be passed to avoid comm-stream CG allocations.
    assert cand.dispatch_seen_out[0] is not None


def test_1wave_split_shared_prequantized_mxfp8_routed_input(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify compatibility with `!66` overlap
    (`VLLM_KIMI_K3_OVERLAP_TOPK_QUANT_WITH_DOWN_PROJ=1`, pre-quantized MXFP8
    `QuantizedActivation` passed as `hidden_states`)."""
    monkeypatch.setenv("VLLM_KIMI_K3_OVERLAP_TOPK_QUANT_WITH_DOWN_PROJ", "1")
    num_tokens = 8
    hidden_size = 256
    routed_hidden = 128
    top_k = 16
    local_experts = 4
    num_ranks = 2

    gen = torch.Generator().manual_seed(99)
    a1_q = (torch.randn((num_tokens, routed_hidden), generator=gen) * 0.25).to(
        torch.float8_e4m3fn
    )
    a1_scale = torch.ones((num_tokens, routed_hidden // 128), dtype=torch.int32)
    shared_bf16 = (torch.randn((num_tokens, hidden_size), generator=gen) * 0.25).to(
        torch.bfloat16
    )
    w1 = torch.full((local_experts, 16, routed_hidden), 0.5, dtype=torch.bfloat16)
    w2 = torch.full((local_experts, routed_hidden, 8), 0.25, dtype=torch.bfloat16)
    topk_ids = torch.randint(
        0,
        local_experts * num_ranks,
        (num_tokens, top_k),
        generator=gen,
        dtype=torch.int32,
    )
    topk_weights = torch.softmax(
        torch.randn((num_tokens, top_k), generator=gen), dim=-1
    ).to(torch.float32)

    q_routed = QuantizedActivation(
        data=_as_cuda_like(a1_q),
        scale=_as_cuda_like(a1_scale),
        orig_dtype=torch.bfloat16,
        orig_shape=torch.Size((num_tokens, routed_hidden)),
        quant_key=kMxfp8Dynamic,
    )

    cand = _build_1wave_e2e_harness(
        monkeypatch,
        num_tokens=num_tokens,
        hidden_size=hidden_size,
        routed_hidden=routed_hidden,
        top_k=top_k,
        local_num_experts=local_experts,
        num_ranks=num_ranks,
        raw_mxfp8_dispatch=True,
        one_wave_split_shared=True,
    )
    monkeypatch.setattr(cand.kernel, "input_quant_key", lambda: kMxfp8Dynamic)
    assert cand.pf.supports_prequantized_input() is True

    out = cand.kernel.apply(
        hidden_states=q_routed,
        w1=w1,
        w2=w2,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        activation=MoEActivation.SILU,
        global_num_experts=local_experts * num_ranks,
        shared_experts=cand.shared_wrapper,
        shared_experts_input=shared_bf16,
    )
    shared_out = cand.shared_wrapper.output
    assert out.shape == (num_tokens, routed_hidden)
    assert shared_out.shape == (num_tokens, hidden_size)
    assert ("compute", "shared_gate_up_act") in cand.timeline
    assert ("dispatch_comm", "combine") in cand.timeline
    assert ("compute", "shared_down_proj") in cand.timeline


@pytest.mark.parametrize(
    "case",
    [
        "shard_sp_no_overlap",
        "tp_reduce_unsplittable",
        "plain_mlp_unsplittable",
        "cpu_non_cuda",
    ],
)
def test_1wave_split_shared_safe_fallbacks(
    monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    num_tokens = 8
    hidden_size = 128
    top_k = 16
    local_experts = 4
    num_ranks = 2

    gen = torch.Generator().manual_seed(555)
    a1_cpu = (torch.randn((num_tokens, hidden_size), generator=gen) * 0.25).to(
        torch.bfloat16
    )
    w1 = torch.full((local_experts, 16, hidden_size), 0.5, dtype=torch.bfloat16)
    w2 = torch.full((local_experts, hidden_size, 8), 0.25, dtype=torch.bfloat16)
    topk_ids = torch.randint(
        0,
        local_experts * num_ranks,
        (num_tokens, top_k),
        generator=gen,
        dtype=torch.int32,
    )
    topk_weights = torch.softmax(
        torch.randn((num_tokens, top_k), generator=gen), dim=-1
    ).to(torch.float32)

    is_cuda = case != "cpu_non_cuda"
    h = _build_1wave_e2e_harness(
        monkeypatch,
        num_tokens=num_tokens,
        hidden_size=hidden_size,
        routed_hidden=hidden_size,
        top_k=top_k,
        local_num_experts=local_experts,
        num_ranks=num_ranks,
        one_wave_split_shared=True,
        shard_sequence_parallel=(case == "shard_sp_no_overlap"),
        tp_reduce_shared=(case == "tp_reduce_unsplittable"),
        plain_unsplittable_shared=(case == "plain_mlp_unsplittable"),
        use_cuda_like=is_cuda,
    )

    x_in = _as_cuda_like(a1_cpu.clone()) if is_cuda else a1_cpu.clone()
    out = h.kernel.apply(
        hidden_states=x_in,
        w1=w1,
        w2=w2,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        activation=MoEActivation.SILU,
        global_num_experts=local_experts * num_ranks,
        shared_experts=h.shared_wrapper,
        shared_experts_input=a1_cpu,
    )
    assert out.shape == (num_tokens, hidden_size)

    if case == "shard_sp_no_overlap":
        # NO_OVERLAP: inline dispatch -> routed -> combine (zero cross-stream events).
        assert h.timeline == [
            ("compute", "dispatch"),
            ("compute", "routed_experts"),
            ("compute", "combine"),
        ]
    elif case in ("tp_reduce_unsplittable", "plain_mlp_unsplittable"):
        # Unsplittable MK_INTERNAL_OVERLAPPED: overlaps whole shared_experts
        # inside dispatch_comm, then inline combine on compute (no combine fork).
        assert h.timeline == [
            ("compute", "record:ev_prep_done"),
            ("dispatch_comm", "wait:ev_prep_done"),
            ("dispatch_comm", "dispatch"),
            ("dispatch_comm", "record:ev_d0"),
            ("compute", "shared_gate_up_act"),
            ("compute", "shared_down_proj"),
            ("compute", "wait:ev_d0"),
            ("compute", "routed_experts"),
            ("compute", "combine"),
        ]
        assert h.shared_wrapper.output.shape == (num_tokens, hidden_size)
    else:
        # Pure CPU: sequential inline execution with zero stream forks.
        assert h.timeline == [
            ("compute", "dispatch"),
            ("compute", "shared_gate_up_act"),
            ("compute", "shared_down_proj"),
            ("compute", "routed_experts"),
            ("compute", "combine"),
        ]
        assert h.shared_wrapper.output.shape == (num_tokens, hidden_size)


def test_1wave_split_shared_cudagraph_capture_warmup_safety(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    num_tokens = 8
    hidden_size = 128
    top_k = 16
    local_experts = 4
    num_ranks = 2

    gen = torch.Generator().manual_seed(777)
    a1_cpu = (torch.randn((num_tokens, hidden_size), generator=gen) * 0.25).to(
        torch.bfloat16
    )
    w1 = torch.full((local_experts, 16, hidden_size), 0.5, dtype=torch.bfloat16)
    w2 = torch.full((local_experts, hidden_size, 8), 0.25, dtype=torch.bfloat16)
    topk_ids = torch.randint(
        0,
        local_experts * num_ranks,
        (num_tokens, top_k),
        generator=gen,
        dtype=torch.int32,
    )
    topk_weights = torch.softmax(
        torch.randn((num_tokens, top_k), generator=gen), dim=-1
    ).to(torch.float32)

    h = _build_1wave_e2e_harness(
        monkeypatch,
        num_tokens=num_tokens,
        hidden_size=hidden_size,
        routed_hidden=hidden_size,
        top_k=top_k,
        local_num_experts=local_experts,
        num_ranks=num_ranks,
        one_wave_split_shared=True,
    )

    # Eager call populates persistent dispatch_out and exercises record_stream.
    eager_routed = h.kernel.apply(
        hidden_states=_as_cuda_like(a1_cpu.clone()),
        w1=w1,
        w2=w2,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        activation=MoEActivation.SILU,
        global_num_experts=local_experts * num_ranks,
        shared_experts=h.shared_wrapper,
        shared_experts_input=a1_cpu,
    )
    eager_shared = h.shared_wrapper.output
    eager_timeline = list(h.timeline)
    eager_out_tuple = h.dispatch_seen_out[0]
    assert eager_out_tuple is not None
    assert len(_CudaLikeTensor.record_stream_calls) > 0

    # Inside cudagraph_capture_warmup(FULL): zero record_stream, zero dynamic
    # Event/Stream creation, identical dispatch_out object reuse, 0-ULP parity.
    h.timeline.clear()
    _CudaLikeTensor.record_stream_calls.clear()
    with cudagraph_capture_warmup(CUDAGraphMode.FULL):
        cg_routed = h.kernel.apply(
            hidden_states=_as_cuda_like(a1_cpu.clone()),
            w1=w1,
            w2=w2,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            activation=MoEActivation.SILU,
            global_num_experts=local_experts * num_ranks,
            shared_experts=h.shared_wrapper,
            shared_experts_input=a1_cpu,
        )
        cg_shared = h.shared_wrapper.output

    assert _CudaLikeTensor.record_stream_calls == []
    assert h.created_events == []
    assert h.created_streams == []
    assert h.timeline == eager_timeline
    assert h.dispatch_seen_out[1] is eager_out_tuple
    assert torch.equal(
        cg_routed.as_subclass(torch.Tensor), eager_routed.as_subclass(torch.Tensor)
    )
    assert torch.equal(
        cg_shared.as_subclass(torch.Tensor), eager_shared.as_subclass(torch.Tensor)
    )


def test_1wave_split_shared_exception_joins_inflight_combine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    num_tokens = 8
    hidden_size = 128
    top_k = 16
    local_experts = 4
    num_ranks = 2

    gen = torch.Generator().manual_seed(1234)
    a1_cpu = (torch.randn((num_tokens, hidden_size), generator=gen) * 0.25).to(
        torch.bfloat16
    )
    w1 = torch.full((local_experts, 16, hidden_size), 0.5, dtype=torch.bfloat16)
    w2 = torch.full((local_experts, hidden_size, 8), 0.25, dtype=torch.bfloat16)
    topk_ids = torch.randint(
        0,
        local_experts * num_ranks,
        (num_tokens, top_k),
        generator=gen,
        dtype=torch.int32,
    )
    topk_weights = torch.softmax(
        torch.randn((num_tokens, top_k), generator=gen), dim=-1
    ).to(torch.float32)

    h = _build_1wave_e2e_harness(
        monkeypatch,
        num_tokens=num_tokens,
        hidden_size=hidden_size,
        routed_hidden=hidden_size,
        top_k=top_k,
        local_num_experts=local_experts,
        num_ranks=num_ranks,
        one_wave_split_shared=True,
        down_proj_raises=RuntimeError("boom in down_proj"),
    )

    with pytest.raises(RuntimeError, match="boom in down_proj"):
        h.kernel.apply(
            hidden_states=_as_cuda_like(a1_cpu.clone()),
            w1=w1,
            w2=w2,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            activation=MoEActivation.SILU,
            global_num_experts=local_experts * num_ranks,
            shared_experts=h.shared_wrapper,
            shared_experts_input=a1_cpu,
        )
    # In-flight combine stream MUST be joined on compute_stream in finally!
    assert h.timeline[-1] == ("compute", "wait:ev_c0")
