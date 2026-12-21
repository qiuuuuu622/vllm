# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for zero-weight-bloat SM120 4D Decode communication overlap
(`VLLM_FLASHINFER_RDMA_1WAVE_SHARED_OVERLAP_MODE` in {off, combine, split} and
`VLLM_FLASHINFER_RDMA_1WAVE_DISPATCH_SMS`).

Verifies:
1. Env registration (`vllm/envs.py`, `vllm/envs_compile_factors.py`), strict
   default OFF zero-drift semantics, mode normalization/validation, and
   `#67` Rule #3 AST audit (zero bare `is_current_stream_capturing()` in all
   new/modified paths).
2. `all2all_utils.py` 1-wave wiring for `"combine"` (uncontended full-SM
   dispatch + auto-capped `combine_num_sms=64` + optional comm-only GreenCtx)
   and `"split"` (auto-capped `dispatch_num_sms=30` + `combine_num_sms=64` +
   explicit overrides) plus mutual exclusion with expert/chunk pipelines & DBO.
3. Deadlock-freedom SM co-residency guard
   (`_comm_op_safe_for_sp_collective_overlap`): guarantees
   `worst_case_rdma_ctas + 64 <= device_num_sms` before overlapping any
   intra-node TP PCIe IPC collective (`sp_all_gather` / `sp_reduce_scatter`).
4. `SharedExperts` & `KimiMLP` SP-sharded (`shard_sequence_parallel=True`)
   overlap and split contracts — OFF=0 drift, ON forces
   `MK_INTERNAL_OVERLAPPED` on the primary compute stream (never `aux_stream`),
   and split is 0-ULP identical to `KimiMLP.forward()` with both BF16
   `sp_all_gather` and `!71` `VLLM_KIMI_K3_SM120_SP_AG_MXFP8=1`.
5. End-to-end stream/event happens-before proofs, 0-ULP bit-exact parity,
   `!71` SP-AG MXFP8 + `!66` pre-quantized MXFP8 routed input compatibility,
   unsafe-SM degradation & storage-alias safety, CUDA Graph warmup/capture
   parity (`in_cudagraph_capture_or_warmup()`), and exception-safe join.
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
    _DEFAULT_1WAVE_SP_COMBINE_SMS,
    _DEFAULT_1WAVE_SP_DISPATCH_SMS,
    FlashInferRdmaPrepareAndFinalize,
    resolve_1wave_shared_overlap_mode,
)
from vllm.model_executor.layers.fused_moe.runner.shared_experts import (
    SharedExperts,
    SharedExpertsOrder,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceDelegate,
)
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.models.kimi_k3.nvidia import model as kimi_model_mod
from vllm.models.kimi_k3.nvidia.model import KimiMLP, KimiRoutedOutputTransform
from vllm.models.kimi_k3.nvidia.ops import sp_ag_mxfp8 as sp_ag_mod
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
    hidden_size: int = 256,
    intermediate_size: int = 64,
    dtype: torch.dtype = torch.bfloat16,
    hidden_act: str = "situ",
    situ_beta: float = 1.0,
    situ_linear_beta: float | None = 7.0,
    shard_sequence_parallel: bool = True,
    tp_size: int = 8,
    reduce_results: bool = False,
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
        reduce_results=False if shard_sequence_parallel else reduce_results,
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
    all2all_backend: str = "flashinfer_rdma",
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
        all2all_backend=all2all_backend,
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


# ---------------------------------------------------------------------------
# 1. Env registration, validation, COMPILE_FACTORS, and #67 Rule #3 AST audit
# ---------------------------------------------------------------------------


def test_env_registration_validation_compile_factors_and_rule3_ast(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    new_envs = (
        "VLLM_FLASHINFER_RDMA_1WAVE_SHARED_OVERLAP_MODE",
        "VLLM_FLASHINFER_RDMA_1WAVE_DISPATCH_SMS",
    )
    for name in new_envs:
        monkeypatch.delenv(name, raising=False)
        assert name in envs.environment_variables, f"{name} missing from envs.py"
        assert name in COMPILE_FACTORS, f"{name} missing from COMPILE_FACTORS"
        assert name not in NOT_COMPILE_FACTORS

    # Strict opt-in defaults: OFF / 0.
    assert envs.VLLM_FLASHINFER_RDMA_1WAVE_SHARED_OVERLAP_MODE == ""
    assert resolve_1wave_shared_overlap_mode() == "off"
    assert envs.VLLM_FLASHINFER_RDMA_1WAVE_DISPATCH_SMS == 0

    for raw, expected in (
        ("", "off"),
        ("0", "off"),
        ("off", "off"),
        ("false", "off"),
        ("combine", "combine"),
        ("combine_only", "combine"),
        ("1", "combine"),
        ("COMBINE", "combine"),
        ("split", "split"),
        ("split_sp", "split"),
        ("2", "split"),
    ):
        monkeypatch.setenv("VLLM_FLASHINFER_RDMA_1WAVE_SHARED_OVERLAP_MODE", raw)
        assert resolve_1wave_shared_overlap_mode() == expected

    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_1WAVE_SHARED_OVERLAP_MODE", "bogus")
    with pytest.raises(ValueError, match="1WAVE_SHARED_OVERLAP_MODE"):
        resolve_1wave_shared_overlap_mode()

    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_1WAVE_DISPATCH_SMS", "48")
    assert envs.VLLM_FLASHINFER_RDMA_1WAVE_DISPATCH_SMS == 48
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_1WAVE_DISPATCH_SMS", "-8")
    assert envs.VLLM_FLASHINFER_RDMA_1WAVE_DISPATCH_SMS == 0
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_1WAVE_DISPATCH_SMS", "")
    assert envs.VLLM_FLASHINFER_RDMA_1WAVE_DISPATCH_SMS == 0

    # #67 Rule #3 AST audit: zero bare is_current_stream_capturing() in all
    # added / modified functions across the touched source files.
    audit_targets: list[tuple[str, set[str]]] = [
        (
            "vllm/model_executor/layers/fused_moe/prepare_finalize/flashinfer_rdma.py",
            {
                "resolve_1wave_shared_overlap_mode",
                "_tensors_storage_disjoint",
                "supports_single_wave_split_shared",
                "supports_sp_sharded_shared_overlap",
                "_resolve_device_num_sms",
                "_comm_op_safe_for_sp_collective_overlap",
                "run_single_wave_split_shared",
            },
        ),
        (
            "vllm/model_executor/layers/fused_moe/runner/shared_experts.py",
            {
                "_disable_shared_experts_overlap",
                "_determine_shared_experts_order",
                "supports_split_forward",
                "forward_gate_up_act",
                "forward_down_proj",
            },
        ),
        (
            "vllm/models/kimi_k3/nvidia/model.py",
            {
                "supports_split_forward",
                "forward_gate_up_act",
                "forward_down_proj",
            },
        ),
    ]
    for rel_path, expected_funcs in audit_targets:
        src = (_REPO_ROOT / rel_path).read_text(encoding="utf-8")
        tree = ast.parse(src)
        found: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name in expected_funcs:
                found.add(node.name)
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Attribute):
                        assert sub.attr != "is_current_stream_capturing", (
                            f"#67 Rule #3 violation in {rel_path}:{node.name}"
                        )
                    if isinstance(sub, ast.Name):
                        assert sub.id != "_is_current_stream_capturing", (
                            f"#67 Rule #3 violation in {rel_path}:{node.name}"
                        )
        assert found == expected_funcs, (
            f"Missing functions in {rel_path}: {expected_funcs - found}"
        )


# ---------------------------------------------------------------------------
# 2. all2all_utils.py wiring for combine-only, split, SM caps & mutual excl.
# ---------------------------------------------------------------------------


def _run_all2all_utils_1wave(
    monkeypatch: pytest.MonkeyPatch,
    *,
    overlap_mode_env: str | None = None,
    split_combine_env: str | None = None,
    dispatch_sms_env: str | None = None,
    combine_sms_env: str | None = None,
    combine_green_ctx_env: str | None = None,
    expert_pipeline_env: str | None = None,
    chunk_pipeline_env: str | None = None,
    comm_only_green_return: tuple[Any, int] | None = None,
    device_num_sms: int = 188,
    num_experts: int = 896,
    world_size: int = 32,
) -> tuple[FlashInferRdmaPrepareAndFinalize, list[dict[str, Any]], dict[str, Any]]:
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
    if overlap_mode_env is not None:
        monkeypatch.setenv(
            "VLLM_FLASHINFER_RDMA_1WAVE_SHARED_OVERLAP_MODE", overlap_mode_env
        )
    if split_combine_env is not None:
        monkeypatch.setenv(
            "VLLM_FLASHINFER_RDMA_1WAVE_SPLIT_SHARED_COMBINE", split_combine_env
        )
    if dispatch_sms_env is not None:
        monkeypatch.setenv("VLLM_FLASHINFER_RDMA_1WAVE_DISPATCH_SMS", dispatch_sms_env)
    if combine_sms_env is not None:
        monkeypatch.setenv("VLLM_FLASHINFER_RDMA_1WAVE_COMBINE_SMS", combine_sms_env)
    if combine_green_ctx_env is not None:
        monkeypatch.setenv(
            "VLLM_FLASHINFER_RDMA_1WAVE_COMBINE_GREEN_CTX", combine_green_ctx_env
        )
    if expert_pipeline_env is not None:
        monkeypatch.setenv("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE", expert_pipeline_env)
    if chunk_pipeline_env is not None:
        monkeypatch.setenv("VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE", chunk_pipeline_env)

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
                communication_dtype="nvfp4",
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
        max_num_tokens = 256
        hidden_dim = 3584
        num_experts = _num_experts
        num_local_experts = _num_experts // _world_size
        experts_per_token = 16
        moe_parallel_config = SimpleNamespace(
            use_passthrough_all2all=False,
            use_all2all_kernels=True,
            sp_size=8,
            dp_size=4,
            ep_size=_world_size,
            is_sequence_parallel=True,
        )

    pf = all2all_utils.maybe_make_prepare_finalize(
        _FakeMoe(),  # type: ignore[arg-type]
        quant_config=None,
        all2all_manager=_FakeA2A(),
    )
    assert isinstance(pf, FlashInferRdmaPrepareAndFinalize)
    return pf, captured_handles, meta


def test_all2all_utils_combine_only_mode_wiring(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # Default OFF: 0 drift.
    pf_off, handles_off, _ = _run_all2all_utils_1wave(monkeypatch)
    assert pf_off.supports_single_wave_split_shared() is False
    assert pf_off.supports_sp_sharded_shared_overlap() is False
    assert pf_off.prefers_multi_stream_shared_experts() is True
    assert "combine_num_sms" not in handles_off[0]
    assert "dispatch_num_sms" not in handles_off[0]

    # MODE=combine with auto-safe combine_num_sms=64 and ignored dispatch_sms.
    with caplog.at_level(logging.INFO):
        pf_comb, handles_comb, meta_comb = _run_all2all_utils_1wave(
            monkeypatch,
            overlap_mode_env="combine",
            dispatch_sms_env="48",
        )
    assert pf_comb.supports_single_wave_split_shared() is True
    assert pf_comb.supports_sp_sharded_shared_overlap() is True
    assert pf_comb.prefers_multi_stream_shared_experts() is False
    assert pf_comb._one_wave_shared_overlap_mode == "combine_only"
    assert pf_comb._one_wave_dispatch_stream is None
    assert pf_comb._one_wave_combine_stream is not None
    assert handles_comb[0]["combine_num_sms"] == _DEFAULT_1WAVE_SP_COMBINE_SMS
    assert "dispatch_num_sms" not in handles_comb[0]
    assert meta_comb["stream_calls"] == [(-1, 0)]

    # MODE=combine + explicit COMBINE_SMS=80 + COMBINE_GREEN_CTX=1.
    green_stream = SimpleNamespace(name="green_64_or_80")
    pf_g, handles_g, meta_g = _run_all2all_utils_1wave(
        monkeypatch,
        overlap_mode_env="combine",
        combine_sms_env="80",
        combine_green_ctx_env="1",
        comm_only_green_return=(green_stream, 80),
    )
    assert handles_g[0]["combine_num_sms"] == 80
    assert "dispatch_num_sms" not in handles_g[0]
    assert pf_g._one_wave_combine_stream is green_stream
    assert pf_g._one_wave_combine_green_sms == 80
    assert meta_g["green_calls"] == [(80, -1)]


def test_all2all_utils_split_mode_dispatch_sms_and_mutual_exclusion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # MODE=split auto-caps dispatch=30 and combine=64.
    pf_split, handles_split, _ = _run_all2all_utils_1wave(
        monkeypatch,
        overlap_mode_env="split",
    )
    assert pf_split.supports_single_wave_split_shared() is True
    assert pf_split.supports_sp_sharded_shared_overlap() is True
    assert pf_split._one_wave_shared_overlap_mode == "split"
    assert pf_split._one_wave_dispatch_stream is not None
    assert pf_split._one_wave_combine_stream is not None
    assert handles_split[0]["dispatch_num_sms"] == _DEFAULT_1WAVE_SP_DISPATCH_SMS
    assert handles_split[0]["combine_num_sms"] == _DEFAULT_1WAVE_SP_COMBINE_SMS

    # Explicit DISPATCH_SMS=32 + COMBINE_SMS=96 on MODE=split.
    _, handles_exp, _ = _run_all2all_utils_1wave(
        monkeypatch,
        overlap_mode_env="split",
        dispatch_sms_env="32",
        combine_sms_env="96",
    )
    assert handles_exp[0]["dispatch_num_sms"] == 32
    assert handles_exp[0]["combine_num_sms"] == 96

    # Legacy !69 flag + explicit DISPATCH_SMS=48: caps dispatch without
    # unlocking SP-sharded overlap.
    pf_legacy, handles_legacy, _ = _run_all2all_utils_1wave(
        monkeypatch,
        split_combine_env="1",
        dispatch_sms_env="48",
        combine_sms_env="64",
    )
    assert pf_legacy.supports_single_wave_split_shared() is True
    assert pf_legacy.supports_sp_sharded_shared_overlap() is False
    assert handles_legacy[0]["dispatch_num_sms"] == 48
    assert handles_legacy[0]["combine_num_sms"] == 64

    # Mutual exclusion with expert_pipeline & chunk_pipeline.
    pf_ep, _, _ = _run_all2all_utils_1wave(
        monkeypatch,
        overlap_mode_env="combine",
        expert_pipeline_env="1",
    )
    assert pf_ep.supports_expert_pipeline() is True
    assert pf_ep.supports_single_wave_split_shared() is False
    assert pf_ep.supports_sp_sharded_shared_overlap() is False

    pf_cp, _, _ = _run_all2all_utils_1wave(
        monkeypatch,
        overlap_mode_env="combine",
        chunk_pipeline_env="1",
    )
    assert pf_cp.supports_chunk_pipeline() is True
    assert pf_cp.supports_single_wave_split_shared() is False
    assert pf_cp.supports_sp_sharded_shared_overlap() is False


# ---------------------------------------------------------------------------
# 3. Deadlock-freedom SM co-residency guard
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("op", "sms", "reduction", "green_sms", "expected"),
    [
        # Combine (1 CTA/SM legacy fp32) on 188-SM SM120: ceiling = 188 - 64 = 124
        ("combine", None, "fp32", None, False),
        ("combine", 0, "fp32", None, False),
        ("combine", 64, "fp32", None, True),
        ("combine", 96, "fp32", None, True),
        ("combine", 124, "fp32", None, True),
        ("combine", 125, "fp32", None, False),
        ("combine", 180, "fp32", None, False),
        # Multi-CTA nvfp4_local_partial combine: 4 CTAs/SM
        # (__launch_bounds__(256, 4)) unless GreenCtx-confined -> <= 31 SMs safe
        ("combine", 31, "nvfp4_local_partial", None, True),
        ("combine", 32, "nvfp4_local_partial", None, False),
        ("combine", 60, "nvfp4_local_partial", None, False),
        ("combine", 64, "nvfp4_local_partial", None, False),
        ("combine", 31, "nvfp4_local_partial_planned", None, True),
        ("combine", 32, "nvfp4_local_partial_planned", None, False),
        ("combine", 64, "nvfp4_local_partial", 64, True),
        ("combine", 64, "nvfp4_local_partial", 124, True),
        ("combine", 64, "nvfp4_local_partial", 128, False),
        ("combine", 40, "nvfp4_local_partial", 140, False),
        # Dispatch rank-packet (4 CTAs/SM spread round-robin): <= 31 SMs safe
        ("dispatch", None, "fp32", None, False),
        ("dispatch", 0, "fp32", None, False),
        ("dispatch", 24, "fp32", None, True),
        ("dispatch", 30, "fp32", None, True),
        ("dispatch", 31, "fp32", None, True),
        ("dispatch", 32, "fp32", None, False),
        ("dispatch", 48, "fp32", None, False),
        ("dispatch", 60, "fp32", None, False),
        ("dispatch", 62, "fp32", None, False),
        ("dispatch", 64, "fp32", None, False),
        ("dispatch", 188, "fp32", None, False),
        ("dispatch", 64, "fp32", 32, True),
        ("dispatch", 64, "fp32", 124, True),
        ("dispatch", 64, "fp32", 128, False),
        ("dispatch", 40, "fp32", 140, False),
    ],
)
def test_sp_collective_sm_coresidency_deadlock_guard(
    op: str,
    sms: int | None,
    reduction: str,
    green_sms: int | None,
    expected: bool,
) -> None:
    buf = SimpleNamespace(
        combine_reduction=reduction,
        config=SimpleNamespace(
            dispatch_num_sms=sms if op == "dispatch" else 188,
            combine_num_sms=sms if op == "combine" else 188,
        ),
    )
    pf = FlashInferRdmaPrepareAndFinalize(
        buffers=buf,
        max_tokens_per_rank=32,
        num_dispatchers=32,
        one_wave_split_shared=True,
        one_wave_shared_overlap_mode="combine_only",
        one_wave_allow_sp_sharded_shared=True,
    )
    assert (
        pf._comm_op_safe_for_sp_collective_overlap(
            buf, op=op, device=torch.device("cpu"), green_ctx_sms=green_sms
        )
        is expected
    )


# ---------------------------------------------------------------------------
# 4. SharedExperts & KimiMLP SP-sharded contract (+ !71 SP-AG MXFP8 parity)
# ---------------------------------------------------------------------------


def test_shared_experts_sp_sharded_order_gating() -> None:
    mlp = _make_kimi_mlp(shard_sequence_parallel=True)
    x = torch.randn((4, 256), dtype=torch.bfloat16)

    # OFF (default): strictly NO_OVERLAP.
    se_off = SharedExperts(
        mlp,
        moe_config=_make_moe_config(),
        enable_dbo=False,
        mk_can_overlap_shared_experts=lambda: True,
        mk_prefers_multi_stream_shared_experts=lambda: False,
        mk_supports_sp_sharded_shared_overlap=lambda: False,
    )
    assert se_off._determine_shared_experts_order(x) == SharedExpertsOrder.NO_OVERLAP
    assert se_off.uses_mk_internal_overlap(x) is False

    # ON with flashinfer_rdma: strictly MK_INTERNAL_OVERLAPPED (never aux stream).
    se_on = SharedExperts(
        mlp,
        moe_config=_make_moe_config(all2all_backend="flashinfer_rdma"),
        enable_dbo=False,
        mk_can_overlap_shared_experts=lambda: True,
        mk_prefers_multi_stream_shared_experts=lambda: True,  # must NOT pick aux!
        mk_supports_sp_sharded_shared_overlap=lambda: True,
    )
    assert (
        se_on._determine_shared_experts_order(x)
        == SharedExpertsOrder.MK_INTERNAL_OVERLAPPED
    )
    assert se_on.uses_mk_internal_overlap(x) is True
    assert se_on.supports_split_forward(x) is False
    assert se_on.supports_split_forward(x, allow_sp_sharded=True) is True

    # Non-flashinfer_rdma backend stays NO_OVERLAP even if callback returns True.
    se_other = SharedExperts(
        mlp,
        moe_config=_make_moe_config(all2all_backend="deepep_v2"),
        enable_dbo=False,
        mk_can_overlap_shared_experts=lambda: True,
        mk_prefers_multi_stream_shared_experts=lambda: False,
        mk_supports_sp_sharded_shared_overlap=lambda: True,
    )
    assert se_other._determine_shared_experts_order(x) == SharedExpertsOrder.NO_OVERLAP


@pytest.mark.parametrize("use_sp_ag_mxfp8", [False, True])
def test_kimi_mlp_sp_sharded_split_zero_ulp_parity(
    monkeypatch: pytest.MonkeyPatch, use_sp_ag_mxfp8: bool
) -> None:
    tp_size = 4
    shard_m = 4
    hidden_size = 512
    inter_size = 64

    events: list[str] = []
    monkeypatch.setattr(
        kimi_model_mod, "get_tensor_model_parallel_world_size", lambda: tp_size
    )
    monkeypatch.setattr(
        kimi_model_mod,
        "sp_all_gather",
        lambda t: events.append("bf16_ag") or t.repeat(tp_size, 1),
    )
    monkeypatch.setattr(
        sp_ag_mod,
        "sp_all_gather",
        lambda t: events.append("mxfp8_ag") or t.repeat(tp_size, 1).contiguous(),
    )
    monkeypatch.setattr(
        kimi_model_mod,
        "sp_reduce_scatter",
        lambda t: (
            events.append("sp_rs")
            or t.view(tp_size, shard_m, hidden_size).sum(dim=0).to(t.dtype)
        ),
    )

    mlp = _make_kimi_mlp(
        hidden_size=hidden_size,
        intermediate_size=inter_size,
        shard_sequence_parallel=True,
        tp_size=tp_size,
        can_sp_ag_mxfp8=use_sp_ag_mxfp8,
        on_gate_up=lambda inp: events.append(f"gate_up:{type(inp).__name__}"),
        on_down=lambda _inp: events.append("down_proj"),
    )
    monkeypatch.setattr(mlp, "_can_sp_ag_mxfp8", lambda _x: use_sp_ag_mxfp8)

    assert mlp.supports_split_forward() is False
    assert mlp.supports_split_forward(allow_sp_sharded=True) is True

    # gemm_rs_ar disables split even with allow_sp_sharded=True.
    mlp_rs = _make_kimi_mlp(shard_sequence_parallel=True, gemm_rs_ar=object())
    assert mlp_rs.supports_split_forward(allow_sp_sharded=True) is False

    gen = torch.Generator().manual_seed(42)
    x_shard = (torch.randn((shard_m, hidden_size), generator=gen) * 0.25).to(
        torch.bfloat16
    )

    # Full forward reference.
    events.clear()
    ref_out = mlp(x_shard)
    ref_events = list(events)

    # Split forward with allow_sp_sharded=True.
    events.clear()
    mid = mlp.forward_gate_up_act(x_shard, allow_sp_sharded=True)
    phase1_events = list(events)
    events.clear()
    split_out = mlp.forward_down_proj(mid, allow_sp_sharded=True)
    phase2_events = list(events)

    assert torch.equal(split_out, ref_out)
    assert phase1_events + phase2_events == ref_events
    expected_ag = "mxfp8_ag" if use_sp_ag_mxfp8 else "bf16_ag"
    expected_in_cls = "QuantizedActivation" if use_sp_ag_mxfp8 else "Tensor"
    assert phase1_events == [expected_ag, f"gate_up:{expected_in_cls}"]
    assert phase2_events == ["down_proj", "sp_rs"]


# ---------------------------------------------------------------------------
# 5. End-to-End Stream/Event Timeline, 0-ULP Parity, !71 + !66, CG & Safety
# ---------------------------------------------------------------------------


def _build_decode_overlap_harness(
    monkeypatch: pytest.MonkeyPatch,
    *,
    num_tokens: int = 8,
    tp_size: int = 4,
    hidden_size: int = 512,
    routed_hidden: int = 128,
    top_k: int = 16,
    local_num_experts: int = 4,
    num_ranks: int = 2,
    hidden_act: str = "situ",
    one_wave_split_shared: bool = True,
    overlap_mode: str = "combine_only",
    allow_sp_sharded: bool = True,
    shard_sequence_parallel: bool = True,
    use_sp_ag_mxfp8: bool = False,
    dispatch_num_sms: int | None = _DEFAULT_1WAVE_SP_DISPATCH_SMS,
    combine_num_sms: int | None = 64,
    separate_combine_stream: bool = False,
    combine_green_sms: int | None = None,
    raw_mxfp8_dispatch: bool = False,
    rs_raises: Exception | None = None,
    use_cuda_like: bool = True,
) -> SimpleNamespace:
    timeline: list[tuple[str, str]] = []
    created_events: list[Any] = []
    created_streams: list[Any] = []
    dispatch_seen_out: list[Any] = []

    class _FakeStream:
        def __init__(self, name: str = "dynamic_stream", priority: int = 0) -> None:
            self.name = name
            self.priority = priority
            if name == "dynamic_stream":
                created_streams.append(self)

        def wait_event(self, ev: Any) -> None:
            timeline.append((self.name, f"wait:{ev.name}"))

    class _FakeEvent:
        def __init__(self, name: str = "dynamic_ev", enable_timing: bool = False):
            self.name = name
            self.enable_timing = enable_timing
            if name == "dynamic_ev":
                created_events.append(self)

        def record(self, stream: Any = None) -> None:
            s_name = stream.name if stream is not None else cur_stream[0].name
            timeline.append((s_name, f"record:{self.name}"))

    compute_stream = _FakeStream("compute")
    dispatch_stream = (
        None if overlap_mode == "combine_only" else _FakeStream("dispatch_comm", -1)
    )
    combine_stream = (
        _FakeStream("combine_green", -1)
        if separate_combine_stream
        else (
            _FakeStream("combine_comm", -1)
            if dispatch_stream is None
            else dispatch_stream
        )
    )
    cur_stream = [compute_stream]

    @contextmanager
    def _stream_ctx(s: Any):
        prev = cur_stream[0]
        cur_stream[0] = s
        try:
            yield
        finally:
            cur_stream[0] = prev

    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_MAX_TOP_K", "16")
    monkeypatch.setattr(rdma_mod, "current_stream", lambda: cur_stream[0])
    monkeypatch.setattr(torch.cuda, "Stream", _FakeStream)
    monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)
    monkeypatch.setattr(torch.cuda, "stream", _stream_ctx)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(rdma_mod, "dbo_enabled", lambda *a, **kw: False)
    monkeypatch.setattr(rdma_mod, "dbo_current_ubatch_id", lambda: 0)
    monkeypatch.setattr(
        FlashInferRdmaPrepareAndFinalize,
        "SUPPORTED_HIDDEN_SIZES",
        (routed_hidden, hidden_size, 3584, 4096, 5120, 6144, 7168),
    )

    monkeypatch.setattr(
        kimi_model_mod, "get_tensor_model_parallel_world_size", lambda: tp_size
    )
    monkeypatch.setattr(
        kimi_model_mod,
        "sp_all_gather",
        lambda t: (
            timeline.append((cur_stream[0].name, "sp_all_gather"))
            or t.repeat(tp_size, 1)
        ),
    )
    monkeypatch.setattr(
        sp_ag_mod,
        "sp_all_gather",
        lambda t: (
            timeline.append((cur_stream[0].name, "sp_ag_mxfp8"))
            or t.repeat(tp_size, 1).contiguous()
        ),
    )

    def _mock_rs(t: torch.Tensor) -> torch.Tensor:
        timeline.append((cur_stream[0].name, "sp_reduce_scatter"))
        if rs_raises is not None:
            raise rs_raises
        return t.view(tp_size, num_tokens, hidden_size).sum(dim=0).to(t.dtype)

    monkeypatch.setattr(kimi_model_mod, "sp_reduce_scatter", _mock_rs)

    _CudaLikeTensor.record_stream_calls.clear()

    class _FakeRdmaBuf:
        def __init__(self) -> None:
            self.num_experts = local_num_experts * num_ranks
            self.num_ranks = num_ranks
            self.hidden = routed_hidden
            self.num_max_dispatch_tokens_per_rank = num_tokens
            self.dispatch_dtype = "raw" if raw_mxfp8_dispatch else "bf16"
            self.dispatch_layout = (
                SimpleNamespace(
                    data_bytes=routed_hidden, scale_bytes=routed_hidden // 32
                )
                if raw_mxfp8_dispatch
                else None
            )
            self.communication_dtype = "nvfp4"
            self.combine_reduction = "fp32"
            self.device = torch.device("cpu")
            self.config = SimpleNamespace(
                dispatch_num_sms=dispatch_num_sms,
                combine_num_sms=combine_num_sms,
            )

        def dispatch(
            self,
            x: torch.Tensor,
            topk_ids: torch.Tensor,
            *,
            out: Any = None,
            x_scales: torch.Tensor | None = None,
            return_recv_hook: bool = False,
            **kw: Any,
        ) -> Any:
            timeline.append((cur_stream[0].name, "dispatch"))
            dispatch_seen_out.append(out)
            cap = num_ranks * num_tokens
            x_plain = x.as_subclass(torch.Tensor)
            if out is not None:
                recv_x, recv_s, counts = out[0], out[1], out[2]
                recv_x.zero_()
                counts.fill_(num_tokens)
                for e in range(local_num_experts):
                    recv_x[e, :num_tokens].copy_(x_plain)
            else:
                recv_x = torch.zeros(
                    (local_num_experts, cap, routed_hidden), dtype=x_plain.dtype
                )
                for e in range(local_num_experts):
                    recv_x[e, :num_tokens].copy_(x_plain)
                recv_s = (
                    torch.ones(
                        (local_num_experts, cap, routed_hidden // 128),
                        dtype=torch.int32,
                    )
                    if raw_mxfp8_dispatch
                    else torch.empty((local_num_experts, cap, 0), dtype=torch.uint8)
                )
                counts = torch.full((local_num_experts,), num_tokens, dtype=torch.int32)
            if use_cuda_like:
                recv_x = _as_cuda_like(recv_x)
                recv_s = _as_cuda_like(recv_s)
                counts = _as_cuda_like(counts)
            handle = SimpleNamespace(
                src_tokens=num_tokens,
                topk_ids=topk_ids.clone(),
            )
            return SimpleNamespace(
                data=recv_x,
                scales=recv_s,
                counts=counts,
                handle=handle,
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
            global_scale: torch.Tensor | None = None,
            return_recv_hook: bool = False,
            accumulate: bool = False,
            **kw: Any,
        ) -> Any:
            timeline.append((cur_stream[0].name, "combine"))
            eo = expert_out.as_subclass(torch.Tensor)
            reduced = eo[:, : handle.src_tokens].to(torch.float32).mean(dim=0)
            if topk_weights is not None:
                w_sum = topk_weights.to(torch.float32).sum(dim=-1, keepdim=True)
                reduced = reduced * w_sum
            dst = out.as_subclass(torch.Tensor)
            if accumulate:
                dst.copy_((dst.to(torch.float32) + reduced).to(dst.dtype))
            else:
                dst.copy_(reduced.to(dst.dtype))
            return SimpleNamespace(
                recv_hook=(lambda: None) if return_recv_hook else None
            )

    buf = _FakeRdmaBuf()
    pf = FlashInferRdmaPrepareAndFinalize(
        buffers=buf,
        max_tokens_per_rank=num_tokens,
        num_dispatchers=num_ranks,
        one_wave_split_shared=one_wave_split_shared,
        one_wave_dispatch_stream=dispatch_stream,  # type: ignore[arg-type]
        one_wave_combine_stream=combine_stream,  # type: ignore[arg-type]
        one_wave_combine_green_sms=combine_green_sms,
        one_wave_shared_overlap_mode=overlap_mode,
        one_wave_allow_sp_sharded_shared=allow_sp_sharded,
    )
    if one_wave_split_shared:
        pf._ev_prep_done = _FakeEvent("ev_prep_done")  # type: ignore[assignment]
        pf._ev_wave_d = [_FakeEvent("ev_d0")]  # type: ignore[list-item]
        pf._ev_wave_moe = [_FakeEvent("ev_moe0")]  # type: ignore[list-item]
        pf._ev_wave_c = [_FakeEvent("ev_c0")]  # type: ignore[list-item]

    class _FakeBatchedExperts(mk.FusedMoEExpertsModular):
        def __init__(self) -> None:
            super().__init__(
                _make_moe_config(
                    num_experts=local_num_experts * num_ranks,
                    local_experts=local_num_experts,
                    hidden_dim=routed_hidden,
                    top_k=top_k,
                    ep_size=num_ranks,
                    tp_size=tp_size,
                ),
                FUSED_MOE_UNQUANTIZED_CONFIG,
                max_num_tokens=num_tokens,
                num_dispatchers=num_ranks,
            )

        @staticmethod
        def activation_format() -> mk.FusedMoEActivationFormat:
            return mk.FusedMoEActivationFormat.BatchedExperts

        @staticmethod
        def _supports_current_device() -> bool:
            return True

        @staticmethod
        def _supports_no_act_and_mul() -> bool:
            return True

        @staticmethod
        def _supports_quant_scheme(*a: Any, **kw: Any) -> bool:
            return True

        @staticmethod
        def _supports_activation(*a: Any, **kw: Any) -> bool:
            return True

        @staticmethod
        def _supports_parallel_config(*a: Any, **kw: Any) -> bool:
            return True

        def supports_chunking(self) -> bool:
            return True

        def supports_expert_map(self) -> bool:
            return True

        def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
            return TopKWeightAndReduceDelegate()

        def workspace_shapes(self, *a: Any, **kw: Any):
            cap = num_ranks * num_tokens
            s = (local_num_experts, cap, routed_hidden)
            return s, s, s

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
            timeline.append((cur_stream[0].name, "routed_experts"))
            hs = hidden_states.as_subclass(torch.Tensor).to(torch.float32)
            out_t = output.as_subclass(torch.Tensor)
            out_t.copy_((hs * 0.5 + 0.125).to(out_t.dtype))

    experts = _FakeBatchedExperts()
    kernel = mk.FusedMoEKernelModularImpl(pf, experts)

    shared_mlp = _make_kimi_mlp(
        hidden_size=hidden_size,
        intermediate_size=64,
        hidden_act=hidden_act,
        shard_sequence_parallel=shard_sequence_parallel,
        tp_size=tp_size,
        can_sp_ag_mxfp8=use_sp_ag_mxfp8,
        on_gate_up=lambda _x: timeline.append(
            (cur_stream[0].name, "shared_gate_up_act")
        ),
        on_down=lambda _x: timeline.append((cur_stream[0].name, "shared_down_proj")),
    )
    monkeypatch.setattr(shared_mlp, "_can_sp_ag_mxfp8", lambda _x: use_sp_ag_mxfp8)

    shared_wrapper = SharedExperts(
        shared_mlp,
        moe_config=_make_moe_config(
            num_experts=local_num_experts * num_ranks,
            local_experts=local_num_experts,
            hidden_dim=routed_hidden,
            top_k=top_k,
            ep_size=num_ranks,
            tp_size=tp_size,
        ),
        enable_dbo=False,
        mk_can_overlap_shared_experts=lambda: True,
        mk_prefers_multi_stream_shared_experts=pf.prefers_multi_stream_shared_experts,
        mk_supports_sp_sharded_shared_overlap=pf.supports_sp_sharded_shared_overlap,
    )

    return SimpleNamespace(
        pf=pf,
        buf=buf,
        kernel=kernel,
        shared_mlp=shared_mlp,
        shared_wrapper=shared_wrapper,
        timeline=timeline,
        created_events=created_events,
        created_streams=created_streams,
        dispatch_seen_out=dispatch_seen_out,
    )


@pytest.mark.parametrize("use_sp_ag_mxfp8", [False, True])
@pytest.mark.parametrize("separate_combine_stream", [False, True])
@pytest.mark.parametrize("hidden_act", ["situ", "silu"])
def test_e2e_combine_only_sp_sharded_timeline_and_zero_ulp_parity(
    monkeypatch: pytest.MonkeyPatch,
    use_sp_ag_mxfp8: bool,
    separate_combine_stream: bool,
    hidden_act: str,
) -> None:
    """Primary SM120 4D Decode target: `shard_sp_shared_expert=True` (1/8
    weights, 0 GiB bloat) with `MODE=combine` overlaps the ENTIRE SP-sharded
    `shared_experts` (including `!71` MXFP8 SP-AG) with SM-capped
    `low_precision_combine` while keeping `dispatch` 100% uncontended."""
    num_tokens = 8
    hidden_size = 512
    routed_hidden = 128
    top_k = 16
    local_experts = 4
    num_ranks = 2

    gen = torch.Generator().manual_seed(2026)
    a1_cpu = (torch.randn((num_tokens, routed_hidden), generator=gen) * 0.25).to(
        torch.bfloat16
    )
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

    # --- Baseline (OFF: shard_sp_shared_expert=True runs NO_OVERLAP before MK) ---
    ref = _build_decode_overlap_harness(
        monkeypatch,
        num_tokens=num_tokens,
        hidden_size=hidden_size,
        routed_hidden=routed_hidden,
        top_k=top_k,
        local_num_experts=local_experts,
        num_ranks=num_ranks,
        hidden_act=hidden_act,
        one_wave_split_shared=False,
        allow_sp_sharded=False,
        shard_sequence_parallel=True,
        use_sp_ag_mxfp8=use_sp_ag_mxfp8,
    )
    ref.shared_wrapper(shared_bf16, SharedExpertsOrder.NO_OVERLAP)
    ref_routed = ref.kernel.apply(
        hidden_states=_as_cuda_like(a1_cpu.clone()),
        w1=w1,
        w2=w2,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        activation=MoEActivation.SILU,
        global_num_experts=local_experts * num_ranks,
        shared_experts=ref.shared_wrapper,
        shared_experts_input=shared_bf16,
    )
    ref_shared = ref.shared_wrapper.output

    # --- Candidate (MODE=combine, shard_sp_shared_expert=True, COMBINE_SMS=64) ---
    cand = _build_decode_overlap_harness(
        monkeypatch,
        num_tokens=num_tokens,
        hidden_size=hidden_size,
        routed_hidden=routed_hidden,
        top_k=top_k,
        local_num_experts=local_experts,
        num_ranks=num_ranks,
        hidden_act=hidden_act,
        one_wave_split_shared=True,
        overlap_mode="combine_only",
        allow_sp_sharded=True,
        shard_sequence_parallel=True,
        use_sp_ag_mxfp8=use_sp_ag_mxfp8,
        dispatch_num_sms=None,  # dispatch 100% uncapped/uncontended!
        combine_num_sms=64,
        separate_combine_stream=separate_combine_stream,
        combine_green_sms=64 if separate_combine_stream else None,
    )
    # NO_OVERLAP pre-call in MoERunner must be a no-op
    # (order == MK_INTERNAL_OVERLAPPED).
    cand.shared_wrapper(shared_bf16, SharedExpertsOrder.NO_OVERLAP)
    assert cand.timeline == []

    cand_routed = cand.kernel.apply(
        hidden_states=_as_cuda_like(a1_cpu.clone()),
        w1=w1,
        w2=w2,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        activation=MoEActivation.SILU,
        global_num_experts=local_experts * num_ranks,
        shared_experts=cand.shared_wrapper,
        shared_experts_input=shared_bf16,
    )
    cand_shared = cand.shared_wrapper.output

    # 1. Exact 0-ULP bit-for-bit parity (routed, shared, and latent up_proj merge).
    assert torch.equal(
        cand_routed.as_subclass(torch.Tensor), ref_routed.as_subclass(torch.Tensor)
    )
    assert torch.equal(
        cand_shared.as_subclass(torch.Tensor), ref_shared.as_subclass(torch.Tensor)
    )
    up_proj = _MockLinear(routed_hidden, hidden_size, seed=777)
    xform = KimiRoutedOutputTransform(norm=None, up_proj=up_proj)  # type: ignore[arg-type]
    assert torch.equal(
        xform(
            cand_routed.as_subclass(torch.Tensor),
            residual=cand_shared.as_subclass(torch.Tensor).clone(),
        ),
        xform(
            ref_routed.as_subclass(torch.Tensor),
            residual=ref_shared.as_subclass(torch.Tensor).clone(),
        ),
    )

    # 2. Exact happens-before timeline proof:
    #    - dispatch runs UNCONTENDED on compute (zero dispatch_stream fork!)
    #    - routed_experts runs on full-SM compute
    #    - combine_stream waits ev_moe0, launches combine, records ev_c0
    #    - ENTIRE SP-sharded shared_experts runs on compute concurrently with combine
    #    - compute waits ev_c0 before returning to MoERunner!
    comb_name = "combine_green" if separate_combine_stream else "combine_comm"
    ag_tag = "sp_ag_mxfp8" if use_sp_ag_mxfp8 else "sp_all_gather"
    assert cand.timeline == [
        ("compute", "dispatch"),
        ("compute", "routed_experts"),
        ("compute", "record:ev_moe0"),
        (comb_name, "wait:ev_moe0"),
        (comb_name, "combine"),
        (comb_name, "record:ev_c0"),
        ("compute", ag_tag),
        ("compute", "shared_gate_up_act"),
        ("compute", "shared_down_proj"),
        ("compute", "sp_reduce_scatter"),
        ("compute", "wait:ev_c0"),
    ]
    # Zero cross-stream dispatch_out allocation in combine-only mode!
    assert cand.dispatch_seen_out == [None]


@pytest.mark.parametrize("use_sp_ag_mxfp8", [False, True])
def test_e2e_split_sp_sharded_timeline_and_zero_ulp_parity(
    monkeypatch: pytest.MonkeyPatch,
    use_sp_ag_mxfp8: bool,
) -> None:
    """`MODE=split` with `shard_sp_shared_expert=True` and safe SM caps
    (`DISPATCH_SMS=30`, `COMBINE_SMS=64`) splits SP-sharded `shared_experts`
    into Phase 1 (`sp_all_gather + gate_up + act` || `dispatch`) and Phase 2
    (`down_proj + sp_reduce_scatter` || `combine`)."""
    num_tokens = 8
    hidden_size = 512
    routed_hidden = 128
    top_k = 16
    local_experts = 4
    num_ranks = 2

    gen = torch.Generator().manual_seed(303)
    a1_cpu = (torch.randn((num_tokens, routed_hidden), generator=gen) * 0.25).to(
        torch.bfloat16
    )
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

    ref = _build_decode_overlap_harness(
        monkeypatch,
        num_tokens=num_tokens,
        hidden_size=hidden_size,
        routed_hidden=routed_hidden,
        top_k=top_k,
        local_num_experts=local_experts,
        num_ranks=num_ranks,
        one_wave_split_shared=False,
        allow_sp_sharded=False,
        shard_sequence_parallel=True,
        use_sp_ag_mxfp8=use_sp_ag_mxfp8,
    )
    ref.shared_wrapper(shared_bf16, SharedExpertsOrder.NO_OVERLAP)
    ref_routed = ref.kernel.apply(
        hidden_states=_as_cuda_like(a1_cpu.clone()),
        w1=w1,
        w2=w2,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        activation=MoEActivation.SILU,
        global_num_experts=local_experts * num_ranks,
        shared_experts=ref.shared_wrapper,
        shared_experts_input=shared_bf16,
    )
    ref_shared = ref.shared_wrapper.output

    cand = _build_decode_overlap_harness(
        monkeypatch,
        num_tokens=num_tokens,
        hidden_size=hidden_size,
        routed_hidden=routed_hidden,
        top_k=top_k,
        local_num_experts=local_experts,
        num_ranks=num_ranks,
        one_wave_split_shared=True,
        overlap_mode="split",
        allow_sp_sharded=True,
        shard_sequence_parallel=True,
        use_sp_ag_mxfp8=use_sp_ag_mxfp8,
        dispatch_num_sms=_DEFAULT_1WAVE_SP_DISPATCH_SMS,
        combine_num_sms=64,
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
        shared_experts_input=shared_bf16,
    )
    cand_shared = cand.shared_wrapper.output

    assert torch.equal(
        cand_routed.as_subclass(torch.Tensor), ref_routed.as_subclass(torch.Tensor)
    )
    assert torch.equal(
        cand_shared.as_subclass(torch.Tensor), ref_shared.as_subclass(torch.Tensor)
    )

    ag_tag = "sp_ag_mxfp8" if use_sp_ag_mxfp8 else "sp_all_gather"
    assert cand.timeline == [
        ("compute", "record:ev_prep_done"),
        ("dispatch_comm", "wait:ev_prep_done"),
        ("dispatch_comm", "dispatch"),
        ("dispatch_comm", "record:ev_d0"),
        ("compute", ag_tag),
        ("compute", "shared_gate_up_act"),
        ("compute", "wait:ev_d0"),
        ("compute", "routed_experts"),
        ("compute", "record:ev_moe0"),
        ("dispatch_comm", "wait:ev_moe0"),
        ("dispatch_comm", "combine"),
        ("dispatch_comm", "record:ev_c0"),
        ("compute", "shared_down_proj"),
        ("compute", "sp_reduce_scatter"),
        ("compute", "wait:ev_c0"),
    ]
    # Persistent dispatch_out is used when dispatch runs on dispatch_stream.
    assert cand.dispatch_seen_out[0] is not None


def test_combine_only_prequantized_mxfp8_routed_input_and_non_sp_replicated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `!66` pre-quantized MXFP8 routed input (`QuantizedActivation`)
    compatibility in `MODE=combine` with both SP-sharded and replicated shared
    experts."""
    monkeypatch.setenv("VLLM_KIMI_K3_OVERLAP_TOPK_QUANT_WITH_DOWN_PROJ", "1")
    num_tokens = 8
    hidden_size = 512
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

    for shard_sp in (True, False):
        h = _build_decode_overlap_harness(
            monkeypatch,
            num_tokens=num_tokens,
            hidden_size=hidden_size,
            routed_hidden=routed_hidden,
            top_k=top_k,
            local_num_experts=local_experts,
            num_ranks=num_ranks,
            one_wave_split_shared=True,
            overlap_mode="combine_only",
            allow_sp_sharded=True,
            shard_sequence_parallel=shard_sp,
            use_sp_ag_mxfp8=shard_sp,
            raw_mxfp8_dispatch=True,
            combine_num_sms=64,
        )
        monkeypatch.setattr(h.kernel, "input_quant_key", lambda: kMxfp8Dynamic)
        assert h.pf.supports_prequantized_input() is True

        out = h.kernel.apply(
            hidden_states=q_routed,
            w1=w1,
            w2=w2,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            activation=MoEActivation.SILU,
            global_num_experts=local_experts * num_ranks,
            shared_experts=h.shared_wrapper,
            shared_experts_input=shared_bf16,
        )
        assert out.shape == (num_tokens, routed_hidden)
        assert h.shared_wrapper.output.shape == (num_tokens, hidden_size)
        assert ("compute", "dispatch") in h.timeline
        assert ("combine_comm", "combine") in h.timeline
        assert ("compute", "shared_gate_up_act") in h.timeline
        assert ("compute", "shared_down_proj") in h.timeline


def test_unsafe_sm_degradation_storage_alias_and_exception_safety(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    num_tokens = 8
    hidden_size = 512
    routed_hidden = 128
    top_k = 16
    local_experts = 4
    num_ranks = 2

    gen = torch.Generator().manual_seed(777)
    a1_cpu = (torch.randn((num_tokens, routed_hidden), generator=gen) * 0.25).to(
        torch.bfloat16
    )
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

    # 1. MODE=split with unsafe dispatch_num_sms=160 but safe combine_num_sms=64:
    #    degrades gracefully to combine-only overlap (zero dispatch deadlock!).
    h_deg = _build_decode_overlap_harness(
        monkeypatch,
        num_tokens=num_tokens,
        hidden_size=hidden_size,
        routed_hidden=routed_hidden,
        top_k=top_k,
        local_num_experts=local_experts,
        num_ranks=num_ranks,
        one_wave_split_shared=True,
        overlap_mode="split",
        allow_sp_sharded=True,
        shard_sequence_parallel=True,
        dispatch_num_sms=160,
        combine_num_sms=64,
    )
    h_deg.kernel.apply(
        hidden_states=_as_cuda_like(a1_cpu.clone()),
        w1=w1,
        w2=w2,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        activation=MoEActivation.SILU,
        global_num_experts=local_experts * num_ranks,
        shared_experts=h_deg.shared_wrapper,
        shared_experts_input=shared_bf16,
    )
    assert h_deg.shared_wrapper.output.shape == (num_tokens, hidden_size)
    assert h_deg.timeline == [
        ("compute", "dispatch"),
        ("compute", "routed_experts"),
        ("compute", "record:ev_moe0"),
        ("dispatch_comm", "wait:ev_moe0"),
        ("dispatch_comm", "combine"),
        ("dispatch_comm", "record:ev_c0"),
        ("compute", "sp_all_gather"),
        ("compute", "shared_gate_up_act"),
        ("compute", "shared_down_proj"),
        ("compute", "sp_reduce_scatter"),
        ("compute", "wait:ev_c0"),
    ]

    # 2. MODE=combine with unsafe uncapped combine_num_sms=180: falls back
    #    completely inline (zero AB-BA deadlock!).
    h_inline = _build_decode_overlap_harness(
        monkeypatch,
        num_tokens=num_tokens,
        hidden_size=hidden_size,
        routed_hidden=routed_hidden,
        top_k=top_k,
        local_num_experts=local_experts,
        num_ranks=num_ranks,
        one_wave_split_shared=True,
        overlap_mode="combine_only",
        allow_sp_sharded=True,
        shard_sequence_parallel=True,
        combine_num_sms=180,
    )
    h_inline.kernel.apply(
        hidden_states=_as_cuda_like(a1_cpu.clone()),
        w1=w1,
        w2=w2,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        activation=MoEActivation.SILU,
        global_num_experts=local_experts * num_ranks,
        shared_experts=h_inline.shared_wrapper,
        shared_experts_input=shared_bf16,
    )
    assert h_inline.shared_wrapper.output.shape == (num_tokens, hidden_size)
    assert h_inline.timeline == [
        ("compute", "dispatch"),
        ("compute", "sp_all_gather"),
        ("compute", "shared_gate_up_act"),
        ("compute", "shared_down_proj"),
        ("compute", "sp_reduce_scatter"),
        ("compute", "routed_experts"),
        ("compute", "combine"),
    ]

    # 3. Storage alias guard: output aliasing se_input refuses combine overlap.
    h_alias = _build_decode_overlap_harness(
        monkeypatch,
        num_tokens=num_tokens,
        hidden_size=hidden_size,
        routed_hidden=hidden_size,
        top_k=top_k,
        local_num_experts=local_experts,
        num_ranks=num_ranks,
        one_wave_split_shared=True,
        overlap_mode="combine_only",
        allow_sp_sharded=True,
        shard_sequence_parallel=True,
        combine_num_sms=64,
    )
    aliased = _as_cuda_like(shared_bf16.clone())
    h_alias.kernel.apply(
        hidden_states=aliased,
        w1=torch.full((local_experts, 16, hidden_size), 0.5, dtype=torch.bfloat16),
        w2=torch.full((local_experts, hidden_size, 8), 0.25, dtype=torch.bfloat16),
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        activation=MoEActivation.SILU,
        global_num_experts=local_experts * num_ranks,
        shared_experts=h_alias.shared_wrapper,
        shared_experts_input=aliased,
        output=aliased,
    )
    assert ("combine_comm", "combine") not in h_alias.timeline
    assert ("compute", "combine") in h_alias.timeline
    assert h_alias.shared_wrapper.output.shape == (num_tokens, hidden_size)

    # 4. Exception inside sp_reduce_scatter during combine joins ev_c0 in finally.
    h_exc = _build_decode_overlap_harness(
        monkeypatch,
        num_tokens=num_tokens,
        hidden_size=hidden_size,
        routed_hidden=routed_hidden,
        top_k=top_k,
        local_num_experts=local_experts,
        num_ranks=num_ranks,
        one_wave_split_shared=True,
        overlap_mode="combine_only",
        allow_sp_sharded=True,
        shard_sequence_parallel=True,
        combine_num_sms=64,
        rs_raises=RuntimeError("boom in sp_reduce_scatter"),
    )
    with pytest.raises(RuntimeError, match="boom in sp_reduce_scatter"):
        h_exc.kernel.apply(
            hidden_states=_as_cuda_like(a1_cpu.clone()),
            w1=w1,
            w2=w2,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            activation=MoEActivation.SILU,
            global_num_experts=local_experts * num_ranks,
            shared_experts=h_exc.shared_wrapper,
            shared_experts_input=shared_bf16,
        )
    assert h_exc.timeline[-1] == ("compute", "wait:ev_c0")


@pytest.mark.parametrize("overlap_mode", ["combine_only", "split"])
def test_cudagraph_warmup_capture_parity_sp_sharded(
    monkeypatch: pytest.MonkeyPatch,
    overlap_mode: str,
) -> None:
    """Verify FULL_DECODE_ONLY CUDA Graph safety (`in_cudagraph_capture_or_warmup`):
    identical stream/event DAG across eager & capture warmup, zero
    `record_stream` calls, zero dynamic Event/Stream creation, and 0-ULP parity."""
    num_tokens = 8
    hidden_size = 512
    routed_hidden = 128
    top_k = 16
    local_experts = 4
    num_ranks = 2

    gen = torch.Generator().manual_seed(888)
    a1_cpu = (torch.randn((num_tokens, routed_hidden), generator=gen) * 0.25).to(
        torch.bfloat16
    )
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

    h = _build_decode_overlap_harness(
        monkeypatch,
        num_tokens=num_tokens,
        hidden_size=hidden_size,
        routed_hidden=routed_hidden,
        top_k=top_k,
        local_num_experts=local_experts,
        num_ranks=num_ranks,
        one_wave_split_shared=True,
        overlap_mode=overlap_mode,
        allow_sp_sharded=True,
        shard_sequence_parallel=True,
        use_sp_ag_mxfp8=True,
        dispatch_num_sms=(
            _DEFAULT_1WAVE_SP_DISPATCH_SMS if overlap_mode == "split" else None
        ),
        combine_num_sms=64,
    )

    eager_routed = h.kernel.apply(
        hidden_states=_as_cuda_like(a1_cpu.clone()),
        w1=w1,
        w2=w2,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        activation=MoEActivation.SILU,
        global_num_experts=local_experts * num_ranks,
        shared_experts=h.shared_wrapper,
        shared_experts_input=shared_bf16,
    )
    eager_shared = h.shared_wrapper.output
    eager_timeline = list(h.timeline)
    assert len(_CudaLikeTensor.record_stream_calls) > 0

    h.timeline.clear()
    _CudaLikeTensor.record_stream_calls.clear()
    with cudagraph_capture_warmup(CUDAGraphMode.FULL_DECODE_ONLY):
        cg_routed = h.kernel.apply(
            hidden_states=_as_cuda_like(a1_cpu.clone()),
            w1=w1,
            w2=w2,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            activation=MoEActivation.SILU,
            global_num_experts=local_experts * num_ranks,
            shared_experts=h.shared_wrapper,
            shared_experts_input=shared_bf16,
        )
        cg_shared = h.shared_wrapper.output

    assert _CudaLikeTensor.record_stream_calls == []
    assert h.created_events == []
    assert h.created_streams == []
    assert h.timeline == eager_timeline
    if overlap_mode == "split":
        assert h.dispatch_seen_out[0] is not None
        assert h.dispatch_seen_out[1] is h.dispatch_seen_out[0]
    else:
        assert h.dispatch_seen_out == [None, None]
    assert torch.equal(
        cg_routed.as_subclass(torch.Tensor), eager_routed.as_subclass(torch.Tensor)
    )
    assert torch.equal(
        cg_shared.as_subclass(torch.Tensor), eager_shared.as_subclass(torch.Tensor)
    )
