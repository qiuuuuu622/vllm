# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for Kimi-K3.1-Pro 2-Wave Expert Pipeline + Split Shared
Experts overlap (`VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE=1` +
`VLLM_FLASHINFER_RDMA_SPLIT_SHARED_EXPERTS=1` +
`VLLM_FLASHINFER_RDMA_C_LAST_STREAM=comm`).

Covers:
1. Env registration (`VLLM_FLASHINFER_RDMA_MAX_TOP_K`,
   `VLLM_FLASHINFER_RDMA_SPLIT_SHARED_EXPERTS`,
   `VLLM_FLASHINFER_RDMA_C_LAST_STREAM`), `COMPILE_FACTORS` consistency, AST
   audit of undeclared env reads, and `#67` Rule #3 compliance (zero bare
   `is_current_stream_capturing()` in newly added split-MLP paths).
2. `KimiMLP` split contract (`supports_split_forward`, `forward_gate_up_act`,
   `forward_down_proj`):
   - Replicated SP (`c33` 4D Decode default) vs sharded SP, `gemm_rs_ar`, and
     `TP > 1` collective guards.
   - 0-ULP bit-exact parity (`SiluAndMul`, `SituAndMul`, BF16/FP32) and
     preservation of pre-quantized MXFP8 inputs / fused MXFP8 activation paths
     and `FlashInferCutlassMxfp8LinearKernel` (`b12x_cutlass`) dispatch.
   - Warmup vs capture dispatch parity (`in_cudagraph_capture_or_warmup()`).
3. `all2all_utils.py` Kimi-K3 `EP32` (`E=896`, `E_local=28`, `top_k=16`) 2-wave
   planning & SM safety:
   - Uses `runtime_max_rdma_top_k()` (`16` when `VLLM_FLASHINFER_RDMA_MAX_TOP_K=16`)
     instead of hardcoded `MAX_RDMA_TOP_K=8`, yielding `(14, 14)` waves
     (`E_wave=448`).
   - Safe fallback when `MAX_TOP_K` stays `8`.
   - `combine_reduction=fp32` (`E_wave=448`, `min_legacy_sms=32`): `GREEN_CTX=32`
     keeps 32/156 hardware isolation; undersized `GREEN_CTX=24` detects post-clamp
     `actual_comb_sms (32) > comm_sms (24)` and falls back cleanly to primary
     high-priority comm streams.
   - Non-GreenCtx post-clamp overlap SM accounting (`188 - 32 = 156` SMs for MoE).
4. End-to-end Kimi-K3 Latent MoE (`hidden=7168`, `latent=3584`, `top_k=16`,
   `E_local=28 -> 14+14`) 2-wave + split-shared DAG & numerical equivalence:
   - GreenCtx 32/156 (`UNCHAIN_COMBINE=0`, `SPLIT_SHARED_W2_ON_MOE_STREAM=0|1`),
     non-GreenCtx (`GREEN_CTX=0`, `UNCHAIN_COMBINE=0|auto`), default-OFF zero
     drift, pre-quantized MXFP8 routed input (`OVERLAP_TOPK_QUANT_WITH_DOWN_PROJ`),
     `KimiRoutedOutputTransform` + shared merge, zero dynamic CUDA Event/Stream
     allocation during CG capture, and `BatchedHummingGroupedExperts`
     `expert_slice` PDL-disable + `SITU` guard.
"""

from __future__ import annotations

import ast
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn

import vllm.envs as envs
import vllm.forward_context as forward_context
from vllm.config import (
    CUDAGraphMode,
    DeviceConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.envs_compile_factors import COMPILE_FACTORS, NOT_COMPILE_FACTORS
from vllm.forward_context import cudagraph_capture_warmup
from vllm.model_executor.layers.activation import SiluAndMul, SituAndMul
from vllm.model_executor.layers.fused_moe import all2all_utils
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
    BatchedHummingGroupedExperts,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize import (
    flashinfer_rdma as rdma_mod,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize.flashinfer_rdma import (
    FlashInferRdmaPrepareAndFinalize,
)
from vllm.model_executor.layers.fused_moe.runner.shared_experts import (
    SharedExperts,
    SharedExpertsOrder,
)
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.models.kimi_k3.nvidia.model import KimiMLP, KimiRoutedOutputTransform
from vllm.utils import cuda_green_ctx

_REPO_ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture(autouse=True)
def _vllm_config_ctx():
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu"))):
        yield


class _CudaLikeTensor(torch.Tensor):
    """CPU-backed tensor reporting `is_cuda=True` for stream-DAG tests."""

    @property
    def is_cuda(self) -> bool:  # type: ignore[override]
        return True

    def record_stream(self, stream: Any) -> None:  # type: ignore[override]
        return None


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
        seed: int = 11,
    ) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.weight = nn.Parameter(
            (torch.randn((out_features, in_features), generator=gen) * 0.04).to(dtype),
            requires_grad=False,
        )
        self.tp_size = tp_size
        self.reduce_results = reduce_results
        self.quant_method = object()
        self.call_count = 0
        self.last_input: Any = None

    def forward(
        self, x: torch.Tensor | QuantizedActivation
    ) -> tuple[torch.Tensor, None]:
        self.call_count += 1
        self.last_input = x
        if isinstance(x, QuantizedActivation):
            x_t = x.data.as_subclass(torch.Tensor).to(self.weight.dtype)
        else:
            x_t = x.as_subclass(torch.Tensor)
        return x_t @ self.weight.t(), None


def _make_kimi_mlp(
    *,
    hidden_size: int = 128,
    intermediate_size: int = 64,
    dtype: torch.dtype = torch.bfloat16,
    hidden_act: str = "situ",
    situ_beta: float = 1.0,
    situ_linear_beta: float | None = 7.0,
    shard_sequence_parallel: bool = False,
    gemm_rs_ar: Any = None,
    tp_size: int = 1,
    reduce_results: bool = False,
) -> KimiMLP:
    mlp = KimiMLP.__new__(KimiMLP)
    nn.Module.__init__(mlp)
    mlp.shard_sequence_parallel = shard_sequence_parallel
    mlp.gate_up_proj = _MockLinear(
        hidden_size,
        2 * intermediate_size,
        dtype=dtype,
        tp_size=tp_size,
        reduce_results=False,
        seed=101,
    )
    mlp.down_proj = _MockLinear(
        intermediate_size,
        hidden_size,
        dtype=dtype,
        tp_size=tp_size,
        reduce_results=reduce_results,
        seed=202,
    )
    mlp.gemm_rs_ar = gemm_rs_ar
    if hidden_act == "silu":
        mlp.act_fn = SiluAndMul()
    else:
        mlp.act_fn = SituAndMul(beta=situ_beta, linear_beta=situ_linear_beta)
    mlp._down_proj_padded_k = 0
    mlp._can_fuse_down_proj_mxfp8 = False
    mlp._can_fuse_down_proj_humming_mxfp8 = False
    mlp._can_fuse_gate_up_mxfp8_input = False
    mlp._humming_down_act_params = None
    return mlp


def _make_shared_experts_wrapper(
    layer: nn.Module,
    *,
    order: SharedExpertsOrder = SharedExpertsOrder.MK_INTERNAL_OVERLAPPED,
) -> SharedExperts:
    se = SharedExperts.__new__(SharedExperts)
    nn.Module.__init__(se)
    se.enable_dbo = False
    se._output = [None, None]
    se._layer = layer
    se._stream = None
    se._lora_fully_sharded = False
    se._mk_can_overlap_shared_experts = lambda: (
        order == SharedExpertsOrder.MK_INTERNAL_OVERLAPPED
    )
    se._mk_prefers_multi_stream_shared_experts = lambda: (
        order == SharedExpertsOrder.MULTI_STREAM_OVERLAPPED
    )
    se._determine_shared_experts_order = lambda _inp: order  # type: ignore[method-assign]
    return se


# ---------------------------------------------------------------------------
# 1. Env var registration, compile factors, and #67 Rule #3 AST audit
# ---------------------------------------------------------------------------


def test_env_registration_and_runtime_max_top_k(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    envs_src = (_REPO_ROOT / "vllm/envs.py").read_text(encoding="utf-8")
    assert '"VLLM_FLASHINFER_RDMA_MAX_TOP_K"' in envs_src
    assert '"VLLM_FLASHINFER_RDMA_SPLIT_SHARED_EXPERTS"' in envs_src
    assert '"VLLM_FLASHINFER_RDMA_C_LAST_STREAM"' in envs_src
    assert "VLLM_FLASHINFER_RDMA_MAX_TOP_K" in COMPILE_FACTORS
    assert "VLLM_FLASHINFER_RDMA_SPLIT_SHARED_EXPERTS" in COMPILE_FACTORS
    assert "VLLM_FLASHINFER_RDMA_C_LAST_STREAM" in COMPILE_FACTORS
    assert "VLLM_FLASHINFER_RDMA_MAX_TOP_K" in envs.environment_variables

    monkeypatch.delenv("VLLM_FLASHINFER_RDMA_MAX_TOP_K", raising=False)
    monkeypatch.delenv("VLLM_FLASHINFER_RDMA_SPLIT_SHARED_EXPERTS", raising=False)
    monkeypatch.delenv("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE", raising=False)
    assert envs.VLLM_FLASHINFER_RDMA_MAX_TOP_K == 8
    assert FlashInferRdmaPrepareAndFinalize.runtime_max_rdma_top_k() == 8
    assert envs.VLLM_FLASHINFER_RDMA_SPLIT_SHARED_EXPERTS is False
    assert envs.VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE is False

    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_MAX_TOP_K", "16")
    assert envs.VLLM_FLASHINFER_RDMA_MAX_TOP_K == 16
    assert FlashInferRdmaPrepareAndFinalize.runtime_max_rdma_top_k() == 16

    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_MAX_TOP_K", "")
    assert FlashInferRdmaPrepareAndFinalize.runtime_max_rdma_top_k() == 8

    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_MAX_TOP_K", "12")
    with pytest.raises(ValueError, match="must be 8 or 16"):
        FlashInferRdmaPrepareAndFinalize.runtime_max_rdma_top_k()


def test_touched_files_env_declaration_and_rule3_ast_audit() -> None:
    """AST-verify that all touched runtime files have zero undeclared env reads
    and that new KimiMLP split methods never call bare
    `is_current_stream_capturing()` (`#67` Rule #3)."""
    upstream_names = frozenset(
        line.strip()
        for line in (_REPO_ROOT / "tests/upstream_env_names.txt")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip() and not line.startswith("#")
    )
    declared = COMPILE_FACTORS.keys() | NOT_COMPILE_FACTORS.keys()
    touched = (
        "vllm/models/kimi_k3/nvidia/model.py",
        "vllm/model_executor/layers/fused_moe/all2all_utils.py",
        "vllm/model_executor/layers/fused_moe/prepare_finalize/flashinfer_rdma.py",
    )
    read_calls = (
        "environ.get",
        "environ.setdefault",
        "environ.pop",
        "getenv",
        "is_set",
    )
    missing: dict[str, list[str]] = {}
    for rel in touched:
        tree = ast.parse((_REPO_ROOT / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            name: str | None = None
            if (
                isinstance(node, ast.Attribute)
                and node.attr.isupper()
                and (
                    (isinstance(node.value, ast.Name) and node.value.id == "envs")
                    or ast.unparse(node.value) == "vllm.envs"
                )
            ):
                name = node.attr
            elif (
                isinstance(node, ast.Call)
                and ast.unparse(node.func).endswith(read_calls)
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
            ):
                name = node.args[0].value
            if (
                name is not None
                and name.startswith("VLLM_")
                and name not in upstream_names
                and name not in declared
            ):
                missing.setdefault(name, []).append(rel)
    assert not missing, f"Undeclared fork env reads: {missing}"

    # Verify new KimiMLP split methods contain zero bare is_current_stream_capturing().
    model_tree = ast.parse(
        (_REPO_ROOT / "vllm/models/kimi_k3/nvidia/model.py").read_text(encoding="utf-8")
    )
    kimi_mlp_cls = next(
        n
        for n in model_tree.body
        if isinstance(n, ast.ClassDef) and n.name == "KimiMLP"
    )
    for method_name in (
        "supports_split_forward",
        "forward_gate_up_act",
        "forward_down_proj",
    ):
        fn_node = next(
            n
            for n in kimi_mlp_cls.body
            if isinstance(n, ast.FunctionDef) and n.name == method_name
        )
        src = ast.unparse(fn_node)
        assert "is_current_stream_capturing" not in src


# ---------------------------------------------------------------------------
# 2. KimiMLP split contract & 0-ULP numerical parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("shard_sp", "gemm_rs_ar", "tp_size", "reduce_results", "expected"),
    [
        # c33 4D Decode default: SP replicated shared expert (disable_tp=True).
        (False, None, 1, False, True),
        # TP=1 dense/shared MLP.
        (False, None, 1, True, True),
        # TP>1 without collective inside down_proj (reduced outside).
        (False, None, 8, False, True),
        # TP>1 with collective inside down_proj -> unsafe to split onto side window.
        (False, None, 8, True, False),
        # Sharded SP shared expert (AG + RS inside forward) -> unsafe.
        (True, None, 8, False, False),
        # Fused GEMM-RS/AR -> unsafe.
        (False, object(), 1, False, False),
    ],
)
def test_kimi_mlp_supports_split_forward_matrix(
    shard_sp: bool,
    gemm_rs_ar: Any,
    tp_size: int,
    reduce_results: bool,
    expected: bool,
) -> None:
    mlp = _make_kimi_mlp(
        shard_sequence_parallel=shard_sp,
        gemm_rs_ar=gemm_rs_ar,
        tp_size=tp_size,
        reduce_results=reduce_results,
    )
    assert mlp.supports_split_forward() is expected

    se = _make_shared_experts_wrapper(mlp)
    x = torch.randn((8, 128), dtype=torch.bfloat16)
    assert se.supports_split_forward(x) is expected


@pytest.mark.parametrize("hidden_act", ["silu", "situ"])
@pytest.mark.parametrize("situ_linear_beta", [None, 7.0])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_kimi_mlp_split_0ulp_numerical_equivalence(
    hidden_act: str,
    situ_linear_beta: float | None,
    dtype: torch.dtype,
) -> None:
    if hidden_act == "silu" and situ_linear_beta is not None:
        pytest.skip("situ_linear_beta only applies to situ")
    mlp = _make_kimi_mlp(
        hidden_size=128,
        intermediate_size=64,
        dtype=dtype,
        hidden_act=hidden_act,
        situ_beta=1.0,
        situ_linear_beta=situ_linear_beta,
    )
    torch.manual_seed(77)
    x = torch.randn((16, 128), dtype=dtype)
    y_full = mlp.forward(x)
    mid = mlp.forward_gate_up_act(x)
    y_split = mlp.forward_down_proj(mid)

    assert torch.equal(y_split, y_full), "KimiMLP split must be 0-ULP bit-identical"
    assert mlp.gate_up_proj.call_count == 2
    assert mlp.down_proj.call_count == 2


def test_kimi_mlp_split_guards_and_prequantized_mxfp8_preservation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Guard assertions on unsupported modes.
    mlp_sp = _make_kimi_mlp(shard_sequence_parallel=True)
    x = torch.randn((4, 128), dtype=torch.bfloat16)
    with pytest.raises(AssertionError, match="shard_sequence_parallel"):
        mlp_sp.forward_gate_up_act(x)
    with pytest.raises(AssertionError, match="shard_sequence_parallel"):
        mlp_sp.forward_down_proj(x[:, :64])

    mlp_rs = _make_kimi_mlp(gemm_rs_ar=object())
    with pytest.raises(AssertionError, match="gemm_rs_ar"):
        mlp_rs.forward_down_proj(x[:, :64])

    # Pre-quantized MXFP8 input (e.g. from AttnRes fusion) & fused
    # situ_and_mul_mxfp8_swizzled output preserved identically across split.
    from vllm.model_executor.layers.quantization.utils import (
        mxfp8_activation as mxfp8_act_mod,
    )

    mlp = _make_kimi_mlp(hidden_size=256, intermediate_size=128, hidden_act="situ")
    mlp._can_fuse_down_proj_mxfp8 = True

    def _cuda_gate_up(inp: Any) -> tuple[torch.Tensor, None]:
        mlp.gate_up_proj.call_count += 1
        mlp.gate_up_proj.last_input = inp
        rows = (
            inp.data.shape[0] if isinstance(inp, QuantizedActivation) else inp.shape[0]
        )
        return _as_cuda_like(torch.ones((rows, 256), dtype=torch.bfloat16)), None

    mlp.gate_up_proj.forward = _cuda_gate_up  # type: ignore[method-assign]

    sentinel_mid = QuantizedActivation(
        data=torch.zeros((48, 128), dtype=torch.uint8),
        scale=torch.zeros((256,), dtype=torch.uint8),
        orig_dtype=torch.bfloat16,
        orig_shape=torch.Size((48, 128)),
        quant_key=kMxfp8Dynamic,
    )
    fused_calls: list[dict[str, Any]] = []

    def _fake_situ_mxfp8(gate_up: torch.Tensor, **kw: Any) -> QuantizedActivation:
        fused_calls.append(kw)
        return sentinel_mid

    monkeypatch.setattr(mxfp8_act_mod, "situ_and_mul_mxfp8_swizzled", _fake_situ_mxfp8)
    monkeypatch.setattr(
        mxfp8_act_mod, "is_situ_and_mul_mxfp8_swizzled_warmed", lambda *a, **kw: True
    )
    monkeypatch.setenv("VLLM_PREFILL_QUANT_FUSION", "1")
    monkeypatch.setenv("VLLM_SHARED_EXPERTS_SILU_MXFP8", "1")

    qa_in = QuantizedActivation(
        data=torch.ones((48, 256), dtype=torch.uint8),
        scale=torch.ones((512,), dtype=torch.uint8),
        orig_dtype=torch.bfloat16,
        orig_shape=torch.Size((48, 256)),
        quant_key=kMxfp8Dynamic,
    )
    mid = mlp.forward_gate_up_act(qa_in)
    assert mid is sentinel_mid
    assert len(fused_calls) == 1
    assert mlp.gate_up_proj.last_input is qa_in

    out = mlp.forward_down_proj(mid)
    assert mlp.down_proj.last_input is sentinel_mid
    assert out.shape == (48, 256)


def test_kimi_mlp_split_humming_mxfp8_warmup_matches_capture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#67 Rule #3: eager-only Humming MXFP8 activation fusion in
    `KimiMLP.forward_gate_up_act` stays OFF during BOTH CG warmup and capture."""
    from vllm.model_executor.layers.quantization.utils.humming import (
        masked_activation as humming_act_mod,
    )

    mlp = _make_kimi_mlp(hidden_size=256, intermediate_size=128, hidden_act="situ")
    mlp._can_fuse_down_proj_humming_mxfp8 = True
    mlp._humming_down_act_params = object()

    def _cuda_gate_up(inp: torch.Tensor) -> tuple[torch.Tensor, None]:
        return _as_cuda_like(
            torch.ones((inp.shape[0], 256), dtype=torch.bfloat16)
        ), None

    mlp.gate_up_proj.forward = _cuda_gate_up  # type: ignore[method-assign]
    monkeypatch.setattr(
        humming_act_mod,
        "contiguous_gated_activation_mxfp8",
        lambda *a, **kw: None,
    )
    monkeypatch.setenv("VLLM_PREFILL_QUANT_FUSION", "1")
    monkeypatch.setenv("VLLM_SHARED_EXPERTS_SILU_MXFP8", "1")

    x = torch.zeros((48, 256), dtype=torch.bfloat16)
    kinds: dict[str, str] = {}
    for mode in ("eager", "warmup", "capture"):
        with ExitStack() as stack:
            if mode == "warmup":
                stack.enter_context(cudagraph_capture_warmup(CUDAGraphMode.FULL))
            elif mode == "capture":
                patch = stack.enter_context(monkeypatch.context())
                patch.setattr(
                    forward_context,
                    "current_platform",
                    SimpleNamespace(is_current_stream_capturing=lambda: True),
                )
            mid = mlp.forward_gate_up_act(x)
            kinds[mode] = "mxfp8" if isinstance(mid, QuantizedActivation) else "bf16"

    assert kinds["eager"] == "mxfp8"
    assert kinds["warmup"] == "bf16"
    assert kinds["capture"] == "bf16"


# ---------------------------------------------------------------------------
# 3. all2all_utils.py Kimi-K3 EP32 top_k=16 2-wave planning & GreenCtx safety
# ---------------------------------------------------------------------------


def _run_all2all_utils_kimi_ep32(
    monkeypatch: pytest.MonkeyPatch,
    *,
    max_top_k_env: str | None = "16",
    green_ctx_sms: int = 32,
    overlap_sms: int = 24,
    full_sms: int = 64,
    c_last_stream: str = "comm",
    split_shared: bool = True,
    combine_reduction: str = "fp32",
    clamp_combine_min_sms: int = 32,
) -> tuple[FlashInferRdmaPrepareAndFinalize, list[dict[str, Any]]]:
    class _FakeGreenCtx:
        def __init__(self, comm_sms: int, compute_sms: int) -> None:
            self.comm_sms = comm_sms
            self.compute_sms = compute_sms
            self.has_disjoint_comm_ctxs = False
            self.comm_stream = SimpleNamespace(name=f"gctx_comm_{comm_sms}")
            self.compute_stream = SimpleNamespace(name=f"gctx_moe_{compute_sms}")

    captured_handles: list[dict[str, Any]] = []
    stream_pool = {
        slot: SimpleNamespace(name=f"primary_comm_slot{slot}") for slot in range(3)
    }

    monkeypatch.setattr(
        cuda_green_ctx,
        "maybe_create_comm_compute_green_ctx",
        lambda *, comm_sms, comm_group_sms=None, force_enable=False: _FakeGreenCtx(
            comm_sms, 188 - comm_sms
        ),
    )
    monkeypatch.setattr(all2all_utils, "get_or_create_compute_aux_stream", lambda: None)
    monkeypatch.setattr(
        all2all_utils,
        "get_or_create_comm_green_streams",
        lambda count=2, priority=-1: (
            SimpleNamespace(name="gctx_disp"),
            SimpleNamespace(name="gctx_comb"),
        ),
    )
    monkeypatch.setattr(
        FlashInferRdmaPrepareAndFinalize,
        "supports_combine_accumulate",
        staticmethod(lambda: True),
    )
    monkeypatch.setattr(
        all2all_utils,
        "get_current_vllm_config",
        lambda: SimpleNamespace(parallel_config=SimpleNamespace(use_ubatching=False)),
    )

    if max_top_k_env is None:
        monkeypatch.delenv("VLLM_FLASHINFER_RDMA_MAX_TOP_K", raising=False)
    else:
        monkeypatch.setenv("VLLM_FLASHINFER_RDMA_MAX_TOP_K", max_top_k_env)
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE", "1")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_WAVES", "2")
    monkeypatch.setenv(
        "VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_GREEN_CTX", str(green_ctx_sms)
    )
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_PIPELINE_OVERLAP_SMS", str(overlap_sms))
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_PIPELINE_FULL_SMS", str(full_sms))
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_C_LAST_STREAM", c_last_stream)
    monkeypatch.setenv(
        "VLLM_FLASHINFER_RDMA_SPLIT_SHARED_EXPERTS", "1" if split_shared else "0"
    )
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_COMBINE_REDUCTION", combine_reduction)
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_COMBINE_DTYPE", "nvfp4")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_DISPATCH_DTYPE", "fp8")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_MAX_CHUNK_TOKENS", "160")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_UNCHAIN_COMBINE", "0")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_C_LAST_SPLIT_SMS", "0")

    class _FakeA2A:
        world_size = 32

        def get_handle(self, args: dict[str, Any]) -> Any:
            captured_handles.append(dict(args))
            req_d = args.get("dispatch_num_sms", 24)
            req_c = args.get("combine_num_sms", 24)
            # Simulate FlashInferRdmaAll2AllManager.clamp_num_sms for
            # E_wave=448 with combine_reduction=fp32 -> ceil(448/14) == 32.
            eff_c = (
                max(req_c, clamp_combine_min_sms)
                if combine_reduction == "fp32" and req_c is not None
                else req_c
            )
            return SimpleNamespace(
                config=SimpleNamespace(
                    dispatch_num_sms=req_d,
                    combine_num_sms=eff_c,
                ),
                communication_dtype="nvfp4",
                combine_reduction=combine_reduction,
                dispatch_dtype="raw",
                dispatch_layout=SimpleNamespace(data_bytes=3584, scale_bytes=112),
                num_max_dispatch_tokens_per_rank=args[
                    "num_max_dispatch_tokens_per_rank"
                ],
                num_experts=args["num_experts"],
                num_ranks=32,
                hidden=args["hidden"],
            )

        def get_pipeline_comm_stream(self, priority: int = -1, slot: int = 0) -> Any:
            return stream_pool[slot]

    class _FakeMoe:
        use_deepep_ht_kernels = False
        use_deepep_ll_kernels = False
        use_deepep_v2_kernels = False
        use_moonep_kernels = False
        use_mori_epv2_kernels = False
        use_mori_epv1_kernels = False
        use_mori_kernels = False
        use_fi_nvl_two_sided_kernels = False
        use_fi_nvl_one_sided_kernels = False
        use_fi_ep_ll_kernels = False
        use_fi_rdma_kernels = True
        use_alltoall_batched_kernels = False
        num_experts = 896
        num_local_experts = 28
        experts_per_token = 16
        hidden_dim = 3584
        max_num_tokens = 4096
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
    return pf, captured_handles


def test_all2all_utils_kimi_ep32_topk16_2wave_and_greenctx_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. With MAX_TOP_K=16 and GREEN_CTX=32 -> 2-wave (14, 14) active, 32/156 GreenCtx.
    pf32, handles32 = _run_all2all_utils_kimi_ep32(
        monkeypatch, max_top_k_env="16", green_ctx_sms=32, overlap_sms=24, full_sms=64
    )
    assert pf32.supports_expert_pipeline() is True
    assert pf32._pipeline_wave_local_counts == (14, 14)
    assert [h["num_experts"] for h in handles32] == [448, 448]
    assert handles32[0]["dispatch_num_sms"] == 24
    assert handles32[1]["combine_num_sms"] == 32  # capped to comm GreenCtx=32
    assert pf32._pipeline_comm_green_sms == 32
    assert pf32._pipeline_comb_green_sms == 32
    assert pf32._pipeline_moe_green_sms == 156
    assert pf32._pipeline_comm_disjoint is False

    # 2. Without MAX_TOP_K=16 (default 8) -> falls back cleanly to monolithic RDMA.
    pf_mono, handles_mono = _run_all2all_utils_kimi_ep32(
        monkeypatch, max_top_k_env=None, green_ctx_sms=32
    )
    assert pf_mono.supports_expert_pipeline() is False
    assert [h["num_experts"] for h in handles_mono] == [896]

    # 3. Undersized GREEN_CTX=24 with E_wave=448 fp32 (clamped comb_sms=32 > 24):
    #    must detect overflow and fall back to high-priority primary comm streams
    #    instead of launching 32-SM cooperative combine on a 24-SM GreenCtx!
    pf24, _ = _run_all2all_utils_kimi_ep32(
        monkeypatch, max_top_k_env="16", green_ctx_sms=24, overlap_sms=24, full_sms=64
    )
    assert pf24.supports_expert_pipeline() is True
    assert pf24._pipeline_comm_green_sms is None
    assert pf24._pipeline_comb_green_sms is None
    assert pf24._pipeline_moe_stream is None
    assert pf24._pipeline_moe_green_sms is None
    assert pf24._pipeline_comm_stream.name == "primary_comm_slot0"
    assert pf24._pipeline_combine_stream.name == "primary_comm_slot1"

    # 4. GREEN_CTX=0 -> primary high-priority comm streams, FULL_SMS=64 preserved.
    pf0, handles0 = _run_all2all_utils_kimi_ep32(
        monkeypatch, max_top_k_env="16", green_ctx_sms=0, overlap_sms=24, full_sms=64
    )
    assert pf0.supports_expert_pipeline() is True
    assert handles0[1]["combine_num_sms"] == 64
    assert pf0._pipeline_comm_green_sms is None
    assert pf0._pipeline_moe_green_sms is None
    assert pf0._pipeline_comm_stream.name == "primary_comm_slot0"
    assert pf0._pipeline_combine_stream.name == "primary_comm_slot1"


# ---------------------------------------------------------------------------
# 4. End-to-end Kimi-K3 Latent MoE 2-Wave + Split Shared Experts DAG & parity
# ---------------------------------------------------------------------------


def _build_kimi_latent_2wave_harness(
    monkeypatch: pytest.MonkeyPatch,
    *,
    num_tokens: int = 8,
    hidden_size: int = 7168,
    latent_size: int = 3584,
    shared_intermediate: int = 64,
    top_k: int = 16,
    local_num_experts: int = 28,
    num_waves: int = 2,
    comm_green_sms: int | None = 32,
    moe_green_sms: int | None = 156,
    comb_sms: int = 32,
    last_comb_sms: int = 32,
    disp_sms: int = 24,
    share_disp_comb_stream: bool = False,
    unchain_mode: str = "off",
    raw_mxfp8_dispatch: bool = True,
) -> SimpleNamespace:
    timeline: list[tuple[str, str]] = []
    cur_stream = ["compute"]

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

    gen = torch.Generator().manual_seed(3301)
    wave_routed = tuple(
        (torch.randn((num_tokens, latent_size), generator=gen) * 0.08).to(
            torch.bfloat16
        )
        for _ in range(num_waves)
    )

    class _FakeBuf:
        def __init__(self, slot: int, c_sms: int) -> None:
            self.slot = slot
            self.communication_dtype = "nvfp4"
            self.dispatch_dtype = "raw" if raw_mxfp8_dispatch else "bf16"
            self.dispatch_layout = (
                SimpleNamespace(data_bytes=latent_size, scale_bytes=latent_size // 32)
                if raw_mxfp8_dispatch
                else None
            )
            self.combine_reduction = "fp32"
            self.config = SimpleNamespace(
                dispatch_num_sms=disp_sms, combine_num_sms=c_sms
            )
            self.num_max_dispatch_tokens_per_rank = 160
            self.num_experts = (local_num_experts // num_waves) * 32
            self.num_ranks = 32
            self.hidden = latent_size

        def dispatch(self, x: torch.Tensor, topk_ids: torch.Tensor, **kw: Any) -> Any:
            timeline.append((cur_stream[0], f"D{self.slot}"))
            return SimpleNamespace(
                data=torch.zeros((2, 4, latent_size), dtype=torch.bfloat16),
                scales=None,
                counts=torch.zeros(local_num_experts // num_waves, dtype=torch.int32),
                handle=SimpleNamespace(slot=self.slot),
            )

        def combine(
            self,
            expert_out: torch.Tensor,
            handle: Any,
            *,
            out: torch.Tensor,
            accumulate: bool = False,
            return_recv_hook: bool = False,
            **kw: Any,
        ) -> Any:
            timeline.append(
                (cur_stream[0], f"C{self.slot}:acc={int(bool(accumulate))}")
            )
            contrib = wave_routed[self.slot]
            if accumulate:
                acc = out.to(torch.float32) + contrib.to(torch.float32)
                out.copy_(acc.to(out.dtype))
            else:
                out.copy_(contrib)
            return SimpleNamespace(recv_hook=None)

    seen_moe_calls: list[dict[str, Any]] = []

    class _FakeExperts:
        a2_scale = None
        quant_config = None
        expects_unquantized_inputs = False
        quant_dtype = torch.bfloat16

        def finalize_weight_and_reduce_impl(self) -> Any:
            return rdma_mod.TopKWeightAndReduceDelegate()

        def moe_problem_size(self, a1, w1, w2, topk_ids):
            return (1, a1.shape[0], latent_size, latent_size, topk_ids.shape[1])

        def workspace_shapes_for_expert_slice(self, *a, **kw):
            return ((4, 4), (4, 4), (2, 4, latent_size))

        def workspace_dtype(self, dt):
            return torch.bfloat16

        def apply_expert_slice(self, *, num_sms: int | None = None, **kw: Any) -> None:
            seen_moe_calls.append(
                {
                    "stream": cur_stream[0],
                    "expert_start": kw["expert_start"],
                    "expert_end": kw["expert_end"],
                    "num_sms": num_sms,
                    "activation": kw["activation"],
                }
            )
            timeline.append(
                (cur_stream[0], f"MoE:{kw['expert_start']}..{kw['expert_end']}")
            )

    compute_s = _FakeStream("compute")
    disp_s = _FakeStream("disp")
    comb_s = disp_s if share_disp_comb_stream else _FakeStream("comb")
    moe_s = _FakeStream("moe") if moe_green_sms is not None else None
    c_last_s = _FakeStream("c_last") if moe_green_sms is not None else None

    monkeypatch.setattr(rdma_mod, "current_stream", lambda: compute_s)
    monkeypatch.setattr(torch.cuda, "stream", _fake_stream_ctx)
    monkeypatch.setattr(rdma_mod, "_unchain_combine_mode", lambda: unchain_mode)
    monkeypatch.setattr(rdma_mod, "_dispatch_before_shared_mode", lambda: "off")
    monkeypatch.setattr(rdma_mod.current_platform, "is_cuda", lambda: False)
    monkeypatch.setattr(
        rdma_mod,
        "_quantize_mxfp8_packed",
        lambda x: (
            torch.zeros(x.shape, dtype=torch.float8_e4m3fn),
            torch.zeros((x.shape[0], x.shape[1] // 128), dtype=torch.int32),
        ),
    )

    orig_split = rdma_mod.split_wave_counts_topk_ids

    def _cpu_split(t_ids, n_local, counts, g2p=None):
        return orig_split(
            t_ids.as_subclass(torch.Tensor),
            n_local,
            counts,
            g2p.as_subclass(torch.Tensor) if g2p is not None else None,
        )

    monkeypatch.setattr(rdma_mod, "split_wave_counts_topk_ids", _cpu_split)

    wave_local = local_num_experts // num_waves
    bufs = tuple(
        _FakeBuf(w, last_comb_sms if w == num_waves - 1 else comb_sms)
        for w in range(num_waves)
    )
    pf = FlashInferRdmaPrepareAndFinalize(
        buffers=bufs,
        max_tokens_per_rank=160,
        num_dispatchers=32,
        expert_pipeline=True,
        pipeline_comm_stream=disp_s,  # type: ignore[arg-type]
        pipeline_comm_stream_wave1=comb_s,  # type: ignore[arg-type]
        pipeline_combine_stream=comb_s,  # type: ignore[arg-type]
        pipeline_moe_stream=moe_s,  # type: ignore[arg-type]
        pipeline_moe_green_sms=moe_green_sms,
        pipeline_comm_green_sms=comm_green_sms,
        pipeline_comb_green_sms=comm_green_sms,
        pipeline_last_combine_stream=c_last_s,  # type: ignore[arg-type]
        pipeline_wave_local_counts=(wave_local,) * num_waves,
        pipeline_comm_disjoint=False,
        pipeline_disp_can_run_combine=True,
    )
    pf._device_sm_count[0] = 188
    pf._ev_prep_done = _FakeEvent("prep")  # type: ignore[assignment]
    pf._ev_moe_entry = _FakeEvent("moe_entry")  # type: ignore[assignment]
    pf._ev_shared_w2_done = _FakeEvent("shared_w2_done")  # type: ignore[assignment]
    pf._ev_wave_d = [_FakeEvent(f"d{i}") for i in range(num_waves)]  # type: ignore[assignment]
    pf._ev_wave_moe = [_FakeEvent(f"m{i}") for i in range(num_waves)]  # type: ignore[assignment]
    pf._ev_wave_c = [_FakeEvent(f"c{i}") for i in range(num_waves)]  # type: ignore[assignment]
    monkeypatch.setattr(pf, "_ensure_wave_events", lambda _n: None)
    monkeypatch.setattr(pf, "_get_wave_dispatch_out", lambda *a, **kw: None)
    monkeypatch.setattr(
        pf,
        "_allocate_n_wave_pipeline_buffers",
        lambda *a, **kw: (
            torch.zeros(1),
            torch.zeros(1),
            tuple(
                torch.zeros((2, 4, latent_size), dtype=torch.bfloat16)
                for _ in range(3 if num_waves >= 3 else 2)
            ),
        ),
    )
    monkeypatch.setattr(
        pf,
        "_get_combine_stage_outs",
        lambda num_stages, num_tokens, hidden_size, dtype, device: tuple(
            torch.zeros((num_tokens, hidden_size), dtype=dtype)
            for _ in range(num_stages)
        ),
    )
    monkeypatch.setattr(pf, "_postprocess_recv", lambda d, s, *a: (d, s))

    # Build a tracking KimiMLP (7168 -> 64 -> 7168, SituAndMul) +
    # KimiRoutedOutputTransform (3584 -> 7168).
    mlp = _make_kimi_mlp(
        hidden_size=hidden_size,
        intermediate_size=shared_intermediate,
        dtype=torch.bfloat16,
        hidden_act="situ",
        situ_beta=1.0,
        situ_linear_beta=7.0,
    )
    orig_w13 = mlp.forward_gate_up_act
    orig_w2 = mlp.forward_down_proj
    orig_full = mlp.forward
    mlp_counts = {"full": 0, "w13": 0, "w2": 0}

    def _traced_w13(x: Any) -> Any:
        mlp_counts["w13"] += 1
        timeline.append((cur_stream[0], "kimi_shared_w13"))
        return orig_w13(x)

    def _traced_w2(mid: Any) -> torch.Tensor:
        mlp_counts["w2"] += 1
        timeline.append((cur_stream[0], "kimi_shared_w2"))
        return orig_w2(mid)

    def _traced_full(x: Any) -> torch.Tensor:
        mlp_counts["full"] += 1
        timeline.append((cur_stream[0], "kimi_shared_full"))
        return orig_full(x)

    mlp.forward_gate_up_act = _traced_w13  # type: ignore[method-assign]
    mlp.forward_down_proj = _traced_w2  # type: ignore[method-assign]
    mlp.forward = _traced_full  # type: ignore[method-assign]

    up_proj = _MockLinear(latent_size, hidden_size, dtype=torch.bfloat16, seed=303)
    xform = KimiRoutedOutputTransform(norm=None, up_proj=up_proj)  # type: ignore[arg-type]

    return SimpleNamespace(
        pf=pf,
        experts=_FakeExperts(),
        mlp=mlp,
        mlp_counts=mlp_counts,
        xform=xform,
        timeline=timeline,
        cur_stream=cur_stream,
        wave_routed=wave_routed,
        seen_moe_calls=seen_moe_calls,
        hidden_size=hidden_size,
        latent_size=latent_size,
        num_tokens=num_tokens,
        top_k=top_k,
        local_num_experts=local_num_experts,
    )


@pytest.mark.parametrize("w2_on_moe_stream", [False, True])
def test_kimi_latent_2wave_greenctx32_split_shared_dag_and_parity(
    monkeypatch: pytest.MonkeyPatch,
    w2_on_moe_stream: bool,
) -> None:
    """c33 4D Decode Recipe A: 2-wave (14+14) + GreenCtx 32/156 +
    C_LAST_STREAM=comm + UNCHAIN_COMBINE=0 + SPLIT_SHARED_EXPERTS=1."""
    env = _build_kimi_latent_2wave_harness(
        monkeypatch,
        comm_green_sms=32,
        moe_green_sms=156,
        comb_sms=32,
        last_comb_sms=32,
        disp_sms=24,
        share_disp_comb_stream=True,
        unchain_mode="off",
    )
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_C_LAST_STREAM", "comm")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_MAX_TOP_K", "16")
    monkeypatch.setenv(
        "VLLM_FLASHINFER_RDMA_SPLIT_SHARED_W2_ON_MOE_STREAM",
        "1" if w2_on_moe_stream else "0",
    )

    torch.manual_seed(4201)
    a1_latent = (torch.randn((8, 3584)) * 0.1).to(torch.bfloat16)
    se_full = (torch.randn((8, 7168)) * 0.1).to(torch.bfloat16)
    topk_ids = torch.randint(0, 896, (8, 16), dtype=torch.int32)
    topk_w = torch.full((8, 16), 1.0 / 16.0, dtype=torch.float32)

    # 1. Baseline: SPLIT_SHARED_EXPERTS=0 (default OFF) -> unsplit full KimiMLP.
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_SPLIT_SHARED_EXPERTS", "0")
    se_base = _make_shared_experts_wrapper(env.mlp)
    routed_base = env.pf.run_expert_pipeline(
        fused_experts=env.experts,  # type: ignore[arg-type]
        output=torch.zeros((8, 3584), dtype=torch.bfloat16),
        a1=_as_cuda_like(a1_latent.clone()),
        w1=torch.zeros(28, 1, 1),
        w2=torch.zeros(28, 1, 1),
        topk_weights=topk_w,
        topk_ids=topk_ids,
        activation=MoEActivation.SITU,
        global_num_experts=896,
        local_num_experts=28,
        expert_map=None,
        shared_experts=se_base,
        shared_experts_input=_as_cuda_like(se_full.clone()),
    )
    shared_base = se_base.output
    final_base = shared_base + env.xform(routed_base)
    assert env.mlp_counts == {"full": 1, "w13": 0, "w2": 0}
    assert routed_base.shape == (8, 3584)
    assert shared_base.shape == (8, 7168)

    # 2. Split Shared Experts ON -> w13 in D0, w2 concurrent with C1 on disp.
    env.timeline.clear()
    env.seen_moe_calls.clear()
    env.mlp_counts.update({"full": 0, "w13": 0, "w2": 0})
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_SPLIT_SHARED_EXPERTS", "1")
    se_split = _make_shared_experts_wrapper(env.mlp)
    routed_split = env.pf.run_expert_pipeline(
        fused_experts=env.experts,  # type: ignore[arg-type]
        output=torch.zeros((8, 3584), dtype=torch.bfloat16),
        a1=_as_cuda_like(a1_latent.clone()),
        w1=torch.zeros(28, 1, 1),
        w2=torch.zeros(28, 1, 1),
        topk_weights=topk_w,
        topk_ids=topk_ids,
        activation=MoEActivation.SITU,
        global_num_experts=896,
        local_num_experts=28,
        expert_map=None,
        shared_experts=se_split,
        shared_experts_input=_as_cuda_like(se_full.clone()),
    )
    shared_split = se_split.output
    final_split = shared_split + env.xform(routed_split)

    assert env.mlp_counts == {"full": 0, "w13": 1, "w2": 1}
    assert routed_split.shape == (8, 3584)
    assert shared_split.shape == (8, 7168)
    assert torch.equal(routed_split, routed_base)
    assert torch.equal(shared_split, shared_base)
    assert torch.equal(final_split, final_base)

    # Verify expert slices (0..14) and (14..28) with SITU & 156 compute SMs.
    assert [(c["expert_start"], c["expert_end"]) for c in env.seen_moe_calls] == [
        (0, 14),
        (14, 28),
    ]
    assert all(c["activation"] == MoEActivation.SITU for c in env.seen_moe_calls)
    assert all(c["num_sms"] == 156 for c in env.seen_moe_calls)

    # Verify exact DAG ordering: D0 || w13 -> MoE0 -> C0 -> MoE1 -> C1 || w2 -> wait:c1.
    tl = env.timeline
    assert tl.index(("disp", "D0")) < tl.index(("compute", "kimi_shared_w13"))
    c0_idx = tl.index(("disp", "C0:acc=0"))
    c1_idx = tl.index(("disp", "C1:acc=1"))
    assert c0_idx < tl.index(("disp", "wait:c0")) < c1_idx
    w2_stream = "moe" if w2_on_moe_stream else "compute"
    w2_idx = tl.index((w2_stream, "kimi_shared_w2"))
    wait_c1_idx = tl.index(("compute", "wait:c1"))
    assert c1_idx < w2_idx < wait_c1_idx
    if w2_on_moe_stream:
        assert tl.index(("moe", "record:shared_w2_done")) < tl.index(
            ("compute", "wait:shared_w2_done")
        )
    else:
        assert c1_idx < tl.index(("compute", "wait:m1")) < w2_idx < wait_c1_idx


@pytest.mark.parametrize("unchain_mode", ["off", "auto"])
def test_kimi_latent_2wave_non_greenctx_c_last_comm_split_shared(
    monkeypatch: pytest.MonkeyPatch,
    unchain_mode: str,
) -> None:
    """c33 4D Decode Recipe B: GREEN_CTX=0 + C_LAST_STREAM=comm +
    SPLIT_SHARED_EXPERTS=1 + OVERLAP_SMS=24 (clamped to 32) + FULL_SMS=64.
    Verifies w2 overlaps C1 on high-priority comb_stream, MoE SM cap uses
    post-clamp 188 - 32 = 156 SMs (zero oversubscription), and 0-ULP parity."""
    env = _build_kimi_latent_2wave_harness(
        monkeypatch,
        comm_green_sms=None,
        moe_green_sms=None,
        comb_sms=32,  # clamped from OVERLAP_SMS=24 by E_wave=448 fp32
        last_comb_sms=64,
        disp_sms=24,
        share_disp_comb_stream=False,
        unchain_mode=unchain_mode,
    )
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_C_LAST_STREAM", "comm")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_PIPELINE_OVERLAP_SMS", "24")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_C_LAST_SPLIT_SMS", "0")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_MAX_TOP_K", "16")
    monkeypatch.delenv("VLLM_FLASHINFER_RDMA_PIPELINE_MOE_SMS", raising=False)
    monkeypatch.setattr(
        env.pf,
        "_resolve_expert_pipeline_moe_sms",
        lambda active_sms, _dev: 188 - active_sms if active_sms > 0 else None,
    )

    torch.manual_seed(4202)
    a1_latent = (torch.randn((8, 3584)) * 0.1).to(torch.bfloat16)
    se_full = (torch.randn((8, 7168)) * 0.1).to(torch.bfloat16)
    topk_ids = torch.randint(0, 896, (8, 16), dtype=torch.int32)
    topk_w = torch.full((8, 16), 1.0 / 16.0, dtype=torch.float32)

    # Default-OFF baseline.
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_SPLIT_SHARED_EXPERTS", "0")
    se_base = _make_shared_experts_wrapper(env.mlp)
    routed_base = env.pf.run_expert_pipeline(
        fused_experts=env.experts,  # type: ignore[arg-type]
        output=torch.zeros((8, 3584), dtype=torch.bfloat16),
        a1=_as_cuda_like(a1_latent.clone()),
        w1=torch.zeros(28, 1, 1),
        w2=torch.zeros(28, 1, 1),
        topk_weights=topk_w,
        topk_ids=topk_ids,
        activation=MoEActivation.SITU,
        global_num_experts=896,
        local_num_experts=28,
        expert_map=None,
        shared_experts=se_base,
        shared_experts_input=_as_cuda_like(se_full.clone()),
    )
    shared_base = se_base.output
    assert env.mlp_counts == {"full": 1, "w13": 0, "w2": 0}

    # Split ON without GreenCtx.
    env.timeline.clear()
    env.seen_moe_calls.clear()
    env.mlp_counts.update({"full": 0, "w13": 0, "w2": 0})
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_SPLIT_SHARED_EXPERTS", "1")
    se_split = _make_shared_experts_wrapper(env.mlp)
    routed_split = env.pf.run_expert_pipeline(
        fused_experts=env.experts,  # type: ignore[arg-type]
        output=torch.zeros((8, 3584), dtype=torch.bfloat16),
        a1=_as_cuda_like(a1_latent.clone()),
        w1=torch.zeros(28, 1, 1),
        w2=torch.zeros(28, 1, 1),
        topk_weights=topk_w,
        topk_ids=topk_ids,
        activation=MoEActivation.SITU,
        global_num_experts=896,
        local_num_experts=28,
        expert_map=None,
        shared_experts=se_split,
        shared_experts_input=_as_cuda_like(se_full.clone()),
    )
    shared_split = se_split.output

    assert env.mlp_counts == {"full": 0, "w13": 1, "w2": 1}
    assert torch.equal(routed_split, routed_base)
    assert torch.equal(shared_split, shared_base)
    # Post-clamp buf0.combine_num_sms=32 accounted -> MoE capped at 188-32=156 SMs.
    assert all(c["num_sms"] == 156 for c in env.seen_moe_calls)

    tl = env.timeline
    c1_tag = "C1:acc=1" if unchain_mode == "off" else "C1:acc=0"
    c1_idx = tl.index(("comb", c1_tag))
    w2_idx = tl.index(("compute", "kimi_shared_w2"))
    wait_c1_idx = tl.index(("compute", "wait:c1"))
    assert tl.index(("disp", "D0")) < tl.index(("compute", "kimi_shared_w13"))
    assert c1_idx < w2_idx < wait_c1_idx
    if unchain_mode == "auto":
        assert tl.index(("comb", "wait:c0")) < c1_idx


def test_kimi_latent_2wave_prequantized_mxfp8_and_cg_zero_alloc(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify compatibility with pre-quantized MXFP8 routed input (MR !66
    `VLLM_KIMI_K3_OVERLAP_TOPK_QUANT_WITH_DOWN_PROJ=1`) and zero dynamic
    `torch.cuda.Event`/`Stream` allocation during CUDA Graph capture."""
    env = _build_kimi_latent_2wave_harness(
        monkeypatch,
        comm_green_sms=32,
        moe_green_sms=156,
        comb_sms=32,
        last_comb_sms=32,
        disp_sms=24,
        share_disp_comb_stream=True,
        unchain_mode="off",
        raw_mxfp8_dispatch=True,
    )
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_C_LAST_STREAM", "comm")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_SPLIT_SHARED_EXPERTS", "1")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_SPLIT_SHARED_W2_ON_MOE_STREAM", "1")
    monkeypatch.setattr(rdma_mod, "_is_current_stream_capturing", lambda: True)

    class _ForbiddenAlloc:
        def __init__(self, *a: Any, **kw: Any) -> None:
            pytest.fail("Dynamic CUDA Event/Stream allocated during CG capture")

    monkeypatch.setattr(torch.cuda, "Event", _ForbiddenAlloc)
    monkeypatch.setattr(torch.cuda, "Stream", _ForbiddenAlloc)

    a1_q = _as_cuda_like(torch.zeros((8, 3584), dtype=torch.float8_e4m3fn))
    a1_s = _as_cuda_like(torch.zeros((8, 3584 // 128), dtype=torch.int32))
    se_in = _as_cuda_like(torch.randn((8, 7168), dtype=torch.bfloat16))
    topk_ids = torch.randint(0, 896, (8, 16), dtype=torch.int32)
    topk_w = torch.full((8, 16), 1.0 / 16.0, dtype=torch.float32)

    se = _make_shared_experts_wrapper(env.mlp)
    assert env.pf.supports_prequantized_input() is True

    routed_out = env.pf.run_expert_pipeline(
        fused_experts=env.experts,  # type: ignore[arg-type]
        output=torch.zeros((8, 3584), dtype=torch.bfloat16),
        a1=a1_q,
        a1_scale=a1_s,
        in_dtype=torch.bfloat16,
        w1=torch.zeros(28, 1, 1),
        w2=torch.zeros(28, 1, 1),
        topk_weights=topk_w,
        topk_ids=topk_ids,
        activation=MoEActivation.SITU,
        global_num_experts=896,
        local_num_experts=28,
        expert_map=None,
        shared_experts=se,
        shared_experts_input=se_in,
    )
    shared_out = se.output
    assert routed_out.shape == (8, 3584)
    assert shared_out.shape == (8, 7168)
    assert env.mlp_counts == {"full": 0, "w13": 1, "w2": 1}


def test_batched_humming_expert_slice_pdl_guard_for_kimi_e28_situ(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Confirm BatchedHummingGroupedExperts.apply_expert_slice forces
    `disable_pdl=True` / `use_pdl=False` for Kimi-K3 2-wave (14+14) SITU slices,
    preventing SM120 back-to-back Humming TMA-C tensor_map_buffer race."""
    humming = BatchedHummingGroupedExperts.__new__(BatchedHummingGroupedExperts)
    humming.num_experts = 28
    humming._compact_grouped_contiguous = False
    humming.use_pdl = True
    humming._w13_fused_silu_mxfp8 = False
    humming.compute_config_str = "{}"
    humming.is_batched = lambda: True  # type: ignore[method-assign]
    humming.estimate_local_valid_shape_m = lambda _ids, num_experts=None: 128  # type: ignore[method-assign]
    humming._should_use_w13_fused_silu_mxfp8 = lambda _m: False  # type: ignore[method-assign]

    dummy_buf = torch.zeros((14 * 4, 64), dtype=torch.bfloat16)
    humming.prepare_buffers = lambda *a, **kw: {  # type: ignore[method-assign]
        "gate_up_output": dummy_buf,
        "quanted_down_input": dummy_buf,
        "w2_group_scales": None,
    }

    tuning_calls: list[dict[str, Any]] = []
    forward_calls: list[dict[str, Any]] = []
    proc_calls: list[dict[str, Any]] = []

    def _rec_tuning(sub: str, n_exp: int | None = None, **kw: Any) -> str:
        tuning_calls.append({"sub": sub, "n_exp": n_exp, **kw})
        return "[]"

    def _rec_proc(sub: str, **kw: Any):
        proc_calls.append({"sub": sub, **kw})
        return dummy_buf, None, None

    def _rec_fwd(sub: str, **kw: Any):
        forward_calls.append({"sub": sub, **kw})
        return dummy_buf

    humming._get_tuning_config_str = _rec_tuning  # type: ignore[method-assign]
    humming.process_input = _rec_proc  # type: ignore[method-assign]
    humming.humming_forward = _rec_fwd  # type: ignore[method-assign]
    monkeypatch.setenv("VLLM_HUMMING_MASKED_PDL", "1")

    for start, end in ((0, 14), (14, 28)):
        humming.apply_expert_slice(
            output=torch.zeros((14, 4, 64), dtype=torch.bfloat16),
            hidden_states=torch.zeros((14, 4, 64), dtype=torch.bfloat16),
            w1=torch.zeros((28, 128, 64), dtype=torch.uint8),
            w2=torch.zeros((28, 64, 64), dtype=torch.uint8),
            topk_weights=torch.ones((4, 16), dtype=torch.float32),
            topk_ids=torch.zeros((4, 16), dtype=torch.int32),
            activation=MoEActivation.SITU,
            global_num_experts=448,
            expert_map=None,
            a1q_scale=None,
            a2_scale=None,
            workspace13=torch.zeros(1),
            workspace2=torch.zeros(1),
            expert_tokens_meta=SimpleNamespace(
                expert_num_tokens=torch.ones(14, dtype=torch.int32),
                expert_offsets=None,
            ),
            apply_router_weight_on_input=False,
            expert_start=start,
            expert_end=end,
            num_sms=156,
        )

    assert len(tuning_calls) == 4
    assert all(c["n_exp"] == 14 for c in tuning_calls)
    assert all(c["disable_pdl"] is True for c in tuning_calls)
    assert all(c["num_sms"] == 156 for c in tuning_calls)
    assert [c["expert_slice"] for c in forward_calls] == [
        (0, 14),
        (0, 14),
        (14, 28),
        (14, 28),
    ]
    # W2 process_input must receive SITU activation and must NOT force use_pdl=True.
    w2_procs = [c for c in proc_calls if c["sub"] == "w2"]
    assert len(w2_procs) == 2
    assert all(c["activation"] == MoEActivation.SITU for c in w2_procs)
    assert all(c["use_pdl"] is None for c in w2_procs)
