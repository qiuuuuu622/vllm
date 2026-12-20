# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for SM120 small-M SituAndMul + F8_128x4 swizzled MXFP8
fusion unlock (`VLLM_SM120_SITU_MXFP8_ALLOW_SMALL_M`), `#67` Rule #3 CG warmup
vs capture parity, and Kimi-K3 Triton warmup registration."""

from __future__ import annotations

import ast
import pathlib
import sys
import types
from types import SimpleNamespace
from typing import Any

import pytest
import torch

REPO = pathlib.Path(__file__).resolve().parents[3]
MODEL_PY = REPO / "vllm/models/kimi_k3/nvidia/model.py"
MXFP8_ACT_PY = (
    REPO / "vllm/model_executor/layers/quantization/utils/mxfp8_activation.py"
)
DECODE_GEMV_PY = REPO / "vllm/model_executor/kernels/linear/decode_gemv.py"
WARMUP_PY = REPO / "vllm/model_executor/warmup/kimi_k3_triton_warmup.py"
ENVS_PY = REPO / "vllm/envs.py"
COMPILE_FACTORS_PY = REPO / "vllm/envs_compile_factors.py"
SP_AG_TEST_PY = REPO / "tests/models/kimi_k3/test_sm120_sp_ag_mxfp8.py"
DECODE_ATTN_RES_TEST_PY = (
    REPO / "tests/models/kimi_k3/test_sm120_decode_attnres_fuse.py"
)


class _CudaLikeTensor(torch.Tensor):
    @property
    def is_cuda(self) -> bool:  # type: ignore[override]
        return True


def _as_cuda_like(t: torch.Tensor) -> torch.Tensor:
    return t.as_subclass(_CudaLikeTensor)


def _extract_fn(path: pathlib.Path, fn_name: str, ns: dict[str, Any]):
    tree = ast.parse(path.read_text(), filename=str(path))
    fn_node = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == fn_name
    )
    mod = ast.Module(body=[fn_node], type_ignores=[])
    ast.fix_missing_locations(mod)
    exec(compile(mod, str(path), "exec"), ns)
    return ns[fn_name]


def _extract_method(
    path: pathlib.Path, class_name: str, method_name: str, ns: dict[str, Any]
):
    tree = ast.parse(path.read_text(), filename=str(path))
    cls_node = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name
    )
    fn_node = next(
        n
        for n in cls_node.body
        if isinstance(n, ast.FunctionDef) and n.name == method_name
    )
    fn_node = ast.FunctionDef(
        name=fn_node.name,
        args=fn_node.args,
        body=fn_node.body,
        decorator_list=[],
        returns=fn_node.returns,
        type_comment=fn_node.type_comment,
    )
    mod = ast.Module(body=[fn_node], type_ignores=[])
    ast.fix_missing_locations(mod)
    exec(compile(mod, str(path), "exec"), ns)
    return ns[method_name]


def _make_b12x_gemv_layer(
    *, max_rows: int = 24, bypass_max_rows: int = 0
) -> SimpleNamespace:
    return SimpleNamespace(
        decode_gemv=SimpleNamespace(
            pairs=False,
            policy=SimpleNamespace(max_rows=max_rows),
            _bypasses_to_b12x_zcgemv=lambda rows, gated=False: (
                bypass_max_rows > 0 and rows <= bypass_max_rows
            ),
        )
    )


def _make_flashinfer_cutlass_layer() -> SimpleNamespace:
    # FlashInferCutlassMxfp8LinearKernel never attaches decode_gemv.
    return SimpleNamespace()


# ---------------------------------------------------------------------------
# 1. Env var and compile_factors registration
# ---------------------------------------------------------------------------


def test_env_and_compile_factors_registration(monkeypatch: pytest.MonkeyPatch) -> None:
    import vllm.envs as envs
    from vllm.envs_compile_factors import COMPILE_FACTORS, NOT_COMPILE_FACTORS

    envs_src = ENVS_PY.read_text()
    assert "VLLM_SM120_SITU_MXFP8_ALLOW_SMALL_M: bool = False" in envs_src
    assert '"VLLM_SM120_SITU_MXFP8_ALLOW_SMALL_M":' in envs_src

    assert "VLLM_SM120_SITU_MXFP8_ALLOW_SMALL_M" in COMPILE_FACTORS
    assert "VLLM_SM120_SITU_MXFP8_ALLOW_SMALL_M" not in NOT_COMPILE_FACTORS
    assert "VLLM_SM120_SITU_MXFP8_ALLOW_SMALL_M" in envs.environment_variables

    monkeypatch.delenv("VLLM_SM120_SITU_MXFP8_ALLOW_SMALL_M", raising=False)
    assert envs.VLLM_SM120_SITU_MXFP8_ALLOW_SMALL_M is False
    for raw in ("0", "false", "no", "off", ""):
        monkeypatch.setenv("VLLM_SM120_SITU_MXFP8_ALLOW_SMALL_M", raw)
        assert envs.VLLM_SM120_SITU_MXFP8_ALLOW_SMALL_M is False
    for raw in ("1", "true", "yes", "on", "TRUE", " 1 "):
        monkeypatch.setenv("VLLM_SM120_SITU_MXFP8_ALLOW_SMALL_M", raw)
        assert envs.VLLM_SM120_SITU_MXFP8_ALLOW_SMALL_M is True

    monkeypatch.setenv("VLLM_SM120_SITU_MXFP8_ALLOW_SMALL_M", "1")
    factors = envs.compile_factors()
    assert factors["VLLM_SM120_SITU_MXFP8_ALLOW_SMALL_M"] is True


# ---------------------------------------------------------------------------
# 2. KimiMLP._forward_gate_up_act small-M gating & #67 Rule #3 parity
# ---------------------------------------------------------------------------


def _build_kimi_mlp_gate_up_harness(monkeypatch: pytest.MonkeyPatch):
    from vllm.model_executor.layers.fusion.quant_activation import (
        QuantizedActivation,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kMxfp8Dynamic,
    )

    class _SiluAndMul:
        def __call__(self, x):
            return ("unfused_silu", tuple(x.shape))

    class _SituAndMul:
        def __init__(self, beta: float = 1.0, linear_beta: float | None = 25.0):
            self.beta = float(beta)
            self.linear_beta = None if linear_beta is None else float(linear_beta)

        def __call__(self, x):
            return ("unfused_situ", tuple(x.shape))

    gemv_fn = _extract_fn(DECODE_GEMV_PY, "linear_uses_decode_gemv", {"torch": torch})
    decode_gemv_stub = types.ModuleType(
        "vllm.model_executor.kernels.linear.decode_gemv"
    )
    decode_gemv_stub.SM12X_DECODE_GEMV = SimpleNamespace(max_rows=24)  # type: ignore[attr-defined]
    decode_gemv_stub.linear_uses_decode_gemv = gemv_fn  # type: ignore[attr-defined]
    monkeypatch.setitem(
        sys.modules,
        "vllm.model_executor.kernels.linear.decode_gemv",
        decode_gemv_stub,
    )

    state = SimpleNamespace(
        in_graph=False,
        warmed_keys=set(),
        situ_calls=[],
        silu_calls=[],
    )

    mxfp8_stub = types.ModuleType(
        "vllm.model_executor.layers.quantization.utils.mxfp8_activation"
    )

    def _is_situ_warmed(device, n, padded_n, has_linear_beta):
        return (int(n), int(padded_n), bool(has_linear_beta)) in state.warmed_keys

    def _fake_situ(x, *, beta=1.0, linear_beta=None, padded_width=0):
        n = x.shape[1] // 2
        padded_n = padded_width if padded_width > 0 else n
        state.situ_calls.append((int(x.shape[0]), n, padded_n, beta, linear_beta))
        return QuantizedActivation(
            data=torch.zeros((x.shape[0], padded_n), dtype=torch.float8_e4m3fn),
            scale=torch.full(
                (((x.shape[0] + 127) // 128) * (padded_n // 128) * 512,),
                127,
                dtype=torch.uint8,
            ),
            orig_dtype=torch.bfloat16,
            orig_shape=torch.Size((x.shape[0], padded_n)),
            quant_key=kMxfp8Dynamic,
        )

    def _fake_silu(x, *, clamped=False, padded_width=0):
        n = x.shape[1] // 2
        padded_n = padded_width if padded_width > 0 else n
        state.silu_calls.append((int(x.shape[0]), n, padded_n, clamped))
        return ("fused_silu", int(x.shape[0]), padded_n)

    mxfp8_stub.is_situ_and_mul_mxfp8_swizzled_warmed = _is_situ_warmed  # type: ignore[attr-defined]
    mxfp8_stub.situ_and_mul_mxfp8_swizzled = _fake_situ  # type: ignore[attr-defined]
    mxfp8_stub.silu_and_mul_mxfp8_swizzled = _fake_silu  # type: ignore[attr-defined]
    monkeypatch.setitem(
        sys.modules,
        "vllm.model_executor.layers.quantization.utils.mxfp8_activation",
        mxfp8_stub,
    )

    envs_stub = SimpleNamespace(
        VLLM_PREFILL_QUANT_FUSION=True,
        VLLM_SHARED_EXPERTS_SILU_MXFP8=True,
        VLLM_SHARED_EXPERTS_SILU_MXFP8_PAD_K=False,
        VLLM_PREFILL_POST_GEMM_QUANT=False,
        VLLM_BATCH_INVARIANT=False,
        VLLM_SM120_SITU_MXFP8_ALLOW_SMALL_M=False,
    )
    torch_stub = SimpleNamespace(
        bfloat16=torch.bfloat16,
        float8_e4m3fn=torch.float8_e4m3fn,
        int32=torch.int32,
        Size=torch.Size,
        Tensor=torch.Tensor,
        empty=torch.empty,
        compiler=SimpleNamespace(is_compiling=lambda: False),
        # Deliberately blow up if bare torch.cuda.is_current_stream_capturing
        # is ever invoked inside _forward_gate_up_act.
        cuda=SimpleNamespace(
            is_current_stream_capturing=lambda: (_ for _ in ()).throw(
                AssertionError("bare is_current_stream_capturing() forbidden (#67 #3)")
            )
        ),
    )
    ns = {
        "envs": envs_stub,
        "torch": torch_stub,
        "SiluAndMul": _SiluAndMul,
        "SituAndMul": _SituAndMul,
        "QuantizedActivation": QuantizedActivation,
        "in_cudagraph_capture_or_warmup": lambda: state.in_graph,
    }
    fwd_act = _extract_method(MODEL_PY, "KimiMLP", "_forward_gate_up_act", ns)
    return (
        fwd_act,
        envs_stub,
        state,
        _SituAndMul,
        _SiluAndMul,
        QuantizedActivation,
        kMxfp8Dynamic,
    )


@pytest.mark.parametrize("num_rows", [0, 1, 4, 8, 16, 20, 24, 32])
def test_kimi_mlp_small_m_gating_flashinfer_vs_b12x(
    monkeypatch: pytest.MonkeyPatch, num_rows: int
) -> None:
    (
        fwd_act,
        envs_stub,
        state,
        _SituAndMul,
        _SiluAndMul,
        QuantizedActivation,
        kMxfp8Dynamic,
    ) = _build_kimi_mlp_gate_up_harness(monkeypatch)

    n = 768  # TP8 Kimi-K3 shared_experts intermediate_size (6144 / 8)
    state.warmed_keys.add((n, n, True))

    def _make_mlp(down_proj, act_fn=None):
        return SimpleNamespace(
            _can_fuse_down_proj_mxfp8=True,
            _can_fuse_down_proj_humming_mxfp8=False,
            _humming_down_act_params=None,
            _down_proj_padded_k=0,
            gemm_rs_ar=None,
            act_fn=act_fn or _SituAndMul(beta=1.0, linear_beta=25.0),
            down_proj=down_proj,
            gate_up_proj=lambda inp: (
                _as_cuda_like(
                    torch.zeros(
                        (
                            inp.data.shape[0]
                            if isinstance(inp, QuantizedActivation)
                            else inp.shape[0],
                            2 * n,
                        ),
                        dtype=torch.bfloat16,
                    )
                ),
                None,
            ),
        )

    x_bf16 = torch.zeros((num_rows, 7168), dtype=torch.bfloat16)

    # 1. Default OFF: FlashInferCutlass keeps exact stock `> 24` cutoff (0 drift).
    envs_stub.VLLM_SM120_SITU_MXFP8_ALLOW_SMALL_M = False
    state.situ_calls.clear()
    out_off = fwd_act(_make_mlp(_make_flashinfer_cutlass_layer()), x_bf16)
    if num_rows > 24:
        assert isinstance(out_off, QuantizedActivation)
        assert len(state.situ_calls) == 1
    else:
        assert out_off == ("unfused_situ", (num_rows, 2 * n))
        assert len(state.situ_calls) == 0

    # 2. Opt-in ON + FlashInferCutlass (no decode_gemv): fuses for ALL M > 0!
    envs_stub.VLLM_SM120_SITU_MXFP8_ALLOW_SMALL_M = True
    state.situ_calls.clear()
    out_fi = fwd_act(_make_mlp(_make_flashinfer_cutlass_layer()), x_bf16)
    if num_rows > 0:
        assert isinstance(out_fi, QuantizedActivation)
        assert state.situ_calls == [(num_rows, n, n, 1.0, 25.0)]
    else:
        assert out_fi == ("unfused_situ", (0, 2 * n))
        assert len(state.situ_calls) == 0

    # 3. Opt-in ON + FlashInferCutlass with QuantizedActivation input (!71 SP-AG).
    if num_rows > 0:
        qa_in = QuantizedActivation(
            data=torch.zeros((num_rows, 7168), dtype=torch.float8_e4m3fn),
            scale=torch.full((56 * 512,), 127, dtype=torch.uint8),
            orig_dtype=torch.bfloat16,
            orig_shape=torch.Size((num_rows, 7168)),
            quant_key=kMxfp8Dynamic,
        )
        state.situ_calls.clear()
        out_qa = fwd_act(_make_mlp(_make_flashinfer_cutlass_layer()), qa_in)
        assert isinstance(out_qa, QuantizedActivation)
        assert state.situ_calls == [(num_rows, n, n, 1.0, 25.0)]

    # 4. Opt-in ON + B12xMxfp8LinearKernel with SM12X_DECODE_GEMV (max_rows=24):
    #    MUST stay unfused BF16 at M <= 24 so SM12X_DECODE_GEMV runs, fuse at M=32!
    state.situ_calls.clear()
    out_b12x = fwd_act(_make_mlp(_make_b12x_gemv_layer(max_rows=24)), x_bf16)
    if num_rows > 24:
        assert isinstance(out_b12x, QuantizedActivation)
        assert len(state.situ_calls) == 1
    else:
        assert out_b12x == ("unfused_situ", (num_rows, 2 * n))
        assert len(state.situ_calls) == 0

    # 5. Opt-in ON + B12x with zcgemv bypass for rows <= 8:
    #    linear_uses_decode_gemv is False for 1..8 and 32 -> fuses;
    #    True for 16, 20, 24 -> keeps decode_gemv.
    state.situ_calls.clear()
    out_zc = fwd_act(
        _make_mlp(_make_b12x_gemv_layer(max_rows=24, bypass_max_rows=8)), x_bf16
    )
    expect_zc_fuse = num_rows > 0 and (num_rows <= 8 or num_rows > 24)
    assert isinstance(out_zc, QuantizedActivation) is expect_zc_fuse

    # 6. Safety guard: SiluAndMul stays on stock `> 24` even when ALLOW_SMALL_M=True
    #    (avoids zero-scale pad rows / unwarmed silu kernel inside CG capture).
    state.silu_calls.clear()
    out_silu = fwd_act(
        _make_mlp(_make_flashinfer_cutlass_layer(), act_fn=_SiluAndMul()), x_bf16
    )
    if num_rows > 24:
        assert out_silu == ("fused_silu", num_rows, n)
        assert len(state.silu_calls) == 1
    else:
        assert out_silu == ("unfused_silu", (num_rows, 2 * n))
        assert len(state.silu_calls) == 0


def test_kimi_mlp_cudagraph_warmup_capture_parity_and_padded_k(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#67 Rule #3: `KimiMLP._forward_gate_up_act` uses
    `in_cudagraph_capture_or_warmup()` so CG warmup and capture ALWAYS take the
    exact same branch (both fused when warmed, both fallback when unwarmed)."""
    (
        fwd_act,
        envs_stub,
        state,
        _SituAndMul,
        _,
        QuantizedActivation,
        _,
    ) = _build_kimi_mlp_gate_up_harness(monkeypatch)

    envs_stub.VLLM_SM120_SITU_MXFP8_ALLOW_SMALL_M = True
    envs_stub.VLLM_SHARED_EXPERTS_SILU_MXFP8_PAD_K = True

    n, padded_k = 288, 384
    mlp = SimpleNamespace(
        _can_fuse_down_proj_mxfp8=True,
        _can_fuse_down_proj_humming_mxfp8=False,
        _humming_down_act_params=None,
        _down_proj_padded_k=padded_k,
        gemm_rs_ar=None,
        act_fn=_SituAndMul(beta=4.0, linear_beta=None),
        down_proj=_make_flashinfer_cutlass_layer(),
        gate_up_proj=lambda inp: (
            _as_cuda_like(torch.zeros((inp.shape[0], 2 * n), dtype=torch.bfloat16)),
            None,
        ),
    )
    x8 = torch.zeros((8, 7168), dtype=torch.bfloat16)

    # Unwarmed: eager fuses, BOTH CG warmup and capture fall back identically.
    state.in_graph = False
    assert isinstance(fwd_act(mlp, x8), QuantizedActivation)
    state.in_graph = True
    assert fwd_act(mlp, x8) == ("unfused_situ", (8, 2 * n))

    # Warmed for (288, 384, has_linear_beta=False): CG warmup & capture fuse!
    state.warmed_keys.add((n, padded_k, False))
    state.situ_calls.clear()
    state.in_graph = True
    out = fwd_act(mlp, x8)
    assert isinstance(out, QuantizedActivation)
    assert out.orig_shape == torch.Size((8, padded_k))
    assert state.situ_calls == [(8, n, padded_k, 4.0, None)]


# ---------------------------------------------------------------------------
# 3. KimiMoE.forward small-M gating & #67 Rule #3 parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num_tokens", [0, 1, 4, 8, 16, 20, 24, 32])
def test_kimi_moe_small_m_shared_quant_and_cg_parity(
    monkeypatch: pytest.MonkeyPatch, num_tokens: int
) -> None:
    from vllm.model_executor.layers.fusion.quant_activation import (
        QuantizedActivation,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kMxfp8Dynamic,
    )

    gemv_fn = _extract_fn(DECODE_GEMV_PY, "linear_uses_decode_gemv", {"torch": torch})
    decode_gemv_stub = types.ModuleType(
        "vllm.model_executor.kernels.linear.decode_gemv"
    )
    decode_gemv_stub.SM12X_DECODE_GEMV = SimpleNamespace(max_rows=24)  # type: ignore[attr-defined]
    decode_gemv_stub.linear_uses_decode_gemv = gemv_fn  # type: ignore[attr-defined]
    monkeypatch.setitem(
        sys.modules,
        "vllm.model_executor.kernels.linear.decode_gemv",
        decode_gemv_stub,
    )

    state = SimpleNamespace(in_graph=False, warmed=set(), quant_calls=[])
    mxfp8_stub = types.ModuleType(
        "vllm.model_executor.layers.quantization.utils.mxfp8_activation"
    )
    mxfp8_stub.is_quantize_mxfp8_rows_swizzled_warmed = (  # type: ignore[attr-defined]
        lambda _dev, k: int(k) in state.warmed
    )

    def _fake_quant(x):
        state.quant_calls.append(int(x.shape[0]))
        return QuantizedActivation(
            data=torch.zeros_like(x, dtype=torch.float8_e4m3fn),
            scale=torch.full(
                (((x.shape[0] + 127) // 128) * (x.shape[1] // 128) * 512,),
                127,
                dtype=torch.uint8,
            ),
            orig_dtype=torch.bfloat16,
            orig_shape=x.shape,
            quant_key=kMxfp8Dynamic,
        )

    mxfp8_stub.quantize_mxfp8_activation_swizzled = _fake_quant  # type: ignore[attr-defined]
    monkeypatch.setitem(
        sys.modules,
        "vllm.model_executor.layers.quantization.utils.mxfp8_activation",
        mxfp8_stub,
    )

    envs_stub = SimpleNamespace(
        VLLM_PREFILL_QUANT_FUSION=True,
        VLLM_BATCH_INVARIANT=False,
        VLLM_KIMI_K3_SM120_DECODE_ATTN_RES_FUSE=False,
        VLLM_SM120_SITU_MXFP8_ALLOW_SMALL_M=False,
    )
    torch_stub = SimpleNamespace(
        bfloat16=torch.bfloat16,
        Tensor=torch.Tensor,
        compiler=SimpleNamespace(is_compiling=lambda: False),
        cuda=SimpleNamespace(
            is_current_stream_capturing=lambda: (_ for _ in ()).throw(
                AssertionError("bare is_current_stream_capturing() forbidden (#67 #3)")
            )
        ),
    )
    ns = {
        "envs": envs_stub,
        "torch": torch_stub,
        "QuantizedActivation": QuantizedActivation,
        "in_cudagraph_capture_or_warmup": lambda: state.in_graph,
    }
    moe_fwd = _extract_method(MODEL_PY, "KimiMoE", "forward", ns)

    seen: dict[str, Any] = {}

    def _make_moe(down_layer, shared_gate_up):
        return SimpleNamespace(
            use_mega_moe=False,
            _can_share_mxfp8_input=True,
            _can_share_humming_mxfp8_input=False,
            routed_expert_down_proj=down_layer,
            shared_experts=SimpleNamespace(gate_up_proj=shared_gate_up),
            _maybe_overlap_router_and_down_proj=lambda h, *, down_proj_input=None: (
                seen.__setitem__("down_proj_input", down_proj_input)
                or (h, "logits", None)
            ),
            experts=lambda *, hidden_states, router_logits, shared_experts_input: (
                seen.__setitem__("shared_experts_input", shared_experts_input)
                or torch.zeros((num_tokens, 7168), dtype=torch.bfloat16)
            ),
        )

    hidden = _as_cuda_like(torch.zeros((num_tokens, 7168), dtype=torch.bfloat16))
    state.warmed.add(7168)

    # 1. Default OFF: FlashInferCutlass stays on `> 24` (0 drift).
    envs_stub.VLLM_SM120_SITU_MXFP8_ALLOW_SMALL_M = False
    state.quant_calls.clear()
    seen.clear()
    moe_fwd(
        _make_moe(_make_flashinfer_cutlass_layer(), _make_flashinfer_cutlass_layer()),
        hidden,
    )
    assert (len(state.quant_calls) == 1) is (num_tokens > 24)
    assert isinstance(seen["down_proj_input"], QuantizedActivation) is (num_tokens > 24)

    # 2. Opt-in ON + both FlashInferCutlass: shares 1 quant for ALL M > 0!
    envs_stub.VLLM_SM120_SITU_MXFP8_ALLOW_SMALL_M = True
    state.quant_calls.clear()
    seen.clear()
    moe_fwd(
        _make_moe(_make_flashinfer_cutlass_layer(), _make_flashinfer_cutlass_layer()),
        hidden,
    )
    assert (len(state.quant_calls) == 1) is (num_tokens > 0)
    assert isinstance(seen["down_proj_input"], QuantizedActivation) is (num_tokens > 0)
    assert isinstance(seen["shared_experts_input"], QuantizedActivation) is (
        num_tokens > 0
    )

    # 3. Opt-in ON + EITHER consumer uses SM12X_DECODE_GEMV (M <= 24):
    #    must skip shared quant so decode_gemv is never bypassed!
    for pair in (
        (_make_b12x_gemv_layer(max_rows=24), _make_flashinfer_cutlass_layer()),
        (_make_flashinfer_cutlass_layer(), _make_b12x_gemv_layer(max_rows=24)),
    ):
        state.quant_calls.clear()
        seen.clear()
        moe_fwd(_make_moe(*pair), hidden)
        assert (len(state.quant_calls) == 1) is (num_tokens > 24)

    # 4. #67 Rule #3: inside CG warmup/capture, unwarmed skips, warmed fuses.
    if num_tokens > 0:
        state.in_graph = True
        state.warmed.clear()
        state.quant_calls.clear()
        moe_fwd(
            _make_moe(
                _make_flashinfer_cutlass_layer(), _make_flashinfer_cutlass_layer()
            ),
            hidden,
        )
        assert state.quant_calls == []

        state.warmed.add(7168)
        moe_fwd(
            _make_moe(
                _make_flashinfer_cutlass_layer(), _make_flashinfer_cutlass_layer()
            ),
            hidden,
        )
        assert state.quant_calls == [num_tokens]


# ---------------------------------------------------------------------------
# 4. Warmup key registration in kimi_k3_triton_warmup.py
# ---------------------------------------------------------------------------


def test_warm_situ_and_mul_mxfp8_swizzled_registers_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `_warm_situ_and_mul_mxfp8_swizzled` deduplicates all eligible
    `_can_fuse_down_proj_mxfp8` `KimiMLP` layers and `_can_share_mxfp8_input`
    `KimiMoE` layers, registers exact keys in `_SITU_SWIZZLED_WARMED_KEYS` and
    `_SWIZZLED_QUANT_WARMED_KEYS`, and respects env/capability/dtype guards."""
    from vllm.model_executor.layers.activation import SiluAndMul, SituAndMul
    from vllm.model_executor.layers.quantization.utils import (
        mxfp8_activation as act_mod,
    )
    from vllm.model_executor.warmup import kimi_k3_triton_warmup as kkw

    def _make_situ(beta: float, linear_beta: float | None) -> SituAndMul:
        op = SituAndMul.__new__(SituAndMul)
        torch.nn.Module.__init__(op)
        op.beta = float(beta)
        op.linear_beta = None if linear_beta is None else float(linear_beta)
        return op

    def _make_silu() -> SiluAndMul:
        op = SiluAndMul.__new__(SiluAndMul)
        torch.nn.Module.__init__(op)
        return op

    situ_launches: list[tuple[tuple[int, int], dict[str, Any]]] = []
    quant_launches: list[tuple[tuple[int, int], dict[str, Any]]] = []

    class _FakeKernel:
        def __init__(self, sink: list[tuple[tuple[int, int], dict[str, Any]]]):
            self.sink = sink

        def __getitem__(self, grid):
            def _launch(*_args, **kwargs):
                self.sink.append((grid, kwargs))

            return _launch

    monkeypatch.setattr(
        act_mod, "_situ_and_mul_mxfp8_swizzled_kernel", _FakeKernel(situ_launches)
    )
    monkeypatch.setattr(
        act_mod, "_quantize_mxfp8_rows_swizzled_kernel", _FakeKernel(quant_launches)
    )
    monkeypatch.setattr(act_mod, "_SITU_SWIZZLED_WARMED_KEYS", set())
    monkeypatch.setattr(act_mod, "_SWIZZLED_QUANT_WARMED_KEYS", set())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    # Wrap torch.zeros inside kimi_k3_triton_warmup so dummy tensors are CUDA-like
    # on CPU while keeping real alignment & executing real mxfp8_activation wrappers.
    orig_zeros = torch.zeros
    monkeypatch.setattr(
        kkw.torch,
        "zeros",
        lambda *args, **kw: _as_cuda_like(
            orig_zeros(*args, dtype=kw.get("dtype", torch.bfloat16))
        ),
    )

    cap_family = [120]
    monkeypatch.setattr(kkw.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        kkw.current_platform,
        "is_device_capability_family",
        lambda c: c == cap_family[0],
    )
    monkeypatch.setattr(kkw.envs, "VLLM_PREFILL_QUANT_FUSION", True)
    monkeypatch.setattr(kkw.envs, "VLLM_SHARED_EXPERTS_SILU_MXFP8", True)
    monkeypatch.setattr(kkw.envs, "VLLM_SHARED_EXPERTS_SILU_MXFP8_PAD_K", False)
    monkeypatch.setattr(kkw.envs, "VLLM_BATCH_INVARIANT", False)

    def _mlp_mod(
        n: int,
        *,
        can_fuse: bool = True,
        padded_k: int = 0,
        beta: float = 1.0,
        linear_beta: float | None = 25.0,
        use_silu: bool = False,
        gemm_rs_ar: object | None = None,
    ) -> torch.nn.Module:
        m = torch.nn.Module()
        m._can_fuse_down_proj_mxfp8 = can_fuse
        m._down_proj_padded_k = padded_k
        m.gemm_rs_ar = gemm_rs_ar
        m.act_fn = _make_silu() if use_silu else _make_situ(beta, linear_beta)
        m.down_proj = SimpleNamespace(input_size_per_partition=n)
        return m

    def _moe_mod(k: int, *, can_share: bool = True) -> torch.nn.Module:
        m = torch.nn.Module()
        m._can_share_mxfp8_input = can_share
        m.routed_expert_down_proj = SimpleNamespace(input_size_per_partition=k)
        return m

    model = torch.nn.Module()
    model.dense_mlp = _mlp_mod(1792, beta=1.0, linear_beta=25.0)
    model.shared_0 = _mlp_mod(768, beta=1.0, linear_beta=25.0)
    model.shared_1 = _mlp_mod(768, beta=1.0, linear_beta=25.0)  # duplicate -> deduped
    model.shared_no_lin = _mlp_mod(768, beta=4.0, linear_beta=None)
    model.shared_padded = _mlp_mod(288, padded_k=384, beta=1.0, linear_beta=25.0)
    model.disabled_mlp = _mlp_mod(1024, can_fuse=False)
    model.rs_ar_mlp = _mlp_mod(1024, gemm_rs_ar=object())
    model.silu_mlp = _mlp_mod(1024, use_silu=True)
    model.moe_0 = _moe_mod(7168, can_share=True)
    model.moe_1 = _moe_mod(7168, can_share=True)  # duplicate -> deduped
    model.moe_off = _moe_mod(3584, can_share=False)

    cpu_dev = torch.device("cpu")
    worker = SimpleNamespace(
        device=cpu_dev,
        model_config=SimpleNamespace(
            dtype=torch.bfloat16,
            hf_text_config=SimpleNamespace(hidden_size=7168),
        ),
        get_model=lambda: model,
    )

    # 1. PAD_K=False: warms (1792,1792,True), (768,768,True), (768,768,False) + k=7168.
    kkw._warm_situ_and_mul_mxfp8_swizzled(worker)  # type: ignore[arg-type]
    assert len(situ_launches) == 3
    assert len(quant_launches) == 1
    assert act_mod.is_situ_and_mul_mxfp8_swizzled_warmed(cpu_dev, 1792, 1792, True)
    assert act_mod.is_situ_and_mul_mxfp8_swizzled_warmed(cpu_dev, 768, 768, True)
    assert act_mod.is_situ_and_mul_mxfp8_swizzled_warmed(cpu_dev, 768, 768, False)
    assert not act_mod.is_situ_and_mul_mxfp8_swizzled_warmed(cpu_dev, 288, 384, True)
    assert not act_mod.is_situ_and_mul_mxfp8_swizzled_warmed(cpu_dev, 1024, 1024, True)
    assert act_mod.is_quantize_mxfp8_rows_swizzled_warmed(cpu_dev, 7168)
    assert not act_mod.is_quantize_mxfp8_rows_swizzled_warmed(cpu_dev, 3584)

    # 2. PAD_K=True: also warms padded-K (288 -> 384)!
    situ_launches.clear()
    quant_launches.clear()
    act_mod._SITU_SWIZZLED_WARMED_KEYS.clear()
    monkeypatch.setattr(kkw.envs, "VLLM_SHARED_EXPERTS_SILU_MXFP8_PAD_K", True)
    kkw._warm_situ_and_mul_mxfp8_swizzled(worker)  # type: ignore[arg-type]
    assert len(situ_launches) == 4
    assert act_mod.is_situ_and_mul_mxfp8_swizzled_warmed(cpu_dev, 288, 384, True)

    # 3. Non-SM12x (e.g. SM103 B300) skips completely.
    situ_launches.clear()
    quant_launches.clear()
    cap_family[0] = 100
    kkw._warm_situ_and_mul_mxfp8_swizzled(worker)  # type: ignore[arg-type]
    assert situ_launches == [] and quant_launches == []

    # 4. VLLM_BATCH_INVARIANT=True skips completely.
    cap_family[0] = 120
    monkeypatch.setattr(kkw.envs, "VLLM_BATCH_INVARIANT", True)
    kkw._warm_situ_and_mul_mxfp8_swizzled(worker)  # type: ignore[arg-type]
    assert situ_launches == [] and quant_launches == []

    # 5. Top-level kimi_k3_triton_warmup invokes _warm_situ_and_mul_mxfp8_swizzled.
    called_warmers: list[str] = []
    monkeypatch.setattr(kkw.current_platform, "is_rocm", lambda: False)
    monkeypatch.setattr(kkw, "_get_kda_layer", lambda _w: object())
    monkeypatch.setattr(
        kkw, "_warm_attn_res", lambda _w: called_warmers.append("attn_res")
    )
    monkeypatch.setattr(
        kkw,
        "_warm_routed_norm_mxfp8",
        lambda _w: called_warmers.append("routed_norm"),
    )
    monkeypatch.setattr(
        kkw,
        "_warm_situ_and_mul_mxfp8_swizzled",
        lambda _w: called_warmers.append("situ_mxfp8"),
    )
    monkeypatch.setattr(
        kkw,
        "_warm_recurrent_kda",
        lambda _l, _d: called_warmers.append("recurrent_kda"),
    )
    kkw.kimi_k3_triton_warmup(worker)  # type: ignore[arg-type]
    assert called_warmers == ["attn_res", "routed_norm", "situ_mxfp8", "recurrent_kda"]


# ---------------------------------------------------------------------------
# 5. Small-M _situ_and_mul_mxfp8_swizzled_kernel OOB & F8_128x4 swizzle audit
# ---------------------------------------------------------------------------


def _cpu_mirror_situ_and_mul_mxfp8_swizzled_kernel(
    x: torch.Tensor,
    *,
    beta: float = 1.0,
    linear_beta: float | None = None,
    padded_width: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact CTA-by-CTA CPU mirror of `_situ_and_mul_mxfp8_swizzled_kernel`
    verifying zero OOB reads/writes, exact 1x write coverage per element,
    UE8M0=127 on all padding rows/CTAs, and F8_128x4 swizzle parity."""
    num_tokens, width2 = int(x.shape[0]), int(x.shape[1])
    assert width2 % 64 == 0
    n = width2 // 2
    padded_n = padded_width if padded_width > 0 else n
    assert n % 32 == 0 and padded_n >= n and padded_n % 128 == 0
    k_tiles = padded_n // 128
    m_pad = num_tokens  # For M < 1024, _resolve_m16_pad(M) == M.
    m_tiles = (num_tokens + 127) // 128 if num_tokens > 0 else 0
    block_m = 8
    subs_per_tile = 128 // block_m  # 16
    subs_per_r4 = 32 // block_m  # 4

    codes = torch.full((m_pad, padded_n), 0xEE, dtype=torch.uint8)
    scales = torch.full((m_tiles * k_tiles * 512,), 0xEE, dtype=torch.uint8)
    code_writes = torch.zeros((m_pad, padded_n), dtype=torch.int32)
    scale_writes = torch.zeros((m_tiles * k_tiles * 512,), dtype=torch.int32)

    for pid_m in range(m_tiles * subs_per_tile):
        m_tile = pid_m // subs_per_tile
        sub = pid_m % subs_per_tile
        r4 = sub // subs_per_r4
        r32 = (sub % subs_per_r4) * block_m + torch.arange(block_m)
        rows = m_tile * 128 + r4 * 32 + r32
        valid_row = rows < num_tokens
        pad_row = rows < m_pad

        for pid_kt in range(k_tiles):
            cols = pid_kt * 128 + torch.arange(128)
            valid_col = cols < n
            load_mask = valid_row[:, None] & valid_col[None, :]

            # Strict OOB read check on every unmasked lane.
            a = torch.zeros((block_m, 128), dtype=torch.float32)
            b = torch.zeros((block_m, 128), dtype=torch.float32)
            for ri in range(block_m):
                r = int(rows[ri])
                if not valid_row[ri]:
                    continue
                assert 0 <= r < num_tokens
                for ci in range(128):
                    c = int(cols[ci])
                    if valid_col[ci]:
                        assert 0 <= c < n and n + c < width2
                        a[ri, ci] = float(x[r, c])
                        b[ri, ci] = float(x[r, n + c])

            gate = beta * torch.tanh(a / beta) * torch.sigmoid(a)
            up = (
                linear_beta * torch.tanh(b / linear_beta)
                if linear_beta is not None
                else b
            )
            val = torch.where(
                load_mask, (gate * up).to(torch.bfloat16).to(torch.float32), 0.0
            )
            vals_g = val.view(block_m, 4, 32)
            amax = vals_g.abs().amax(dim=-1)
            scaled = amax * (1.0 / 448.0)
            bits = scaled.view(torch.int32)
            mant = bits & 0x7FFFFF
            bits = torch.where(mant != 0, (bits + 0x800000) & 0x7F800000, bits)
            sf = ((bits >> 23) & 0xFF).to(torch.int32)
            sf = torch.where(amax == 0.0, torch.full_like(sf, 127), sf)
            inv_bits = torch.where(
                (sf == 0) | (sf >= 255), torch.zeros_like(sf), (254 - sf) << 23
            ).to(torch.int32)
            inv_scale = inv_bits.view(torch.float32)
            cta_codes = (
                (vals_g * inv_scale[..., None])
                .to(torch.float8_e4m3fn)
                .view(torch.uint8)
                .view(block_m, 128)
            )

            # Masked store to codes_ptr: zero OOB writes!
            for ri in range(block_m):
                if pad_row[ri]:
                    r = int(rows[ri])
                    assert 0 <= r < m_pad
                    codes[r, cols] = cta_codes[ri]
                    code_writes[r, cols] += 1

            # Swizzled F8_128x4 store to scales_ptr: padding rows -> UE8M0 127!
            scale_u8 = torch.where(
                pad_row[:, None],
                sf.to(torch.uint8),
                torch.full((block_m, 4), 127, dtype=torch.uint8),
            )
            k4 = torch.arange(4)
            scale_base = (m_tile * k_tiles + pid_kt) * 512 + r4 * 4
            scale_offs = scale_base + r32[:, None] * 16 + k4[None, :]
            assert int(scale_offs.min()) >= 0
            assert int(scale_offs.max()) < scales.numel()
            scales[scale_offs] = scale_u8
            scale_writes[scale_offs] += 1

    return codes.view(torch.float8_e4m3fn), scales, code_writes, scale_writes


@pytest.mark.parametrize("m", [1, 2, 4, 7, 8, 15, 16, 20, 24, 32, 128, 129])
@pytest.mark.parametrize(
    ("n", "padded_n", "linear_beta"),
    [
        (768, 768, 25.0),
        (1792, 1792, None),
        (288, 384, 25.0),
    ],
)
def test_situ_small_m_kernel_padding_zero_oob_and_swizzle_parity(
    m: int, n: int, padded_n: int, linear_beta: float | None
) -> None:
    """Verify `_situ_and_mul_mxfp8_swizzled_kernel` across small M=1..24 and
    multi-tile M=129: zero OOB reads/writes, strict 1x bijection, UE8M0 unity
    127 on all padding CTAs/rows, and bit-exact F8_128x4 swizzle parity."""
    from vllm.model_executor.layers.quantization.utils.mxfp8_activation import (
        situ_and_mul_mxfp8_swizzled_reference,
    )
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        swizzle_mxfp8_scale,
    )

    g = torch.Generator().manual_seed(1000 * m + n)
    x = (torch.randn((m, 2 * n), generator=g) * 3.0).to(torch.bfloat16)

    padded_arg = padded_n if padded_n > n else 0
    codes, scales, code_writes, scale_writes = (
        _cpu_mirror_situ_and_mul_mxfp8_swizzled_kernel(
            x, beta=1.0, linear_beta=linear_beta, padded_width=padded_arg
        )
    )
    ref_codes, ref_scales = situ_and_mul_mxfp8_swizzled_reference(
        x, beta=1.0, linear_beta=linear_beta, padded_width=padded_arg, m_pad=m
    )

    assert torch.all(code_writes == 1), f"Non-bijective code writes for M={m}, N={n}"
    assert torch.all(scale_writes == 1), f"Non-bijective scale writes for M={m}, N={n}"
    assert torch.equal(codes.view(torch.uint8), ref_codes.view(torch.uint8))
    assert torch.equal(scales, ref_scales)

    # Verify every padding row [m, m_tiles * 128) carries UE8M0 unity 127.
    m_tiles = (m + 127) // 128
    k_tiles = padded_n // 128
    unswizzled = (
        scales.view(m_tiles, k_tiles, 32, 4, 4)
        .permute(0, 3, 2, 1, 4)
        .contiguous()
        .view(m_tiles * 128, k_tiles * 4)
    )
    if m_tiles * 128 > m:
        assert torch.all(unswizzled[m:] == 127), (
            f"Padding rows [M={m}..{m_tiles * 128}) must store UE8M0 unity 127"
        )
    if padded_n > n:
        assert torch.all(codes[:, n:].view(torch.uint8) == 0)
        assert torch.all(unswizzled[:m, n // 32 :] == 127)

    # Cross-check F8_128x4 swizzle layout parity against FlashInfer's
    # `swizzle_mxfp8_scale` on all valid rows [0:m).
    fi_swizzled = swizzle_mxfp8_scale(unswizzled[:m].contiguous(), M=m, K=padded_n)
    fi_unswizzled = (
        fi_swizzled.view(m_tiles, k_tiles, 32, 4, 4)
        .permute(0, 3, 2, 1, 4)
        .contiguous()
        .view(m_tiles * 128, k_tiles * 4)
    )
    assert torch.equal(unswizzled[:m], fi_unswizzled[:m])


# ---------------------------------------------------------------------------
# 6. AST / #67 Rule #3 guard & zero-regression parse checks
# ---------------------------------------------------------------------------


def test_rule67_ast_guard_and_zero_regression_parse() -> None:
    """#67 Rule #3: zero bare `is_current_stream_capturing()` in
    `KimiMLP._forward_gate_up_act`, `KimiMoE.forward`, and
    `_warm_situ_and_mul_mxfp8_swizzled`, plus syntax check of all touched files."""
    for path in (
        ENVS_PY,
        COMPILE_FACTORS_PY,
        MODEL_PY,
        MXFP8_ACT_PY,
        WARMUP_PY,
        SP_AG_TEST_PY,
        DECODE_ATTN_RES_TEST_PY,
    ):
        ast.parse(path.read_text(), filename=str(path))

    targets: list[tuple[pathlib.Path, str | None, str, bool]] = [
        (MODEL_PY, "KimiMLP", "_forward_gate_up_act", True),
        (MODEL_PY, "KimiMoE", "forward", True),
        (WARMUP_PY, None, "_warm_situ_and_mul_mxfp8_swizzled", False),
        (WARMUP_PY, None, "kimi_k3_triton_warmup", False),
    ]
    for path, cls_name, fn_name, must_call_cg_helper in targets:
        src = path.read_text()
        tree = ast.parse(src, filename=str(path))
        if cls_name is None:
            fn_node = next(
                n
                for n in tree.body
                if isinstance(n, ast.FunctionDef) and n.name == fn_name
            )
        else:
            cls_node = next(
                n
                for n in tree.body
                if isinstance(n, ast.ClassDef) and n.name == cls_name
            )
            fn_node = next(
                n
                for n in cls_node.body
                if isinstance(n, ast.FunctionDef) and n.name == fn_name
            )
        snippet = ast.get_source_segment(src, fn_node)
        assert snippet is not None
        assert "is_current_stream_capturing" not in snippet, (
            f"{path.name}:{cls_name}.{fn_name} calls bare is_current_stream_capturing()"
        )
        if must_call_cg_helper:
            assert "in_cudagraph_capture_or_warmup()" in snippet

    warmup_src = WARMUP_PY.read_text()
    assert "def _warm_situ_and_mul_mxfp8_swizzled(" in warmup_src
    assert "_warm_situ_and_mul_mxfp8_swizzled(worker)" in warmup_src
