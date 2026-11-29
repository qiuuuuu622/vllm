# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM120 native fused KDA decode tests for GLM-5.3-Flash.

Covers:
1. CPU-runnable backend resolution, single-launch dispatch, and binding checks.
2. CUDA numerical parity (plain T=1 decode, multi-slot MTP verify, RecoverSSM
   verify + rollback commit, padding/null slots, lower_bound, conv_bias,
   SD/DS conv-state layouts, FP32/BF16 recurrent state, and CUDA-graph replay).
"""

from math import prod
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from transformers import Glm5NextTextConfig

import vllm._custom_ops as ops
from vllm.models.glm5next.common import kda as glm5_kda
from vllm.platforms import current_platform
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

D = 128
W = 4
LOWER_BOUND = -5.0
REPO_ROOT = Path(__file__).resolve().parents[3]


def _has_cuda_native_fused_kda() -> bool:
    if not current_platform.is_cuda():
        return False
    if not hasattr(torch.ops._C, "fused_kda_decode"):
        return False
    return (
        current_platform.is_device_capability(90)
        or current_platform.is_device_capability_family(100)
        or current_platform.is_device_capability_family(120)
    )


_requires_cuda_native_kda = pytest.mark.skipif(
    not _has_cuda_native_fused_kda(),
    reason="Requires CUDA SM90/SM10x/SM12x with torch.ops._C.fused_kda_decode built",
)


# ---------------------------------------------------------------------------
# CPU-runnable unit tests (backend resolution, dispatch, binding consistency)
# ---------------------------------------------------------------------------


def _mock_platform(
    monkeypatch: pytest.MonkeyPatch,
    *,
    is_cuda: bool = True,
    cap_major: int = 12,
    cap_minor: int = 0,
    has_native_op: bool = True,
    has_fi_t1: bool = False,
    has_fi_packed: bool = False,
    dim_first: bool = False,
) -> None:
    fake_platform = SimpleNamespace(
        is_cuda=lambda: is_cuda,
        is_rocm=lambda: False,
        is_device_capability=lambda cap: (
            is_cuda and (cap_major * 10 + cap_minor) == cap
        ),
        is_device_capability_family=lambda fam: is_cuda and (cap_major * 10) == fam,
    )
    monkeypatch.setattr(glm5_kda, "current_platform", fake_platform)
    monkeypatch.setattr(glm5_kda, "has_flashinfer_fused_kda_decode", lambda: has_fi_t1)
    monkeypatch.setattr(
        glm5_kda, "has_flashinfer_packed_fused_kda_decode", lambda: has_fi_packed
    )
    monkeypatch.setattr(glm5_kda, "is_conv_state_dim_first", lambda: dim_first)
    if has_native_op:
        monkeypatch.setattr(
            torch.ops._C,
            "fused_kda_decode",
            lambda *args, **kwargs: None,
            raising=False,
        )
    else:
        # A registered op re-resolves after delattr; hide the namespace instead.
        monkeypatch.setattr(torch.ops, "_C", SimpleNamespace())


@pytest.mark.parametrize("num_heads", [8, 12, 16, 24, 32, 48, 64, 96])
@pytest.mark.parametrize("query_len", [1, 4, 8])
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("dim_first", [False, True])
@pytest.mark.parametrize("use_recoverssm", [False, True])
def test_sm120_backend_resolution_auto_selects_native(
    monkeypatch: pytest.MonkeyPatch,
    num_heads: int,
    query_len: int,
    state_dtype: torch.dtype,
    dim_first: bool,
    use_recoverssm: bool,
) -> None:
    _mock_platform(
        monkeypatch,
        cap_major=12,
        cap_minor=0,
        has_native_op=True,
        has_fi_t1=False,
        has_fi_packed=False,
        dim_first=dim_first,
    )
    assert (
        glm5_kda._resolve_kda_decode_backend(
            "auto",
            num_heads,
            D,
            W,
            query_len,
            torch.bfloat16,
            torch.bfloat16,
            state_dtype,
            LOWER_BOUND,
            use_recoverssm=use_recoverssm,
        )
        == "native"
    )
    assert (
        glm5_kda._resolve_kda_decode_backend(
            "native",
            num_heads,
            D,
            W,
            query_len,
            torch.bfloat16,
            torch.bfloat16,
            state_dtype,
            None,
            use_recoverssm=use_recoverssm,
        )
        == "native"
    )
    assert (
        glm5_kda._resolve_kda_decode_backend(
            "triton",
            num_heads,
            D,
            W,
            query_len,
            torch.bfloat16,
            torch.bfloat16,
            state_dtype,
            LOWER_BOUND,
            use_recoverssm=use_recoverssm,
        )
        == "triton"
    )


def test_sm120_explicit_flashinfer_and_invalid_backend_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_platform(monkeypatch, cap_major=12, cap_minor=0, has_native_op=True)
    with pytest.raises(RuntimeError, match="SM10x"):
        glm5_kda._resolve_kda_decode_backend(
            "flashinfer",
            64,
            D,
            W,
            4,
            torch.bfloat16,
            torch.bfloat16,
            torch.float32,
            LOWER_BOUND,
        )
    with pytest.raises(ValueError, match="Unsupported GLM-5.3 KDA decode backend"):
        glm5_kda._resolve_kda_decode_backend(
            "bogus",
            64,
            D,
            W,
            1,
            torch.bfloat16,
            torch.bfloat16,
            torch.float32,
            LOWER_BOUND,
        )


def test_sm100_backend_resolution_preserves_flashinfer_and_adds_recoverssm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_platform(
        monkeypatch,
        cap_major=10,
        cap_minor=0,
        has_native_op=True,
        has_fi_t1=True,
        has_fi_packed=True,
        dim_first=False,
    )
    # Existing SM100 FlashInfer behavior preserved.
    for num_heads in (16, 64):
        for q_len in (1, 4):
            assert (
                glm5_kda._resolve_kda_decode_backend(
                    "auto",
                    num_heads,
                    D,
                    W,
                    q_len,
                    torch.bfloat16,
                    torch.bfloat16,
                    torch.float32,
                    LOWER_BOUND,
                    use_recoverssm=False,
                )
                == "flashinfer"
            )
    # 8-head spec decode without RecoverSSM stays Triton on SM100.
    assert (
        glm5_kda._resolve_kda_decode_backend(
            "auto",
            8,
            D,
            W,
            3,
            torch.bfloat16,
            torch.bfloat16,
            torch.float32,
            LOWER_BOUND,
            use_recoverssm=False,
        )
        == "triton"
    )
    # RecoverSSM draft-verify uses native on SM100 (FlashInfer cannot emit records).
    assert (
        glm5_kda._resolve_kda_decode_backend(
            "auto",
            64,
            D,
            W,
            4,
            torch.bfloat16,
            torch.bfloat16,
            torch.bfloat16,
            LOWER_BOUND,
            use_recoverssm=True,
        )
        == "native"
    )
    with pytest.raises(RuntimeError, match="SM10x"):
        glm5_kda._resolve_kda_decode_backend(
            "flashinfer",
            64,
            D,
            W,
            4,
            torch.bfloat16,
            torch.bfloat16,
            torch.bfloat16,
            LOWER_BOUND,
            use_recoverssm=True,
        )
    # Explicit native works on SM100 too.
    assert (
        glm5_kda._resolve_kda_decode_backend(
            "native",
            64,
            D,
            W,
            4,
            torch.bfloat16,
            torch.bfloat16,
            torch.float32,
            LOWER_BOUND,
        )
        == "native"
    )


@pytest.mark.parametrize(
    ("overrides",),
    [
        ({"cap_major": 8, "cap_minor": 9},),
        ({"has_native_op": False},),
        ({"head_dim": 64},),
        ({"conv_size": 3},),
        ({"query_len": 9},),
        ({"dtype": torch.float16},),
        ({"state_dtype": torch.float16},),
        ({"lower_bound": 0.5},),
    ],
)
def test_backend_resolution_triton_fallback_when_unsupported(
    monkeypatch: pytest.MonkeyPatch, overrides: dict[str, Any]
) -> None:
    plat_keys = {"cap_major", "cap_minor", "has_native_op", "dim_first"}
    plat_kw = {k: v for k, v in overrides.items() if k in plat_keys}
    _mock_platform(monkeypatch, **plat_kw)
    params: dict[str, Any] = dict(
        num_heads=64,
        head_dim=D,
        conv_size=W,
        query_len=4,
        dtype=torch.bfloat16,
        conv_state_dtype=torch.bfloat16,
        state_dtype=torch.float32,
        lower_bound=LOWER_BOUND,
    )
    for k, v in overrides.items():
        if k not in plat_keys:
            params[k] = v
    assert glm5_kda._resolve_kda_decode_backend("auto", **params) == "triton"
    with pytest.raises(RuntimeError, match="Native fused KDA decode requires"):
        glm5_kda._resolve_kda_decode_backend("native", **params)


def _make_cpu_mock_layer(
    *,
    num_heads: int = 8,
    num_spec: int = 0,
    use_recoverssm: bool = False,
    dim_first: bool = False,
) -> glm5_kda.Glm5NextLinearAttention:
    layer = object.__new__(glm5_kda.Glm5NextLinearAttention)
    torch.nn.Module.__init__(layer)
    layer.prefix = "model.layers.0.self_attn"
    layer.local_num_heads = num_heads
    layer.head_dim = D
    layer.conv_size = W
    layer.num_spec = num_spec
    layer.spec_query_len = 1 + num_spec
    layer.local_projection_size = num_heads * D
    layer.kda_safe_gate = True
    layer.kda_lower_bound = LOWER_BOUND
    layer.gate_lower_bound = LOWER_BOUND
    layer._conv_state_dim_first = dim_first
    layer.kda_decode_backend = "native"
    layer.kda_prefill_backend = "triton"
    layer.conv1d = SimpleNamespace(
        weight=torch.zeros(3 * num_heads * D, 1, W, dtype=torch.float32),
        bias=None,
    )
    layer.A_log = torch.zeros(1, 1, num_heads, 1, dtype=torch.float32)
    layer.dt_bias = torch.zeros(num_heads * D, dtype=torch.float32)
    layer.o_norm = SimpleNamespace(
        weight=torch.ones(D, dtype=torch.bfloat16),
        eps=1e-5,
        activation="sigmoid",
    )
    layer._fi_conv_weight = torch.zeros(3, W, num_heads * D, dtype=torch.float32)
    layer._fi_norm_weight = torch.ones(D, dtype=torch.float32)
    layer._triton_checkpoint_spec = None
    layer._checkpoint_exporter = None
    state_len = (W - 1) + num_spec
    conv_shape = (
        (16, 3 * num_heads * D, state_len)
        if dim_first
        else (16, state_len, 3 * num_heads * D)
    )
    layer.kv_cache = (
        torch.zeros(conv_shape, dtype=torch.bfloat16),
        torch.zeros(16, num_heads, D, D, dtype=torch.float32),
    )
    if use_recoverssm:
        layer.recoverssm_records = SimpleNamespace(
            correction=torch.zeros(8, num_heads, 1 + num_spec, D, dtype=torch.float32),
            key_gate=torch.zeros(
                8, num_heads, 1 + num_spec, 2 * D, dtype=torch.bfloat16
            ),
        )
    else:
        layer.recoverssm_records = None
    return layer


@pytest.mark.parametrize("mode", ["plain_t1", "mtp_multislot", "mtp_recoverssm"])
def test_glm5next_forward_single_launch_dispatch(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """Pure decode / MTP verify / RecoverSSM verify execute in ONE call to
    `ops.fused_kda_decode`, bypassing causal_conv1d_update, Triton recurrence /
    kda_recoverssm_verify, and FusedRMSNormGated."""
    num_heads = 8
    num_spec = 0 if mode == "plain_t1" else 3
    use_recoverssm = mode == "mtp_recoverssm"
    layer = _make_cpu_mock_layer(
        num_heads=num_heads, num_spec=num_spec, use_recoverssm=use_recoverssm
    )

    fused_calls: list[dict[str, Any]] = []
    forbidden_calls: list[str] = []

    def _record_fused(**kwargs: Any) -> Any:
        fused_calls.append(kwargs)
        return kwargs["out"]

    monkeypatch.setattr(ops, "fused_kda_decode", _record_fused)
    monkeypatch.setattr(
        glm5_kda,
        "causal_conv1d_update",
        lambda *a, **kw: forbidden_calls.append("conv1d"),
    )
    monkeypatch.setattr(
        glm5_kda,
        "fused_recurrent_kda",
        lambda *a, **kw: forbidden_calls.append("recurrent"),
    )
    if hasattr(glm5_kda, "kda_recoverssm_verify"):
        monkeypatch.setattr(
            glm5_kda,
            "kda_recoverssm_verify",
            lambda *a, **kw: forbidden_calls.append("recoverssm_verify"),
        )

    class _ForbiddenONorm:
        weight = torch.ones(D, dtype=torch.bfloat16)
        eps = 1e-5

        def __call__(self, *a: Any, **kw: Any) -> Any:
            forbidden_calls.append("o_norm")
            return a[0]

    layer.o_norm = _ForbiddenONorm()

    if mode == "plain_t1":
        n = 4
        meta = GDNAttentionMetadata(
            num_prefills=0,
            num_prefill_tokens=0,
            num_decodes=n,
            num_decode_tokens=n,
            num_spec_decodes=0,
            num_spec_decode_tokens=0,
            num_actual_tokens=n,
            non_spec_query_start_loc=torch.arange(n + 1, dtype=torch.int32),
            non_spec_state_indices_tensor=torch.tensor([1, 2, 0, 3], dtype=torch.int32),
        )
    elif mode == "mtp_multislot":
        reqs, qlen = 2, 4
        n = reqs * qlen
        meta = GDNAttentionMetadata(
            num_prefills=0,
            num_prefill_tokens=0,
            num_decodes=0,
            num_decode_tokens=0,
            num_spec_decodes=reqs,
            num_spec_decode_tokens=n,
            num_actual_tokens=n,
            spec_query_start_loc=torch.tensor([0, 4, 8], dtype=torch.int32),
            spec_state_indices_tensor=torch.tensor(
                [[1, 2, 3, 4], [5, 6, 7, 8]], dtype=torch.int32
            ),
            spec_sequence_masks=torch.tensor([True, True]),
            num_accepted_tokens=torch.tensor([2, 4], dtype=torch.int32),
        )
    else:
        # Mirrors KimiK3KDAMetadata for RecoverSSM: spec_sequence_masks is None
        # and spec_state_indices_tensor has shape [reqs, 1].
        reqs, qlen = 2, 4
        n = reqs * qlen
        meta = GDNAttentionMetadata(
            num_prefills=0,
            num_prefill_tokens=0,
            num_decodes=0,
            num_decode_tokens=0,
            num_spec_decodes=reqs,
            num_spec_decode_tokens=n,
            num_actual_tokens=n,
            spec_query_start_loc=torch.tensor([0, 4, 8], dtype=torch.int32),
            spec_state_indices_tensor=torch.tensor([[1], [5]], dtype=torch.int32),
            spec_sequence_masks=None,
            num_accepted_tokens=torch.tensor([1, 1], dtype=torch.int32),
        )

    monkeypatch.setattr(
        glm5_kda,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata={layer.prefix: meta}),
    )

    qkv = torch.zeros(n, 3 * num_heads * D, dtype=torch.bfloat16)
    g1 = torch.zeros(1, n, num_heads, D, dtype=torch.bfloat16)
    beta = torch.zeros(1, n, num_heads, dtype=torch.bfloat16)
    out = torch.zeros(1, n, num_heads, D, dtype=torch.bfloat16)
    g2 = torch.zeros(n, num_heads, D, dtype=torch.bfloat16)

    assert layer._norm_in_forward is True
    layer._forward(qkv, g1, beta, out, g2)

    assert forbidden_calls == []
    assert len(fused_calls) == 1
    call = fused_calls[0]
    assert call["output_gate"] is not None
    assert call["norm_weight"] is layer._fi_norm_weight
    assert call["weight"] is layer._fi_conv_weight
    if mode == "plain_t1":
        assert call["query_start_loc"] is None
        assert call["num_accepted_tokens"] is None
        assert call["correction_cache"] is None
        assert call["kg_cache"] is None
    elif mode == "mtp_multislot":
        assert call["query_start_loc"] is meta.spec_query_start_loc
        assert call["num_accepted_tokens"] is meta.num_accepted_tokens
        assert call["state_indices"].shape == (2, 4)
        assert call["correction_cache"] is None
        assert call["kg_cache"] is None
    else:
        assert call["query_start_loc"] is meta.spec_query_start_loc
        assert call["num_accepted_tokens"] is meta.num_accepted_tokens
        assert call["state_indices"].shape == (2,)
        assert layer.recoverssm_records is not None
        assert call["correction_cache"] is layer.recoverssm_records.correction
        assert call["kg_cache"] is layer.recoverssm_records.key_gate


def test_glm5next_mixed_spec_prefill_fuses_spec_without_onorm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In a mixed spec+prefill step under native decode, the spec half runs
    fused conv+recurrence/RecoverSSM with output_gate=None and o_norm runs
    once at the end of _forward over the merged tokens."""
    num_heads = 8
    layer = _make_cpu_mock_layer(num_heads=num_heads, num_spec=3, use_recoverssm=True)
    fused_calls: list[dict[str, Any]] = []
    onorm_calls: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    def _record_fused(**kwargs: Any) -> Any:
        fused_calls.append(kwargs)
        return kwargs["out"]

    monkeypatch.setattr(ops, "fused_kda_decode", _record_fused)
    monkeypatch.setattr(
        glm5_kda,
        "causal_conv1d_fn",
        lambda x, *a, **kw: torch.zeros_like(x),
    )
    monkeypatch.setattr(
        glm5_kda,
        "gather_initial_states",
        lambda state, idx, has_init: torch.zeros(
            idx.shape[0], num_heads, D, D, dtype=state.dtype
        ),
    )
    monkeypatch.setattr(
        glm5_kda,
        "chunk_kda_with_fused_gate",
        lambda **kw: (
            torch.zeros_like(kw["q"]),
            torch.zeros_like(kw["initial_state"]),
        ),
    )
    monkeypatch.setattr(glm5_kda, "scatter_states", lambda *a, **kw: None)
    monkeypatch.setattr(glm5_kda, "_cast_sigmoid", lambda x: x.float().sigmoid())

    class _RecordingONorm:
        weight = torch.ones(D, dtype=torch.bfloat16)
        eps = 1e-5

        def __call__(self, x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
            onorm_calls.append((tuple(x.shape), tuple(g.shape)))
            return x

    layer.o_norm = _RecordingONorm()

    spec_tokens, prefill_tokens = 4, 5
    total = spec_tokens + prefill_tokens
    meta = GDNAttentionMetadata(
        num_prefills=1,
        num_prefill_tokens=prefill_tokens,
        num_decodes=0,
        num_decode_tokens=0,
        num_spec_decodes=1,
        num_spec_decode_tokens=spec_tokens,
        num_actual_tokens=total,
        has_initial_state=torch.tensor([False]),
        spec_query_start_loc=torch.tensor([0, spec_tokens], dtype=torch.int32),
        non_spec_query_start_loc=torch.tensor([0, prefill_tokens], dtype=torch.int32),
        spec_state_indices_tensor=torch.tensor([[2]], dtype=torch.int32),
        non_spec_state_indices_tensor=torch.tensor([5], dtype=torch.int32),
        spec_token_indx=torch.arange(spec_tokens, dtype=torch.int64),
        non_spec_token_indx=torch.arange(spec_tokens, total, dtype=torch.int64),
        num_accepted_tokens=torch.tensor([1], dtype=torch.int32),
    )
    monkeypatch.setattr(
        glm5_kda,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata={layer.prefix: meta}),
    )

    qkv = torch.zeros(total, 3 * num_heads * D, dtype=torch.bfloat16)
    g1 = torch.zeros(1, total, num_heads, D, dtype=torch.bfloat16)
    beta = torch.zeros(1, total, num_heads, dtype=torch.bfloat16)
    out = torch.zeros(1, total, num_heads, D, dtype=torch.bfloat16)
    g2 = torch.zeros(total, num_heads, D, dtype=torch.bfloat16)

    layer._forward(qkv, g1, beta, out, g2)

    assert len(fused_calls) == 1
    assert fused_calls[0]["output_gate"] is None
    assert fused_calls[0]["norm_weight"] is None
    assert layer.recoverssm_records is not None
    assert fused_calls[0]["correction_cache"] is layer.recoverssm_records.correction
    assert fused_calls[0]["kg_cache"] is layer.recoverssm_records.key_gate
    assert len(onorm_calls) == 1
    assert onorm_calls[0] == ((1, total, num_heads, D), (total, num_heads, D))


def test_cpp_binding_and_cmake_sm120_consistency() -> None:
    """Verify SM120 CMake archs and fused_kda_decode schema match across files."""
    cmake_text = (REPO_ROOT / "CMakeLists.txt").read_text()
    ops_h_text = (REPO_ROOT / "csrc/ops.h").read_text()
    bindings_text = (REPO_ROOT / "csrc/torch_bindings.cpp").read_text()
    cuda_text = (REPO_ROOT / "csrc/kimi_k3/fused_kda_decode_kernel.cu").read_text()
    rocm_text = (REPO_ROOT / "csrc/kimi_k3/fused_kda_decode_kernel_rocm.cu").read_text()

    assert '"9.0a;10.0f;12.0f"' in cmake_text
    assert '"9.0a;10.0a;10.3a;12.0a;12.1a"' in cmake_text

    for arg in (
        "query_start_loc",
        "num_accepted_tokens",
        "correction_cache",
        "kg_cache",
    ):
        assert arg in ops_h_text
        assert arg in bindings_text
        assert arg in cuda_text
        assert arg in rocm_text


# ---------------------------------------------------------------------------
# CUDA numerical parity & CUDA Graph tests (run on RTX 6000D / SM90 / SM10x)
# ---------------------------------------------------------------------------


def _make_conv_state(
    slots: int,
    num_heads: int,
    state_len: int,
    conv_layout: str,
    device: torch.device,
    gen: torch.Generator,
) -> torch.Tensor:
    dim = num_heads * D
    if conv_layout == "DS":
        return 0.2 * torch.randn(
            slots,
            3 * dim,
            state_len,
            dtype=torch.bfloat16,
            device=device,
            generator=gen,
        )
    return (
        0.2
        * torch.randn(
            slots,
            state_len,
            3 * dim,
            dtype=torch.bfloat16,
            device=device,
            generator=gen,
        )
    ).transpose(1, 2)


def _reference_onorm(
    x: torch.Tensor,
    output_gate: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
) -> torch.Tensor:
    x_f = x.float()
    rstd = torch.rsqrt(x_f.square().mean(dim=-1, keepdim=True) + norm_eps)
    gate = output_gate.float().sigmoid()
    if gate.ndim == 3:
        gate = gate.unsqueeze(0)
    return (x_f * rstd * norm_weight.float() * gate).to(x.dtype)


def _reference_kda_step(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state: torch.Tensor,
    lower_bound: float | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-token FP32 KDA reference returning (out [H, D], new_state [H, D, D],
    correction u [H, D])."""
    q_f = q.float()
    k_f = k.float()
    v_f = v.float()
    g_f = raw_g.float()
    beta_f = raw_beta.float()
    q_n = q_f * torch.rsqrt(q_f.square().sum(dim=-1, keepdim=True) + 1e-6) * (D**-0.5)
    k_n = k_f * torch.rsqrt(k_f.square().sum(dim=-1, keepdim=True) + 1e-6)
    exp_a = a_log.float().exp()[:, None]
    g_in = g_f + dt_bias.float().view_as(g_f)
    if lower_bound is not None:
        gate = lower_bound * torch.sigmoid(exp_a * g_in)
    else:
        softplus = torch.where(g_in > 20.0, g_in, torch.log1p(torch.exp(g_in)))
        gate = -exp_a * softplus
    s = state.float() * gate.exp()[:, None, :]
    u = torch.sigmoid(beta_f)[:, None] * (v_f - torch.einsum("hvk,hk->hv", s, k_n))
    s = s + u[:, :, None] * k_n[:, None, :]
    o = torch.einsum("hvk,hk->hv", s, q_n)
    return o, s, u


@_requires_cuda_native_kda
@pytest.mark.parametrize("num_heads", [8, 16, 32, 64])
@pytest.mark.parametrize(
    "state_dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"]
)
@pytest.mark.parametrize("conv_layout", ["SD", "DS"])
@pytest.mark.parametrize("lower_bound", [-5.0, None], ids=["bounded", "softplus"])
@pytest.mark.parametrize("has_bias", [False, True], ids=["nobias", "bias"])
@pytest.mark.parametrize("apply_onorm", [True, False], ids=["onorm", "no_onorm"])
@torch.inference_mode()
def test_cuda_fused_kda_decode_t1_parity(
    num_heads: int,
    state_dtype: torch.dtype,
    conv_layout: str,
    lower_bound: float | None,
    has_bias: bool,
    apply_onorm: bool,
) -> None:
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
        causal_conv1d_update,
    )

    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(101)
    dim = num_heads * D
    batch = 6
    slots = 12
    # Allocate wider conv state (as in num_spec=3) to also test state_len > 3 on T=1.
    conv_len = 6 if num_heads == 64 else 3

    x_buf = torch.randn(
        batch, 3 * dim + 13, dtype=torch.bfloat16, device=device, generator=gen
    )
    x = x_buf[:, : 3 * dim]
    weight_2d = 0.2 * torch.randn(
        3 * dim, W, dtype=torch.float32, device=device, generator=gen
    )
    weight_3d = weight_2d.view(3, dim, W).transpose(1, 2).contiguous()
    bias = (
        0.1 * torch.randn(3 * dim, dtype=torch.float32, device=device, generator=gen)
        if has_bias
        else None
    )
    conv_seed = _make_conv_state(slots, num_heads, conv_len, conv_layout, device, gen)
    raw_g = torch.randn(
        1, batch, num_heads, D, dtype=torch.bfloat16, device=device, generator=gen
    )
    beta_buf = torch.randn(
        1, batch, num_heads + 5, dtype=torch.bfloat16, device=device, generator=gen
    )
    raw_beta = beta_buf[:, :, :num_heads]
    a_log = 0.5 * torch.randn(
        num_heads, dtype=torch.float32, device=device, generator=gen
    )
    dt_bias = 0.1 * torch.randn(dim, dtype=torch.float32, device=device, generator=gen)
    gate_buf = torch.randn(
        batch, dim + 7, dtype=torch.bfloat16, device=device, generator=gen
    )
    output_gate = gate_buf[:, :dim].view(batch, num_heads, D)
    norm_weight = 1.0 + 0.1 * torch.randn(
        D, dtype=torch.float32, device=device, generator=gen
    )
    norm_eps = 1e-5

    # Include strided block_table[:, 0] AND NULL_BLOCK_ID=0 padding rows.
    block_table = torch.zeros(batch, 4, dtype=torch.int32, device=device)
    slot_list = [3, NULL_BLOCK_ID, 7, 1, NULL_BLOCK_ID, 10]
    block_table[:, 0] = torch.tensor(slot_list, dtype=torch.int32, device=device)
    state_indices = block_table[:, 0]
    assert not state_indices.is_contiguous()

    state_seed = (
        0.1
        * torch.randn(
            slots, num_heads, D, D, dtype=torch.float32, device=device, generator=gen
        )
    ).to(state_dtype)

    conv_ref = conv_seed.clone()
    state_ref = state_seed.clone()
    conv_out = causal_conv1d_update(
        x,
        conv_ref,
        weight_2d,
        bias,
        activation="silu",
        conv_state_indices=state_indices,
        out=torch.empty_like(x),
    )
    q_ref, k_ref, v_ref = (
        seg.view(batch, num_heads, D) for seg in conv_out.split(dim, dim=-1)
    )
    expected = torch.zeros(1, batch, num_heads, D, dtype=torch.bfloat16, device=device)
    for b, s_id in enumerate(slot_list):
        if s_id <= 0:
            continue
        o_b, s_b, _ = _reference_kda_step(
            q_ref[b],
            k_ref[b],
            v_ref[b],
            raw_g[0, b],
            raw_beta[0, b],
            a_log,
            dt_bias,
            state_ref[s_id],
            lower_bound,
        )
        state_ref[s_id] = s_b.to(state_dtype)
        expected[0, b] = o_b.to(torch.bfloat16)
    if apply_onorm:
        live_mask = torch.tensor(slot_list, device=device) > 0
        expected_normed = _reference_onorm(expected, output_gate, norm_weight, norm_eps)
        expected[0, live_mask] = expected_normed[0, live_mask]
        expected[0, ~live_mask] = 0

    conv_actual = conv_seed.clone()
    state_actual = state_seed.clone()
    out_actual = torch.full_like(expected, 9.0)
    ops.fused_kda_decode(
        x=x,
        weight=weight_3d,
        bias=bias,
        conv_state=conv_actual,
        raw_g=raw_g,
        raw_beta=raw_beta,
        A_log=a_log,
        dt_bias=dt_bias,
        state_indices=state_indices,
        state=state_actual,
        out=out_actual,
        lower_bound=lower_bound,
        output_gate=output_gate if apply_onorm else None,
        norm_weight=norm_weight if apply_onorm else None,
        norm_eps=norm_eps,
    )

    torch.testing.assert_close(conv_actual, conv_ref, atol=0, rtol=0)
    state_tol = 2e-2 if state_dtype == torch.bfloat16 else 2e-3
    torch.testing.assert_close(state_actual, state_ref, atol=state_tol, rtol=state_tol)
    live = torch.tensor(slot_list, device=device) > 0
    torch.testing.assert_close(
        out_actual[0, live], expected[0, live], atol=3e-2, rtol=3e-2
    )
    torch.testing.assert_close(
        out_actual[0, ~live], torch.zeros_like(out_actual[0, ~live]), atol=0, rtol=0
    )
    untouched = [s for s in range(slots) if s not in slot_list or s == NULL_BLOCK_ID]
    torch.testing.assert_close(
        conv_actual[untouched], conv_seed[untouched], atol=0, rtol=0
    )
    torch.testing.assert_close(
        state_actual[untouched], state_seed[untouched], atol=0, rtol=0
    )


@_requires_cuda_native_kda
@pytest.mark.parametrize("num_heads", [16, 64])
@pytest.mark.parametrize(
    "state_dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"]
)
@pytest.mark.parametrize("conv_layout", ["SD", "DS"])
@pytest.mark.parametrize("lower_bound", [-5.0, None], ids=["bounded", "softplus"])
@pytest.mark.parametrize("has_bias", [False, True], ids=["nobias", "bias"])
@pytest.mark.parametrize(
    "query_lens", [[4, 4, 4, 4], [4, 2, 0, 3, 1]], ids=["mtp_k3", "ragged"]
)
@torch.inference_mode()
def test_cuda_fused_kda_decode_mtp_multislot_parity(
    num_heads: int,
    state_dtype: torch.dtype,
    conv_layout: str,
    lower_bound: float | None,
    has_bias: bool,
    query_lens: list[int],
) -> None:
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
        causal_conv1d_update,
    )

    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(202)
    dim = num_heads * D
    max_qlen = 4
    num_reqs = len(query_lens)
    total_tokens = sum(query_lens)
    slots = num_reqs * max_qlen + 4

    x = torch.randn(
        total_tokens, 3 * dim, dtype=torch.bfloat16, device=device, generator=gen
    )
    weight_2d = 0.2 * torch.randn(
        3 * dim, W, dtype=torch.float32, device=device, generator=gen
    )
    weight_3d = weight_2d.view(3, dim, W).transpose(1, 2).contiguous()
    bias = (
        0.1 * torch.randn(3 * dim, dtype=torch.float32, device=device, generator=gen)
        if has_bias
        else None
    )
    conv_seed = _make_conv_state(
        slots, num_heads, max_qlen + 2, conv_layout, device, gen
    )
    raw_g = torch.randn(
        1,
        total_tokens,
        num_heads,
        D,
        dtype=torch.bfloat16,
        device=device,
        generator=gen,
    )
    raw_beta = torch.randn(
        1, total_tokens, num_heads, dtype=torch.bfloat16, device=device, generator=gen
    )
    a_log = 0.5 * torch.randn(
        num_heads, dtype=torch.float32, device=device, generator=gen
    )
    dt_bias = 0.1 * torch.randn(dim, dtype=torch.float32, device=device, generator=gen)
    output_gate = torch.randn(
        total_tokens, num_heads, D, dtype=torch.bfloat16, device=device, generator=gen
    )
    norm_weight = 1.0 + 0.1 * torch.randn(
        D, dtype=torch.float32, device=device, generator=gen
    )
    norm_eps = 1e-5

    qsl = torch.tensor(
        [0, *torch.tensor(query_lens).cumsum(0).tolist()],
        dtype=torch.int32,
        device=device,
    )
    # Row 1 is a NULL_BLOCK_ID padding row; others cover accepted=1..4 (including
    # accepted=1 where dst_slot == source_slot aliasing occurs).
    state_indices_list: list[list[int]] = []
    next_slot = 1
    for r in range(num_reqs):
        if r == 1:
            state_indices_list.append([NULL_BLOCK_ID] * max_qlen)
        else:
            state_indices_list.append(list(range(next_slot, next_slot + max_qlen)))
            next_slot += max_qlen
    state_indices = torch.tensor(state_indices_list, dtype=torch.int32, device=device)
    accepted_list = [(r % max_qlen) + 1 for r in range(num_reqs)]
    num_accepted = torch.tensor(accepted_list, dtype=torch.int32, device=device)

    state_seed = (
        0.1
        * torch.randn(
            slots, num_heads, D, D, dtype=torch.float32, device=device, generator=gen
        )
    ).to(state_dtype)

    # Reference: Triton causal_conv1d_update + FP32 recurrence + gated RMSNorm
    conv_ref = conv_seed.clone()
    state_ref = state_seed.clone()
    conv_out = causal_conv1d_update(
        x,
        conv_ref,
        weight_2d,
        bias,
        activation="silu",
        conv_state_indices=state_indices[:, 0],
        num_accepted_tokens=num_accepted,
        query_start_loc=qsl,
        max_query_len=max_qlen,
        out=torch.empty_like(x),
    )
    q_ref, k_ref, v_ref = (
        seg.view(total_tokens, num_heads, D) for seg in conv_out.split(dim, dim=-1)
    )
    expected = torch.zeros(
        1, total_tokens, num_heads, D, dtype=torch.bfloat16, device=device
    )
    live_tokens: list[int] = []
    null_tokens: list[int] = []
    qsl_list = qsl.tolist()
    for r in range(num_reqs):
        bos, eos = qsl_list[r], qsl_list[r + 1]
        if bos == eos:
            continue
        if state_indices_list[r][0] <= 0:
            null_tokens.extend(range(bos, eos))
            continue
        live_tokens.extend(range(bos, eos))
        src_slot = state_indices_list[r][accepted_list[r] - 1]
        s = state_ref[src_slot].float()
        for t in range(eos - bos):
            tok = bos + t
            o_t, s, _ = _reference_kda_step(
                q_ref[tok],
                k_ref[tok],
                v_ref[tok],
                raw_g[0, tok],
                raw_beta[0, tok],
                a_log,
                dt_bias,
                s,
                lower_bound,
            )
            dst_slot = state_indices_list[r][t]
            state_ref[dst_slot] = s.to(state_dtype)
            expected[0, tok] = _reference_onorm(
                o_t.to(torch.bfloat16).unsqueeze(0).unsqueeze(0),
                output_gate[tok : tok + 1],
                norm_weight,
                norm_eps,
            )[0, 0]

    conv_actual = conv_seed.clone()
    state_actual = state_seed.clone()
    out_actual = torch.full_like(expected, 7.0)
    ops.fused_kda_decode(
        x=x,
        weight=weight_3d,
        bias=bias,
        conv_state=conv_actual,
        raw_g=raw_g,
        raw_beta=raw_beta,
        A_log=a_log,
        dt_bias=dt_bias,
        state_indices=state_indices,
        state=state_actual,
        out=out_actual,
        lower_bound=lower_bound,
        output_gate=output_gate,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
        query_start_loc=qsl,
        num_accepted_tokens=num_accepted,
    )

    torch.testing.assert_close(conv_actual, conv_ref, atol=0, rtol=0)
    state_tol = 2e-2 if state_dtype == torch.bfloat16 else 2e-3
    torch.testing.assert_close(state_actual, state_ref, atol=state_tol, rtol=state_tol)
    torch.testing.assert_close(
        out_actual[0, live_tokens], expected[0, live_tokens], atol=3e-2, rtol=3e-2
    )
    if null_tokens:
        torch.testing.assert_close(
            out_actual[0, null_tokens],
            torch.zeros_like(out_actual[0, null_tokens]),
            atol=0,
            rtol=0,
        )
    torch.testing.assert_close(conv_actual[0], conv_seed[0], atol=0, rtol=0)
    torch.testing.assert_close(state_actual[0], state_seed[0], atol=0, rtol=0)


@_requires_cuda_native_kda
@pytest.mark.parametrize("num_heads", [16, 64])
@pytest.mark.parametrize(
    "state_dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"]
)
@pytest.mark.parametrize("conv_layout", ["SD", "DS"])
@pytest.mark.parametrize("lower_bound", [-5.0, None], ids=["bounded", "softplus"])
@pytest.mark.parametrize("has_bias", [False, True], ids=["nobias", "bias"])
@torch.inference_mode()
def test_cuda_fused_kda_decode_recoverssm_verify_and_commit_parity(
    monkeypatch: pytest.MonkeyPatch,
    num_heads: int,
    state_dtype: torch.dtype,
    conv_layout: str,
    lower_bound: float | None,
    has_bias: bool,
) -> None:
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
        causal_conv1d_update,
    )
    from vllm.models.kimi_k3.nvidia.ops.recoverssm import (
        KDARecoverSSMCommitContext,
        KDARecoverSSMRecords,
        kda_recoverssm_verify,
    )

    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(303)
    dim = num_heads * D
    spec_qlen = 4
    query_lens = [4, 4, 2, 0, 4]
    num_reqs = len(query_lens)
    total_tokens = sum(query_lens)
    slots = 12

    x = torch.randn(
        total_tokens, 3 * dim, dtype=torch.bfloat16, device=device, generator=gen
    )
    weight_2d = 0.2 * torch.randn(
        3 * dim, W, dtype=torch.float32, device=device, generator=gen
    )
    weight_3d = weight_2d.view(3, dim, W).transpose(1, 2).contiguous()
    bias = (
        0.1 * torch.randn(3 * dim, dtype=torch.float32, device=device, generator=gen)
        if has_bias
        else None
    )
    conv_seed = _make_conv_state(
        slots, num_heads, spec_qlen + 2, conv_layout, device, gen
    )
    state_seed = (
        0.1
        * torch.randn(
            slots, num_heads, D, D, dtype=torch.float32, device=device, generator=gen
        )
    ).to(state_dtype)
    raw_g = torch.randn(
        1,
        total_tokens,
        num_heads,
        D,
        dtype=torch.bfloat16,
        device=device,
        generator=gen,
    )
    raw_beta = torch.randn(
        1, total_tokens, num_heads, dtype=torch.bfloat16, device=device, generator=gen
    )
    a_log = 0.5 * torch.randn(
        num_heads, dtype=torch.float32, device=device, generator=gen
    )
    dt_bias = 0.1 * torch.randn(dim, dtype=torch.float32, device=device, generator=gen)
    output_gate = torch.randn(
        total_tokens, num_heads, D, dtype=torch.bfloat16, device=device, generator=gen
    )
    norm_weight = 1.0 + 0.1 * torch.randn(
        D, dtype=torch.float32, device=device, generator=gen
    )
    norm_eps = 1e-5

    qsl = torch.tensor(
        [0, *torch.tensor(query_lens).cumsum(0).tolist()],
        dtype=torch.int32,
        device=device,
    )
    # Row 1 is NULL_BLOCK_ID=0 padding; row 3 has qlen=0.
    slot_list = [2, NULL_BLOCK_ID, 5, 7, 9]
    state_indices = torch.tensor(slot_list, dtype=torch.int32, device=device)
    num_accepted = torch.ones(num_reqs, dtype=torch.int32, device=device)

    records_ref = KDARecoverSSMRecords.allocate(
        num_reqs + 2, num_heads, spec_qlen, D, torch.bfloat16, device
    )
    records_ref.correction.normal_(generator=gen)
    records_ref.key_gate.normal_(generator=gen)
    records_act = KDARecoverSSMRecords(
        records_ref.correction.clone(), records_ref.key_gate.clone()
    )
    records_init = KDARecoverSSMRecords(
        records_ref.correction.clone(), records_ref.key_gate.clone()
    )

    # Reference: Triton causal_conv1d_update -> kda_recoverssm_verify -> o_norm
    conv_ref = conv_seed.clone()
    state_ref = state_seed.clone()
    conv_out = causal_conv1d_update(
        x,
        conv_ref,
        weight_2d,
        bias,
        activation="silu",
        conv_state_indices=state_indices,
        num_accepted_tokens=num_accepted,
        query_start_loc=qsl,
        max_query_len=spec_qlen,
        out=torch.empty_like(x),
    )
    q_r, k_r, v_r = (
        seg.view(1, total_tokens, num_heads, D) for seg in conv_out.split(dim, dim=-1)
    )
    out_ref = kda_recoverssm_verify(
        q=q_r,
        k=k_r,
        v=v_r,
        raw_g=raw_g,
        raw_beta=raw_beta,
        A_log=a_log,
        dt_bias=dt_bias,
        lower_bound=lower_bound,
        checkpoint_state=state_ref,
        records=records_ref,
        query_start_loc=qsl,
        state_indices=state_indices,
        spec_query_len=spec_qlen,
    )
    out_ref_normed = _reference_onorm(out_ref, output_gate, norm_weight, norm_eps)

    # Fused native RecoverSSM verify (1 launch for conv + verify + o_norm)
    conv_act = conv_seed.clone()
    state_act = state_seed.clone()
    out_act = torch.full_like(out_ref, 7.0)
    ops.fused_kda_decode(
        x=x,
        weight=weight_3d,
        bias=bias,
        conv_state=conv_act,
        raw_g=raw_g,
        raw_beta=raw_beta,
        A_log=a_log,
        dt_bias=dt_bias,
        state_indices=state_indices,
        state=state_act,
        out=out_act,
        lower_bound=lower_bound,
        output_gate=output_gate,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
        query_start_loc=qsl,
        num_accepted_tokens=num_accepted,
        correction_cache=records_act.correction,
        kg_cache=records_act.key_gate,
    )

    # Verify MUST leave checkpoint recurrent state completely untouched.
    torch.testing.assert_close(state_act, state_seed, atol=0, rtol=0)
    # Conv state roll-forward must match bit-for-bit.
    torch.testing.assert_close(conv_act, conv_ref, atol=0, rtol=0)
    torch.testing.assert_close(conv_act[0], conv_seed[0], atol=0, rtol=0)

    qsl_list = qsl.tolist()
    for r, (ql, s_id) in enumerate(zip(query_lens, slot_list, strict=True)):
        bos, eos = qsl_list[r], qsl_list[r + 1]
        if s_id <= 0:
            if ql > 0:
                torch.testing.assert_close(
                    out_act[0, bos:eos],
                    torch.zeros_like(out_act[0, bos:eos]),
                    atol=0,
                    rtol=0,
                )
            torch.testing.assert_close(
                records_act.correction[r], records_init.correction[r], atol=0, rtol=0
            )
            torch.testing.assert_close(
                records_act.key_gate[r], records_init.key_gate[r], atol=0, rtol=0
            )
        elif ql > 0:
            torch.testing.assert_close(
                out_act[0, bos:eos], out_ref_normed[0, bos:eos], atol=3e-2, rtol=3e-2
            )
            torch.testing.assert_close(
                records_act.correction[r, :, :ql],
                records_ref.correction[r, :, :ql],
                atol=2e-3,
                rtol=2e-3,
            )
            torch.testing.assert_close(
                records_act.key_gate[r, :, :ql, :D],
                records_ref.key_gate[r, :, :ql, :D],
                atol=2e-2,
                rtol=2e-2,
            )
            torch.testing.assert_close(
                records_act.key_gate[r, :, :ql, D:],
                records_ref.key_gate[r, :, :ql, D:],
                atol=0,
                rtol=0,
            )

    # Trailing untouched record rows must not be modified.
    torch.testing.assert_close(
        records_act.correction[num_reqs:],
        records_init.correction[num_reqs:],
        atol=0,
        rtol=0,
    )
    torch.testing.assert_close(
        records_act.key_gate[num_reqs:],
        records_init.key_gate[num_reqs:],
        atol=0,
        rtol=0,
    )

    # Post-sampling rollback/commit parity with partial acceptance counts.
    def _wrap_layer(conv_t: torch.Tensor, state_t: torch.Tensor, recs: Any) -> Any:
        stored_conv = conv_t if conv_layout == "DS" else conv_t.transpose(-1, -2)
        return SimpleNamespace(
            kv_cache=(stored_conv, state_t),
            recoverssm_records=recs,
            A_log=a_log,
            dt_bias=dt_bias,
            local_num_heads=num_heads,
            head_dim=D,
            gate_lower_bound=lower_bound,
        )

    from vllm.model_executor.layers.mamba import mamba_utils
    from vllm.models.kimi_k3.nvidia.ops import recoverssm

    # The commit context reads the stored conv state in the process-wide layout.
    monkeypatch.setattr(
        recoverssm, "is_conv_state_dim_first", lambda: conv_layout == "DS"
    )
    orig_layout = mamba_utils.get_conv_state_layout
    try:
        ctx_ref = KDARecoverSSMCommitContext.create(
            [_wrap_layer(conv_ref, state_ref, records_ref)],
            spec_query_len=spec_qlen,
            max_num_reqs=num_reqs,
            backend="triton",
        )
        ctx_act = KDARecoverSSMCommitContext.create(
            [_wrap_layer(conv_act, state_act, records_act)],
            spec_query_len=spec_qlen,
            max_num_reqs=num_reqs,
            backend="triton",
        )
    finally:
        assert mamba_utils.get_conv_state_layout is orig_layout

    commit_accepted = torch.tensor([3, 2, 1, 1, 4], dtype=torch.int32, device=device)
    ctx_ref.commit(commit_accepted, state_indices, qsl)
    ctx_act.commit(commit_accepted, state_indices, qsl)

    torch.testing.assert_close(conv_act, conv_ref, atol=0, rtol=0)
    state_tol = 2e-2 if state_dtype == torch.bfloat16 else 2e-3
    torch.testing.assert_close(state_act, state_ref, atol=state_tol, rtol=state_tol)


@_requires_cuda_native_kda
@pytest.mark.parametrize(
    "use_recoverssm", [False, True], ids=["multislot", "recoverssm"]
)
@pytest.mark.parametrize(
    "state_dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"]
)
@torch.inference_mode()
def test_cuda_glm5next_layer_mtp_and_cudagraph_replay(
    dist_init,
    tmp_path: Path,
    use_recoverssm: bool,
    state_dtype: torch.dtype,
) -> None:
    """End-to-end Glm5NextLinearAttention parity (native vs triton) for MTP K=3
    (both multi-slot and RecoverSSM) and CUDA Graph capture + replay + refit."""
    from tests.v1.attention.utils import create_vllm_config
    from vllm.config import SpeculativeConfig, set_current_vllm_config
    from vllm.forward_context import set_forward_context
    from vllm.model_executor.model_loader.weight_utils import default_weight_loader
    from vllm.utils.torch_utils import set_default_torch_dtype

    hidden = 256
    num_heads = 16
    num_spec = 3
    qlen = 1 + num_spec
    num_slots = 24
    prefix = "model.layers.0.self_attn"

    cfg = Glm5NextTextConfig(
        hidden_size=hidden, num_hidden_layers=1, layer_types=["linear_attention"]
    )
    cfg.architectures = ["Glm5NextForCausalLM"]
    cfg.save_pretrained(tmp_path)

    def make_layer(decode_backend: str):
        vllm_cfg = create_vllm_config(
            model_name=str(tmp_path),
            dtype=torch.bfloat16,
            hf_config_override={"linear_num_heads": num_heads},
        )
        vllm_cfg.cache_config.mamba_ssm_cache_dtype = (
            "float32" if state_dtype == torch.float32 else "bfloat16"
        )
        vllm_cfg.cache_config.use_kda_recoverssm = use_recoverssm
        vllm_cfg.speculative_config = SpeculativeConfig(
            method="ngram", num_speculative_tokens=num_spec
        )
        vllm_cfg.additional_config = {
            "kda_decode_backend": decode_backend,
            "kda_prefill_backend": "triton",
        }
        with (
            set_current_vllm_config(vllm_cfg),
            set_default_torch_dtype(torch.bfloat16),
            torch.device("cuda"),
        ):
            layer = glm5_kda.Glm5NextLinearAttention(
                vllm_cfg.model_config.hf_text_config, vllm_cfg, prefix
            )
        g = torch.Generator(device="cuda").manual_seed(0)
        for p in layer.parameters():
            w = torch.randn(p.shape, device="cuda", generator=g)
            default_weight_loader(p, w / p.shape[-1] ** 0.5)
        heads = torch.linspace(1, 16, layer.local_num_heads, device="cuda")
        default_weight_loader(layer.A_log, heads.log().view_as(layer.A_log))
        layer.o_norm.weight.data.add_(1)
        layer.process_weights_after_loading()
        shapes, dtypes = layer.get_state_shape(), layer.get_state_dtype()
        page_bytes = sum(prod(s) * d.itemsize for s, d in zip(shapes, dtypes))
        layer.bind_kv_cache(
            torch.zeros(num_slots, 1, 1, page_bytes, dtype=torch.int8, device="cuda")
        )
        for cache, sc in zip(layer.kv_cache, (1.0, 0.2)):
            cache.copy_(sc * torch.randn(cache.shape, device="cuda", generator=g))
        return layer, vllm_cfg

    native_layer, native_cfg = make_layer("native")
    triton_layer, triton_cfg = make_layer("triton")
    assert native_layer.kda_decode_backend == "native"

    reqs = 3
    total_tokens = reqs * qlen
    qsl = torch.arange(0, total_tokens + 1, qlen, dtype=torch.int32, device="cuda")
    if use_recoverssm:
        slots = torch.tensor([[1], [0], [6]], dtype=torch.int32, device="cuda")
        accepted = torch.tensor([1, 1, 1], dtype=torch.int32, device="cuda")
        masks = None
    else:
        slots = torch.tensor(
            [[1, 2, 3, 4], [0, 0, 0, 0], [5, 6, 7, 8]],
            dtype=torch.int32,
            device="cuda",
        )
        accepted = torch.tensor([1, 1, 3], dtype=torch.int32, device="cuda")
        masks = torch.tensor([True, True, True], device="cuda")
    meta = GDNAttentionMetadata(
        num_prefills=0,
        num_prefill_tokens=0,
        num_decodes=0,
        num_decode_tokens=0,
        num_spec_decodes=reqs,
        num_spec_decode_tokens=total_tokens,
        num_actual_tokens=total_tokens,
        spec_query_start_loc=qsl,
        spec_state_indices_tensor=slots,
        spec_sequence_masks=masks,
        spec_token_indx=torch.arange(total_tokens, dtype=torch.int32, device="cuda"),
        non_spec_token_indx=torch.empty(0, dtype=torch.int32, device="cuda"),
        num_accepted_tokens=accepted,
    )

    g = torch.Generator(device="cuda").manual_seed(7)
    hidden_in = torch.randn(total_tokens, hidden, device="cuda", generator=g).bfloat16()
    positions = torch.arange(total_tokens, device="cuda")

    def run(layer, cfg_i, h):
        with (
            set_current_vllm_config(cfg_i),
            set_forward_context({prefix: meta}, cfg_i),
        ):
            return layer(h, positions)

    out_n = run(native_layer, native_cfg, hidden_in)
    out_t = run(triton_layer, triton_cfg, hidden_in)

    torch.testing.assert_close(
        native_layer.kv_cache[0], triton_layer.kv_cache[0], atol=0, rtol=0
    )
    tol = 2e-2 if state_dtype == torch.bfloat16 else 2e-3
    torch.testing.assert_close(
        native_layer.kv_cache[1], triton_layer.kv_cache[1], atol=tol, rtol=tol
    )
    live = torch.ones(total_tokens, dtype=torch.bool, device="cuda")
    live[qlen : 2 * qlen] = False
    torch.testing.assert_close(out_n[live], out_t[live], atol=3e-2, rtol=3e-2)

    # CUDA Graph capture + replay with updated inputs and slots.
    cap_layer, cap_cfg = make_layer("native")
    eager_layer, eager_cfg = make_layer("native")
    h_buf = hidden_in.clone()
    run(cap_layer, cap_cfg, h_buf)
    run(eager_layer, eager_cfg, h_buf)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_out = run(cap_layer, cap_cfg, h_buf)

    h_next = torch.randn(total_tokens, hidden, device="cuda", generator=g).bfloat16()
    h_buf.copy_(h_next)
    graph.replay()
    eager_out = run(eager_layer, eager_cfg, h_next)
    torch.testing.assert_close(graph_out[live], eager_out[live], atol=0, rtol=0)
    for c_cap, c_eager in zip(cap_layer.kv_cache, eager_layer.kv_cache, strict=True):
        torch.testing.assert_close(c_cap, c_eager, atol=0, rtol=0)


@_requires_cuda_native_kda
@pytest.mark.parametrize("conv_layout", ["SD", "DS"])
@pytest.mark.parametrize(
    "lower_bound", [LOWER_BOUND, None], ids=["bounded", "softplus"]
)
@torch.inference_mode()
def test_cuda_native_deferred_recoverssm_multistep_and_cudagraph(
    monkeypatch: pytest.MonkeyPatch,
    conv_layout: str,
    lower_bound: float | None,
) -> None:
    """Multi-step numerical parity for SM120 deferred RecoverSSM in
    `ops.fused_kda_decode` + `KDADeferredCommitContext` vs eager RecoverSSM,
    including shuffled request slots, variable acceptance (1..4), interspersed
    eager commits (e.g. prefix-cache boundary), padding/rec_row=-1 rows, and
    CUDA-graph capture + replay."""
    from vllm.models.kimi_k3.nvidia.ops import recoverssm
    from vllm.models.kimi_k3.nvidia.ops.recoverssm import (
        KDARecoverSSMCommitContext,
        KDARecoverSSMRecords,
    )
    from vllm.models.kimi_k3.nvidia.specialized_decode.recoverssm.context import (
        FP32_DEFERRED,
        KDADeferredCommitContext,
        allocate_records,
    )

    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(20261130)
    num_heads = 16
    dim = num_heads * D
    spec_qlen = 4
    num_reqs = 6
    max_num_reqs = 10
    slots = 16

    weight_2d = 0.2 * torch.randn(
        3 * dim, W, dtype=torch.float32, device=device, generator=gen
    )
    weight_3d = weight_2d.view(3, dim, W).transpose(1, 2).contiguous()
    bias = 0.1 * torch.randn(3 * dim, dtype=torch.float32, device=device, generator=gen)
    a_log = 0.5 * torch.randn(
        num_heads, dtype=torch.float32, device=device, generator=gen
    )
    dt_bias = 0.1 * torch.randn(dim, dtype=torch.float32, device=device, generator=gen)
    norm_weight = 1.0 + 0.1 * torch.randn(
        D, dtype=torch.float32, device=device, generator=gen
    )
    norm_eps = 1e-5

    conv_seed = _make_conv_state(
        slots, num_heads, spec_qlen + 2, conv_layout, device, gen
    )
    state_seed = 0.1 * torch.randn(
        slots, num_heads, D, D, dtype=torch.float32, device=device, generator=gen
    )

    conv_eager = conv_seed.clone()
    state_eager = state_seed.clone()
    conv_def = conv_seed.clone()
    state_def = state_seed.clone()

    rec_eager = KDARecoverSSMRecords.allocate(
        max_num_reqs, num_heads, spec_qlen, D, torch.bfloat16, device
    )
    rec_def = allocate_records(
        max_num_reqs, num_heads, spec_qlen, D, torch.bfloat16, device
    )

    def _wrap_layer(conv_t: torch.Tensor, state_t: torch.Tensor, recs: Any) -> Any:
        stored_conv = conv_t if conv_layout == "DS" else conv_t.transpose(-1, -2)
        return SimpleNamespace(
            kv_cache=(stored_conv, state_t),
            recoverssm_records=recs,
            A_log=a_log,
            dt_bias=dt_bias,
            local_num_heads=num_heads,
            head_dim=D,
            gate_lower_bound=lower_bound,
        )

    monkeypatch.setattr(
        recoverssm, "is_conv_state_dim_first", lambda: conv_layout == "DS"
    )
    ctx_eager = KDARecoverSSMCommitContext.create(
        [_wrap_layer(conv_eager, state_eager, rec_eager)],
        spec_query_len=spec_qlen,
        max_num_reqs=max_num_reqs,
        backend="triton",
    )
    ctx_def = KDADeferredCommitContext.create(
        [_wrap_layer(conv_def, state_def, rec_def)],
        spec_query_len=spec_qlen,
        max_num_reqs=max_num_reqs,
        backend=FP32_DEFERRED,
    )
    assert ctx_def.backend == FP32_DEFERRED

    pending = torch.zeros(max_num_reqs, dtype=torch.int32, device=device)
    ones_accepted = torch.ones(num_reqs, dtype=torch.int32, device=device)

    # 4 live requests mapped to persistent (state_slot, record_slot) pairs,
    # plus 1 NULL_BLOCK_ID padding row and 1 dummy row with rec_row = -1.
    live_pairs = [(2, 7), (5, 1), (8, 4), (11, 9)]
    # Step schedule: (order of live_pairs, accepted counts, eager mask or None)
    schedule = [
        ([0, 1, 2, 3], [3, 1, 4, 2], None),
        ([3, 1, 0, 2], [2, 4, 1, 3], None),
        ([2, 0, 3, 1], [4, 2, 3, 1], [1, 0, 1, 0]),  # partial eager (boundary)
        ([1, 3, 2, 0], [1, 3, 2, 4], None),
        ([0, 2, 1, 3], [2, 2, 4, 1], [1, 1, 1, 1]),  # all eager flush at end
    ]

    for step_idx, (order, acc_live, eager_live) in enumerate(schedule):
        # Assemble batch: 4 live + 1 null padding + 1 live-slot dummy (rec=-1)
        batch_slots = [live_pairs[i][0] for i in order] + [NULL_BLOCK_ID, 14]
        batch_recs = [live_pairs[i][1] for i in order] + [-1, -1]
        batch_acc = [acc_live[i] for i in range(4)] + [2, 1]
        q_lens = [spec_qlen, spec_qlen, spec_qlen, spec_qlen, spec_qlen, 2]
        total_tokens = sum(q_lens)

        state_indices = torch.tensor(batch_slots, dtype=torch.int32, device=device)
        record_rows = torch.tensor(batch_recs, dtype=torch.int32, device=device)
        qsl = torch.tensor(
            [0, *torch.tensor(q_lens).cumsum(0).tolist()],
            dtype=torch.int32,
            device=device,
        )
        commit_accepted = torch.tensor(batch_acc, dtype=torch.int32, device=device)

        x = torch.randn(
            total_tokens, 3 * dim, dtype=torch.bfloat16, device=device, generator=gen
        )
        raw_g = torch.randn(
            1,
            total_tokens,
            num_heads,
            D,
            dtype=torch.bfloat16,
            device=device,
            generator=gen,
        )
        raw_beta = torch.randn(
            1,
            total_tokens,
            num_heads,
            dtype=torch.bfloat16,
            device=device,
            generator=gen,
        )
        output_gate = torch.randn(
            total_tokens,
            num_heads,
            D,
            dtype=torch.bfloat16,
            device=device,
            generator=gen,
        )

        out_eager = torch.empty(
            1, total_tokens, num_heads, D, dtype=torch.bfloat16, device=device
        )
        ops.fused_kda_decode(
            x=x,
            weight=weight_3d,
            bias=bias,
            conv_state=conv_eager,
            raw_g=raw_g,
            raw_beta=raw_beta,
            A_log=a_log,
            dt_bias=dt_bias,
            state_indices=state_indices,
            state=state_eager,
            out=out_eager,
            lower_bound=lower_bound,
            output_gate=output_gate,
            norm_weight=norm_weight,
            norm_eps=norm_eps,
            query_start_loc=qsl,
            num_accepted_tokens=ones_accepted,
            correction_cache=rec_eager.correction,
            kg_cache=rec_eager.key_gate,
        )
        ctx_eager.commit(commit_accepted, state_indices, qsl)

        out_def = torch.empty_like(out_eager)
        ops.fused_kda_decode(
            x=x,
            weight=weight_3d,
            bias=bias,
            conv_state=conv_def,
            raw_g=raw_g,
            raw_beta=raw_beta,
            A_log=a_log,
            dt_bias=dt_bias,
            state_indices=state_indices,
            state=state_def,
            out=out_def,
            lower_bound=lower_bound,
            output_gate=output_gate,
            norm_weight=norm_weight,
            norm_eps=norm_eps,
            query_start_loc=qsl,
            num_accepted_tokens=ones_accepted,
            correction_cache=rec_def.correction,
            kg_cache=rec_def.key_gate,
            record_indices=record_rows,
            pending_commits=pending,
        )
        eager_tensor = (
            torch.tensor(eager_live + [0, 0], dtype=torch.int32, device=device)
            if eager_live is not None
            else None
        )
        ctx_def.commit(
            commit_accepted,
            state_indices,
            qsl,
            record_rows=record_rows,
            pending=pending,
            eager=eager_tensor,
        )

        # Verify step outputs for all 4 live requests match eager closely.
        live_tok_end = 4 * spec_qlen
        torch.testing.assert_close(
            out_def[0, :live_tok_end],
            out_eager[0, :live_tok_end],
            atol=1e-2,
            rtol=1e-2,
            msg=f"step {step_idx} output mismatch",
        )
        # Padding row (index 4) must produce exact zeros.
        pad_bos, pad_eos = qsl[4].item(), qsl[5].item()
        torch.testing.assert_close(
            out_def[0, pad_bos:pad_eos],
            torch.zeros_like(out_def[0, pad_bos:pad_eos]),
            atol=0,
            rtol=0,
        )

    # After the final all-eager step, every live checkpoint & conv state must match!
    for s_slot, r_slot in live_pairs:
        assert pending[r_slot].item() == 0
        torch.testing.assert_close(
            state_def[s_slot], state_eager[s_slot], atol=2e-3, rtol=2e-3
        )
        # Compacted history taps [0..2] match bit-for-bit.
        if conv_layout == "DS":
            torch.testing.assert_close(
                conv_def[s_slot, :, :3], conv_eager[s_slot, :, :3], atol=0, rtol=0
            )
        else:
            torch.testing.assert_close(
                conv_def[s_slot, :3, :], conv_eager[s_slot, :3, :], atol=0, rtol=0
            )

    # CUDA Graph capture + replay with deferred RecoverSSM static buffers.
    cg_state_cap = state_eager.clone()
    cg_conv_cap = conv_eager.clone()
    cg_state_ref = state_eager.clone()
    cg_conv_ref = conv_eager.clone()
    cg_rec_cap = allocate_records(
        max_num_reqs, num_heads, spec_qlen, D, torch.bfloat16, device
    )
    cg_rec_ref = allocate_records(
        max_num_reqs, num_heads, spec_qlen, D, torch.bfloat16, device
    )
    cg_rec_cap.correction.normal_(generator=gen)
    cg_rec_cap.key_gate.normal_(generator=gen)
    cg_rec_ref.correction.copy_(cg_rec_cap.correction)
    cg_rec_ref.key_gate.copy_(cg_rec_cap.key_gate)

    cg_slots = torch.tensor([2, 5, NULL_BLOCK_ID, 8], dtype=torch.int32, device=device)
    cg_rows = torch.tensor([-1, -1, -1, -1], dtype=torch.int32, device=device)
    cg_pending = torch.zeros(max_num_reqs, dtype=torch.int32, device=device)
    cg_qsl = torch.arange(
        0, 4 * spec_qlen + 1, spec_qlen, dtype=torch.int32, device=device
    )
    cg_acc = torch.ones(4, dtype=torch.int32, device=device)
    cg_x = torch.randn(
        4 * spec_qlen, 3 * dim, dtype=torch.bfloat16, device=device, generator=gen
    )
    cg_g = torch.randn(
        1,
        4 * spec_qlen,
        num_heads,
        D,
        dtype=torch.bfloat16,
        device=device,
        generator=gen,
    )
    cg_beta = torch.randn(
        1, 4 * spec_qlen, num_heads, dtype=torch.bfloat16, device=device, generator=gen
    )
    cg_og = torch.randn(
        4 * spec_qlen, num_heads, D, dtype=torch.bfloat16, device=device, generator=gen
    )
    cg_out = torch.empty(
        1, 4 * spec_qlen, num_heads, D, dtype=torch.bfloat16, device=device
    )

    def _run_cg(st, cv, rc, out_buf):
        ops.fused_kda_decode(
            x=cg_x,
            weight=weight_3d,
            bias=bias,
            conv_state=cv,
            raw_g=cg_g,
            raw_beta=cg_beta,
            A_log=a_log,
            dt_bias=dt_bias,
            state_indices=cg_slots,
            state=st,
            out=out_buf,
            lower_bound=lower_bound,
            output_gate=cg_og,
            norm_weight=norm_weight,
            norm_eps=norm_eps,
            query_start_loc=cg_qsl,
            num_accepted_tokens=cg_acc,
            correction_cache=rc.correction,
            kg_cache=rc.key_gate,
            record_indices=cg_rows,
            pending_commits=cg_pending,
        )

    # Warmup & capture with rec_row = -1 (mirrors FULL CUDA-graph capture).
    _run_cg(cg_state_cap, cg_conv_cap, cg_rec_cap, cg_out)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _run_cg(cg_state_cap, cg_conv_cap, cg_rec_cap, cg_out)

    # Reset state to identical baseline, stage live record_rows + pending > 0, replay!
    cg_state_cap.copy_(state_eager)
    cg_conv_cap.copy_(conv_eager)
    cg_state_ref.copy_(state_eager)
    cg_conv_ref.copy_(conv_eager)
    cg_rows.copy_(torch.tensor([3, 6, -1, 2], dtype=torch.int32, device=device))
    cg_pending.zero_()
    cg_pending[3] = 3
    cg_pending[6] = 2
    cg_pending[2] = 4

    graph.replay()
    cg_out_ref = torch.empty_like(cg_out)
    _run_cg(cg_state_ref, cg_conv_ref, cg_rec_ref, cg_out_ref)
    torch.testing.assert_close(cg_out, cg_out_ref, atol=0, rtol=0)
    torch.testing.assert_close(cg_state_cap, cg_state_ref, atol=0, rtol=0)
    torch.testing.assert_close(cg_conv_cap, cg_conv_ref, atol=0, rtol=0)
