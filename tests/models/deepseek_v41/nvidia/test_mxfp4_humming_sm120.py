# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for SM120 Official MXFP4 (W4A8) Humming MoE selection,
safe DeferringHummingExperts fallback, HummingGroupedExperts MXFP8 input
handoff, and grouped tuning-bucket warmup."""

from __future__ import annotations

from enum import Enum
from types import SimpleNamespace
from typing import Any, TypeVar

import pytest
import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.model_executor.layers.fused_moe.activation import (
    ApplyMoEActivationConfig,
    MoEActivation,
)
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    RoutingMethodType,
)
from vllm.model_executor.layers.fused_moe.experts import (
    fused_humming_moe as humming_moe_mod,
)
from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
    BatchedHummingGroupedExperts,
    HummingExpertsBase,
    HummingGroupedExperts,
    HummingIndexedExperts,
)
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
    Mxfp4MoeBackend,
    _validate_mxfp4_experts_with_quant_config,
    select_deepseek_v4_mxfp4_moe_backend,
)
from vllm.model_executor.layers.quantization import mxfp4 as mxfp4_quant
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kMxfp8Dynamic,
    kNvfp4DynamicToken,
)
from vllm.model_executor.warmup import humming_warmup as hw
from vllm.models.deepseek_v41.nvidia.quantization import (
    DeferringHummingExperts,
    HummingMxfp4MoEMethod,
)
from vllm.platforms import current_platform
from vllm.utils import import_utils


class _FakeGemmType(Enum):
    INDEXED = "indexed"
    GROUPED_CONTIGUOUS = "grouped_contiguous"
    GROUPED_MASKED = "grouped_masked"


class _FakeQuantMode(Enum):
    Disabled = "none"
    DynamicGroup = "dynamic_group"
    DynamicGroupToken = "dynamic_group_token"

    @property
    def should_quantize(self) -> bool:
        return self is not _FakeQuantMode.Disabled

    @property
    def has_group_scale(self) -> bool:
        return self in (_FakeQuantMode.DynamicGroup, _FakeQuantMode.DynamicGroupToken)

    @property
    def has_secondary_scale(self) -> bool:
        return self is _FakeQuantMode.DynamicGroupToken


class _FakeDtype:
    def __init__(self, name: str, num_bits: int):
        self.name = name
        self.num_bits = num_bits

    def __hash__(self) -> int:
        return hash(self.name)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _FakeDtype) and self.name == other.name

    def __str__(self) -> str:
        return self.name


_FAKE_DTYPES = SimpleNamespace(
    float16=_FakeDtype("float16", 16),
    bfloat16=_FakeDtype("bfloat16", 16),
    float32=_FakeDtype("float32", 32),
    float8e3m4=_FakeDtype("float8e3m4", 8),
    float8e4m3=_FakeDtype("float8e4m3", 8),
    float8e5m2=_FakeDtype("float8e5m2", 8),
    float8e8m0=_FakeDtype("float8e8m0", 8),
    int8=_FakeDtype("int8", 8),
    int4=_FakeDtype("int4", 4),
    float4e0m3=_FakeDtype("float4e0m3", 4),
    float4e2m1=_FakeDtype("float4e2m1", 4),
)


def _patch_sm120_humming(monkeypatch: pytest.MonkeyPatch) -> None:
    import vllm.utils.humming as humming_utils

    monkeypatch.setitem(humming_utils.__dict__, "GemmType", _FakeGemmType)
    monkeypatch.setitem(humming_utils.__dict__, "InputQuantizationMode", _FakeQuantMode)
    monkeypatch.setitem(humming_utils.__dict__, "dtypes", _FAKE_DTYPES)
    monkeypatch.setattr(import_utils, "has_humming", lambda: True)
    monkeypatch.setattr(humming_moe_mod, "has_humming", lambda: True)
    monkeypatch.setattr(
        HummingExpertsBase, "_supports_current_device", staticmethod(lambda: True)
    )
    monkeypatch.setattr(
        type(current_platform), "is_cuda", classmethod(lambda cls: True)
    )
    monkeypatch.setattr(
        type(current_platform),
        "is_device_capability_family",
        classmethod(lambda cls, fam: fam == 120),
    )
    monkeypatch.setattr(mxfp4_quant, "_use_k3_situ_aiter", lambda _moe: False)
    monkeypatch.setattr(mxfp4_quant, "is_requantization_source", lambda: False)
    monkeypatch.delenv("VLLM_HUMMING_MOE_GEMM_TYPE", raising=False)
    monkeypatch.delenv("VLLM_HUMMING_INPUT_QUANT_CONFIG", raising=False)


def _make_moe_config(
    *,
    tp_size: int = 8,
    dp_size: int = 1,
    ep_size: int = 8,
    use_ep: bool = True,
    all2all_backend: str = "allgather_reducescatter",
    moe_backend: str = "auto",
) -> FusedMoEConfig:
    parallel = FusedMoEParallelConfig(
        tp_size=tp_size,
        pcp_size=1,
        dp_size=dp_size,
        ep_size=ep_size,
        tp_rank=0,
        pcp_rank=0,
        dp_rank=0,
        ep_rank=0,
        sp_size=1,
        use_ep=use_ep,
        all2all_backend=all2all_backend,
        enable_eplb=False,
    )
    return FusedMoEConfig(
        num_experts=128,
        experts_per_token=6,
        hidden_dim=5120,
        intermediate_size=2304,
        num_local_experts=128 // ep_size if use_ep else 128,
        num_logical_experts=128,
        activation=MoEActivation.SILU,
        device="cpu",
        routing_method=RoutingMethodType.DeepseekV4,
        moe_parallel_config=parallel,
        in_dtype=torch.bfloat16,
        moe_backend=moe_backend,  # type: ignore[arg-type]
    )


@pytest.mark.parametrize(
    ("tp_size", "dp_size", "ep_size", "moe_backend"),
    [
        (8, 1, 8, "auto"),
        (8, 1, 8, "humming"),
        (1, 4, 4, "auto"),
        (1, 8, 8, "humming"),
    ],
)
def test_sm120_official_mxfp4_ep_prefill_selects_grouped_contiguous(
    monkeypatch: pytest.MonkeyPatch,
    tp_size: int,
    dp_size: int,
    ep_size: int,
    moe_backend: str,
) -> None:
    """Official MXFP4 (kMxfp8Dynamic) with EP on SM120 selects
    HummingGroupedExperts (grouped_contiguous) without needing env overrides."""
    _patch_sm120_humming(monkeypatch)
    moe = _make_moe_config(
        tp_size=tp_size,
        dp_size=dp_size,
        ep_size=ep_size,
        use_ep=True,
        moe_backend=moe_backend,
    )
    method = HummingMxfp4MoEMethod(moe, activation_key=kMxfp8Dynamic)
    assert method.mxfp4_backend == Mxfp4MoeBackend.HUMMING
    assert method.experts_cls is HummingGroupedExperts

    # Validation succeeds cleanly for HummingGroupedExperts with W4A8 quant config.
    w4a8_qcfg = SimpleNamespace(
        quant_dtype="float8e4m3",
        w1_humming_config=SimpleNamespace(
            a_dtype=_FAKE_DTYPES.float8e4m3,
            input_quant_mode=_FakeQuantMode.DynamicGroup,
        ),
    )
    _validate_mxfp4_experts_with_quant_config(
        HummingGroupedExperts,
        moe,
        Mxfp4MoeBackend.HUMMING,
        moe_quant_config=w4a8_qcfg,  # type: ignore[arg-type]
    )


def test_sm120_official_mxfp4_batched_ep_and_pure_tp_selection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Batched EP keeps BatchedHummingGroupedExperts; pure TP keeps
    DeferringHummingExperts by default and unlocks grouped via env."""
    _patch_sm120_humming(monkeypatch)

    batched_moe = _make_moe_config(
        tp_size=1,
        dp_size=8,
        ep_size=8,
        use_ep=True,
        all2all_backend="flashinfer_rdma",
        moe_backend="auto",
    )
    batched_method = HummingMxfp4MoEMethod(batched_moe, activation_key=kMxfp8Dynamic)
    assert batched_method.mxfp4_backend == Mxfp4MoeBackend.HUMMING
    assert batched_method.experts_cls is BatchedHummingGroupedExperts

    tp_only_moe = _make_moe_config(
        tp_size=8, dp_size=1, ep_size=1, use_ep=False, moe_backend="auto"
    )
    tp_method = HummingMxfp4MoEMethod(tp_only_moe, activation_key=kMxfp8Dynamic)
    assert tp_method.mxfp4_backend == Mxfp4MoeBackend.HUMMING
    assert tp_method.experts_cls is DeferringHummingExperts

    monkeypatch.setenv("VLLM_HUMMING_MOE_GEMM_TYPE", "grouped")
    tp_grouped = HummingMxfp4MoEMethod(tp_only_moe, activation_key=kMxfp8Dynamic)
    assert tp_grouped.mxfp4_backend == Mxfp4MoeBackend.HUMMING
    assert tp_grouped.experts_cls is HummingGroupedExperts


def test_sm120_w4a16_ignore_experts_stays_indexed_and_validates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When VLLM_HUMMING_INPUT_QUANT_CONFIG ignores experts (W4A16 mode),
    SM120 EP selects DeferringHummingExperts (indexed) and validates cleanly."""
    _patch_sm120_humming(monkeypatch)
    monkeypatch.setenv("VLLM_HUMMING_INPUT_QUANT_CONFIG", '{"ignore": ["experts"]}')

    moe = _make_moe_config(tp_size=8, ep_size=8, use_ep=True, moe_backend="auto")
    method = HummingMxfp4MoEMethod(moe, activation_key=kMxfp8Dynamic)
    assert method.mxfp4_backend == Mxfp4MoeBackend.HUMMING
    assert method.experts_cls is DeferringHummingExperts

    w4a16_qcfg = SimpleNamespace(
        quant_dtype=None,
        w1_humming_config=SimpleNamespace(
            a_dtype=_FAKE_DTYPES.bfloat16,
            input_quant_mode=_FakeQuantMode.Disabled,
        ),
    )
    _validate_mxfp4_experts_with_quant_config(
        DeferringHummingExperts,
        moe,
        Mxfp4MoeBackend.HUMMING,
        moe_quant_config=w4a16_qcfg,  # type: ignore[arg-type]
    )


def test_deferring_humming_experts_auto_fallback_and_strict_conflict_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Direct validation of DeferringHummingExperts under EP8 W4A8 safely falls
    back to indexed when VLLM_HUMMING_MOE_GEMM_TYPE is unset/auto, but still
    fails closed on explicit gemm-type conflicts or incompatible formats."""
    _patch_sm120_humming(monkeypatch)
    ep_moe = _make_moe_config(tp_size=8, ep_size=8, use_ep=True, moe_backend="humming")
    w4a8_qcfg = SimpleNamespace(
        quant_dtype="float8e4m3",
        w1_humming_config=SimpleNamespace(
            a_dtype=_FAKE_DTYPES.float8e4m3,
            input_quant_mode=_FakeQuantMode.DynamicGroup,
        ),
    )

    # Unset and explicit "auto" must NOT crash startup on DeferringHummingExperts.
    for env_val in (None, "auto"):
        if env_val is None:
            monkeypatch.delenv("VLLM_HUMMING_MOE_GEMM_TYPE", raising=False)
        else:
            monkeypatch.setenv("VLLM_HUMMING_MOE_GEMM_TYPE", env_val)
        _validate_mxfp4_experts_with_quant_config(
            DeferringHummingExperts,
            ep_moe,
            Mxfp4MoeBackend.HUMMING,
            moe_quant_config=w4a8_qcfg,  # type: ignore[arg-type]
        )

    # Explicit user pin VLLM_HUMMING_MOE_GEMM_TYPE=indexed succeeds too.
    monkeypatch.setenv("VLLM_HUMMING_MOE_GEMM_TYPE", "indexed")
    assert select_deepseek_v4_mxfp4_moe_backend(
        ep_moe, activation_key=kMxfp8Dynamic
    ) == (Mxfp4MoeBackend.HUMMING, HummingIndexedExperts)
    _validate_mxfp4_experts_with_quant_config(
        DeferringHummingExperts,
        ep_moe,
        Mxfp4MoeBackend.HUMMING,
        moe_quant_config=w4a8_qcfg,  # type: ignore[arg-type]
    )

    # Explicit contradicting pin VLLM_HUMMING_MOE_GEMM_TYPE=grouped fails closed.
    monkeypatch.setenv("VLLM_HUMMING_MOE_GEMM_TYPE", "grouped")
    with pytest.raises(ValueError, match="grouped_contiguous != supported.*indexed"):
        _validate_mxfp4_experts_with_quant_config(
            DeferringHummingExperts,
            ep_moe,
            Mxfp4MoeBackend.HUMMING,
            moe_quant_config=w4a8_qcfg,  # type: ignore[arg-type]
        )

    # Incompatible activation format (BatchedExperts vs PaddedStandard) always
    # fails closed even when VLLM_HUMMING_MOE_GEMM_TYPE is unset.
    monkeypatch.delenv("VLLM_HUMMING_MOE_GEMM_TYPE", raising=False)
    batched_moe = _make_moe_config(
        tp_size=1,
        dp_size=8,
        ep_size=8,
        use_ep=True,
        all2all_backend="flashinfer_rdma",
        moe_backend="humming",
    )
    assert batched_moe.activation_format == mk.FusedMoEActivationFormat.BatchedExperts
    with pytest.raises(ValueError, match="DeferringHummingExperts"):
        _validate_mxfp4_experts_with_quant_config(
            DeferringHummingExperts,
            batched_moe,
            Mxfp4MoeBackend.HUMMING,
            moe_quant_config=w4a8_qcfg,  # type: ignore[arg-type]
        )


_ExpertsT = TypeVar("_ExpertsT", bound=HummingExpertsBase)


def _make_grouped_experts(**kwargs: Any) -> HummingGroupedExperts:
    return _make_humming_experts(HummingGroupedExperts, **kwargs)


def _make_humming_experts(
    experts_cls: type[_ExpertsT],
    *,
    hidden_dim: int = 5120,
    intermediate_dim: int = 2304,
    num_experts: int = 16,
    w13_mode: _FakeQuantMode = _FakeQuantMode.DynamicGroup,
    w1_hadamard: int | None = None,
) -> _ExpertsT:
    obj = object.__new__(experts_cls)
    obj.num_experts = num_experts
    obj.global_num_experts = num_experts * 8
    # Batched experts: 4 tokens per dispatcher, 2 dispatchers.
    obj.max_num_tokens = 4 if experts_cls.is_batched() else None
    obj.num_dispatchers = 2 if experts_cls.is_batched() else None
    obj.use_pdl = True
    obj.compute_config = {"gemm_type": "grouped_contiguous"}
    obj.compute_config_str = '{"gemm_type": "grouped_contiguous"}'
    obj.w13_tuning_config = [[0, 4096, {"block_shape": [64, 256, 64]}]]
    obj.w2_tuning_config = [[0, 4096, {"block_shape": [64, 256, 64]}]]
    obj.w13_tuning_config_str = "[]"
    obj.w2_tuning_config_str = "[]"
    obj.activation_config = ApplyMoEActivationConfig()
    obj.moe_config = SimpleNamespace(
        in_dtype=torch.bfloat16,
        hidden_dim=hidden_dim,
        experts_per_token=6,
        activation=MoEActivation.SILU,
        intermediate_size_per_partition=intermediate_dim,
    )
    obj.quant_config = SimpleNamespace(
        w1_input_scale=None,
        w1_input_scale_2=None,
        w2_input_scale=None,
        w2_input_scale_2=None,
        w1_hadamard_block_size=w1_hadamard,
        w2_hadamard_block_size=None,
    )
    if w13_mode is _FakeQuantMode.DynamicGroupToken:
        a_dtype = _FAKE_DTYPES.float4e2m1
        as_dtype = _FAKE_DTYPES.float8e4m3
        group_size = 16
    elif w13_mode is _FakeQuantMode.DynamicGroup:
        a_dtype = _FAKE_DTYPES.float8e4m3
        as_dtype = _FAKE_DTYPES.float8e8m0
        group_size = 32
    else:
        a_dtype = _FAKE_DTYPES.bfloat16
        as_dtype = _FAKE_DTYPES.float8e8m0
        group_size = 32
    obj.humming_configs = {
        "w13": SimpleNamespace(
            num_experts=num_experts,
            shape_n=2 * intermediate_dim,
            pad_shape_n=0,
            shape_k=hidden_dim,
            pad_shape_k=0,
            a_dtype=a_dtype,
            c_dtype=_FAKE_DTYPES.bfloat16,
            as_dtype=as_dtype,
            input_quant_mode=w13_mode,
            input_scale_group_size=group_size,
        ),
        "w2": SimpleNamespace(
            num_experts=num_experts,
            shape_n=hidden_dim,
            pad_shape_n=0,
            shape_k=intermediate_dim,
            pad_shape_k=0,
            a_dtype=_FAKE_DTYPES.float8e4m3,
            c_dtype=_FAKE_DTYPES.bfloat16,
            as_dtype=_FAKE_DTYPES.float8e8m0,
            input_quant_mode=_FakeQuantMode.DynamicGroup,
            input_scale_group_size=32,
        ),
    }
    obj._init_buffer_layout()
    return obj


def test_humming_grouped_experts_input_quant_key_and_prequant_apply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """HummingGroupedExperts advertises kMxfp8Dynamic / kNvfp4DynamicToken when
    aligned to 128 and packs 1-byte group scales into int32 before moe_permute."""
    _patch_sm120_humming(monkeypatch)
    monkeypatch.setattr(
        humming_moe_mod, "moe_permute_unpermute_supported", lambda: True
    )

    mx_experts = _make_grouped_experts(hidden_dim=5120, intermediate_dim=256)
    assert mx_experts.input_quant_key() == kMxfp8Dynamic

    nvfp4_experts = _make_grouped_experts(
        hidden_dim=5120,
        intermediate_dim=256,
        w13_mode=_FakeQuantMode.DynamicGroupToken,
    )
    assert nvfp4_experts.input_quant_key() == kNvfp4DynamicToken

    # Disqualified by non-128 hidden dim, Hadamard, or missing moe_permute.
    assert (
        _make_grouped_experts(hidden_dim=192, intermediate_dim=256).input_quant_key()
        is None
    )
    assert (
        _make_grouped_experts(
            hidden_dim=5120, intermediate_dim=256, w1_hadamard=32
        ).input_quant_key()
        is None
    )
    monkeypatch.setattr(
        humming_moe_mod, "moe_permute_unpermute_supported", lambda: False
    )
    assert mx_experts.input_quant_key() is None

    # Exercise pre-quantized MXFP8 apply(): 1-byte scale packed to int32 before
    # moe_permute, forwarded to w13 humming_forward with expert_layout.
    monkeypatch.setattr(
        humming_moe_mod, "moe_permute_unpermute_supported", lambda: True
    )
    experts = _make_grouped_experts(hidden_dim=256, intermediate_dim=128, num_experts=4)
    experts._get_permute_scratch = lambda: None  # type: ignore[method-assign]
    experts.estimate_local_valid_shape_m = lambda topk_ids: topk_ids.numel()  # type: ignore[method-assign]

    permute_seen: dict[str, torch.Tensor | None] = {}

    def _fake_moe_permute(
        *,
        hidden_states,
        a1q_scale,
        topk_ids,
        n_expert,
        n_local_expert,
        expert_map,
        permuted_hidden_states,
        scratch,
    ):
        permute_seen["a1q_scale"] = a1q_scale
        m, k = topk_ids.shape
        offsets = torch.tensor([0, m * k, m * k, m * k, m * k], dtype=torch.int64)
        inv_perm = torch.arange(m * k, dtype=torch.int32)
        perm_idx = torch.arange(m * k, dtype=torch.int32)
        perm_scale = a1q_scale[perm_idx // k]
        return permuted_hidden_states, perm_scale, offsets, inv_perm, perm_idx

    monkeypatch.setattr(humming_moe_mod, "moe_permute", _fake_moe_permute)
    unpermute_called: list[bool] = []
    monkeypatch.setattr(
        humming_moe_mod, "moe_unpermute", lambda **kw: unpermute_called.append(True)
    )

    fwd_calls: list[tuple[str, dict[str, Any]]] = []
    experts.humming_forward = lambda sub, **kw: fwd_calls.append((sub, kw))  # type: ignore[method-assign]
    orig_process = experts.process_input

    def _spy_process(sub, **kw):
        if sub == "w2":
            return kw["quanted_input"], kw["group_scales"], None
        return orig_process(sub, **kw)

    experts.process_input = _spy_process  # type: ignore[method-assign]

    M, topk = 4, 2
    ws1_s, ws2_s, _ = experts._workspace_shapes(M, topk, MoEActivation.SILU)
    ws1 = torch.empty(ws1_s, dtype=torch.bfloat16)
    ws2 = torch.empty(ws2_s, dtype=torch.bfloat16)
    out = torch.empty((M, 256), dtype=torch.bfloat16)
    a1 = torch.zeros((M, 256), dtype=torch.float8_e4m3fn)
    a1_scale = torch.zeros((M, 256 // 32), dtype=torch.uint8)
    a1_scale2 = torch.ones((M, 1), dtype=torch.float32)
    topk_ids = torch.zeros((M, topk), dtype=torch.int32)
    topk_weights = torch.ones((M, topk), dtype=torch.float32)

    experts.apply(
        out,
        a1,
        torch.empty(0),
        torch.empty(0),
        topk_weights,
        topk_ids,
        MoEActivation.SILU,
        32,
        None,
        a1_scale,
        None,
        ws1,
        ws2,
        None,
        False,
        a1q_scale2=a1_scale2,
    )
    assert permute_seen["a1q_scale"] is not None
    assert permute_seen["a1q_scale"].dtype == torch.int32
    assert permute_seen["a1q_scale"].shape == (M, 2)
    assert [sub for sub, _ in fwd_calls] == ["w13", "w2"]
    assert fwd_calls[0][1]["input_scale"].dtype == torch.int32
    assert fwd_calls[0][1]["input_scale_2"].shape == (M * topk, 1)
    assert unpermute_called == [True]


def _make_batched_experts(**kwargs: Any) -> BatchedHummingGroupedExperts:
    return _make_humming_experts(
        BatchedHummingGroupedExperts,
        hidden_dim=256,
        intermediate_dim=128,
        num_experts=4,
        **kwargs,
    )


def test_batched_humming_experts_take_mxfp8_rows_into_gemm1(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """BatchedHummingGroupedExperts advertises kMxfp8Dynamic for dynamic
    group-32 UE8M0 inputs only, and hands dispatched MXFP8 rows with a 1-byte
    `[E, M, K / 32]` scale to GEMM1 as they are, the scale viewed as Humming's
    int32 rows (four groups each, low byte first)."""
    _patch_sm120_humming(monkeypatch)
    assert _make_batched_experts().input_quant_key() == kMxfp8Dynamic
    for kwargs in (
        {"w13_mode": _FakeQuantMode.DynamicGroupToken},
        {"w13_mode": _FakeQuantMode.Disabled},
        {"w1_hadamard": 32},
    ):
        assert _make_batched_experts(**kwargs).input_quant_key() is None
    m_major = _make_batched_experts()
    m_major.compute_config["use_m_major_input_scale"] = True
    assert m_major.input_quant_key() is None

    experts = _make_batched_experts()
    experts.estimate_local_valid_shape_m = lambda topk_ids, num_experts=None: 8  # type: ignore[method-assign]
    fwd_calls: list[tuple[str, dict[str, Any]]] = []
    experts.humming_forward = lambda sub, **kw: fwd_calls.append((sub, kw))  # type: ignore[method-assign]
    orig_process = experts.process_input

    def _spy_process(sub, **kw):
        if sub == "w2":
            return kw["quanted_input"], kw["group_scales"], None
        return orig_process(sub, **kw)

    experts.process_input = _spy_process  # type: ignore[method-assign]

    num_experts, rows, hidden = 4, 8, 256
    ws1_s, ws2_s, out_s = experts._workspace_shapes(rows, 2, MoEActivation.SILU)
    a1q = torch.zeros((num_experts, rows, hidden), dtype=torch.float8_e4m3fn)
    a1q_scale = (
        torch.arange(num_experts * rows * hidden // 32, dtype=torch.int32)
        .remainder(251)
        .to(torch.uint8)
        .view(num_experts, rows, hidden // 32)
    )
    expert_num_tokens = torch.tensor([0, 3, rows, 1], dtype=torch.int32)
    experts.apply(
        torch.empty(out_s, dtype=torch.bfloat16),
        a1q,
        torch.empty(0),
        torch.empty(0),
        torch.ones((rows, 2)),
        torch.zeros((rows, 2), dtype=torch.int32),
        MoEActivation.SILU,
        32,
        None,
        a1q_scale,
        None,
        torch.empty(ws1_s, dtype=torch.bfloat16),
        torch.empty(ws2_s, dtype=torch.bfloat16),
        mk.ExpertTokensMetadata(
            expert_num_tokens=expert_num_tokens, expert_num_tokens_cpu=None
        ),
        False,
    )

    assert [sub for sub, _ in fwd_calls] == ["w13", "w2"]
    w13 = fwd_calls[0][1]
    assert w13["inputs"].data_ptr() == a1q.data_ptr()
    assert w13["inputs"].shape == (num_experts * rows, hidden)
    assert w13["input_scale"].dtype == torch.int32
    assert w13["input_scale"].shape == (num_experts * rows, hidden // 128)
    assert torch.equal(
        w13["input_scale"].view(torch.uint8).view(a1q_scale.shape), a1q_scale
    )
    assert w13["input_scale_2"] is None
    assert w13["expert_layout"] is expert_num_tokens


def test_batched_humming_w2_input_masked_mxfp8_on_sm120_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On SM120 the batched w2 input (gated activation + dynamic MXFP8) covers
    each expert's valid rows only (`masked_gated_activation_mxfp8`), writing
    the workspace scales GEMM2 reads. Other GPUs (SM100/SM103), Hadamard,
    static input scales, unmatched workspace scales, valid-token masks and
    ungated activations keep Humming's full-capacity `may_process_input`."""
    import vllm.utils.humming as humming_utils
    from vllm.model_executor.layers.quantization.utils.humming import (
        masked_activation,
    )

    _patch_sm120_humming(monkeypatch)
    masked: list[tuple[Any, ...]] = []
    humming: list[dict[str, Any]] = []

    def _fake_masked(x, out, scales, tokens, params):
        masked.append((x, out, scales, tokens, params))
        return out, scales

    def _fake_may_process_input(config, **kw):
        humming.append(kw)
        return kw["outputs"], kw["group_scales"], kw["token_scales"]

    monkeypatch.setattr(
        masked_activation, "masked_gated_activation_mxfp8", _fake_masked
    )
    monkeypatch.setitem(
        humming_utils.__dict__, "may_process_input", _fake_may_process_input
    )

    experts = _make_batched_experts()
    ws1_s, ws2_s, _ = experts._workspace_shapes(8, 2, MoEActivation.SILU)
    buffers = experts.prepare_buffers(
        torch.empty(ws1_s, dtype=torch.bfloat16),
        torch.empty(ws2_s, dtype=torch.bfloat16),
        8,
        2,
        MoEActivation.SILU,
    )
    gate_up = buffers["gate_up_output"]
    quanted = buffers["quanted_down_input"]
    scales = buffers["w2_group_scales"]
    tokens = torch.tensor([0, 3, 8, 1], dtype=torch.int32)

    def w2_input(**kwargs: Any) -> tuple[Any, ...]:
        kwargs = {"group_scales": scales, "activation": MoEActivation.SILU} | kwargs
        masked.clear()
        humming.clear()
        return experts.process_input(
            "w2",
            inputs=gate_up,
            quanted_input=quanted,
            expert_tokens=tokens,
            **kwargs,
        )

    out, scale, scale2 = w2_input()
    assert out is quanted and scale is scales and scale2 is None
    ((x, out_buf, scales_buf, tok, params),) = masked
    assert x is gate_up and out_buf is quanted and scales_buf is scales
    assert tok is tokens and params == (False, 0.0, 1.0, 0.0)
    assert not humming

    def assert_humming(**kwargs: Any) -> None:
        w2_input(**kwargs)
        assert not masked and len(humming) == 1

    assert_humming(num_valid_tokens=torch.tensor([12]))
    assert_humming(group_scales=scales[:1])
    assert_humming(activation=MoEActivation.GELU)
    for name, value in (
        ("w2_input_scale", torch.ones(1)),
        ("w2_hadamard_block_size", 32),
    ):
        setattr(experts.quant_config, name, value)
        assert_humming()
        setattr(experts.quant_config, name, None)
    monkeypatch.setattr(
        type(current_platform),
        "is_device_capability_family",
        classmethod(lambda cls, fam: fam == 100),
    )
    assert_humming()


@pytest.mark.parametrize(
    ("w13_mode", "chunk_pipeline", "marked"),
    [
        (_FakeQuantMode.DynamicGroup, True, True),
        (_FakeQuantMode.DynamicGroup, False, False),
        (_FakeQuantMode.DynamicGroupToken, True, False),
    ],
)
def test_batched_humming_mxfp8_rows_mark_shared_gate_up_for_chunk_pipeline(
    monkeypatch: pytest.MonkeyPatch,
    w13_mode: _FakeQuantMode,
    chunk_pipeline: bool,
    marked: bool,
) -> None:
    """MXFP8 BatchedHumming experts behind a chunk-pipelined FlashInfer RDMA
    prepare/finalize mark the b12x MXFP8 shared gate_up `prequantized_input`,
    so `run_chunk_pipeline` hands the shared expert the dispatch's MXFP8 rows.
    The routed rows stay BF16: the RDMA prepare/finalize takes no
    caller-quantized input, so the routed key stays None."""
    from vllm.model_executor.kernels.linear.mxfp8.b12x import B12xMxfp8LinearKernel
    from vllm.model_executor.layers.fused_moe.prepare_finalize.flashinfer_rdma import (  # noqa: E501
        FlashInferRdmaPrepareAndFinalize,
    )
    from vllm.models.deepseek_v41.nvidia import model

    _patch_sm120_humming(monkeypatch)
    experts = _make_batched_experts(w13_mode=w13_mode)
    prepare_finalize = object.__new__(FlashInferRdmaPrepareAndFinalize)
    prepare_finalize._chunk_pipeline = chunk_pipeline
    moe_kernel = SimpleNamespace(
        prepare_finalize=prepare_finalize, fused_experts=experts
    )
    routed_key = mk.FusedMoEKernelModularImpl.input_quant_key(moe_kernel)
    assert routed_key is None

    gate_up = SimpleNamespace(
        quant_method=SimpleNamespace(kernel=object.__new__(B12xMxfp8LinearKernel))
    )
    moe = SimpleNamespace(
        experts=SimpleNamespace(
            routed_input_quant_key=routed_key,
            routed_experts=SimpleNamespace(
                quant_method=SimpleNamespace(moe_kernel=moe_kernel)
            ),
        ),
        shared_experts=SimpleNamespace(gate_up_proj=gate_up),
        token_parallel_row_codec="nvfp4",
    )
    model.DeepseekV4MoE.take_mxfp8_rows(moe)
    assert moe.takes_mxfp8_rows is False
    assert getattr(gate_up, "prequantized_input", False) is marked


def test_humming_grouped_experts_warm_tuning_buckets_and_humming_warmup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """humming_warmup discovers HummingGroupedExperts layers, skips Triton
    indexed-activation warmup, and launches grouped GEMM tuning buckets."""
    _patch_sm120_humming(monkeypatch)
    experts = _make_grouped_experts(hidden_dim=256, intermediate_dim=128, num_experts=4)
    experts.w13_tuning_config = [
        [0, 512, {"block_shape": [64, 256, 64]}],
        [512, 4096, {"block_shape": [80, 256, 128]}],
    ]
    experts.w2_tuning_config = [[0, 4096, {"block_shape": [64, 256, 64]}]]

    launched_calls: list[tuple[str, int, torch.Tensor]] = []
    experts.process_input = lambda sub, **kw: (  # type: ignore[method-assign]
        kw["quanted_input"],
        kw["group_scales"],
        None,
    )
    experts.humming_forward = lambda sub, **kw: launched_calls.append(  # type: ignore[method-assign]
        (sub, kw["valid_shape_m"], kw["expert_layout"])
    )

    seen: set[tuple[object, ...]] = set()
    w13 = torch.zeros((4, 256, 128), dtype=torch.int32)
    w2 = torch.zeros((4, 256, 64), dtype=torch.int32)
    expert_map = torch.tensor([-1, -1, 0, 1, 2, 3], dtype=torch.int32)
    count = experts.warm_tuning_buckets(
        w13,
        w2,
        MoEActivation.SILU,
        expert_map,
        {
            "w13": (("k13",), [(512, 64), (1024, 80)]),
            "w2": (("k2",), [(1024, 64)]),
        },
        seen,
    )
    assert count == 3
    assert [(sub, m) for sub, m, _ in launched_calls] == [
        ("w13", 512),
        ("w13", 1024),
        ("w2", 1024),
    ]
    assert launched_calls[0][2].tolist() == [0, 6, 6, 6, 6]

    # Verify humming_warmup routes grouped layers to bucket warmup without
    # triggering Triton indexed-activation compilation.
    class _Layer(torch.nn.Module):
        def __init__(self, exp: object) -> None:
            super().__init__()
            self.quant_method = SimpleNamespace(
                moe_kernel=SimpleNamespace(fused_experts=exp)
            )

    model = _Layer(experts)
    worker = SimpleNamespace(
        get_model=lambda: model,
        get_draft_model=lambda: None,
        scheduler_config=SimpleNamespace(max_num_batched_tokens=2048),
    )
    monkeypatch.setattr(hw, "has_humming", lambda: True)
    monkeypatch.setattr(hw, "HAS_TRITON", True)
    monkeypatch.setattr(
        hw,
        "compile_triton_warmup",
        lambda *a, **kw: (_ for _ in ()).throw(
            AssertionError("grouped experts must not compile indexed Triton kernels")
        ),
    )
    warmed_layers: list[object] = []

    def _fake_warm_buckets(layers, max_tokens: int) -> int:
        warmed_layers.extend(layers)
        return len(layers)

    monkeypatch.setattr(hw, "_warm_humming_indexed_buckets", _fake_warm_buckets)
    hw.humming_warmup(worker)  # type: ignore[arg-type]
    assert warmed_layers == [(model, experts)]
