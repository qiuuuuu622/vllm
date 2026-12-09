# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for SM120 Official MXFP4 (W4A8) Humming MoE selection,
safe DeferringHummingExperts fallback, HummingGroupedExperts MXFP8 input
handoff, and grouped tuning-bucket warmup."""

from __future__ import annotations

from enum import Enum
from types import SimpleNamespace
from typing import Any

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
    _validate_mxfp4_experts_config,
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


_FAKE_DTYPES = SimpleNamespace(
    float16=_FakeDtype("fp16", 16),
    bfloat16=_FakeDtype("bf16", 16),
    float32=_FakeDtype("fp32", 32),
    float8e3m4=_FakeDtype("fp8e3m4", 8),
    float8e4m3=_FakeDtype("fp8e4m3", 8),
    float8e5m2=_FakeDtype("fp8e5m2", 8),
    float8e8m0=_FakeDtype("fp8e8m0", 8),
    int8=_FakeDtype("i8", 8),
    int4=_FakeDtype("i4", 4),
    float4e0m3=_FakeDtype("fp4e0m3", 4),
    float4e2m1=_FakeDtype("fp4e2m1", 4),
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
    _validate_mxfp4_experts_config(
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
    _validate_mxfp4_experts_config(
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
        _validate_mxfp4_experts_config(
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
    _validate_mxfp4_experts_config(
        DeferringHummingExperts,
        ep_moe,
        Mxfp4MoeBackend.HUMMING,
        moe_quant_config=w4a8_qcfg,  # type: ignore[arg-type]
    )

    # Explicit contradicting pin VLLM_HUMMING_MOE_GEMM_TYPE=grouped fails closed.
    monkeypatch.setenv("VLLM_HUMMING_MOE_GEMM_TYPE", "grouped")
    with pytest.raises(ValueError, match="grouped_contiguous != supported.*indexed"):
        _validate_mxfp4_experts_config(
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
        _validate_mxfp4_experts_config(
            DeferringHummingExperts,
            batched_moe,
            Mxfp4MoeBackend.HUMMING,
            moe_quant_config=w4a8_qcfg,  # type: ignore[arg-type]
        )


def _make_grouped_experts(
    *,
    hidden_dim: int = 5120,
    intermediate_dim: int = 2304,
    num_experts: int = 16,
    w13_mode: _FakeQuantMode = _FakeQuantMode.DynamicGroup,
    w1_hadamard: int | None = None,
) -> HummingGroupedExperts:
    obj = object.__new__(HummingGroupedExperts)
    obj.num_experts = num_experts
    obj.global_num_experts = num_experts * 8
    obj.max_num_tokens = None
    obj.num_dispatchers = None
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
