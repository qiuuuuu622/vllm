# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for SM120 CAKE fused split-K inv-RoPE + MXFP8 merge wiring:
1. `VLLM_CAKE_FUSED_MXFP8_SPLIT_MERGE` env parsing, `COMPILE_FACTORS` registration,
   and delegation to FlashInfer's
   `cake_sparse_mla_sm120_dsv41_mixed_fused_mxfp8_split_merge_enabled()`.
2. `_cake_fused_mxfp8_splits_ok` behavior with split-merge ON vs OFF (including
   bypassing `VLLM_CAKE_FUSED_MXFP8_MIN_TOKENS=64` when split-merge is active,
   and zero behavior change when unset/off).
3. Decode, prefill, and FULL CUDA Graph capture eligibility across `M=1..64+`
   for H=64 (Track B/C, 8 groups) vs H=8 (Track A, 1 group, safely rejected)
   plus LoRA / bias / PCP / PIECEWISE-in-decode guards.
4. Exact `MXFP8Rows` buffer sizing, alignment, and `F8_128x4` swizzled scale
   bijection with FlashInfer `merge_body_fused_mxfp8<64>`, and `dsv41_o_proj`
   handoff (`M <= 32` BF16 to `wo_b` preserving `decode_gemv`; `M >= 33`
   `QuantizedActivation` to `wo_b`).
5. Zero-allocation static workspace carving for `(mid_out, mid_lse)` in
   `_forward_decode` / `_forward_prefill` and `prepare_for_cudagraph_capture`
   split-K pre-capture warmup.
"""

from __future__ import annotations

import base64
import importlib.machinery
import sys
import types
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch


def _install_optional_cpu_test_stubs() -> None:
    """Stub optional host-only runtime packages absent in minimal CPU venvs.

    No-op when all packages are installed (standard Linux CI / GPU envs).
    """

    class _StubType(type):
        def __getattr__(cls, name: str) -> Any:
            if name.startswith("__") and name.endswith("__"):
                raise AttributeError(name)
            return _StubType(name, (), {})

    class _StubBase(metaclass=_StubType):
        def __init_subclass__(cls, **kwargs: Any) -> None:
            pass

        def __new__(cls, *args: Any, **kwargs: Any) -> Any:
            return object.__new__(cls)

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def __class_getitem__(cls, item: Any) -> Any:
            return cls

    def _make_stub(name: str) -> types.ModuleType:
        mod = types.ModuleType(name)
        mod.__path__ = []  # type: ignore[attr-defined]
        mod.__spec__ = importlib.machinery.ModuleSpec(name, None, is_package=True)

        def _ga(attr: str) -> Any:
            if attr.startswith("__") and attr.endswith("__"):
                raise AttributeError(attr)
            return _StubType(attr, (_StubBase,), {})

        mod.__getattr__ = _ga  # type: ignore[attr-defined]
        return mod

    try:
        import scipy  # noqa: F401
    except Exception:
        sys.modules.setdefault("scipy", _make_stub("scipy"))
        sys.modules.setdefault("scipy.optimize", _make_stub("scipy.optimize"))

    for _ in range(40):
        try:
            from vllm.models.deepseek_v41 import attention as _attn  # noqa: F401
            from vllm.models.deepseek_v41.nvidia import (
                flashinfer_sparse as _fs,  # noqa: F401
            )
            from vllm.models.deepseek_v41.nvidia.ops import (
                o_proj as _op,  # noqa: F401
            )

            return
        except ModuleNotFoundError as exc:
            missing = exc.name
            if not missing or missing.startswith("vllm"):
                raise
            parts = missing.split(".")
            for i in range(1, len(parts) + 1):
                sub = ".".join(parts[:i])
                if sub not in sys.modules:
                    sys.modules[sub] = (
                        base64 if sub == "pybase64" else _make_stub(sub)
                    )


_install_optional_cpu_test_stubs()

import vllm.envs as envs  # noqa: E402
from vllm.config import CUDAGraphMode  # noqa: E402
from vllm.envs_compile_factors import (  # noqa: E402
    COMPILE_FACTORS,
    NOT_COMPILE_FACTORS,
)
from vllm.model_executor.kernels.linear.mxfp8.b12x_bmm import (  # noqa: E402
    PackedGroupedMxfp8Weight,
)
from vllm.model_executor.layers.fusion.quant_activation import (  # noqa: E402
    QuantizedActivation,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (  # noqa: E402
    kMxfp8Dynamic,
)
from vllm.models.deepseek_v41.nvidia import flashinfer_sparse as fs_mod  # noqa: E402
from vllm.models.deepseek_v41.nvidia.ops import o_proj as o_proj_mod  # noqa: E402

pytestmark = pytest.mark.cpu_test

_CAKE_MOD_NAME = "flashinfer.mla._sparse_mla_sm120.cake_dsv41_mixed"


class _FakeCudaTensor(torch.Tensor):
    """CPU-backed tensor reporting `is_cuda=True` for host-only eligibility tests."""

    @staticmethod
    def __new__(cls, base: torch.Tensor) -> _FakeCudaTensor:
        return torch.Tensor._make_subclass(cls, base)

    @property
    def is_cuda(self) -> bool:  # type: ignore[override]
        return True


@dataclass(frozen=True)
class _FakeMXFP8Rows:
    values: torch.Tensor
    scale_rows: torch.Tensor
    scale_mma: torch.Tensor


def _make_fake_wo_mod() -> SimpleNamespace:
    return SimpleNamespace(MXFP8Rows=_FakeMXFP8Rows)


def _install_fake_cake_mod(
    monkeypatch: pytest.MonkeyPatch,
    *,
    split_merge: bool | None = None,
    max_chunks: int | None = None,
    plan_fused_splits: Any = None,
    supported_heads: tuple[int, ...] | None = None,
) -> types.ModuleType:
    fake_mod = types.ModuleType(_CAKE_MOD_NAME)
    if split_merge is not None:
        fake_mod.cake_sparse_mla_sm120_dsv41_mixed_fused_mxfp8_split_merge_enabled = (  # type: ignore[attr-defined]
            lambda: split_merge
        )
    if max_chunks is not None:
        fake_mod.cake_sparse_mla_sm120_dsv41_mixed_fused_mxfp8_max_chunks = (  # type: ignore[attr-defined]
            lambda: max_chunks
        )
    if plan_fused_splits is not None:
        fake_mod.cake_sparse_mla_sm120_dsv41_mixed_plan_fused_mxfp8_splits = (  # type: ignore[attr-defined]
            plan_fused_splits
        )
    if supported_heads is not None:
        fake_mod.cake_sparse_mla_sm120_dsv41_mixed_fused_mxfp8_supported_heads = (  # type: ignore[attr-defined]
            lambda: supported_heads
        )
    monkeypatch.setitem(sys.modules, _CAKE_MOD_NAME, fake_mod)
    return fake_mod


def _fake_plan_splits_sm120(
    *, num_tokens: int, topk: int = 128, extra_topk: int = 512, **kwargs: Any
) -> tuple[int, int]:
    """Emulate SM120 non-fused plan_splits: splits > 1 for M < 64 & M in 96..128,
    200..234."""
    del kwargs
    chunks = ((topk + 63) // 64) + ((extra_topk + 63) // 64)
    if num_tokens < 64:
        splits = min(chunks, max(2, 188 // max(1, 2 * num_tokens)))
        cpb = (chunks + splits - 1) // splits
        return (chunks + cpb - 1) // cpb, cpb
    if num_tokens in (96, 112, 128, 210, 228):
        return 2, (chunks + 1) // 2
    return 1, chunks


def _make_sm120_attn_layer(
    *,
    heads: int = 64,
    groups: int = 8,
    o_lora_rank: int = 512,
    wo_a_bias: torch.Tensor | None = None,
    wo_a_requires_unquant: bool = False,
    use_pcp: bool = False,
    extra_topk: int = 512,
) -> fs_mod.DeepseekV4FlashInferSM120Attention:
    layer = object.__new__(fs_mod.DeepseekV4FlashInferSM120Attention)
    torch.nn.Module.__init__(layer)
    layer.prefix = "model.layers.2.self_attn"
    layer._use_cake_decode = True
    layer.compress_ratio = 2
    layer.index_source_layer_id = 0
    layer.use_pcp = use_pcp
    layer.window_size = 128
    layer.padded_heads = heads
    layer.n_local_heads = heads
    layer.n_local_groups = groups
    layer.head_dim = 512
    layer.nope_head_dim = 448
    layer.rope_head_dim = 64
    layer.o_lora_rank = o_lora_rank
    layer.kv_mxfp8 = True
    layer.kv_footer_scales = True
    layer.kv_cache_torch_dtype = torch.uint8
    layer._kv_cache_format = "fp8_dsv41_fp4_ca"
    layer.scale = 512**-0.5
    layer.attn_sink = torch.zeros(heads, dtype=torch.float32)
    layer.gemm_rs = None
    layer.topk_indices_buffer = torch.zeros((256, extra_topk), dtype=torch.int32)
    layer.rotary_emb = SimpleNamespace(
        cos_sin_cache=torch.zeros((4096, 64), dtype=torch.float32)
    )
    layer.swa_cache_layer = SimpleNamespace(
        prefix="swa",
        kv_cache=torch.zeros((2, 64, 528), dtype=torch.uint8),
    )
    layer.compressed_cache_prefix = "mla"
    compressed_kv = torch.zeros((2, 64, 288), dtype=torch.uint8)
    layer._compressed_kv_cache = lambda: compressed_kv  # type: ignore[method-assign]
    layer._as_sparse_cache = lambda x: x  # type: ignore[method-assign]

    if groups > 1:
        packed_a: Any = PackedGroupedMxfp8Weight(
            values=torch.empty((o_lora_rank, 4096, groups), dtype=torch.float8_e4m3fn),
            scale_mma=torch.empty((32, 4, 4, 4, 32, groups), dtype=torch.uint8),
            num_groups=groups,
            out_features=o_lora_rank,
            in_features=4096,
        )
    else:
        # Pure-TP8 H=8 single-group MXFP8LinearWeight stand-in
        packed_a = SimpleNamespace(
            in_features=4096,
            padded_in_features=4096,
            out_features=o_lora_rank,
        )
    total_k = groups * o_lora_rank
    packed_b = SimpleNamespace(
        in_features=total_k,
        padded_in_features=total_k,
        out_features=5120,
    )
    layer.wo_a = SimpleNamespace(
        b12x_mxfp8_packed_weight=packed_a,
        bias=wo_a_bias,
        requires_unquantized_input=wo_a_requires_unquant,
    )
    layer.wo_b = SimpleNamespace(
        b12x_mxfp8_packed_weight=packed_b,
        prequantized_input=True,
        requires_unquantized_input=False,
        input_is_parallel=True,
    )
    return layer


# ---------------------------------------------------------------------------
# 1. Env var registration, compile factors & FlashInfer toggle detection
# ---------------------------------------------------------------------------


def test_split_merge_env_and_flashinfer_detection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert "VLLM_CAKE_FUSED_MXFP8_SPLIT_MERGE" in envs.environment_variables
    assert "VLLM_CAKE_FUSED_MXFP8_SPLIT_MERGE" in COMPILE_FACTORS
    assert "VLLM_CAKE_FUSED_MXFP8_SPLIT_MERGE" not in NOT_COMPILE_FACTORS

    monkeypatch.delenv("VLLM_CAKE_FUSED_MXFP8_SPLIT_MERGE", raising=False)
    assert envs.VLLM_CAKE_FUSED_MXFP8_SPLIT_MERGE is True
    for off_val in ("0", "false", "no", "off", "OFF"):
        monkeypatch.setenv("VLLM_CAKE_FUSED_MXFP8_SPLIT_MERGE", off_val)
        assert envs.VLLM_CAKE_FUSED_MXFP8_SPLIT_MERGE is False
    for on_val in ("1", "true", "yes", "on"):
        monkeypatch.setenv("VLLM_CAKE_FUSED_MXFP8_SPLIT_MERGE", on_val)
        assert envs.VLLM_CAKE_FUSED_MXFP8_SPLIT_MERGE is True

    # Older FlashInfer without export -> safely returns False.
    monkeypatch.delenv("VLLM_CAKE_FUSED_MXFP8_SPLIT_MERGE", raising=False)
    _install_fake_cake_mod(monkeypatch, split_merge=None)
    assert fs_mod._cake_fused_mxfp8_split_merge_enabled() is False

    # FlashInfer split_merge OFF -> False (zero behavior change).
    _install_fake_cake_mod(monkeypatch, split_merge=False)
    assert fs_mod._cake_fused_mxfp8_split_merge_enabled() is False

    # FlashInfer split_merge ON -> True by default.
    _install_fake_cake_mod(monkeypatch, split_merge=True)
    assert fs_mod._cake_fused_mxfp8_split_merge_enabled() is True

    # vLLM kill-switch VLLM_CAKE_FUSED_MXFP8_SPLIT_MERGE=0 overrides to False.
    monkeypatch.setenv("VLLM_CAKE_FUSED_MXFP8_SPLIT_MERGE", "0")
    assert fs_mod._cake_fused_mxfp8_split_merge_enabled() is False


# ---------------------------------------------------------------------------
# 2. _cake_fused_mxfp8_splits_ok with split_merge ON vs OFF across M=1..256
# ---------------------------------------------------------------------------


def test_splits_ok_split_merge_enabled_vs_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("VLLM_CAKE_FUSED_MXFP8_SPLIT_MERGE", raising=False)
    # Emulate live Track B/C launch env where MIN_TOKENS=64 is set.
    monkeypatch.setenv("VLLM_CAKE_FUSED_MXFP8_MIN_TOKENS", "64")

    # Split-merge OFF: exact legacy behavior (M < 64 blocked by MIN_TOKENS=64).
    _install_fake_cake_mod(monkeypatch, split_merge=False, max_chunks=16)
    for m in (1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 63):
        assert not fs_mod._cake_fused_mxfp8_splits_ok(
            m, 128, 512, 188, False, _fake_plan_splits_sm120
        ), f"M={m} should remain blocked when split_merge is off"
    for m in (64, 96, 128, 210, 256):
        assert fs_mod._cake_fused_mxfp8_splits_ok(
            m, 128, 512, 188, False, _fake_plan_splits_sm120
        ), f"M={m} should stay allowed via MIN_TOKENS=64"

    # Without MIN_TOKENS and split-merge OFF: splits > 1 valleys rejected.
    monkeypatch.setenv("VLLM_CAKE_FUSED_MXFP8_MIN_TOKENS", "0")
    assert not fs_mod._cake_fused_mxfp8_splits_ok(
        6, 128, 512, 188, False, _fake_plan_splits_sm120
    )
    assert not fs_mod._cake_fused_mxfp8_splits_ok(
        96, 128, 512, 188, False, _fake_plan_splits_sm120
    )
    assert fs_mod._cake_fused_mxfp8_splits_ok(
        64, 128, 512, 188, False, _fake_plan_splits_sm120
    )

    # Split-merge ON + MIN_TOKENS=64: ALL M=1..256 pass (splits > 1 handled natively),
    # including long topk up to 128 chunks!
    monkeypatch.setenv("VLLM_CAKE_FUSED_MXFP8_MIN_TOKENS", "64")
    _install_fake_cake_mod(monkeypatch, split_merge=True, max_chunks=128)
    for m in (1, 2, 4, 6, 8, 12, 16, 24, 32, 33, 48, 63, 64, 96, 128, 210, 256):
        assert fs_mod._cake_fused_mxfp8_splits_ok(
            m, 128, 512, 188, False, _fake_plan_splits_sm120
        ), f"M={m} should be eligible with split_merge=True"
        assert fs_mod._cake_fused_mxfp8_splits_ok(
            m, 128, 2048, 188, False, _fake_plan_splits_sm120
        ), f"M={m} topk=2048 should be eligible with split_merge=True (max_chunks=128)"

    # Width / chunk hardware limits still enforced with split_merge=True.
    assert not fs_mod._cake_fused_mxfp8_splits_ok(
        6, 126, 512, 188, False, _fake_plan_splits_sm120
    )
    assert not fs_mod._cake_fused_mxfp8_splits_ok(
        6, 128, 8192, 188, False, _fake_plan_splits_sm120
    )  # 2 + 128 = 130 > 128


# ---------------------------------------------------------------------------
# 3. Decode & Prefill eligibility: M=1..64, H=64 vs H=8, FULL CG, LoRA/bias
# ---------------------------------------------------------------------------


def test_decode_eligibility_m1_to_64_h64_vs_h8_and_cg(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_CAKE_FUSED_MXFP8", "1")
    monkeypatch.setenv("VLLM_CAKE_FUSED_MXFP8_DECODE", "1")
    monkeypatch.setenv("VLLM_CAKE_FUSED_MXFP8_MIN_TOKENS", "64")
    monkeypatch.delenv("VLLM_CAKE_FUSED_MXFP8_SPLIT_MERGE", raising=False)

    fake_wo = _make_fake_wo_mod()
    monkeypatch.setattr(fs_mod, "get_b12x_wo_mxfp8", lambda: fake_wo)
    monkeypatch.setattr(o_proj_mod, "get_b12x_wo_mxfp8", lambda: fake_wo)
    monkeypatch.setattr(o_proj_mod, "get_b12x_gemm", lambda: SimpleNamespace(mm=object))
    monkeypatch.setattr(fs_mod, "_get_device_facts", lambda _dev: (188, False))
    monkeypatch.setattr(
        fs_mod,
        "_get_cake_fused_fns",
        lambda: (
            lambda: True,
            lambda **kw: None,
            _fake_plan_splits_sm120,
            lambda *a, **kw: (2, 64, 64 * 528),
        ),
    )

    layer_h64 = _make_sm120_attn_layer(heads=64, groups=8)
    layer_h8 = _make_sm120_attn_layer(heads=8, groups=1)
    layer_lora = _make_sm120_attn_layer(heads=64, groups=8, wo_a_requires_unquant=True)
    layer_bias = _make_sm120_attn_layer(
        heads=64, groups=8, wo_a_bias=torch.zeros(4096, dtype=torch.bfloat16)
    )
    layer_pcp = _make_sm120_attn_layer(heads=64, groups=8, use_pcp=True)

    def _meta_for(m: int) -> dict[str, Any]:
        return {
            "swa": SimpleNamespace(
                num_prefills=0,
                num_prefill_tokens=0,
                num_decodes=m,
                num_decode_tokens=m,
                decode_swa_indices=torch.zeros((m, 1, 128), dtype=torch.int32),
                decode_swa_lens=torch.full((m,), 128, dtype=torch.int32),
                is_valid_token=torch.ones((m,), dtype=torch.bool),
            ),
            "mla": SimpleNamespace(),
        }

    # --- A. Split-merge OFF: zero behavior change (M <= 63 blocked) ---
    _install_fake_cake_mod(monkeypatch, split_merge=False, max_chunks=16)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    for m in (1, 6, 12, 24, 32, 33, 48, 63):
        h = _FakeCudaTensor(torch.zeros((m, 5120), dtype=torch.bfloat16))
        assert not layer_h64._can_use_cake_fused_mxfp8_decode(
            m, h, attn_metadata=_meta_for(m)
        )
    h64 = _FakeCudaTensor(torch.zeros((64, 5120), dtype=torch.bfloat16))
    assert layer_h64._can_use_cake_fused_mxfp8_decode(
        64, h64, attn_metadata=_meta_for(64)
    )

    # --- B. Split-merge ON: H=64 unlocked for ALL M=1..64+, H=8 cleanly rejected ---
    _install_fake_cake_mod(monkeypatch, split_merge=True, max_chunks=128)
    for m in (1, 2, 4, 6, 8, 12, 16, 24, 32, 33, 48, 64, 96, 128):
        h = _FakeCudaTensor(torch.zeros((m, 5120), dtype=torch.bfloat16))
        meta = _meta_for(m)
        assert layer_h64._can_use_cake_fused_mxfp8_decode(
            m, h, attn_metadata=meta
        ), f"H=64 M={m} must be eligible under split-merge"
        assert not layer_h8._can_use_cake_fused_mxfp8_decode(
            m, h, attn_metadata=meta
        ), f"H=8 (Track A) M={m} must NOT enter H=64 fused MXFP8 path"

    # LoRA / bias / PCP remain strictly blocked even with split-merge ON.
    h6 = _FakeCudaTensor(torch.zeros((6, 5120), dtype=torch.bfloat16))
    meta6 = _meta_for(6)
    assert not layer_lora._can_use_cake_fused_mxfp8_decode(6, h6, attn_metadata=meta6)
    assert not layer_bias._can_use_cake_fused_mxfp8_decode(6, h6, attn_metadata=meta6)
    assert not layer_pcp._can_use_cake_fused_mxfp8_decode(6, h6, attn_metadata=meta6)

    # --- C. CUDA Graph capture safety: FULL allowed, PIECEWISE rejected in decode ---
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(fs_mod, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(
        fs_mod,
        "get_forward_context",
        lambda: SimpleNamespace(
            cudagraph_runtime_mode=CUDAGraphMode.FULL, attn_metadata=meta6
        ),
    )
    assert layer_h64._can_use_cake_fused_mxfp8_decode(6, h6, attn_metadata=meta6)

    monkeypatch.setattr(
        fs_mod,
        "get_forward_context",
        lambda: SimpleNamespace(
            cudagraph_runtime_mode=CUDAGraphMode.PIECEWISE, attn_metadata=meta6
        ),
    )
    assert not layer_h64._can_use_cake_fused_mxfp8_decode(6, h6, attn_metadata=meta6)


def test_prefill_eligibility_with_split_merge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_CAKE_FUSED_MXFP8", "1")
    monkeypatch.setenv("VLLM_CAKE_FUSED_MXFP8_MIN_TOKENS", "0")
    monkeypatch.delenv("VLLM_CAKE_FUSED_MXFP8_SPLIT_MERGE", raising=False)

    fake_wo = _make_fake_wo_mod()
    monkeypatch.setattr(fs_mod, "get_b12x_wo_mxfp8", lambda: fake_wo)
    monkeypatch.setattr(o_proj_mod, "get_b12x_wo_mxfp8", lambda: fake_wo)
    monkeypatch.setattr(o_proj_mod, "get_b12x_gemm", lambda: SimpleNamespace(mm=object))
    monkeypatch.setattr(fs_mod, "_get_device_facts", lambda _dev: (188, False))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        fs_mod,
        "_get_cake_fused_fns",
        lambda: (
            lambda: True,
            lambda **kw: None,
            _fake_plan_splits_sm120,
            lambda *a, **kw: (2, 64, 64 * 528),
        ),
    )

    layer = _make_sm120_attn_layer(heads=64, groups=8)
    m = 16
    pf_meta = {
        "swa": SimpleNamespace(
            num_decodes=0,
            num_decode_tokens=0,
            num_prefills=1,
            num_prefill_tokens=m,
            prefill_swa_indices=torch.zeros((m, 128), dtype=torch.int32),
            prefill_swa_lens=torch.full((m,), 128, dtype=torch.int32),
            query_start_loc_cpu=np.array([0, m], dtype=np.int32),
            token_to_req_indices=torch.zeros(m, dtype=torch.int32),
            is_valid_token=torch.ones(m, dtype=torch.bool),
        ),
        "mla": SimpleNamespace(),
    }
    monkeypatch.setattr(
        fs_mod,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata=pf_meta),
    )
    h = _FakeCudaTensor(torch.zeros((m, 5120), dtype=torch.bfloat16))

    _install_fake_cake_mod(monkeypatch, split_merge=False, max_chunks=16)
    assert not layer._can_use_cake_fused_mxfp8_prefill(m, h)

    _install_fake_cake_mod(monkeypatch, split_merge=True, max_chunks=128)
    assert layer._can_use_cake_fused_mxfp8_prefill(m, h)


# ---------------------------------------------------------------------------
# 4. Exact scale layout (F8_128x4) + dsv41_o_proj / wo_a handoff for M=1..129
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num_tokens", [1, 6, 12, 16, 24, 32, 33, 48, 64, 128, 129])
def test_mxfp8_rows_scale_layout_and_o_proj_handoff(
    num_tokens: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_wo = _make_fake_wo_mod()
    monkeypatch.setattr(fs_mod, "get_b12x_wo_mxfp8", lambda: fake_wo)
    monkeypatch.setattr(o_proj_mod, "get_b12x_wo_mxfp8", lambda: fake_wo)
    monkeypatch.setattr(o_proj_mod, "get_b12x_gemm", lambda: SimpleNamespace(mm=object))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    rows = fs_mod._alloc_mxfp8_rows(num_tokens, torch.device("cpu"))
    assert isinstance(rows, _FakeMXFP8Rows)

    m_tiles = (num_tokens + 127) // 128
    assert rows.values.shape == (num_tokens, 4096, 8)
    assert rows.values.stride() == (4096, 1, num_tokens * 4096)
    assert rows.values.dtype == torch.float8_e4m3fn
    assert rows.scale_mma.shape == (32, 4, m_tiles, 4, 32, 8)
    assert rows.scale_mma.dtype == torch.float8_e8m0fnu

    # Exact physical buffers passed to FlashInfer decode_body_fused_mxfp8 /
    # merge_body_fused_mxfp8.
    fp8_values_base = rows.values.permute(2, 0, 1)
    fp8_scale_base = rows.scale_mma.permute(5, 2, 4, 0, 1, 3).view(torch.uint8)
    assert fp8_values_base.is_contiguous()
    assert fp8_values_base.shape == (8, num_tokens, 4096)
    assert fp8_scale_base.is_contiguous()
    assert fp8_scale_base.shape == (8, m_tiles, 32, 32, 4, 4)

    # Verify byte addressing of merge_body_fused_mxfp8<64> matches scale_mma view.
    flat_scale = fp8_scale_base.view(-1)
    for tok in (0, num_tokens - 1):
        tile_m = tok >> 7
        row4 = (tok >> 5) & 3
        row32 = tok & 31
        for h in (0, 7, 8, 31, 32, 63):
            grp = h >> 3
            h_in_grp = h & 7
            for wt in range(4):
                tile_k = h_in_grp * 4 + wt
                off = (
                    grp * (m_tiles * 16384)
                    + tile_m * 16384
                    + tile_k * 512
                    + row32 * 16
                    + row4 * 4
                )
                marker = ((tok + h + wt) % 120) + 1
                flat_scale[off : off + 4] = marker
                view_slice = rows.scale_mma.view(torch.uint8)[
                    row32, row4, tile_m, :, tile_k, grp
                ]
                assert bool((view_slice == marker).all())

    # Verify dsv41_o_proj routes M <= 32 as BF16 to wo_b (preserving decode_gemv)
    # and M >= 33 as pre-swizzled QuantizedActivation to wo_b.
    layer = _make_sm120_attn_layer(heads=64, groups=8, o_lora_rank=512)
    gemm_calls: list[dict[str, Any]] = []
    wo_b_inputs: list[Any] = []

    def _fake_grouped_gemm(
        x_q: Any, packed: Any, *, tokens: int, out_dtype: torch.dtype, **kw: Any
    ) -> torch.Tensor | QuantizedActivation:
        gemm_calls.append(
            {
                "x_q": x_q,
                "packed": packed,
                "tokens": tokens,
                "out_dtype": out_dtype,
                "return_mxfp8_mma": kw.get("return_mxfp8_mma", False),
            }
        )
        total_k = packed.num_groups * packed.out_features
        if kw.get("return_mxfp8_mma", False):
            return QuantizedActivation(
                data=torch.zeros((tokens, total_k), dtype=torch.float8_e4m3fn),
                scale=torch.zeros(
                    ((tokens + 127) // 128, total_k // 128, 32, 4, 4),
                    dtype=torch.float8_e8m0fnu,
                ),
                orig_dtype=out_dtype,
                orig_shape=torch.Size((tokens, total_k)),
                quant_key=kMxfp8Dynamic,
            )
        return torch.zeros(
            (tokens, packed.num_groups, packed.out_features), dtype=out_dtype
        )

    def _fake_wo_b(z: Any) -> torch.Tensor:
        wo_b_inputs.append(z)
        return torch.zeros((num_tokens, 5120), dtype=torch.bfloat16)

    layer._wo_b_proj = _fake_wo_b  # type: ignore[method-assign]
    monkeypatch.setattr(o_proj_mod, "_run_grouped_dense_gemm", _fake_grouped_gemm)

    positions = torch.arange(num_tokens, dtype=torch.int64)
    out = o_proj_mod.dsv41_o_proj(layer, rows, positions)
    assert out.shape == (num_tokens, 5120)
    assert len(gemm_calls) == 1
    assert gemm_calls[0]["x_q"] is rows
    assert gemm_calls[0]["tokens"] == num_tokens
    if num_tokens <= 32:
        assert gemm_calls[0]["return_mxfp8_mma"] is False
        assert isinstance(wo_b_inputs[0], torch.Tensor)
        assert wo_b_inputs[0].dtype == torch.bfloat16
        assert wo_b_inputs[0].shape == (num_tokens, 8 * 512)
    else:
        assert gemm_calls[0]["return_mxfp8_mma"] is True
        assert isinstance(wo_b_inputs[0], QuantizedActivation)
        assert wo_b_inputs[0].quant_key == kMxfp8Dynamic


# ---------------------------------------------------------------------------
# 5. Workspace-carved split-K scratch & forward/pre-capture CG safety
# ---------------------------------------------------------------------------


def test_carve_split_scratch_and_forward_decode_passes_mid_buffers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("VLLM_CAKE_FUSED_MXFP8_SPLIT_MERGE", raising=False)
    monkeypatch.setattr(fs_mod, "_get_device_facts", lambda _dev: (188, False))

    def _fake_plan_fused(
        *, num_tokens: int, topk: int, extra_topk: int, num_sms: int, **kw: Any
    ) -> tuple[int, int]:
        del num_sms, kw
        chunks = ((topk + 63) // 64) + ((extra_topk + 63) // 64)
        if num_tokens == 6:
            return 10, 1
        if num_tokens == 32:
            return 2, (chunks + 1) // 2
        return 1, chunks

    ws = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8)
    dev = torch.device("cpu")

    # Split-merge OFF -> no scratch carved.
    _install_fake_cake_mod(
        monkeypatch, split_merge=False, plan_fused_splits=_fake_plan_fused
    )
    assert fs_mod._carve_cake_fused_split_scratch(
        ws, num_tokens=6, topk=128, extra_topk=512, device=dev
    ) == (None, None)

    # Split-merge ON, splits == 1 (M=64) -> no scratch carved.
    _install_fake_cake_mod(
        monkeypatch, split_merge=True, plan_fused_splits=_fake_plan_fused
    )
    assert fs_mod._carve_cake_fused_split_scratch(
        ws, num_tokens=64, topk=128, extra_topk=512, device=dev
    ) == (None, None)

    # Split-merge ON, splits == 10 (M=6) -> carved from static workspace, 0 alloc.
    mid_out, mid_lse = fs_mod._carve_cake_fused_split_scratch(
        ws, num_tokens=6, topk=128, extra_topk=512, device=dev
    )
    assert mid_out is not None and mid_lse is not None
    assert mid_out.shape == (6, 64, 10, 512)
    assert mid_out.dtype == torch.bfloat16
    assert mid_out.is_contiguous()
    assert mid_lse.shape == (6, 64, 10)
    assert mid_lse.dtype == torch.float32
    assert mid_lse.is_contiguous()
    ws_lo = ws.data_ptr()
    ws_hi = ws_lo + ws.numel()
    assert ws_lo <= mid_out.data_ptr()
    assert mid_out.data_ptr() % 16 == 0
    assert mid_out.data_ptr() + mid_out.numel() * 2 <= mid_lse.data_ptr()
    assert mid_lse.data_ptr() % 16 == 0
    assert mid_lse.data_ptr() + mid_lse.numel() * 4 <= ws_hi

    # Too-small workspace -> graceful fallback (None, None).
    tiny_ws = torch.zeros(1024, dtype=torch.uint8)
    assert fs_mod._carve_cake_fused_split_scratch(
        tiny_ws, num_tokens=6, topk=128, extra_topk=512, device=dev
    ) == (None, None)

    # End-to-end _forward_decode check: verifies mid_out/mid_lse passed ONLY when
    # split_merge=True and splits > 1, and omitted when split_merge=False.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    fake_wo = _make_fake_wo_mod()
    monkeypatch.setattr(fs_mod, "get_b12x_wo_mxfp8", lambda: fake_wo)
    monkeypatch.setattr(
        fs_mod, "_is_b12x_mxfp8_rows", lambda obj: isinstance(obj, _FakeMXFP8Rows)
    )
    monkeypatch.setattr(
        fs_mod,
        "compute_global_topk_indices_and_lens",
        lambda local_idx, *a, **kw: (
            torch.zeros_like(local_idx),
            torch.full((local_idx.shape[0],), 512, dtype=torch.int32),
        ),
    )

    fused_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        fs_mod,
        "_get_cake_fused_fns",
        lambda: (
            lambda: True,
            lambda **kw: fused_calls.append(kw),
            _fake_plan_splits_sm120,
            lambda *a, **kw: (2, 64, 64 * 528),
        ),
    )

    layer = _make_sm120_attn_layer(heads=64, groups=8)
    ws_calls = 0

    def _get_ws(_device: torch.device) -> torch.Tensor:
        nonlocal ws_calls
        ws_calls += 1
        return ws

    layer._get_workspace = _get_ws  # type: ignore[method-assign]
    compressed_kv = layer._compressed_kv_cache()

    cases = ((6, True, True), (64, True, False), (64, False, False))
    for m, split_on, expect_mid in cases:
        fused_calls.clear()
        ws_calls = 0
        _install_fake_cake_mod(
            monkeypatch, split_merge=split_on, plan_fused_splits=_fake_plan_fused
        )
        out_rows = fs_mod._alloc_mxfp8_rows(m, dev)
        swa_meta = SimpleNamespace(
            num_decodes=m,
            num_decode_tokens=m,
            num_prefills=0,
            num_prefill_tokens=0,
            decode_swa_indices=torch.zeros((m, 1, 128), dtype=torch.int32),
            decode_swa_lens=torch.full((m,), 128, dtype=torch.int32),
            token_to_req_indices=torch.arange(m, dtype=torch.int32),
            is_valid_token=torch.ones(m, dtype=torch.bool),
        )
        mla_meta = SimpleNamespace(
            block_table=torch.zeros((m, 4), dtype=torch.int32),
            block_size=64,
            decode_global_topk={},
            prefill_global_topk={},
        )
        q = torch.zeros((m, 64, 512), dtype=torch.bfloat16)
        pos = torch.arange(m, dtype=torch.int64)
        layer._forward_decode(
            q=q,
            kv_cache=compressed_kv,
            swa_metadata=swa_meta,  # type: ignore[arg-type]
            attn_metadata=mla_meta,  # type: ignore[arg-type]
            swa_only=False,
            output=out_rows,
            positions=pos,
        )
        assert len(fused_calls) == 1
        call = fused_calls[0]
        assert call["fp8_values"].shape == (8, m, 4096)
        assert call["fp8_scale_mma"].shape == (8, (m + 127) // 128, 32, 32, 4, 4)
        if expect_mid:
            assert ws_calls == 1
            assert call["mid_out"].shape == (m, 64, 10, 512)
            assert call["mid_lse"].shape == (m, 64, 10)
        else:
            assert "mid_out" not in call and "mid_lse" not in call
            if not split_on:
                assert ws_calls == 0


def test_o_proj_3d_tensor_fallback_when_use_mma_out_true(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If `_run_grouped_dense_gemm` falls back to a 3D BF16 tensor even when
    `use_mma_out=True` (`M >= 33`), `dsv41_o_proj` must still flatten `[M, 8, N]`
    to `[M, 8 * N]` before calling `wo_b`."""
    fake_wo = _make_fake_wo_mod()
    monkeypatch.setattr(o_proj_mod, "get_b12x_wo_mxfp8", lambda: fake_wo)
    monkeypatch.setattr(o_proj_mod, "get_b12x_gemm", lambda: object())
    monkeypatch.setattr(fs_mod, "get_b12x_wo_mxfp8", lambda: fake_wo)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    layer = _make_sm120_attn_layer(heads=64, groups=8, o_lora_rank=256)
    wo_b_inputs: list[Any] = []
    layer._wo_b_proj = lambda x: (  # type: ignore[method-assign]
        wo_b_inputs.append(x) or torch.zeros((64, 7168), dtype=torch.bfloat16)
    )

    monkeypatch.setattr(
        o_proj_mod,
        "_run_grouped_dense_gemm",
        lambda x_q, packed, *, tokens, out_dtype, return_mxfp8_mma=False: torch.zeros(
            (tokens, packed.num_groups, packed.out_features), dtype=out_dtype
        ),
    )

    mxfp8_rows = fs_mod._alloc_mxfp8_rows(64, torch.device("cpu"))
    o_proj_mod.dsv41_o_proj(layer, mxfp8_rows, torch.arange(64, dtype=torch.int64))
    assert len(wo_b_inputs) == 1
    assert isinstance(wo_b_inputs[0], torch.Tensor)
    assert wo_b_inputs[0].shape == (64, 8 * 256)


def test_prepare_for_cudagraph_capture_warms_split_merge_low_m(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`prepare_for_cudagraph_capture` must warm the fused split-K + merge path
    outside CUDA Graph capture for low-M (`M=6`) when split-merge is active, and
    skip fused warmup when split-merge is disabled."""
    monkeypatch.delenv("VLLM_CAKE_FUSED_MXFP8", raising=False)
    monkeypatch.delenv("VLLM_CAKE_FUSED_MXFP8_DECODE", raising=False)
    monkeypatch.delenv("VLLM_CAKE_FUSED_MXFP8_MIN_TOKENS", raising=False)
    monkeypatch.delenv("VLLM_CAKE_FUSED_MXFP8_SPLIT_MERGE", raising=False)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(fs_mod, "in_cudagraph_capture_warmup", lambda: False)
    monkeypatch.setattr(fs_mod, "in_piecewise_cudagraph_capture_warmup", lambda: False)
    monkeypatch.setattr(fs_mod, "_get_device_facts", lambda _dev: (188, False))

    fake_wo = _make_fake_wo_mod()
    monkeypatch.setattr(fs_mod, "get_b12x_wo_mxfp8", lambda: fake_wo)
    monkeypatch.setattr(o_proj_mod, "get_b12x_wo_mxfp8", lambda: fake_wo)
    monkeypatch.setattr(o_proj_mod, "get_b12x_gemm", lambda: object())
    monkeypatch.setattr(
        fs_mod, "_is_b12x_mxfp8_rows", lambda obj: isinstance(obj, _FakeMXFP8Rows)
    )
    monkeypatch.setattr(
        fs_mod,
        "_get_cake_fused_fns",
        lambda: (
            lambda: True,
            lambda **kw: None,
            _fake_plan_splits_sm120,
            lambda *a, **kw: (2, 64, 64 * 528),
        ),
    )

    m = 6
    layer = _make_sm120_attn_layer(heads=64, groups=8)
    layer.attn_sink = torch.zeros(64, dtype=torch.float32)

    # Mark q as CUDA in static checks via a lightweight proxy only on `.is_cuda`.
    orig_static = (
        fs_mod.DeepseekV4FlashInferSM120Attention._can_use_cake_fused_mxfp8_static
    )

    def _cpu_static(self_arg: Any, num_tokens: int, hidden_states: Any) -> Any:
        return orig_static(self_arg, num_tokens, _FakeCudaTensor(hidden_states))

    monkeypatch.setattr(
        fs_mod.DeepseekV4FlashInferSM120Attention,
        "_can_use_cake_fused_mxfp8_static",
        _cpu_static,
    )

    swa_meta = SimpleNamespace(
        num_decodes=m,
        num_decode_tokens=m,
        num_prefills=0,
        num_prefill_tokens=0,
        decode_swa_indices=torch.zeros((m, 1, 128), dtype=torch.int32),
        decode_swa_lens=torch.full((m,), 128, dtype=torch.int32),
        token_to_req_indices=torch.arange(m, dtype=torch.int32),
        is_valid_token=torch.ones(m, dtype=torch.bool),
    )
    mla_meta = SimpleNamespace(
        block_table=torch.zeros((m, 4), dtype=torch.int32),
        block_size=64,
        decode_global_topk={},
        prefill_global_topk={},
    )
    attn_metadata = {
        layer.swa_cache_layer.prefix: swa_meta,
        layer.compressed_cache_prefix: mla_meta,
    }

    calls: list[bool] = []
    layer._forward_sparse_impl = lambda **kw: calls.append(  # type: ignore[method-assign]
        isinstance(kw["output"], _FakeMXFP8Rows)
    )

    # Split-merge OFF -> only BF16 warmup runs (M=6 < MIN_TOKENS=64).
    _install_fake_cake_mod(monkeypatch, split_merge=False, max_chunks=16)
    layer.prepare_for_cudagraph_capture(m, attn_metadata)
    assert calls == [False]

    # Split-merge ON -> BF16 warmup + fused MXFP8 split-K warmup both run.
    calls.clear()
    _install_fake_cake_mod(monkeypatch, split_merge=True, max_chunks=128)
    layer.prepare_for_cudagraph_capture(m, attn_metadata)
    assert calls == [False, True]


# ---------------------------------------------------------------------------
# 6. Opt-in H=8 (Pure-TP8, n_local_groups == 1) CAKE fused MXFP8 for M > 24
# ---------------------------------------------------------------------------


def test_h8_env_compile_factor_and_flashinfer_head_gating(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert "VLLM_CAKE_FUSED_MXFP8_H8" in envs.environment_variables
    assert "VLLM_CAKE_FUSED_MXFP8_H8" in COMPILE_FACTORS
    assert "VLLM_CAKE_FUSED_MXFP8_H8" not in NOT_COMPILE_FACTORS

    monkeypatch.delenv("VLLM_CAKE_FUSED_MXFP8_H8", raising=False)
    assert envs.VLLM_CAKE_FUSED_MXFP8_H8 is False
    _install_fake_cake_mod(monkeypatch, supported_heads=(8, 64))
    assert fs_mod._cake_fused_mxfp8_h8_enabled() is False

    monkeypatch.setenv("VLLM_CAKE_FUSED_MXFP8_H8", "1")
    assert envs.VLLM_CAKE_FUSED_MXFP8_H8 is True
    assert fs_mod._cake_fused_mxfp8_h8_enabled() is True

    # Older FlashInfer without export or without H=8 -> safely False.
    _install_fake_cake_mod(monkeypatch, supported_heads=None)
    assert fs_mod._cake_fused_mxfp8_h8_enabled() is False
    _install_fake_cake_mod(monkeypatch, supported_heads=(64,))
    assert fs_mod._cake_fused_mxfp8_h8_enabled() is False


def test_h8_eligibility_m_gt_24_decode_prefill_cg_and_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_CAKE_FUSED_MXFP8", "1")
    monkeypatch.setenv("VLLM_CAKE_FUSED_MXFP8_DECODE", "1")
    monkeypatch.delenv("VLLM_CAKE_FUSED_MXFP8_SPLIT_MERGE", raising=False)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    fake_wo = _make_fake_wo_mod()
    monkeypatch.setattr(fs_mod, "get_b12x_wo_mxfp8", lambda: fake_wo)
    monkeypatch.setattr(o_proj_mod, "get_b12x_wo_mxfp8", lambda: fake_wo)
    monkeypatch.setattr(o_proj_mod, "get_b12x_gemm", lambda: SimpleNamespace(mm=object))
    monkeypatch.setattr(
        "vllm.model_executor.kernels.linear.mxfp8.b12x_bmm.get_b12x_mxfp8_linear",
        lambda: SimpleNamespace(mm=object),
    )
    monkeypatch.setattr(fs_mod, "_get_device_facts", lambda _dev: (188, False))
    monkeypatch.setattr(
        fs_mod,
        "_get_cake_fused_fns",
        lambda: (
            lambda: True,
            lambda **kw: None,
            _fake_plan_splits_sm120,
            lambda *a, **kw: (2, 64, 64 * 528),
        ),
    )

    layer_h8 = _make_sm120_attn_layer(heads=8, groups=1, o_lora_rank=1024)
    layer_h8_lora = _make_sm120_attn_layer(
        heads=8, groups=1, o_lora_rank=1024, wo_a_requires_unquant=True
    )
    layer_h8_bias = _make_sm120_attn_layer(
        heads=8,
        groups=1,
        o_lora_rank=1024,
        wo_a_bias=torch.zeros(1024, dtype=torch.bfloat16),
    )
    layer_h8_pcp = _make_sm120_attn_layer(
        heads=8, groups=1, o_lora_rank=1024, use_pcp=True
    )

    def _dec_meta(m: int) -> dict[str, Any]:
        return {
            "swa": SimpleNamespace(
                num_prefills=0,
                num_prefill_tokens=0,
                num_decodes=m,
                num_decode_tokens=m,
                decode_swa_indices=torch.zeros((m, 1, 128), dtype=torch.int32),
                decode_swa_lens=torch.full((m,), 128, dtype=torch.int32),
                is_valid_token=torch.ones((m,), dtype=torch.bool),
            ),
            "mla": SimpleNamespace(),
        }

    _install_fake_cake_mod(
        monkeypatch, split_merge=True, max_chunks=128, supported_heads=(8, 64)
    )

    # Opt-in default OFF: H=8 stays rejected across all M.
    monkeypatch.delenv("VLLM_CAKE_FUSED_MXFP8_H8", raising=False)
    for m in (16, 24, 32, 64, 128):
        h = _FakeCudaTensor(torch.zeros((m, 5120), dtype=torch.bfloat16))
        assert not layer_h8._can_use_cake_fused_mxfp8_decode(
            m, h, attn_metadata=_dec_meta(m)
        )

    # Opt-in ON: M <= 24 strictly rejected (keeps _wo_a_decode_gemv), M > 24 unlocked.
    monkeypatch.setenv("VLLM_CAKE_FUSED_MXFP8_H8", "1")
    for m in (1, 4, 8, 16, 24):
        h = _FakeCudaTensor(torch.zeros((m, 5120), dtype=torch.bfloat16))
        assert not layer_h8._can_use_cake_fused_mxfp8_decode(
            m, h, attn_metadata=_dec_meta(m)
        ), f"H=8 M={m} <= 24 must stay on _wo_a_decode_gemv"
    for m in (25, 32, 48, 64, 96, 128, 256):
        h = _FakeCudaTensor(torch.zeros((m, 5120), dtype=torch.bfloat16))
        assert layer_h8._can_use_cake_fused_mxfp8_decode(
            m, h, attn_metadata=_dec_meta(m)
        ), f"H=8 M={m} > 24 must be eligible"

    # LoRA / bias / PCP remain blocked on H=8.
    h32 = _FakeCudaTensor(torch.zeros((32, 5120), dtype=torch.bfloat16))
    meta32 = _dec_meta(32)
    assert not layer_h8_lora._can_use_cake_fused_mxfp8_decode(
        32, h32, attn_metadata=meta32
    )
    assert not layer_h8_bias._can_use_cake_fused_mxfp8_decode(
        32, h32, attn_metadata=meta32
    )
    assert not layer_h8_pcp._can_use_cake_fused_mxfp8_decode(
        32, h32, attn_metadata=meta32
    )

    # Prefill eligibility for H=8: M=16 rejected (<=24), M=64 eligible.
    for m, expected in ((16, False), (64, True)):
        pf_meta = {
            "swa": SimpleNamespace(
                num_decodes=0,
                num_decode_tokens=0,
                num_prefills=1,
                num_prefill_tokens=m,
                prefill_swa_indices=torch.zeros((m, 128), dtype=torch.int32),
                prefill_swa_lens=torch.full((m,), 128, dtype=torch.int32),
                query_start_loc_cpu=np.array([0, m], dtype=np.int32),
                token_to_req_indices=torch.zeros(m, dtype=torch.int32),
                is_valid_token=torch.ones(m, dtype=torch.bool),
            ),
            "mla": SimpleNamespace(),
        }
        monkeypatch.setattr(
            fs_mod,
            "get_forward_context",
            lambda pf=pf_meta: SimpleNamespace(attn_metadata=pf),
        )
        h = _FakeCudaTensor(torch.zeros((m, 5120), dtype=torch.bfloat16))
        assert layer_h8._can_use_cake_fused_mxfp8_prefill(m, h) is expected


@pytest.mark.parametrize("num_tokens", [0, 32, 64, 384, 385, 512])
def test_h8_single_group_mxfp8_rows_scale_bijection_o_proj_and_scratch(
    num_tokens: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_wo = _make_fake_wo_mod()
    monkeypatch.setattr(fs_mod, "get_b12x_wo_mxfp8", lambda: fake_wo)
    monkeypatch.setattr(o_proj_mod, "get_b12x_wo_mxfp8", lambda: fake_wo)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setenv("VLLM_TP8_FUSED_WO_A_MXFP8", "1")
    monkeypatch.setenv("VLLM_MXFP8_CUBLAS_M16_ZEROPAD", "0")

    rows = fs_mod._alloc_mxfp8_rows(num_tokens, torch.device("cpu"), num_groups=1)
    assert isinstance(rows, _FakeMXFP8Rows)

    m_tiles = (num_tokens + 127) // 128
    assert rows.values.shape == (num_tokens, 4096, 1)
    assert rows.scale_mma.shape == (32, 4, m_tiles, 4, 32, 1)

    fp8_values_base = rows.values.permute(2, 0, 1)
    fp8_scale_base = rows.scale_mma.permute(5, 2, 4, 0, 1, 3).view(torch.uint8)
    assert fp8_values_base.is_contiguous()
    assert fp8_values_base.shape == (1, num_tokens, 4096)
    assert fp8_scale_base.is_contiguous()
    assert fp8_scale_base.shape == (1, m_tiles, 32, 32, 4, 4)

    # Verify byte bijection of H=8 direct uint16_t scale writes into scale_mma.
    if num_tokens > 0:
        flat_scale = fp8_scale_base.view(-1)
        for tok in (0, num_tokens - 1):
            tile_m = tok >> 7
            row4 = (tok >> 5) & 3
            row32 = tok & 31
            for h in range(8):
                for wt in range(8):
                    tile_k = h * 4 + (wt >> 1)
                    off16 = (
                        tile_m * 16384
                        + tile_k * 512
                        + row32 * 16
                        + row4 * 4
                        + (wt & 1) * 2
                    )
                    m0 = ((tok + h + wt * 2) % 120) + 1
                    m1 = ((tok + h + wt * 2 + 1) % 120) + 1
                    flat_scale[off16] = m0
                    flat_scale[off16 + 1] = m1
                    sl = rows.scale_mma.view(torch.uint8)[
                        row32, row4, tile_m, :, tile_k, 0
                    ]
                    k4_lo = (wt & 1) * 2
                    assert int(sl[k4_lo]) == m0
                    assert int(sl[k4_lo + 1]) == m1

    # Verify dsv41_o_proj dispatches single-group MXFP8Rows cleanly across M=0..512.
    layer = _make_sm120_attn_layer(heads=8, groups=1, o_lora_rank=1024)
    single_calls: list[dict[str, Any]] = []
    wo_b_inputs: list[Any] = []

    def _fake_single_gemm(
        x_q: Any, packed: Any, *, tokens: int, out_dtype: torch.dtype, **kw: Any
    ) -> torch.Tensor | QuantizedActivation:
        single_calls.append(
            {
                "x_q": x_q,
                "packed": packed,
                "tokens": tokens,
                "out_dtype": out_dtype,
                "return_mxfp8_mma": kw.get("return_mxfp8_mma", False),
            }
        )
        if kw.get("return_mxfp8_mma", False):
            return QuantizedActivation(
                data=torch.zeros(
                    (tokens, packed.out_features), dtype=torch.float8_e4m3fn
                ),
                scale=torch.zeros(
                    ((tokens + 127) // 128, packed.out_features // 128, 32, 4, 4),
                    dtype=torch.float8_e8m0fnu,
                ),
                orig_dtype=out_dtype,
                orig_shape=torch.Size((tokens, packed.out_features)),
                quant_key=kMxfp8Dynamic,
            )
        return torch.zeros((tokens, packed.out_features), dtype=out_dtype)

    layer._wo_b_proj = lambda z: (  # type: ignore[method-assign]
        wo_b_inputs.append(z) or torch.zeros((num_tokens, 5120), dtype=torch.bfloat16)
    )
    monkeypatch.setattr(o_proj_mod, "_run_single_group_dense_gemm", _fake_single_gemm)

    positions = torch.arange(num_tokens, dtype=torch.int64)
    out = o_proj_mod.dsv41_o_proj(layer, rows, positions)
    assert out.shape == (num_tokens, 5120)
    if num_tokens == 0:
        assert single_calls == []
        assert isinstance(wo_b_inputs[0], torch.Tensor)
        assert wo_b_inputs[0].shape == (0, 1024)
    elif num_tokens <= 384:
        assert len(single_calls) == 1
        assert single_calls[0]["return_mxfp8_mma"] is False
        assert isinstance(wo_b_inputs[0], torch.Tensor)
        assert wo_b_inputs[0].shape == (num_tokens, 1024)
    else:
        assert len(single_calls) == 1
        assert single_calls[0]["return_mxfp8_mma"] is True
        assert isinstance(wo_b_inputs[0], QuantizedActivation)
        assert wo_b_inputs[0].quant_key == kMxfp8Dynamic

    # Verify H=8 static workspace carving shapes (M, 8, splits, 512) & (M, 8, splits).
    if num_tokens == 32:
        monkeypatch.delenv("VLLM_CAKE_FUSED_MXFP8_SPLIT_MERGE", raising=False)
        monkeypatch.setattr(fs_mod, "_get_device_facts", lambda _dev: (188, False))
        seen_heads: list[int] = []

        def _fake_plan_h8(
            *,
            num_tokens: int,
            topk: int,
            extra_topk: int,
            num_sms: int,
            num_heads: int = 64,
            **kw: Any,
        ) -> tuple[int, int]:
            del topk, extra_topk, num_sms, kw
            seen_heads.append(num_heads)
            return (5, 2) if num_heads == 8 and num_tokens == 32 else (1, 10)

        _install_fake_cake_mod(
            monkeypatch,
            split_merge=True,
            plan_fused_splits=_fake_plan_h8,
            supported_heads=(8, 64),
        )
        ws = torch.zeros(16 * 1024 * 1024, dtype=torch.uint8)
        mid_out, mid_lse = fs_mod._carve_cake_fused_split_scratch(
            ws,
            num_tokens=32,
            topk=128,
            extra_topk=512,
            device=torch.device("cpu"),
            num_heads=8,
        )
        assert seen_heads == [8]
        assert mid_out is not None and mid_lse is not None
        assert mid_out.shape == (32, 8, 5, 512)
        assert mid_lse.shape == (32, 8, 5)
        assert mid_out.data_ptr() % 16 == 0 and mid_lse.data_ptr() % 16 == 0
