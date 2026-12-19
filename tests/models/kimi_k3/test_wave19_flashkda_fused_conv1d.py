# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only unit tests for Wave 19 #1 FlashKDA K1 inline width-4 causal conv1d.

Covers:
1. `VLLM_KIMI_K3_FLASHKDA_FUSED_CONV1D` env var default/parsing & compile-factor
   registration (`vllm/envs.py`, `vllm/envs_compile_factors.py`).
2. `csrc/flashkda_registration.cpp` guarded `fwd_fused_conv1d` schema/impl.
3. `_resolve_flashkda_fused_conv1d_op()` priority (`_flashkda_C` -> `flash_kda`
   -> `None`), `_flashkda_fused_conv1d_supported()` precondition validation, and
   `_flashkda_prefill_fused_conv1d()` argument forwarding.
4. `KimiK3KDA._forward_core` fused dispatch (zero-copy strided Q/K/V views,
   single-plane `v_conv_buf`, cold `has_initial_state=None`, warm
   `has_initial_state`, checkpoint export, graceful fallback when disabled or
   unsupported, and safe `conv_out_buf` shape guard when falling back with a
   1-plane workspace).
"""

from __future__ import annotations

import ast
import os
import sys
import types
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

_VLLM_ROOT = Path(__file__).resolve().parents[3]
_KDA_PY = _VLLM_ROOT / "vllm/models/kimi_k3/nvidia/kda.py"
_ENVS_PY = _VLLM_ROOT / "vllm/envs.py"
_COMPILE_FACTORS_PY = _VLLM_ROOT / "vllm/envs_compile_factors.py"
_REG_CPP = _VLLM_ROOT / "csrc/flashkda_registration.cpp"


def _extract_function(path: Path, fn_name: str, ns: dict[str, Any]):
    src = path.read_text()
    tree = ast.parse(src, filename=str(path))
    fn_node = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == fn_name
    )
    mod = ast.Module(body=[fn_node], type_ignores=[])
    ast.fix_missing_locations(mod)
    exec(compile(mod, str(path), "exec"), ns)
    return ns[fn_name]


def _extract_method(path: Path, class_name: str, method_name: str, ns: dict[str, Any]):
    src = path.read_text()
    tree = ast.parse(src, filename=str(path))
    fn_node = next(
        n
        for cls in tree.body
        if isinstance(cls, ast.ClassDef) and cls.name == class_name
        for n in cls.body
        if isinstance(n, ast.FunctionDef) and n.name == method_name
    )
    mod = ast.Module(body=[fn_node], type_ignores=[])
    ast.fix_missing_locations(mod)
    exec(compile(mod, str(path), "exec"), ns)
    return ns[method_name]


class _FakeCudaTensor(torch.Tensor):
    """CPU-backed tensor reporting `is_cuda == True` for precondition tests."""

    @property
    def is_cuda(self) -> bool:
        return True


def _as_fake_cuda(t: torch.Tensor) -> torch.Tensor:
    return t.as_subclass(_FakeCudaTensor)


def test_env_flag_and_compile_factor_registration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    envs_src = _ENVS_PY.read_text()
    cf_src = _COMPILE_FACTORS_PY.read_text()
    assert "VLLM_KIMI_K3_FLASHKDA_FUSED_CONV1D: bool = False" in envs_src
    assert '"VLLM_KIMI_K3_FLASHKDA_FUSED_CONV1D"' in envs_src
    assert '"VLLM_KIMI_K3_FLASHKDA_FUSED_CONV1D"' in cf_src
    assert "VLLM_KIMI_K3_FLASHKDA_FUSED_CONV1D_MIN_TOKENS: int = 8192" in envs_src
    assert '"VLLM_KIMI_K3_FLASHKDA_FUSED_CONV1D_MIN_TOKENS"' in envs_src
    assert '"VLLM_KIMI_K3_FLASHKDA_FUSED_CONV1D_MIN_TOKENS"' in cf_src

    # Verify parsing lambda semantics directly from envs.py AST.
    tree = ast.parse(envs_src, filename=str(_ENVS_PY))
    env_dict_node = next(
        node.value
        for node in tree.body
        if (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "environment_variables"
        )
        or (
            isinstance(node, ast.Assign)
            and any(
                isinstance(t, ast.Name) and t.id == "environment_variables"
                for t in node.targets
            )
        )
    )
    assert isinstance(env_dict_node, ast.Dict)
    getter_node = next(
        v
        for k, v in zip(env_dict_node.keys, env_dict_node.values)
        if isinstance(k, ast.Constant)
        and k.value == "VLLM_KIMI_K3_FLASHKDA_FUSED_CONV1D"
    )
    getter = eval(
        compile(ast.Expression(getter_node), str(_ENVS_PY), "eval"), {"os": os}
    )

    monkeypatch.delenv("VLLM_KIMI_K3_FLASHKDA_FUSED_CONV1D", raising=False)
    assert getter() is False
    for truthy in ("1", "true", "TRUE", "yes", "on"):
        monkeypatch.setenv("VLLM_KIMI_K3_FLASHKDA_FUSED_CONV1D", truthy)
        assert getter() is True
    for falsy in ("0", "false", "no", "off", ""):
        monkeypatch.setenv("VLLM_KIMI_K3_FLASHKDA_FUSED_CONV1D", falsy)
        assert getter() is False

    min_tok_node = next(
        v
        for k, v in zip(env_dict_node.keys, env_dict_node.values)
        if isinstance(k, ast.Constant)
        and k.value == "VLLM_KIMI_K3_FLASHKDA_FUSED_CONV1D_MIN_TOKENS"
    )
    min_tok_getter = eval(
        compile(ast.Expression(min_tok_node), str(_ENVS_PY), "eval"), {"os": os}
    )
    monkeypatch.delenv("VLLM_KIMI_K3_FLASHKDA_FUSED_CONV1D_MIN_TOKENS", raising=False)
    assert min_tok_getter() == 8192
    monkeypatch.setenv("VLLM_KIMI_K3_FLASHKDA_FUSED_CONV1D_MIN_TOKENS", "4096")
    assert min_tok_getter() == 4096
    monkeypatch.setenv("VLLM_KIMI_K3_FLASHKDA_FUSED_CONV1D_MIN_TOKENS", "0")
    assert min_tok_getter() == 0


def test_flashkda_cpp_registration_guarded_and_backward_compatible() -> None:
    reg = _REG_CPP.read_text()
    assert "#ifdef FLASHKDA_HAS_FUSED_CONV1D" in reg
    assert "fwd_fused_conv1d(" in reg
    assert 'm.impl("fwd", TORCH_BOX(&fwd));' in reg
    assert 'm.impl("fwd_fused_conv1d", TORCH_BOX(&fwd_fused_conv1d));' in reg
    for alias in (
        "Tensor(a!) out",
        "Tensor(f!) v_conv_out",
        "Tensor(c!) workspace",
        "Tensor(e!) conv_state",
    ):
        assert alias in reg


def test_resolve_fused_conv1d_op_priority_and_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    unset = object()
    ns: dict[str, Any] = {
        "torch": None,
        "Callable": Callable,
        "Any": Any,
        "_FLASHKDA_FUSED_CONV1D_OP_UNSET": unset,
        "_FLASHKDA_FUSED_CONV1D_OP_CACHE": unset,
    }

    # Case 1: vllm._flashkda_C exposes fwd_fused_conv1d -> preferred & cached.
    def op_vllm(*args, **kwargs):
        return None

    def op_standalone(*args, **kwargs):
        return None
    fake_torch = SimpleNamespace(
        ops=SimpleNamespace(
            _flashkda_C=SimpleNamespace(fwd_fused_conv1d=op_vllm),
            flash_kda=SimpleNamespace(fwd_fused_conv1d=op_standalone),
        )
    )
    ns["torch"] = fake_torch
    resolve_fn = _extract_function(_KDA_PY, "_resolve_flashkda_fused_conv1d_op", ns)
    monkeypatch.setitem(
        sys.modules, "vllm._flashkda_C", types.ModuleType("vllm._flashkda_C")
    )
    monkeypatch.setitem(sys.modules, "flash_kda", types.ModuleType("flash_kda"))
    assert resolve_fn() is op_vllm
    # Cached result returned without re-probing torch.ops.
    fake_torch.ops._flashkda_C = SimpleNamespace()
    assert resolve_fn() is op_vllm

    # Case 2: fresh cache + _flashkda_C lacks op -> falls back to standalone flash_kda.
    ns["_FLASHKDA_FUSED_CONV1D_OP_CACHE"] = unset
    assert resolve_fn() is op_standalone

    # Case 3: fresh cache + neither exposes op -> returns None and caches None.
    ns["_FLASHKDA_FUSED_CONV1D_OP_CACHE"] = unset
    fake_torch.ops.flash_kda = SimpleNamespace()
    assert resolve_fn() is None
    assert ns["_FLASHKDA_FUSED_CONV1D_OP_CACHE"] is None


def test_fused_conv1d_supported_preconditions() -> None:
    ns: dict[str, Any] = {
        "torch": torch,
        "envs": SimpleNamespace(VLLM_KIMI_K3_FLASHKDA_FUSED_CONV1D_MIN_TOKENS=8192),
    }
    supported_fn = _extract_function(_KDA_PY, "_flashkda_fused_conv1d_supported", ns)

    H, D = 12, 128
    lp = H * D
    dim = 3 * lp
    packed = torch.empty((16, 6288), dtype=torch.bfloat16)
    mixed = _as_fake_cuda(packed[:, :dim])  # row-strided 6288, inner stride 1
    w = _as_fake_cuda(torch.empty((dim, 4), dtype=torch.float32))
    cs_dim_first = _as_fake_cuda(torch.empty((8, dim, 3), dtype=torch.bfloat16))
    cs_tok_first = _as_fake_cuda(
        torch.empty((8, 3, dim), dtype=torch.bfloat16).transpose(-1, -2)
    )
    cs_fp32 = _as_fake_cuda(torch.empty((8, dim, 4), dtype=torch.float32))
    bias = _as_fake_cuda(torch.empty((dim,), dtype=torch.float32))

    # Default real-silicon min_tokens=8192 gate: T=16 / 4096 / 8191 rejected,
    # T=8192 / 16384 accepted, and env override works cleanly.
    assert supported_fn(mixed, w, None, cs_dim_first, lp, D) is False
    lp_sm = D  # H=1 -> compact 6 MiB CPU buffer for 8192-row threshold checks
    dim_sm = 3 * lp_sm
    w_sm = _as_fake_cuda(torch.empty((dim_sm, 4), dtype=torch.float32))
    cs_sm = _as_fake_cuda(torch.empty((2, dim_sm, 3), dtype=torch.bfloat16))
    assert (
        supported_fn(
            _as_fake_cuda(torch.empty((4096, dim_sm), dtype=torch.bfloat16)),
            w_sm,
            None,
            cs_sm,
            lp_sm,
            D,
        )
        is False
    )
    assert (
        supported_fn(
            _as_fake_cuda(torch.empty((8191, dim_sm), dtype=torch.bfloat16)),
            w_sm,
            None,
            cs_sm,
            lp_sm,
            D,
        )
        is False
    )
    assert (
        supported_fn(
            _as_fake_cuda(torch.empty((8192, dim_sm), dtype=torch.bfloat16)),
            w_sm,
            None,
            cs_sm,
            lp_sm,
            D,
        )
        is True
    )
    assert (
        supported_fn(
            _as_fake_cuda(torch.empty((0, dim_sm), dtype=torch.bfloat16)),
            w_sm,
            None,
            cs_sm,
            lp_sm,
            D,
            min_tokens=0,
        )
        is False
    )

    # Override env min_tokens=1 for shape/dtype/stride precondition checks.
    ns["envs"] = SimpleNamespace(VLLM_KIMI_K3_FLASHKDA_FUSED_CONV1D_MIN_TOKENS=1)

    # Valid dim-first BF16, token-first BF16, FP32 width>=3, and optional FP32 bias.
    assert supported_fn(mixed, w, None, cs_dim_first, lp, D) is True
    assert supported_fn(mixed, w, None, cs_tok_first, lp, D) is True
    assert supported_fn(mixed, w, bias, cs_fp32, lp, D) is True

    # Reject invalid head_dim, dtype, width, bias dtype, or non-CUDA tensor.
    assert supported_fn(mixed, w, None, cs_dim_first, lp, 64) is False
    assert supported_fn(packed[:, :dim], w, None, cs_dim_first, lp, D) is False
    assert (
        supported_fn(
            _as_fake_cuda(torch.empty((16, dim), dtype=torch.float16)),
            w,
            None,
            cs_dim_first,
            lp,
            D,
        )
        is False
    )
    assert (
        supported_fn(
            mixed,
            _as_fake_cuda(torch.empty((dim, 4), dtype=torch.bfloat16)),
            None,
            cs_dim_first,
            lp,
            D,
        )
        is False
    )
    assert (
        supported_fn(
            mixed,
            _as_fake_cuda(torch.empty((dim, 3), dtype=torch.float32)),
            None,
            cs_dim_first,
            lp,
            D,
        )
        is False
    )
    assert (
        supported_fn(
            mixed,
            w,
            _as_fake_cuda(torch.empty((dim,), dtype=torch.bfloat16)),
            cs_dim_first,
            lp,
            D,
        )
        is False
    )
    # Valid T=1 regardless of row stride, and reject overlapping/broadcast row
    # strides (stride(0) < 3 * lp when T > 1) or broadcast conv_state slot stride.
    assert (
        supported_fn(
            _as_fake_cuda(torch.empty((1, dim), dtype=torch.bfloat16)),
            w,
            None,
            cs_dim_first,
            lp,
            D,
        )
        is True
    )
    assert (
        supported_fn(
            _as_fake_cuda(
                torch.empty((1, dim), dtype=torch.bfloat16).expand(16, dim)
            ),
            w,
            None,
            cs_dim_first,
            lp,
            D,
        )
        is False
    )
    assert (
        supported_fn(
            mixed,
            w,
            None,
            _as_fake_cuda(
                torch.empty((1, dim, 3), dtype=torch.bfloat16).expand(8, dim, 3)
            ),
            lp,
            D,
        )
        is False
    )
    assert (
        supported_fn(
            mixed,
            w,
            None,
            _as_fake_cuda(torch.empty((8, dim, 2), dtype=torch.bfloat16)),
            lp,
            D,
        )
        is False
    )


def test_forward_core_fused_conv1d_dispatch_and_fallbacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise real `KimiK3DeltaAttention._forward` with mocked ops on CPU."""
    H, D = 2, 128
    lp = H * D
    dim = 3 * lp
    T = 16
    N = 2

    kda_ops_stub = types.ModuleType("vllm.models.kimi_k3.nvidia.ops.third_party.kda")
    kda_ops_stub.chunk_kda_with_fused_gate = None  # type: ignore[attr-defined]
    kda_ops_stub.fused_recurrent_kda = None  # type: ignore[attr-defined]
    kda_ops_stub.fused_recurrent_kda_packed_decode = None  # type: ignore[attr-defined]
    for pkg_name in (
        "vllm",
        "vllm.models",
        "vllm.models.kimi_k3",
        "vllm.models.kimi_k3.nvidia",
        "vllm.models.kimi_k3.nvidia.ops",
        "vllm.models.kimi_k3.nvidia.ops.third_party",
    ):
        monkeypatch.setitem(sys.modules, pkg_name, types.ModuleType(pkg_name))
    monkeypatch.setitem(
        sys.modules, "vllm.models.kimi_k3.nvidia.ops.third_party.kda", kda_ops_stub
    )

    class _DummyMeta:
        def __init__(self, *, any_has_initial_state: bool, checkpoint: Any = None):
            self.has_initial_state = torch.tensor(
                [any_has_initial_state, False], dtype=torch.bool
            )
            self.any_has_initial_state = any_has_initial_state
            self.non_spec_query_start_loc = torch.tensor([0, 7, T], dtype=torch.int32)
            self.non_spec_state_indices_tensor = torch.tensor([1, 2], dtype=torch.int32)
            self.spec_token_indx = None
            self.non_spec_token_indx = None
            self.spec_token_start = None
            self.non_spec_token_start = None
            self.spec_state_indices_tensor = None
            self.spec_query_start_loc = None
            self.num_accepted_tokens = None
            self.num_actual_tokens = T
            self.checkpoint = checkpoint
            self.num_spec_decodes = 0
            self.num_prefills = N
            self.num_decodes = 0
            self.num_prefill_tokens = T
            self.num_decode_tokens = 0
            self.num_spec_decode_tokens = 0

    def _run_case(
        *,
        env_enabled: bool,
        op_available: bool,
        any_has_initial_state: bool,
        ws_conv_shape: tuple[int, ...],
        with_checkpoint: bool = False,
        min_tokens: int = 1,
        use_real_supported: bool = False,
    ) -> dict[str, Any]:
        calls: dict[str, Any] = {
            "fused": [],
            "unfused": [],
            "packed_conv": [],
            "gather": 0,
            "scatter": 0,
            "ckpt_export": 0,
            "warnings": [],
        }

        def fake_fused_op(*args, **kwargs):
            calls["fused"].append((args, kwargs))

        def fake_unfused(**kwargs):
            calls["unfused"].append(kwargs)
            return kwargs["out"], kwargs["final_state"]

        def fake_packed_conv(*args, **kwargs):
            calls["packed_conv"].append((args, kwargs))
            return torch.zeros((3, T, lp), dtype=torch.bfloat16)

        def fake_gather(rec_state, indices, has_init):
            calls["gather"] += 1
            return torch.zeros((N, H, D, D), dtype=torch.float32)

        def fake_scatter(*args, **kwargs):
            calls["scatter"] += 1

        ws_bufs = (
            torch.empty((1, T, H, D), dtype=torch.bfloat16),
            torch.empty((N, H, D, D), dtype=torch.float32),
            torch.empty((N, H, D, D), dtype=torch.float32),
            torch.empty((4096,), dtype=torch.uint8),
            torch.empty(ws_conv_shape, dtype=torch.bfloat16),
        )

        class _FakeWsMgr:
            def get_simultaneous(self, *specs):
                return ws_bufs

        ckpt = (
            SimpleNamespace(checkpoint_offsets=torch.tensor([0, 16], dtype=torch.int32))
            if with_checkpoint
            else None
        )
        meta = _DummyMeta(
            any_has_initial_state=any_has_initial_state, checkpoint=ckpt
        )

        ns: dict[str, Any] = {
            "torch": torch,
            "Callable": Callable,
            "Any": Any,
            "NULL_BLOCK_ID": 0,
            "KimiK3KDAMetadata": _DummyMeta,
            "eager_break_during_capture": lambda fn: fn,
            "get_forward_context": lambda: SimpleNamespace(
                attn_metadata={"layer0": meta}
            ),
            "envs": SimpleNamespace(
                VLLM_KIMI_K3_FLASHKDA_FUSED_CONV1D=env_enabled,
                VLLM_KIMI_K3_FLASHKDA_FUSED_CONV1D_MIN_TOKENS=min_tokens,
            ),
            "logger": SimpleNamespace(
                warning_once=lambda msg, *a: calls["warnings"].append(msg)
            ),
            "is_conv_state_dim_first": lambda: True,
            "is_workspace_manager_initialized": lambda: True,
            "current_workspace_manager": lambda: _FakeWsMgr(),
            "_resolve_flashkda_fused_conv1d_op": lambda: (
                fake_fused_op if op_available else None
            ),
            "_flashkda_fused_conv1d_supported": lambda *a: True,
            "packed_causal_conv1d_supported": lambda *a: True,
            "packed_causal_conv1d_fn": fake_packed_conv,
            "gather_initial_states": fake_gather,
            "scatter_states": fake_scatter,
            "_flashkda_prefill": fake_unfused,
            "causal_conv1d_fn": None,
            "causal_conv1d_update": None,
            "rearrange": None,
            "ops": None,
            "flashinfer_fused_kda_decode": None,
            "flashinfer_packed_fused_kda_decode": None,
            "_flashinfer_kda_prefill": None,
            "get_triton_kda_checkpoint_buffer": None,
        }
        if use_real_supported:
            ns["_flashkda_fused_conv1d_supported"] = _extract_function(
                _KDA_PY, "_flashkda_fused_conv1d_supported", ns
            )
        ns["_flashkda_prefill_fused_conv1d"] = _extract_function(
            _KDA_PY, "_flashkda_prefill_fused_conv1d", ns
        )
        forward_core = _extract_method(
            _KDA_PY, "KimiK3DeltaAttention", "_forward", ns
        )

        conv_state = _as_fake_cuda(torch.zeros((4, dim, 3), dtype=torch.bfloat16))
        rec_state = _as_fake_cuda(torch.zeros((4, H, D, D), dtype=torch.float32))
        layer = SimpleNamespace(
            prefix="layer0",
            kda_spec_decode_backend="triton",
            kda_decode_backend="triton",
            kda_prefill_backend="flashkda",
            decode_conv1d_weight=None,
            decode_norm_weight=None,
            use_recoverssm=False,
            local_projection_size=lp,
            local_num_heads=H,
            head_dim=D,
            gate_lower_bound=-5.0,
            A_log=torch.zeros((H,), dtype=torch.float32),
            dt_bias=torch.zeros((H, D), dtype=torch.float32),
            conv1d=SimpleNamespace(
                weight=_as_fake_cuda(torch.zeros((dim, 1, 4), dtype=torch.float32)),
                bias=None,
            ),
            kv_cache=(conv_state, rec_state),
            _flashkda_buffer_specs=(
                ((1, T, H, D), torch.bfloat16),
                ((N, H, D, D), torch.float32),
                ((N, H, D, D), torch.float32),
                ((4096,), torch.uint8),
                (ws_conv_shape, torch.bfloat16),
            ),
            _checkpoint_exporter=SimpleNamespace(
                export=lambda *a, **kw: calls.__setitem__(
                    "ckpt_export", calls["ckpt_export"] + 1
                )
            ),
            o_norm=lambda out, _g2: out,
        )

        # Row-strided mixed_qkv mimicking K3.1 projected_qkvgfab [T, 6288]
        packed = torch.randn((T, dim + 128), dtype=torch.bfloat16)
        mixed_qkv = _as_fake_cuda(packed[:, :dim])
        g1 = torch.randn((1, T, H, D), dtype=torch.bfloat16)
        g2 = torch.randn((T, lp), dtype=torch.bfloat16)
        beta = packed[:, dim : dim + H].unsqueeze(0)
        core_attn_out = torch.empty((1, T, H, D), dtype=torch.bfloat16)

        forward_core(layer, mixed_qkv, g1, g2, beta, core_attn_out)
        calls["packed_ptr"] = packed.data_ptr()
        calls["ws_conv_ptr"] = ws_bufs[4].data_ptr()
        return calls

    # 1. Enabled + cold prefill: fused op called with zero-copy strided Q/K/V,
    #    1-plane v_conv_out from workspace[4], has_initial_state/initial_state None.
    res = _run_case(
        env_enabled=True,
        op_available=True,
        any_has_initial_state=False,
        ws_conv_shape=(1, T, H, D),
    )
    assert len(res["fused"]) == 1
    assert len(res["packed_conv"]) == 0
    assert len(res["unfused"]) == 0
    assert res["gather"] == 0
    assert res["scatter"] == 1
    f_args, f_kw = res["fused"][0]
    q_in, k_in, v_in = f_args[0], f_args[1], f_args[2]
    v_conv_out = f_args[7]
    assert q_in.data_ptr() == res["packed_ptr"]  # zero-copy view!
    assert q_in.stride(1) == dim + 128
    assert k_in.stride(1) == dim + 128
    assert v_in.stride(1) == dim + 128
    assert v_conv_out.data_ptr() == res["ws_conv_ptr"]
    assert tuple(v_conv_out.shape) == (1, T, H, D)
    assert f_kw["has_initial_state"] is None
    assert f_kw["initial_state"] is None
    assert f_kw["null_block_id"] == 0

    # 2. Enabled + warm prefill + checkpoint: gathers initial_state, forwards
    #    has_initial_state + checkpoint_state/offsets, exports checkpoint!
    res_warm = _run_case(
        env_enabled=True,
        op_available=True,
        any_has_initial_state=True,
        ws_conv_shape=(1, T, H, D),
        with_checkpoint=True,
    )
    assert len(res_warm["fused"]) == 1
    assert res_warm["gather"] == 1
    assert res_warm["ckpt_export"] == 1
    _, fw_kw = res_warm["fused"][0]
    assert fw_kw["has_initial_state"] is not None
    assert fw_kw["initial_state"] is not None
    assert fw_kw["checkpoint_state"] is not None
    assert fw_kw["checkpoint_offsets"] is not None

    # 3. Disabled (default): runs packed_causal_conv1d_fn + stock _flashkda_prefill.
    res_off = _run_case(
        env_enabled=False,
        op_available=True,
        any_has_initial_state=False,
        ws_conv_shape=(3, T, lp),
    )
    assert len(res_off["fused"]) == 0
    assert len(res_off["packed_conv"]) == 1
    assert len(res_off["unfused"]) == 1
    assert res_off["packed_conv"][0][1]["out"] is not None

    # 4. Enabled but op missing in .so + 1-plane workspace: warns once, falls back
    #    cleanly to packed_causal_conv1d_fn with out=None (no shape crash!).
    res_missing = _run_case(
        env_enabled=True,
        op_available=False,
        any_has_initial_state=False,
        ws_conv_shape=(1, T, H, D),
    )
    assert len(res_missing["warnings"]) == 1
    assert len(res_missing["fused"]) == 0
    assert len(res_missing["packed_conv"]) == 1
    assert res_missing["packed_conv"][0][1]["out"] is None
    assert len(res_missing["unfused"]) == 1

    # 5. Enabled with real precondition check + T < min_tokens (default 8192)
    #    + 1-plane workspace: falls back cleanly to unfused with out=None and
    #    zero warnings (retaining the 1-plane workspace memory savings!).
    res_below_min = _run_case(
        env_enabled=True,
        op_available=True,
        any_has_initial_state=False,
        ws_conv_shape=(1, T, H, D),
        min_tokens=8192,
        use_real_supported=True,
    )
    assert len(res_below_min["warnings"]) == 0
    assert len(res_below_min["fused"]) == 0
    assert len(res_below_min["packed_conv"]) == 1
    assert res_below_min["packed_conv"][0][1]["out"] is None
    assert len(res_below_min["unfused"]) == 1

    # 6. Enabled with real precondition check + T >= min_tokens: dispatches fused!
    res_at_min = _run_case(
        env_enabled=True,
        op_available=True,
        any_has_initial_state=False,
        ws_conv_shape=(1, T, H, D),
        min_tokens=T,
        use_real_supported=True,
    )
    assert len(res_at_min["warnings"]) == 0
    assert len(res_at_min["fused"]) == 1
    assert len(res_at_min["packed_conv"]) == 0
    assert len(res_at_min["unfused"]) == 0
