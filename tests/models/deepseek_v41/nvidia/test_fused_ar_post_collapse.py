# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for vLLM #62: FlashInfer FI!26 fused Lamport 4+4 AllReduce[_MoE]
+ mHC PostCollapse + RMSNorm integration in DeepSeek-V4.1."""

from __future__ import annotations

import sys
from types import ModuleType
from typing import Any

import pytest
import torch

import vllm.envs as envs
from vllm.model_executor.layers.fused_moe.moe_output import (
    MoEOutput,
    UnfinalizedMoEOutput,
)
from vllm.models.deepseek_v41.nvidia.ops import mhc


class _FakeCudaTensor(torch.Tensor):
    """CPU-backed tensor subclass reporting `is_cuda=True` for unit tests."""

    @staticmethod
    def __new__(cls, data: torch.Tensor):
        return torch.Tensor._make_subclass(cls, data, require_grad=False)

    @property
    def is_cuda(self) -> bool:
        return True


def _cuda_t(shape: tuple[int, ...], dtype: torch.dtype) -> _FakeCudaTensor:
    return _FakeCudaTensor(torch.zeros(shape, dtype=dtype))


class _FakeTpGroup:
    def __init__(self, *, max_bytes: int = 81920) -> None:
        self.max_bytes = max_bytes
        self.plain_calls: list[dict[str, Any]] = []
        self.moe_calls: list[dict[str, Any]] = []
        self.ar_calls: list[tuple[int, int]] = []

    def supports_all_reduce_post_collapse(
        self, tensor: torch.Tensor, *, max_bytes: int | None = None
    ) -> bool:
        cap = self.max_bytes if max_bytes is None else max_bytes
        rows, hidden = tensor.shape
        return (
            tensor.dtype == torch.bfloat16
            and rows > 0
            and hidden % 256 == 0
            and rows * hidden * 2 <= cap
        )

    def supports_all_reduce_moe_post_collapse(
        self,
        shared: torch.Tensor,
        route_weights: torch.Tensor | None = None,
        *,
        max_bytes: int | None = None,
    ) -> bool:
        if not self.supports_all_reduce_post_collapse(shared, max_bytes=max_bytes):
            return False
        return route_weights is None or route_weights.shape[1] in (3, 6)

    def all_reduce_post_collapse(
        self,
        inp,
        residual,
        post_mix,
        comb_mix,
        pre_mix,
        norm_weight,
        norm_eps,
        *,
        write_aux: bool = False,
        inplace_residual: bool = False,
        enable_pdl: bool | None = None,
    ):
        self.plain_calls.append(
            {
                "shape": tuple(inp.shape),
                "pre_mix_is_none": pre_mix is None,
                "pre_mix_shape": None if pre_mix is None else tuple(pre_mix.shape),
                "write_aux": write_aux,
                "inplace_residual": inplace_residual,
                "norm_eps": norm_eps,
            }
        )
        rows, hidden = inp.shape
        res_out = (
            residual if inplace_residual else _cuda_t((rows, 4, hidden), torch.bfloat16)
        )
        layer_in = _cuda_t((rows, hidden), torch.bfloat16)
        aux = _cuda_t((rows if write_aux else 0, hidden), torch.bfloat16)
        return res_out, layer_in, aux

    def all_reduce_moe_post_collapse(
        self,
        routes,
        route_weights,
        route_ids,
        shared,
        residual,
        post_mix,
        comb_mix,
        pre_mix,
        norm_weight,
        norm_eps,
        *,
        write_aux: bool = False,
        inplace_residual: bool = False,
        enable_pdl: bool | None = None,
    ):
        self.moe_calls.append(
            {
                "shape": tuple(shared.shape),
                "top_k": int(route_weights.shape[1]),
                "pre_mix_is_none": pre_mix is None,
                "pre_mix_shape": None if pre_mix is None else tuple(pre_mix.shape),
                "write_aux": write_aux,
                "inplace_residual": inplace_residual,
                "norm_eps": norm_eps,
            }
        )
        rows, hidden = shared.shape
        res_out = (
            residual if inplace_residual else _cuda_t((rows, 4, hidden), torch.bfloat16)
        )
        layer_in = _cuda_t((rows, hidden), torch.bfloat16)
        aux = _cuda_t((rows if write_aux else 0, hidden), torch.bfloat16)
        return res_out, layer_in, aux

    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        self.ar_calls.append(tuple(x.shape))
        return x


def _make_moe_output(rows: int, hidden: int, top_k: int) -> MoEOutput:
    routed = UnfinalizedMoEOutput(
        gemm2_permuted=_cuda_t((rows * top_k, hidden), torch.bfloat16),
        expert_weights=_cuda_t((rows, top_k), torch.float32),
        expanded_idx_to_permuted_idx=None,
        route_ids=_cuda_t((rows, top_k), torch.int32),
        route_major=True,
    )
    shared = _cuda_t((rows, hidden), torch.bfloat16)
    return MoEOutput(routed=routed, shared_output=shared)


def test_env_flag_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    """`VLLM_DSV41_FUSED_AR_POST_COLLAPSE` defaults False and parses booleans."""
    monkeypatch.delenv("VLLM_DSV41_FUSED_AR_POST_COLLAPSE", raising=False)
    assert envs.VLLM_DSV41_FUSED_AR_POST_COLLAPSE is False
    for raw in ("0", "false", "False", "no", "off", ""):
        monkeypatch.setenv("VLLM_DSV41_FUSED_AR_POST_COLLAPSE", raw)
        assert envs.VLLM_DSV41_FUSED_AR_POST_COLLAPSE is False
    for raw in ("1", "true", "True", "yes", "on"):
        monkeypatch.setenv("VLLM_DSV41_FUSED_AR_POST_COLLAPSE", raw)
        assert envs.VLLM_DSV41_FUSED_AR_POST_COLLAPSE is True


def test_try_pcie_ipc_fused_post_collapse_helpers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Direct helpers validate env, shapes, TopK=3/6, pre_mix=None, write_aux,
    inplace_residual, compiling guard, and M > 8 rejection."""
    tp_group = _FakeTpGroup()
    monkeypatch.setattr(mhc, "get_tp_group", lambda: tp_group)
    monkeypatch.setattr(mhc.current_platform, "is_cuda", lambda: True)

    rows, hidden = 6, 5120
    x = _cuda_t((rows, hidden), torch.bfloat16)
    residual = _cuda_t((rows, 4, hidden), torch.bfloat16)
    post_mix = _cuda_t((rows, 4, 1), torch.float32)
    comb_mix = _cuda_t((rows, 4, 4), torch.float32)
    pre_mix = _cuda_t((rows, 4), torch.float32)
    nw = _cuda_t((hidden,), torch.bfloat16)
    moe6 = _make_moe_output(rows, hidden, top_k=6)
    moe3 = _make_moe_output(rows, hidden, top_k=3)
    moe4 = _make_moe_output(rows, hidden, top_k=4)

    # Disabled by default -> returns None.
    monkeypatch.setenv("VLLM_DSV41_FUSED_AR_POST_COLLAPSE", "0")
    assert (
        mhc.try_pcie_ipc_fused_post_collapse(
            x, residual, post_mix, comb_mix, pre_mix, nw, 1e-6
        )
        is None
    )
    assert (
        mhc.try_pcie_ipc_fused_moe_post_collapse(
            moe6, residual, post_mix, comb_mix, pre_mix, nw, 1e-6
        )
        is None
    )

    monkeypatch.setenv("VLLM_DSV41_FUSED_AR_POST_COLLAPSE", "1")

    # Plain attention AR + pre_mix=None + write_aux=True + inplace_residual=True.
    res = mhc.try_pcie_ipc_fused_post_collapse(
        x,
        residual,
        post_mix,
        comb_mix,
        None,
        nw,
        1e-6,
        write_aux=True,
        inplace_residual=True,
    )
    assert res is not None
    r_out, l_in, aux = res
    assert r_out is residual
    assert l_in.shape == (rows, hidden)
    assert aux.shape == (rows, hidden)
    assert tp_group.plain_calls[-1] == {
        "shape": (6, 5120),
        "pre_mix_is_none": True,
        "pre_mix_shape": None,
        "write_aux": True,
        "inplace_residual": True,
        "norm_eps": 1e-6,
    }

    # MoE TopK=6 (target) and TopK=3 (DSpark draft) succeed; TopK=4 rejected.
    res6 = mhc.try_pcie_ipc_fused_moe_post_collapse(
        moe6, residual, post_mix, comb_mix, pre_mix, nw, 1e-6, write_aux=False
    )
    assert res6 is not None and res6[2].shape == (0, hidden)
    res3 = mhc.try_pcie_ipc_fused_moe_post_collapse(
        moe3, residual, post_mix, comb_mix, None, nw, 1e-6, write_aux=True
    )
    assert res3 is not None and res3[2].shape == (rows, hidden)
    assert [c["top_k"] for c in tp_group.moe_calls] == [6, 3]
    assert tp_group.moe_calls[1]["pre_mix_is_none"] is True
    assert (
        mhc.try_pcie_ipc_fused_moe_post_collapse(
            moe4, residual, post_mix, comb_mix, pre_mix, nw, 1e-6
        )
        is None
    )

    # M > 8 (payload > 80 KiB) returns None cleanly.
    x9 = _cuda_t((9, hidden), torch.bfloat16)
    res9 = _cuda_t((9, 4, hidden), torch.bfloat16)
    post9 = _cuda_t((9, 4, 1), torch.float32)
    comb9 = _cuda_t((9, 4, 4), torch.float32)
    assert (
        mhc.try_pcie_ipc_fused_post_collapse(x9, res9, post9, comb9, None, nw, 1e-6)
        is None
    )
    assert (
        mhc.try_pcie_ipc_fused_moe_post_collapse(
            _make_moe_output(9, hidden, 6), res9, post9, comb9, None, nw, 1e-6
        )
        is None
    )

    # Under torch.compiler.is_compiling() returns None cleanly.
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    assert (
        mhc.try_pcie_ipc_fused_post_collapse(
            x, residual, post_mix, comb_mix, pre_mix, nw, 1e-6
        )
        is None
    )


def test_mhc_shifted_post_pre_fused_dispatch_and_fallbacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`mhc_shifted_post_pre` routes both plain attention (`reduce_results=True`)
    and MoE (`MoEOutput`) boundaries through FI!26 at M <= 8, handles
    `capture_aux`, `pre_mix=None`, `inplace_residual`, and cleanly falls back on
    M > 8 or when `mxfp8_mode != 0`."""
    tp_group = _FakeTpGroup()
    coeff_calls: list[dict[str, Any]] = []
    fallback_post_pre_calls: list[dict[str, Any]] = []
    moe_ar_calls: list[int] = []
    boundary_ar_calls: list[int] = []

    fake_ops = ModuleType(
        "vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.mhc.ops"
    )

    def _fake_mhc_coefficients(
        x,
        residual,
        post_mix,
        comb_mix,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        *,
        stream=None,
    ):
        rows = residual.shape[0]
        coeff_calls.append({"x": x, "rows": rows, "stream": stream})
        return (
            _cuda_t((rows, 4), torch.float32),
            _cuda_t((rows, 4, 4), torch.float32),
            _cuda_t((rows, 4), torch.float32),
        )

    def _fake_mhc_post_pre(
        x,
        residual,
        post_mix,
        comb_mix,
        *args,
        mxfp8_mode=0,
        mxfp8_out=None,
        **kwargs,
    ):
        rows, hidden = x.shape
        fallback_post_pre_calls.append(
            {"rows": rows, "mxfp8_mode": mxfp8_mode, "mxfp8_out": mxfp8_out}
        )
        return (
            residual,
            _cuda_t((rows, 4, 1), torch.float32),
            _cuda_t((rows, 4, 4), torch.float32),
            _cuda_t((rows, hidden), torch.bfloat16),
            _cuda_t((rows, 4), torch.float32),
            _cuda_t((0, hidden), torch.bfloat16),
        )

    fake_ops.mhc_coefficients = _fake_mhc_coefficients  # type: ignore[attr-defined]
    fake_ops.mhc_post_pre = _fake_mhc_post_pre  # type: ignore[attr-defined]
    fake_ops.supports = lambda rows, hidden, hc: 0 < rows <= 1024 and hc == 4  # type: ignore[attr-defined]
    monkeypatch.setitem(
        sys.modules,
        "vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.mhc.ops",
        fake_ops,
    )
    monkeypatch.setattr(mhc, "get_tp_group", lambda: tp_group)
    monkeypatch.setattr(mhc, "_all_reduce_mhc", None)
    monkeypatch.setattr(mhc, "_ampere_all_reduce", None)
    monkeypatch.setattr(
        mhc, "_ampere_mhc", lambda r, nw: nw is not None and r.shape[0] <= 1024
    )
    monkeypatch.setattr(mhc.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        mhc,
        "moe_all_reduce",
        lambda moe: (
            moe_ar_calls.append(moe.shared_output.shape[0]),
            moe.shared_output,
        )[1],
    )
    monkeypatch.setattr(
        mhc,
        "boundary_all_reduce",
        lambda t: (boundary_ar_calls.append(t.shape[0]), t)[1],
    )
    monkeypatch.setenv("VLLM_DSV41_FUSED_AR_POST_COLLAPSE", "1")
    monkeypatch.setenv("VLLM_DSV41_MHC_INPLACE_RESIDUAL", "1")

    hidden = 5120
    fn = _cuda_t((4 * hidden, 24), torch.bfloat16)
    hc_scale = _cuda_t((3,), torch.float32)
    hc_base = _cuda_t((24,), torch.float32)
    nw = _cuda_t((hidden,), torch.bfloat16)
    stream_marker = object()

    def _call(
        x,
        rows,
        *,
        pre_mix,
        capture_aux=False,
        reduce_results=False,
        inplace_residual=False,
        mxfp8_mode=0,
        mxfp8_out=None,
    ):
        residual = _cuda_t((rows, 4, hidden), torch.bfloat16)
        post_mix = _cuda_t((rows, 4, 1), torch.float32)
        comb_mix = _cuda_t((rows, 4, 4), torch.float32)
        out = mhc.mhc_shifted_post_pre(
            x,
            residual,
            post_mix,
            comb_mix,
            fn,
            hc_scale,
            hc_base,
            1e-6,
            1e-6,
            1e-6,
            2.0,
            20,
            pre_mix=pre_mix,
            norm_weight=nw,
            norm_eps=1e-6,
            capture_aux=capture_aux,
            stream=stream_marker,  # type: ignore[arg-type]
            reduce_results=reduce_results,
            inplace_residual=inplace_residual,
            mxfp8_mode=mxfp8_mode,
            mxfp8_out=mxfp8_out,
        )
        return residual, out

    # 1. Plain attention boundary (M=6, reduce_results=True, pre_mix=None, inplace).
    res_in, (r_out, post_out, comb_out, x_out, pre_out, aux_out) = _call(
        _cuda_t((6, hidden), torch.bfloat16),
        6,
        pre_mix=None,
        capture_aux=False,
        reduce_results=True,
        inplace_residual=True,
    )
    assert r_out is res_in
    assert post_out.shape == (6, 4, 1)
    assert comb_out.shape == (6, 4, 4)
    assert x_out.shape == (6, hidden)
    assert pre_out.shape == (6, 4)
    assert aux_out.shape == (0, hidden)
    assert len(tp_group.plain_calls) == 1
    assert tp_group.plain_calls[0]["inplace_residual"] is True
    assert tp_group.plain_calls[0]["pre_mix_is_none"] is True
    assert coeff_calls[-1] == {"x": None, "rows": 6, "stream": stream_marker}
    assert not boundary_ar_calls and not fallback_post_pre_calls

    # 2. MoE boundary (M=6, TopK=6, capture_aux=True, inplace=False).
    _, (r_out2, _, _, _, _, aux_out2) = _call(
        _make_moe_output(6, hidden, 6),
        6,
        pre_mix=_cuda_t((6, 4), torch.float32),
        capture_aux=True,
        reduce_results=False,
        inplace_residual=False,
    )
    assert aux_out2.shape == (6, hidden)
    assert len(tp_group.moe_calls) == 1
    assert tp_group.moe_calls[0]["top_k"] == 6
    assert tp_group.moe_calls[0]["write_aux"] is True
    assert tp_group.moe_calls[0]["inplace_residual"] is False
    assert not moe_ar_calls and not fallback_post_pre_calls

    # 3. M > 8 (M=16) MoE + plain cleanly fall back to existing paths.
    _call(
        _make_moe_output(16, hidden, 6),
        16,
        pre_mix=_cuda_t((16, 4), torch.float32),
        reduce_results=False,
    )
    _call(
        _cuda_t((16, hidden), torch.bfloat16),
        16,
        pre_mix=_cuda_t((16, 4), torch.float32),
        reduce_results=True,
    )
    assert moe_ar_calls == [16]
    assert boundary_ar_calls == [16]
    assert [c["rows"] for c in fallback_post_pre_calls] == [16, 16]

    # 4. Explicit mxfp8_mode != 0 at M=6 must NEVER drop MXFP8 contract.
    mxfp8_box: list[Any] = []
    _call(
        _cuda_t((6, hidden), torch.bfloat16),
        6,
        pre_mix=_cuda_t((6, 4), torch.float32),
        reduce_results=True,
        mxfp8_mode=2,
        mxfp8_out=mxfp8_box,
    )
    assert len(tp_group.plain_calls) == 1  # fused kernel NOT called
    assert boundary_ar_calls == [16, 6]
    assert len(fallback_post_pre_calls) == 3

    # 5. super-fi27 workspace reporting M=64 supported (HC INT8 PostCollapse):
    #    both plain and MoE boundaries fuse at M=64 when mxfp8_mode == 0.
    tp_group.max_bytes = 192 * hidden * 2
    _call(
        _cuda_t((64, hidden), torch.bfloat16),
        64,
        pre_mix=_cuda_t((64, 4), torch.float32),
        reduce_results=True,
    )
    _call(
        _make_moe_output(64, hidden, 6),
        64,
        pre_mix=_cuda_t((64, 4), torch.float32),
        reduce_results=False,
    )
    assert tp_group.plain_calls[-1]["shape"] == (64, 5120)
    assert tp_group.moe_calls[-1]["shape"] == (64, 5120)
    assert len(fallback_post_pre_calls) == 3  # no fallback taken for M=64


def test_final_collapse_fuses_moe_post_collapse_and_falls_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`DeepseekV4Model._collapse` fuses `MoEOutput` via FI!26 at M <= 8 and
    falls back cleanly to `moe_all_reduce` + `mhc_post_collapse_norm_final_cute`
    when M > 8."""
    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.models.deepseek_v41.nvidia import model as dsv41_model

    tp_group = _FakeTpGroup()
    monkeypatch.setattr(mhc, "get_tp_group", lambda: tp_group)
    monkeypatch.setattr(mhc.current_platform, "is_cuda", lambda: True)
    monkeypatch.setenv("VLLM_DSV41_FUSED_AR_POST_COLLAPSE", "1")

    fallback_moe_ar: list[int] = []
    fallback_final_cute: list[int] = []
    monkeypatch.setattr(
        dsv41_model,
        "moe_all_reduce",
        lambda moe: (
            fallback_moe_ar.append(moe.shared_output.shape[0]),
            moe.shared_output,
        )[1],
    )
    monkeypatch.setattr(
        dsv41_model,
        "supports_sm120_mhc_post_collapse_norm_final",
        lambda *_a, **_k: True,
    )
    monkeypatch.setattr(
        dsv41_model,
        "mhc_post_collapse_norm_final_cute",
        lambda hs, *_a, **_k: (fallback_final_cute.append(hs.shape[0]), (hs, hs))[1],
    )

    norm = RMSNorm.__new__(RMSNorm)
    torch.nn.Module.__init__(norm)
    norm.__dict__["weight"] = _cuda_t((5120,), torch.bfloat16)
    norm.variance_epsilon = 1e-6

    m = dsv41_model.DeepseekV4Model.__new__(dsv41_model.DeepseekV4Model)
    torch.nn.Module.__init__(m)
    m.fuse_mhc_all_reduce = False
    m.use_sequence_parallel = False
    m.end_layer = 61
    m.aux_hidden_state_layers = {61}
    m.norm = norm

    # M=6: fused in a single kernel, captures final aux, no fallback.
    aux_by_layer: dict[int, torch.Tensor] = {}
    out6 = m._collapse(
        _make_moe_output(6, 5120, 6),
        _cuda_t((6, 4, 5120), torch.bfloat16),
        _cuda_t((6, 4, 1), torch.float32),
        _cuda_t((6, 4, 4), torch.float32),
        aux_by_layer,
        6,
        pre_mix=_cuda_t((6, 4), torch.float32),
        fuse_final_norm=True,
    )
    assert out6.shape == (6, 5120)
    assert 61 in aux_by_layer and aux_by_layer[61].shape == (6, 5120)
    assert len(tp_group.moe_calls) == 1
    assert not fallback_moe_ar and not fallback_final_cute

    # M=16 (> 80 KiB): falls back cleanly to moe_all_reduce + final cute norm.
    aux_by_layer.clear()
    out16 = m._collapse(
        _make_moe_output(16, 5120, 6),
        _cuda_t((16, 4, 5120), torch.bfloat16),
        _cuda_t((16, 4, 1), torch.float32),
        _cuda_t((16, 4, 4), torch.float32),
        aux_by_layer,
        16,
        pre_mix=_cuda_t((16, 4), torch.float32),
        fuse_final_norm=True,
    )
    assert out16.shape == (16, 5120)
    assert fallback_moe_ar == [16]
    assert fallback_final_cute == [16]


def test_mhc_shifted_post_pre_fi28_fused_mxfp8_mode1_and_mode2(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FI!28 2D multi-CTA fused AllReduce[_MoE] + PostCollapse + RMSNorm +
    MXFP8 (`mxfp8_mode=1` for MoE->Attn and `mxfp8_mode=2` for Attn->FFN)
    populates `mxfp8_out`, overlaps `mhc_coefficients` on `stream`, and falls
    back cleanly when the workspace rejects or lacks MXFP8 support."""
    from vllm.distributed.device_communicators import cuda_communicator
    from vllm.distributed.device_communicators import (
        flashinfer_pcie_ipc_all_reduce as pcie_ipc,
    )
    from vllm.distributed.parallel_state import GroupCoordinator

    coeff_calls: list[dict[str, Any]] = []
    fallback_post_pre_calls: list[dict[str, Any]] = []
    moe_ar_calls: list[int] = []
    boundary_ar_calls: list[int] = []
    ws_calls: list[dict[str, Any]] = []

    class _FakeFi28Workspace:
        def __init__(self, *, allow_mxfp8: bool = True) -> None:
            self.allow_mxfp8 = allow_mxfp8

        def supports_all_reduce_post_collapse(
            self,
            tensor: torch.Tensor,
            *,
            max_bytes: int | None = None,
            mxfp8_mode: int = 0,
        ) -> bool:
            del max_bytes
            if mxfp8_mode not in (0, 1, 2):
                return False
            if mxfp8_mode != 0 and not self.allow_mxfp8:
                return False
            rows, hidden = tensor.shape
            return rows > 0 and hidden % 256 == 0 and rows <= 192

        def _emit_mxfp8(
            self,
            rows: int,
            hidden: int,
            mxfp8_mode: int,
            mxfp8_pad_rows: int,
            mxfp8_out: list[Any] | None,
        ) -> None:
            if mxfp8_mode in (1, 2) and mxfp8_out is not None:
                pad = max(rows, int(mxfp8_pad_rows))
                codes = _cuda_t((pad, hidden), torch.float8_e4m3fn)
                compact = (
                    _cuda_t((rows, hidden // 32), torch.uint8)
                    if mxfp8_mode == 2
                    else None
                )
                swiz = _cuda_t(
                    (((pad + 127) // 128) * (hidden // 128) * 512,), torch.uint8
                )
                mxfp8_out.append((codes[:rows], compact, swiz))

        def all_reduce_post_collapse(
            self,
            inp,
            residual,
            post_mix,
            comb_mix,
            pre_mix,
            norm_weight,
            norm_eps,
            *,
            write_aux=False,
            inplace_residual=False,
            mxfp8_mode=0,
            mxfp8_pad_rows=0,
            mxfp8_out=None,
            enable_pdl=None,
        ):
            del post_mix, comb_mix, pre_mix, norm_weight, norm_eps, enable_pdl
            rows, hidden = inp.shape
            ws_calls.append(
                {
                    "kind": "plain",
                    "rows": rows,
                    "mxfp8_mode": mxfp8_mode,
                    "mxfp8_pad_rows": mxfp8_pad_rows,
                    "write_aux": write_aux,
                    "inplace_residual": inplace_residual,
                }
            )
            self._emit_mxfp8(rows, hidden, mxfp8_mode, mxfp8_pad_rows, mxfp8_out)
            res_out = (
                residual
                if inplace_residual
                else _cuda_t((rows, 4, hidden), torch.bfloat16)
            )
            layer_in = _cuda_t((rows, hidden), torch.bfloat16)
            aux = _cuda_t((rows if write_aux else 0, hidden), torch.bfloat16)
            return res_out, layer_in, aux

        def all_reduce_moe_post_collapse(
            self,
            routes,
            route_weights,
            route_ids,
            shared,
            residual,
            post_mix,
            comb_mix,
            pre_mix,
            norm_weight,
            norm_eps,
            *,
            write_aux=False,
            inplace_residual=False,
            mxfp8_mode=0,
            mxfp8_pad_rows=0,
            mxfp8_out=None,
            enable_pdl=None,
        ):
            del (
                routes,
                route_ids,
                post_mix,
                comb_mix,
                pre_mix,
                norm_weight,
                norm_eps,
                enable_pdl,
            )
            rows, hidden = shared.shape
            ws_calls.append(
                {
                    "kind": "moe",
                    "rows": rows,
                    "top_k": int(route_weights.shape[1]),
                    "mxfp8_mode": mxfp8_mode,
                    "mxfp8_pad_rows": mxfp8_pad_rows,
                    "write_aux": write_aux,
                    "inplace_residual": inplace_residual,
                }
            )
            self._emit_mxfp8(rows, hidden, mxfp8_mode, mxfp8_pad_rows, mxfp8_out)
            res_out = (
                residual
                if inplace_residual
                else _cuda_t((rows, 4, hidden), torch.bfloat16)
            )
            layer_in = _cuda_t((rows, hidden), torch.bfloat16)
            aux = _cuda_t((rows if write_aux else 0, hidden), torch.bfloat16)
            return res_out, layer_in, aux

    ar_comm = pcie_ipc.FlashInferPcieIpcAllReduce.__new__(
        pcie_ipc.FlashInferPcieIpcAllReduce
    )
    ar_comm.disabled = False
    ar_comm.world_size = 8
    ar_comm.device = torch.device("cpu")
    ar_comm.dtype = torch.bfloat16
    ar_comm.widths = frozenset({5120})
    ar_comm.workspace = _FakeFi28Workspace(allow_mxfp8=True)

    cuda_comm = cuda_communicator.CudaCommunicator.__new__(
        cuda_communicator.CudaCommunicator
    )
    cuda_comm.fi_pcie_ipc_ar_comm = ar_comm

    tp_group = GroupCoordinator.__new__(GroupCoordinator)
    tp_group.world_size = 8
    tp_group.device_communicator = cuda_comm

    fake_ops = ModuleType(
        "vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.mhc.ops"
    )

    def _fake_mhc_coefficients(
        x,
        residual,
        post_mix,
        comb_mix,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        *,
        stream=None,
    ):
        del (
            post_mix,
            comb_mix,
            fn,
            hc_scale,
            hc_base,
            rms_eps,
            hc_pre_eps,
            hc_sinkhorn_eps,
            hc_post_mult_value,
            sinkhorn_repeat,
        )
        rows = residual.shape[0]
        coeff_calls.append(
            {"x": x, "residual": residual, "rows": rows, "stream": stream}
        )
        return (
            _cuda_t((rows, 4), torch.float32),
            _cuda_t((rows, 4, 4), torch.float32),
            _cuda_t((rows, 4), torch.float32),
        )

    def _fake_mhc_post_pre(
        x,
        residual,
        post_mix,
        comb_mix,
        *args,
        mxfp8_mode=0,
        mxfp8_out=None,
        **kwargs,
    ):
        del post_mix, comb_mix, args, kwargs
        rows, hidden = x.shape
        fallback_post_pre_calls.append(
            {"rows": rows, "mxfp8_mode": mxfp8_mode, "mxfp8_out": mxfp8_out}
        )
        return (
            residual,
            _cuda_t((rows, 4, 1), torch.float32),
            _cuda_t((rows, 4, 4), torch.float32),
            _cuda_t((rows, hidden), torch.bfloat16),
            _cuda_t((rows, 4), torch.float32),
            _cuda_t((0, hidden), torch.bfloat16),
        )

    fake_ops.mhc_coefficients = _fake_mhc_coefficients  # type: ignore[attr-defined]
    fake_ops.mhc_post_pre = _fake_mhc_post_pre  # type: ignore[attr-defined]
    fake_ops.supports = lambda rows, hidden, hc: 0 < rows <= 1024 and hc == 4  # type: ignore[attr-defined]
    monkeypatch.setitem(
        sys.modules,
        "vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.mhc.ops",
        fake_ops,
    )
    monkeypatch.setattr(pcie_ipc, "_stream_compatible", lambda *_a, **_k: True)
    monkeypatch.setattr("vllm.v1.worker.ubatching.dbo_enabled", lambda *_a, **_k: False)
    monkeypatch.setattr(mhc, "get_tp_group", lambda: tp_group)
    monkeypatch.setattr(mhc, "_all_reduce_mhc", None)
    monkeypatch.setattr(mhc, "_ampere_all_reduce", None)
    monkeypatch.setattr(
        mhc, "_ampere_mhc", lambda r, nw: nw is not None and r.shape[0] <= 1024
    )
    monkeypatch.setattr(mhc.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        mhc,
        "moe_all_reduce",
        lambda moe: (
            moe_ar_calls.append(moe.shared_output.shape[0]),
            moe.shared_output,
        )[1],
    )
    monkeypatch.setattr(
        mhc,
        "boundary_all_reduce",
        lambda t: (boundary_ar_calls.append(t.shape[0]), t)[1],
    )
    monkeypatch.setenv("VLLM_DSV41_FUSED_AR_POST_COLLAPSE", "1")
    monkeypatch.setenv("VLLM_DSV41_MHC_INPLACE_RESIDUAL", "1")
    monkeypatch.setenv("VLLM_DSV41_TP_MHC_FFN_MXFP8", "1")

    hidden = 5120
    fn = _cuda_t((4 * hidden, 24), torch.bfloat16)
    hc_scale = _cuda_t((3,), torch.float32)
    hc_base = _cuda_t((24,), torch.float32)
    nw = _cuda_t((hidden,), torch.bfloat16)
    mhc_stream = object()

    # 1. MoE -> Attention boundary (M=48, mxfp8_mode=1, capture_aux=True, inplace=True).
    res48 = _cuda_t((48, 4, hidden), torch.bfloat16)
    attn_mxfp8_out: list[tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]] = []
    r_out, post_out, comb_out, layer_in, pre_out, aux_out = mhc.mhc_shifted_post_pre(
        _make_moe_output(48, hidden, 6),
        res48,
        _cuda_t((48, 4, 1), torch.float32),
        _cuda_t((48, 4, 4), torch.float32),
        fn,
        hc_scale,
        hc_base,
        1e-6,
        1e-6,
        1e-6,
        2.0,
        20,
        pre_mix=_cuda_t((48, 4), torch.float32),
        norm_weight=nw,
        norm_eps=1e-6,
        capture_aux=True,
        stream=mhc_stream,  # type: ignore[arg-type]
        reduce_results=False,
        inplace_residual=True,
        mxfp8_mode=1,
        mxfp8_out=attn_mxfp8_out,
    )
    assert r_out is res48
    assert post_out.shape == (48, 4, 1) and comb_out.shape == (48, 4, 4)
    assert layer_in.shape == (48, hidden) and pre_out.shape == (48, 4)
    assert aux_out.shape == (48, hidden)
    assert ws_calls[-1] == {
        "kind": "moe",
        "rows": 48,
        "top_k": 6,
        "mxfp8_mode": 1,
        "mxfp8_pad_rows": 0,
        "write_aux": True,
        "inplace_residual": True,
    }
    assert len(attn_mxfp8_out) == 1
    codes1, compact1, swiz1 = attn_mxfp8_out[0]
    assert codes1.shape == (48, hidden) and codes1.dtype == torch.float8_e4m3fn
    assert compact1 is None
    assert swiz1.ndim == 1 and swiz1.dtype == torch.uint8
    assert coeff_calls[-1] == {
        "x": None,
        "residual": res48,
        "rows": 48,
        "stream": mhc_stream,
    }
    assert not moe_ar_calls and not fallback_post_pre_calls

    # 2. Attention -> FFN boundary (M=48, reduce_results=True, mxfp8_mode=2, pad=64).
    res48_ffn = _cuda_t((48, 4, hidden), torch.bfloat16)
    ffn_mxfp8_out: list[tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]] = []
    r_out2, _, _, layer_in2, _, aux_out2 = mhc.mhc_shifted_post_pre(
        _cuda_t((48, hidden), torch.bfloat16),
        res48_ffn,
        _cuda_t((48, 4, 1), torch.float32),
        _cuda_t((48, 4, 4), torch.float32),
        fn,
        hc_scale,
        hc_base,
        1e-6,
        1e-6,
        1e-6,
        2.0,
        20,
        pre_mix=_cuda_t((48, 4), torch.float32),
        norm_weight=nw,
        norm_eps=1e-6,
        capture_aux=False,
        stream=mhc_stream,  # type: ignore[arg-type]
        reduce_results=True,
        inplace_residual=True,
        mxfp8_mode=2,
        mxfp8_pad_rows=64,
        mxfp8_out=ffn_mxfp8_out,
    )
    assert r_out2 is res48_ffn and layer_in2.shape == (48, hidden)
    assert aux_out2.shape == (0, hidden)
    assert ws_calls[-1] == {
        "kind": "plain",
        "rows": 48,
        "mxfp8_mode": 2,
        "mxfp8_pad_rows": 64,
        "write_aux": False,
        "inplace_residual": True,
    }
    assert len(ffn_mxfp8_out) == 1
    codes2, compact2, swiz2 = ffn_mxfp8_out[0]
    assert codes2.shape == (48, hidden) and codes2.dtype == torch.float8_e4m3fn
    assert compact2 is not None and compact2.shape == (48, hidden // 32)
    assert swiz2.ndim == 1 and swiz2.dtype == torch.uint8
    assert coeff_calls[-1]["residual"] is res48_ffn
    assert coeff_calls[-1]["stream"] is mhc_stream
    assert not boundary_ar_calls and not fallback_post_pre_calls

    # 3. Workspace rejects mxfp8_mode != 0 -> clean fallback with mxfp8_out intact.
    ar_comm.workspace = _FakeFi28Workspace(allow_mxfp8=False)
    fb_box: list[tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]] = []
    mhc.mhc_shifted_post_pre(
        _make_moe_output(48, hidden, 6),
        _cuda_t((48, 4, hidden), torch.bfloat16),
        _cuda_t((48, 4, 1), torch.float32),
        _cuda_t((48, 4, 4), torch.float32),
        fn,
        hc_scale,
        hc_base,
        1e-6,
        1e-6,
        1e-6,
        2.0,
        20,
        pre_mix=_cuda_t((48, 4), torch.float32),
        norm_weight=nw,
        norm_eps=1e-6,
        reduce_results=False,
        mxfp8_mode=1,
        mxfp8_out=fb_box,
    )
    assert len(ws_calls) == 2
    assert moe_ar_calls == [48]
    assert len(fallback_post_pre_calls) == 1
    assert fallback_post_pre_calls[0]["mxfp8_mode"] == 1
    assert fallback_post_pre_calls[0]["mxfp8_out"] is fb_box
    assert fb_box == []
