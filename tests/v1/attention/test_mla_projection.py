# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The fork's MLA W_UK / W_UV hooks (`mla_projection`) on the stock code of
`MLAAttention`: registry selection, bit-exact results against torch
references, the ROCm kernels each path dispatches to and the DCP decode
routes a projection can take over."""

from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch import nn

from vllm._aiter_ops import rocm_aiter_ops
from vllm.model_executor.layers.attention import mla_attention, mla_dcp
from vllm.model_executor.layers.attention.mla_attention import MLAAttention
from vllm.model_executor.layers.attention.mla_projection import (
    MLAProjection,
    RocmBf16Projection,
    mla_bmm,
    select_mla_projection,
)
from vllm.model_executor.layers.attention.mla_projection import base as base_mod
from vllm.model_executor.layers.attention.mla_projection import rocm as rocm_mod
from vllm.platforms import current_platform

N, P, R, L, V = 4, 8, 4, 16, 8
DTYPE = torch.bfloat16


class _FakeDcpGroup:
    world_size = 2

    def all_gather(self, x: torch.Tensor, dim: int = 0) -> torch.Tensor:
        return torch.cat([x, x + 1], dim=dim)


def _impl(**attrs: Any) -> SimpleNamespace:
    impl = SimpleNamespace(
        dcp_world_size=1,
        pcp_world_size=1,
        supports_quant_query_input=False,
        latent_rotation=lambda _device: None,
        process_weights_after_loading=lambda _dtype: None,
    )
    impl.__dict__.update(attrs)
    return impl


def _layer(**attrs: Any) -> MLAAttention:
    layer = MLAAttention.__new__(MLAAttention)
    nn.Module.__init__(layer)
    kv_b_proj = nn.Module()
    kv_b_proj.weight = nn.Parameter(
        torch.randn(N * (P + V), L, dtype=DTYPE), requires_grad=False
    )
    kv_b_proj.quant_method = None
    defaults: dict[str, Any] = dict(
        num_heads=N,
        qk_nope_head_dim=P,
        qk_rope_head_dim=R,
        kv_lora_rank=L,
        v_head_dim=V,
        act_dtype=DTYPE,
        kv_cache_dtype="auto",
        q_pad_num_heads=None,
        use_pcp=False,
        dcp_q_replicate=False,
        is_amx_bmm_enabled=False,
        is_aiter_triton_fp4_bmm_enabled=False,
        is_aiter_triton_fp8_bmm_enabled=False,
        is_aiter_triton_bf16_bmm_enabled=False,
        W_UK_T_dcp_qrep=None,
        W_UV_dcp=None,
        dcp_manager=None,
        kv_b_proj=kv_b_proj,
        impl=_impl(),
        quant_config=None,
        layer_name="layers.0.attn",
        _q_scale=torch.ones(()),
    )
    defaults.update(attrs)
    for name, value in defaults.items():
        setattr(layer, name, value)
    layer.projection = select_mla_projection(layer)
    return layer


@pytest.fixture
def rocm(monkeypatch: pytest.MonkeyPatch) -> list[tuple]:
    """ROCm without gfx950 kernels taking a call; records each kernel probe."""
    probes: list[tuple] = []
    monkeypatch.setattr(current_platform, "is_rocm", lambda: True)

    def probe(name: str, result: Any):
        def record(*args, **kwargs):
            probes.append((name, args, kwargs))
            return result

        return record

    monkeypatch.setattr(rocm_mod, "maybe_rocm_mla_bmm", probe("bmm", None))
    monkeypatch.setattr(rocm_mod, "maybe_rocm_mla_wuk_bmm_cat_pe", probe("wuk", False))
    monkeypatch.setattr(rocm_mod, "maybe_rocm_mla_wuv_bmm", probe("wuv", False))
    return probes


@pytest.mark.parametrize(
    ("is_rocm", "flags", "expected"),
    [
        pytest.param(False, {}, MLAProjection, id="b300_kimi_k31_glm53_bf16"),
        pytest.param(
            True,
            {"is_aiter_triton_bf16_bmm_enabled": True},
            RocmBf16Projection,
            id="mi350x_kimi_k31_aiter_mla",
        ),
        pytest.param(
            True, {"is_aiter_triton_fp8_bmm_enabled": True}, MLAProjection, id="fp8"
        ),
        pytest.param(
            True, {"is_aiter_triton_fp4_bmm_enabled": True}, MLAProjection, id="mxfp4"
        ),
        pytest.param(False, {"is_amx_bmm_enabled": True}, MLAProjection, id="amx"),
    ],
)
def test_registry_selects_projection(
    monkeypatch: pytest.MonkeyPatch, is_rocm: bool, flags: dict, expected: type
) -> None:
    monkeypatch.setattr(current_platform, "is_rocm", lambda: is_rocm)
    assert type(_layer(**flags).projection) is expected


@pytest.mark.parametrize("dcp_q_replicate", [False, True])
@pytest.mark.parametrize("v_up_combine", [False, True])
@pytest.mark.parametrize("rotate", [False, True])
def test_weights_layout_rotation_and_dcp_copies(
    monkeypatch: pytest.MonkeyPatch,
    dcp_q_replicate: bool,
    v_up_combine: bool,
    rotate: bool,
) -> None:
    monkeypatch.setattr(mla_attention, "get_dcp_group", lambda: _FakeDcpGroup())
    monkeypatch.setattr(mla_attention, "set_default_quant_scales", lambda *a, **k: None)
    rotation = torch.linalg.qr(torch.randn(L, L))[0] if rotate else None
    layer = _layer(
        dcp_q_replicate=dcp_q_replicate,
        dcp_manager=SimpleNamespace(
            v_up_proj_combine=(lambda *_a, **_k: None) if v_up_combine else None
        ),
        impl=_impl(latent_rotation=lambda _device: rotation),
    )
    w_uk, w_uv = mla_attention.split_kv_b_proj(layer.kv_b_proj, DTYPE, L, N, P, V)
    if rotation is not None:
        w_uk = torch.einsum("lnp,lm->mnp", w_uk.float(), rotation).to(DTYPE)
        w_uv = torch.einsum("lnv,lm->mnv", w_uv.float(), rotation).to(DTYPE)

    layer.process_weights_after_loading()

    assert torch.equal(layer.W_UK_T, w_uk.permute(1, 2, 0))
    assert torch.equal(layer.W_UV, w_uv.transpose(0, 1))
    assert layer.W_UK_T_cat is None
    if dcp_q_replicate:
        assert torch.equal(
            layer.W_UK_T_dcp_qrep, _FakeDcpGroup().all_gather(layer.W_UK_T)
        )
    else:
        assert layer.W_UK_T_dcp_qrep is None
    if v_up_combine:
        assert torch.equal(layer.W_UV_dcp, _FakeDcpGroup().all_gather(layer.W_UV))
    else:
        assert layer.W_UV_dcp is None


def _absorb_reference(layer: MLAAttention, q: torch.Tensor, qrep: bool) -> tuple:
    q_nope, q_pe = q.split([P, layer.qk_rope_head_dim], dim=-1)
    w_uk_t = layer.W_UK_T_dcp_qrep if qrep else layer.W_UK_T
    return torch.bmm(q_nope.transpose(0, 1), w_uk_t).transpose(0, 1), q_pe


def _query_layer(dcp: int, quant_query: bool, rope: int) -> MLAAttention:
    layer = _layer(
        qk_rope_head_dim=rope,
        kv_cache_dtype="fp8" if quant_query else "auto",
        impl=_impl(dcp_world_size=dcp, supports_quant_query_input=quant_query),
        dcp_manager=SimpleNamespace(query_gather=lambda q: q * 2),
    )
    layer.W_UK_T = torch.randn(N, P, L, dtype=DTYPE)
    layer._decode_concat_quant_fp8_op = lambda ql, pe, _s: (  # type: ignore[method-assign]
        torch.cat((ql, pe), dim=-1) - 1
    )
    return layer


@pytest.mark.parametrize("on_rocm", [False, True])
@pytest.mark.parametrize("dcp", [1, 2])
@pytest.mark.parametrize("quant_query", [False, True])
@pytest.mark.parametrize("rope", [R, 0])
@pytest.mark.parametrize("out_buf", [False, True])
def test_prepare_mqa_query_matches_torch(
    request: pytest.FixtureRequest,
    on_rocm: bool,
    dcp: int,
    quant_query: bool,
    rope: int,
    out_buf: bool,
) -> None:
    if on_rocm:
        request.getfixturevalue("rocm")
    if out_buf and dcp == 1:
        pytest.skip("only the DCP score overlap passes out_buf")
    layer = _query_layer(dcp, quant_query, rope)
    q = torch.randn(5, N, P + rope, dtype=DTYPE)
    buf = torch.empty(5, N, L + rope, dtype=DTYPE) if out_buf else None

    got = layer._prepare_mqa_query(
        q, qrep_decode=False, gather_dcp_query=not out_buf, out_buf=buf
    )

    expected = torch.cat(_absorb_reference(layer, q, qrep=False), dim=-1)
    if quant_query:
        expected = expected - 1
    if dcp > 1 and not out_buf:
        expected = expected * 2
    # Without DCP or FP8 query quantization the RoPE part stays separate.
    concatenated = dcp > 1 or quant_query
    assert isinstance(got, torch.Tensor) is concatenated
    assert torch.equal(got if concatenated else torch.cat(got, dim=-1), expected)
    if out_buf and not quant_query:
        assert got.data_ptr() == buf.data_ptr()


@pytest.mark.parametrize("on_rocm", [False, True])
def test_prepare_mqa_query_qrep_and_head_padding(
    request: pytest.FixtureRequest, on_rocm: bool
) -> None:
    probes = request.getfixturevalue("rocm") if on_rocm else []
    layer = _layer(dcp_q_replicate=True)
    layer.W_UK_T_dcp_qrep = torch.randn(2 * N, P, L, dtype=DTYPE)
    q = torch.randn(3, 2 * N, P + R, dtype=DTYPE)
    ql_nope, q_pe = layer._prepare_mqa_query(q, qrep_decode=True)
    ref_nope, ref_pe = _absorb_reference(layer, q, qrep=True)
    assert torch.equal(ql_nope, ref_nope) and torch.equal(q_pe, ref_pe)

    padded = _layer(q_pad_num_heads=2 * N)
    padded.W_UK_T = torch.randn(N, P, L, dtype=DTYPE)
    q = torch.randn(3, N, P + R, dtype=DTYPE)
    ql_nope, q_pe = padded._prepare_mqa_query(q, qrep_decode=False)
    ref_nope, ref_pe = _absorb_reference(padded, q, qrep=False)
    assert torch.equal(ql_nope, ref_nope) and torch.equal(q_pe, ref_pe)
    assert ql_nope.untyped_storage().nbytes() == 2 * N * 3 * L * DTYPE.itemsize
    # On ROCm the gfx950 BMM is offered each product first.
    assert [p[0] for p in probes] == (["bmm", "bmm"] if on_rocm else [])


def test_rocm_concat_dispatch_order(rocm: list[tuple]) -> None:
    layer = _query_layer(dcp=2, quant_query=False, rope=R)
    q = torch.randn(3, N, P + R, dtype=DTYPE)
    expected = torch.cat(_absorb_reference(layer, q, qrep=False), dim=-1) * 2

    # No W_UK_T_cat: the gfx950 W_UK + RoPE kernel, then the BMM + copy.
    assert torch.equal(layer._prepare_mqa_query(q, qrep_decode=False), expected)
    assert [p[0] for p in rocm] == ["wuk", "bmm"]
    assert rocm[0][1][0] is q and rocm[0][1][1] is layer.W_UK_T

    # W_UK_T_cat = diag(W_UK_T, I_R) computes the concatenated query in one BMM
    # (bit-exact on hipBLASLt; CPU BLAS may block the longer K differently).
    rocm.clear()
    layer.projection.after_weights(layer)
    assert layer.W_UK_T_cat is not None
    got = layer._prepare_mqa_query(q, qrep_decode=False)
    assert isinstance(got, torch.Tensor)
    torch.testing.assert_close(got, expected)
    assert torch.equal(got[..., L:], expected[..., L:])
    assert [p[0] for p in rocm] == ["wuk", "bmm"]
    assert rocm[1][1][1] is layer.W_UK_T_cat


@pytest.mark.parametrize("on_rocm", [False, True])
@pytest.mark.parametrize("with_gate", [False, True])
def test_v_up_proj_matches_torch(
    request: pytest.FixtureRequest, on_rocm: bool, with_gate: bool
) -> None:
    probes = request.getfixturevalue("rocm") if on_rocm else []
    layer = _layer()
    layer.W_UV = torch.randn(N, L, V, dtype=DTYPE)
    x = torch.randn(6, N * L, dtype=DTYPE)
    out = torch.empty(6, N * V, dtype=DTYPE)
    gate = torch.randn(6, N * V, dtype=DTYPE) if with_gate else None

    # Only the gfx950 kernel fuses the gate; elsewhere the caller applies it.
    assert layer._v_up_proj(x, out, output_gate=gate) is False
    expected = torch.bmm(x.view(6, N, L).transpose(0, 1), layer.W_UV).transpose(0, 1)
    assert torch.equal(out.view(6, N, V), expected)
    names = [p[0] for p in probes]
    assert names == ((["wuv"] if with_gate else []) + ["bmm"] if on_rocm else [])


def test_rocm_gated_v_up_proj_and_aiter_bf16_order(
    monkeypatch: pytest.MonkeyPatch, rocm: list[tuple]
) -> None:
    layer = _layer(is_aiter_triton_bf16_bmm_enabled=True)
    layer.W_UV = torch.randn(N, L, V, dtype=DTYPE)
    x = torch.randn(6, N * L, dtype=DTYPE)
    out = torch.empty(6, N * V, dtype=DTYPE)
    gate = torch.randn(6, N * V, dtype=DTYPE)
    calls: list[str] = []

    def tuned(*_args) -> bool:
        calls.append("tuned")
        return True

    def gated_wuv(_x, _w_uv, dst, output_gate) -> bool:
        calls.append("wuv")
        dst.fill_(3.0)
        return True

    monkeypatch.setattr(rocm_aiter_ops, "is_triton_bf16_bmm_tuned", tuned)
    monkeypatch.setattr(rocm_mod, "maybe_rocm_mla_wuv_bmm", gated_wuv)

    # The gated gfx950 kernel goes ahead of the tuned AITER BF16 BMM.
    assert layer._v_up_proj(x, out, output_gate=gate) is True
    assert calls == ["wuv"] and torch.equal(out, torch.full_like(out, 3.0))


class _DecodeProjection(MLAProjection):
    """A model's fused DCP decode: a gathered query and a fused combine."""

    def __init__(self, decode_q: torch.Tensor | None, fuse: bool) -> None:
        self.decode_q = decode_q
        self.fuse = fuse
        self.combined: list[torch.Tensor] = []

    def take_decode_query(self, num_tokens: int) -> torch.Tensor | None:
        q, self.decode_q = self.decode_q, None
        return None if q is None else q[:num_tokens]

    def v_up_proj_combine(
        self, layer, attn_out, lse, out, seq_lens, query_start_loc
    ) -> bool:
        self.combined.append(attn_out)
        if self.fuse:
            out.fill_(5.0)
        return self.fuse


@pytest.mark.parametrize("fuse", [False, True])
def test_gathered_decode_query_route(fuse: bool) -> None:
    n_tok, dcp_heads = 3, 2 * N
    events: list[str] = []

    def forward_mqa(q: torch.Tensor, *_args) -> tuple[torch.Tensor, torch.Tensor]:
        events.append(f"mqa:{tuple(q.shape)}")
        out = torch.ones(q.shape[0], dcp_heads, L, dtype=DTYPE)
        return out, torch.zeros(q.shape[0], dcp_heads)

    def combine(out: torch.Tensor, lse: torch.Tensor, **_kwargs) -> torch.Tensor:
        events.append("combine")
        return out[:, :N]

    layer = _layer(
        impl=_impl(dcp_world_size=2, is_sparse=True, forward_mqa=forward_mqa),
        dcp_manager=SimpleNamespace(combine=combine, v_up_proj_combine=None),
    )
    layer.W_UV = torch.randn(N, L, V, dtype=DTYPE)
    decode_q = torch.randn(n_tok, dcp_heads, L + R, dtype=DTYPE)
    layer.projection = _DecodeProjection(decode_q, fuse)
    meta = SimpleNamespace(
        num_decodes=n_tok,
        decode=SimpleNamespace(seq_lens=torch.ones(n_tok, dtype=torch.int32)),
        query_start_loc=torch.arange(n_tok + 1, dtype=torch.int32),
    )
    output = torch.zeros(n_tok, N * V, dtype=DTYPE)
    gate = torch.zeros(n_tok, N * V, dtype=DTYPE)

    routed = mla_dcp.forward_mqa_route(
        layer,
        torch.randn(n_tok, N, P + R, dtype=DTYPE),
        torch.empty(0),
        meta,  # type: ignore[arg-type]
        output,
        gate,
        n_tok,
        use_mha=False,
        shardq=None,
        mqa_q_prepared=None,
        q_dcp_replicated=None,
    )

    assert routed and layer.projection.decode_q is None
    assert events[0] == f"mqa:{(n_tok, dcp_heads, L + R)}"
    assert len(layer.projection.combined) == 1
    assert events[1:] == ([] if fuse else ["combine"])
    if fuse:
        # sigmoid(0) = 0.5 on top of the fused combine's output
        assert torch.equal(output, torch.full_like(output, 2.5))
    else:
        expected = torch.bmm(
            torch.ones(N, n_tok, L, dtype=DTYPE), layer.W_UV
        ).transpose(0, 1).reshape(n_tok, N * V) * torch.sigmoid(gate)
        assert torch.equal(output, expected.to(DTYPE))


def test_routes_leave_stock_steps_to_the_layer() -> None:
    layer = _layer(impl=_impl(dcp_world_size=2))
    layer.projection = _DecodeProjection(torch.ones(2, N, L), fuse=False)
    meta = SimpleNamespace(dcp_prefill_gather=None)
    args = (layer, torch.empty(0), torch.empty(0), meta, torch.empty(0), None)
    kw: dict[str, Any] = dict(
        use_mha=True, shardq=None, mqa_q_prepared=None, q_dcp_replicated=None
    )
    # An MHA-only step still consumes the query gathered ahead of the layer.
    assert not mla_dcp.forward_mqa_route(*args, 0, **kw)  # type: ignore[arg-type]
    assert layer.projection.decode_q is None
    assert not mla_dcp.forward_mqa_route(*args, 2, **kw)  # type: ignore[arg-type]


def test_mla_projection_defaults_keep_the_stock_path() -> None:
    projection = MLAProjection()
    layer = _layer()
    t = torch.empty(0)
    assert not projection.kv_cache_written()
    assert projection.take_decode_query(4) is None
    assert not projection.v_up_proj_combine(layer, t, t, t, None, t)
    assert not projection.gated_v_up_proj(layer, t, t, torch.ones(1))
    q = torch.randn(3, N, P + R, dtype=DTYPE)
    q_nope, q_pe = q[..., :P].transpose(0, 1), q[..., P:]
    assert projection.absorb_query(layer, q, q_nope, q_pe, False, True, None) is None


def test_mla_bmm_falls_back_to_torch_bmm() -> None:
    lhs = torch.randn(4, 5, 16, dtype=DTYPE)
    weight = torch.randn(4, 16, 32, dtype=DTYPE)
    expected = torch.bmm(lhs, weight)
    assert torch.equal(mla_bmm(lhs, weight), expected)
    out = torch.empty_like(expected)
    assert mla_bmm(lhs, weight, out=out) is out
    assert torch.equal(out, expected)


def test_weights_pre_processed_keep_the_bf16_weights(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(base_mod, "is_weights_pre_processed", lambda: True)
    monkeypatch.setattr(base_mod, "get_dcp_group", lambda: _FakeDcpGroup())
    monkeypatch.setattr(base_mod, "set_default_quant_scales", lambda *a, **k: None)
    ensured: list[bool] = []
    layer = _layer(
        dcp_q_replicate=True,
        dcp_manager=SimpleNamespace(
            device=torch.device("cpu"),
            v_up_proj_combine=lambda *_a, **_k: None,
            ensure_rocm_mailbox_workspaces=lambda: ensured.append(True),
        ),
    )
    w_uk_t = torch.randn(N, P, L, dtype=DTYPE)
    w_uv = torch.randn(N, L, V, dtype=DTYPE)
    layer.W_UK_T = nn.Parameter(w_uk_t.clone(), requires_grad=False)
    layer.W_UV = nn.Parameter(w_uv.clone(), requires_grad=False)

    layer.process_weights_after_loading()

    assert torch.equal(layer.W_UK_T, w_uk_t)  # not rebuilt from kv_b_proj
    assert torch.equal(layer.W_UK_T_dcp_qrep, _FakeDcpGroup().all_gather(w_uk_t))
    assert torch.equal(layer.W_UV_dcp, _FakeDcpGroup().all_gather(w_uv))
    # The DCP manager is built on its group's device (#413); adopting the
    # pre-processed weights leaves it alone.
    assert layer.dcp_manager.device == torch.device("cpu") and ensured == []
