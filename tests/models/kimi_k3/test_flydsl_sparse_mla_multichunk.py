# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for multi-chunk (>16 heads) FlyDSL sparse MLA dispatch on ROCm."""

import importlib
import sys
import types
from unittest.mock import patch

import torch

from vllm._aiter_ops import rocm_aiter_ops


def _load_flydsl_sparse_mla(monkeypatch):
    """Import flydsl_sparse_mla without requiring a live FlyDSL installation."""
    gfx_mod_name = "vllm.models.kimi_k3.amd.ops.flydsl_sparse_mla_gfx950"
    kern_mod_name = "vllm.v1.attention.ops.flydsl_kernels"
    target_name = "vllm.models.kimi_k3.amd.ops.flydsl_sparse_mla"
    if gfx_mod_name not in sys.modules:
        fake_gfx = types.ModuleType(gfx_mod_name)
        fake_gfx.KV_LORA_RANK = 512  # type: ignore[attr-defined]
        fake_gfx.MAX_HEADS = 16  # type: ignore[attr-defined]
        fake_gfx.QK_ROPE_HEAD_DIM = 64  # type: ignore[attr-defined]
        fake_gfx.RECORD_BYTES = 656  # type: ignore[attr-defined]
        fake_gfx.build_sparse_mla_fp8ds_module = lambda *a, **kw: None  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, gfx_mod_name, fake_gfx)
    if kern_mod_name not in sys.modules:
        fake_kern = types.ModuleType(kern_mod_name)
        fake_kern._run_compiled = lambda *a, **kw: None  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, kern_mod_name, fake_kern)
    monkeypatch.delitem(sys.modules, target_name, raising=False)
    return importlib.import_module(target_name)


def test_flydsl_sparse_mla_supports_over_16_heads_and_chunks_launch(
    monkeypatch,
) -> None:
    mod = _load_flydsl_sparse_mla(monkeypatch)
    q = torch.zeros(4, 20, 576, dtype=torch.bfloat16)
    kv = torch.zeros(8, 1, 656, dtype=torch.uint8)
    indptr = torch.arange(5, dtype=torch.int32)
    indices = torch.zeros(4, dtype=torch.int32)
    out = torch.zeros(4, 20, 512, dtype=torch.bfloat16)
    calls: list[tuple[int, int, int, tuple[int, ...], tuple[int, ...]]] = []

    def fake_get_launcher(chunk_h: int, has_invalid: bool, return_lse: bool):
        return (chunk_h, has_invalid, return_lse)

    def fake_run_compiled(
        launcher,
        q_chunk,
        _kv,
        _indices,
        _indptr,
        out_chunk,
        lse_dst,
        _num_tokens,
        _stride_q,
        stride_qh,
        _stride_o,
        stride_oh,
        _c_log2,
        _idx_bytes,
        _stream,
    ):
        chunk_h = launcher[0]
        calls.append(
            (chunk_h, stride_qh, stride_oh, tuple(q_chunk.shape), tuple(lse_dst.shape))
        )
        base_idx = 0 if len(calls) == 1 else 16
        for h in range(chunk_h):
            out_chunk[:, h, :] = float(base_idx + h + 1)
            if launcher[2]:
                lse_dst[:, h] = float(base_idx + h + 100)

    with (
        patch.object(torch.Tensor, "is_cuda", property(lambda self: True)),
        patch.object(torch.accelerator, "current_device_index", return_value=0),
        patch.object(mod, "_is_gfx950", return_value=True),
        patch.object(mod, "_get_launcher", side_effect=fake_get_launcher),
        patch.object(mod, "_run_compiled", side_effect=fake_run_compiled),
        patch.object(torch.cuda, "current_stream", return_value=None),
    ):
        assert mod.flydsl_sparse_mla_fp8ds_supported(q, kv, indptr, indices, out=out)
        res_out, res_lse = mod.flydsl_sparse_mla_fp8ds_fwd(
            q, kv, indptr, indices, 0.125, has_invalid=False, out=out, return_lse=True
        )

    assert [c[0] for c in calls] == [16, 4]
    assert calls[0][3] == (4, 16, 576) and calls[0][4] == (4, 16)
    assert calls[1][3] == (4, 4, 576) and calls[1][4] == (4, 4)
    assert res_out is out
    assert res_lse is not None and res_lse.shape == (4, 20)
    for h in range(20):
        assert torch.all(res_out[:, h, :] == float(h + 1))
        assert torch.all(res_lse[:, h] == float(h + 100))


def test_aiter_ops_tracks_compiled_chunk_heads_under_graph_capture() -> None:
    q = torch.zeros(256, 96, 576, dtype=torch.bfloat16)
    kv = torch.zeros(8, 1, 656, dtype=torch.uint8)
    o = torch.zeros(256, 96, 512, dtype=torch.bfloat16)
    indptr = torch.arange(257, dtype=torch.int32)
    indices = torch.zeros(256, dtype=torch.int32)
    called: list[bool] = []

    def fake_supported(*_args, **_kwargs) -> bool:
        return True

    def fake_fwd(*_args, **_kwargs):
        called.append(True)
        return o, torch.zeros(256, 96, dtype=torch.float32)

    saved = set(rocm_aiter_ops._FLYDSL_SPARSE_MLA_COMPILED)
    try:
        rocm_aiter_ops._FLYDSL_SPARSE_MLA_COMPILED.clear()
        rocm_aiter_ops._FLYDSL_SPARSE_MLA_COMPILED.add((16, False, True))
        with (
            patch.object(rocm_aiter_ops, "_FLYDSL_SPARSE_MLA", True),
            patch.object(rocm_aiter_ops, "_AITER_ENABLED", True),
            patch.object(rocm_aiter_ops, "_FLYDSL_SPARSE_MLA_MIN_TOKENS", 160),
            patch.object(
                rocm_aiter_ops,
                "_flydsl_sparse_mla_ops",
                return_value=(fake_supported, fake_fwd),
            ),
            patch.object(
                torch.cuda, "is_current_stream_capturing", return_value=True
            ),
        ):
            # 96 heads only requires chunk size 16, which is already compiled.
            handled, lse = rocm_aiter_ops._flydsl_sparse_mla_fwd(
                q, kv, o, 0.125, indptr, indices, 512, 64, False, True
            )
            assert handled is True and lse is not None and len(called) == 1
    finally:
        rocm_aiter_ops._FLYDSL_SPARSE_MLA_COMPILED.clear()
        rocm_aiter_ops._FLYDSL_SPARSE_MLA_COMPILED.update(saved)
