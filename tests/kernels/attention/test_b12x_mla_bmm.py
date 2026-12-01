# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import pytest
import torch

from vllm.config.kernel import KernelConfig
from vllm.model_executor.layers.attention import b12x_mla_bmm
from vllm.model_executor.layers.attention.b12x_mla_bmm import (
    B12xMxfp8BmmWeight,
    can_use_b12x_mla_mxfp8_bmm,
    clear_b12x_mla_bmm_plan_cache,
    mla_bmm,
    pack_and_store_mla_mxfp8_weight,
    slice_mla_bmm_weight,
)


def _has_sm120_b12x() -> bool:
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability()
    if major != 12:
        return False
    try:
        from b12x import gemm

        return bool(hasattr(gemm, "prepare_bmm") and gemm.is_bmm_supported())
    except Exception:
        return False


def test_can_use_disabled_by_default():
    assert KernelConfig().mla_kv_b_proj_mxfp8 is False
    assert not can_use_b12x_mla_mxfp8_bmm(
        enabled=KernelConfig().mla_kv_b_proj_mxfp8,
        device=torch.device("cuda:0"),
        act_dtype=torch.bfloat16,
        num_heads=8,
        qk_nope_head_dim=192,
        kv_lora_rank=512,
        v_head_dim=256,
        q_pad_num_heads=None,
    )


def test_mla_bmm_bf16_dispatch():
    lhs = torch.randn(4, 5, 16, dtype=torch.bfloat16)
    weight = torch.randn(4, 16, 32, dtype=torch.bfloat16)
    expected = torch.bmm(lhs, weight)
    torch.testing.assert_close(mla_bmm(lhs, weight), expected)
    out = torch.empty_like(expected)
    assert mla_bmm(lhs, weight, out=out) is out
    torch.testing.assert_close(out, expected)


def test_pack_dcp_zero_copy_slice_and_reload_pointer_stability(monkeypatch):
    prepared_instances: dict[tuple[int, int, int, str], _FakePreparedBmm] = {}
    run_calls: list[tuple[int, tuple[int, ...], tuple[int, ...]]] = []

    class _FakePreparedBmm:
        def __init__(self, *, batch: int, in_features: int, out_features: int, b_major):
            self.batch = batch
            self.in_features = in_features
            self.out_features = out_features
            self.b_major = b_major
            self.closed = False

        def run(self, lhs, rhs, out):
            run_calls.append((self.batch, tuple(lhs.shape), tuple(rhs[0].shape)))
            return out.zero_()

        def close(self):
            self.closed = True

    class _FakeGemm:
        @staticmethod
        def quantize_bmm_mxfp8_weight(weight, *, b_major):
            phys = (
                weight.contiguous()
                if b_major == "n"
                else weight.transpose(1, 2).contiguous()
            )
            vals = phys.to(torch.float8_e4m3fn)
            scales = torch.full(
                (phys.shape[0], phys.shape[1], phys.shape[2] // 32),
                127,
                dtype=torch.uint8,
            ).view(torch.float8_e8m0fnu)
            return vals, scales

        @staticmethod
        def prepare_bmm(*, batch, in_features, out_features, b_major, device):
            del device
            key = (batch, in_features, out_features, b_major)
            inst = prepared_instances.get(key)
            if inst is None:
                inst = _FakePreparedBmm(
                    batch=batch,
                    in_features=in_features,
                    out_features=out_features,
                    b_major=b_major,
                )
                prepared_instances[key] = inst
            return inst

    class _FakeDcpGroup:
        rank_in_group = 1
        world_size = 2

        @staticmethod
        def all_gather(tensor, dim=0):
            assert tensor.dtype == torch.uint8
            return torch.cat((tensor, tensor), dim=dim)

    clear_b12x_mla_bmm_plan_cache()
    monkeypatch.setattr(b12x_mla_bmm, "get_b12x_gemm", lambda: _FakeGemm)
    monkeypatch.setattr(b12x_mla_bmm, "_normalize_device", lambda dev: (dev, 0))

    try:
        mod = torch.nn.Module()
        w1 = torch.randn(8, 512, 256, dtype=torch.bfloat16)
        pack_and_store_mla_mxfp8_weight(
            mod,
            local_attr="W_UV_mxfp8",
            dcp_attr="W_UV_dcp_mxfp8",
            weight_bf16=w1,
            b_major="k",
            dcp_group=_FakeDcpGroup(),
        )
        dcp_w = mod.W_UV_dcp_mxfp8
        local_w = mod.W_UV_mxfp8
        assert isinstance(dcp_w, B12xMxfp8BmmWeight)
        assert isinstance(local_w, B12xMxfp8BmmWeight)
        assert dcp_w.shape == (16, 512, 256)
        assert local_w.shape == (8, 512, 256)
        assert dcp_w.prepared is prepared_instances[(16, 512, 256, "k")]
        assert local_w.prepared is prepared_instances[(8, 512, 256, "k")]
        # Local weight aliases the DCP weight storage with zero copy.
        assert (
            local_w.values.untyped_storage().data_ptr()
            == dcp_w.values.untyped_storage().data_ptr()
        )
        assert local_w.values.data_ptr() == dcp_w.values[8:16].data_ptr()

        sliced = slice_mla_bmm_weight(dcp_w, 8, 16)
        assert isinstance(sliced, B12xMxfp8BmmWeight)
        assert sliced.shape == (8, 512, 256)
        assert sliced.prepared is local_w.prepared
        assert sliced.values.data_ptr() == local_w.values.data_ptr()

        # mla_bmm delegates directly to PreparedBmm.run.
        lhs = torch.randn(8, 4, 512, dtype=torch.bfloat16)
        out = mla_bmm(lhs, sliced)
        assert out.shape == (8, 4, 256)
        assert run_calls == [(8, (8, 4, 512), (8, 256, 512))]

        # Reload preserves both DCP and local storage pointers and object identity.
        dcp_v_ptr = dcp_w.values.data_ptr()
        dcp_s_ptr = dcp_w.scales.data_ptr()
        w2 = torch.randn(8, 512, 256, dtype=torch.bfloat16)
        pack_and_store_mla_mxfp8_weight(
            mod,
            local_attr="W_UV_mxfp8",
            dcp_attr="W_UV_dcp_mxfp8",
            weight_bf16=w2,
            b_major="k",
            dcp_group=_FakeDcpGroup(),
        )
        assert mod.W_UV_dcp_mxfp8 is dcp_w
        assert mod.W_UV_mxfp8 is local_w
        assert mod.W_UV_dcp_mxfp8.values.data_ptr() == dcp_v_ptr
        assert mod.W_UV_dcp_mxfp8.scales.data_ptr() == dcp_s_ptr
    finally:
        clear_b12x_mla_bmm_plan_cache()
        assert all(inst.closed for inst in prepared_instances.values())


@pytest.mark.skipif(not _has_sm120_b12x(), reason="Requires SM120 GPU with b12x")
@pytest.mark.parametrize(
    "b_major,k,n",
    [("n", 192, 512), ("k", 512, 256)],
)
def test_sm120_mla_bmm_accuracy_and_cudagraph(b_major, k, n):
    mod = torch.nn.Module()
    weight = torch.randn(64, k, n, device="cuda", dtype=torch.bfloat16) * 0.1
    pack_and_store_mla_mxfp8_weight(
        mod,
        local_attr="w_mxfp8",
        dcp_attr="w_dcp_mxfp8",
        weight_bf16=weight,
        b_major=b_major,
        dcp_group=None,
    )
    w_packed = mod.w_mxfp8
    assert isinstance(w_packed, B12xMxfp8BmmWeight)

    for m in (1, 16, 44, 64, 96, 128):
        lhs_t = torch.randn(m, 64, k, device="cuda", dtype=torch.bfloat16)
        out_t = torch.empty(m, 64, n, device="cuda", dtype=torch.bfloat16)
        mla_bmm(lhs_t.transpose(0, 1), w_packed, out=out_t.transpose(0, 1))
        ref = torch.bmm(lhs_t.transpose(0, 1), weight).transpose(0, 1)
        cos = torch.nn.functional.cosine_similarity(
            out_t.float().reshape(-1), ref.float().reshape(-1), dim=0
        )
        assert cos.item() > 0.997, f"b_major={b_major} m={m} cos={cos.item()}"

    # Verify CUDA graph capture + replay on a side stream (dcp.py overlap pattern).
    m = 96
    lhs_buf = torch.zeros(m, 64, k, device="cuda", dtype=torch.bfloat16)
    out_buf = torch.empty(64, m, n, device="cuda", dtype=torch.bfloat16)
    side_stream = torch.cuda.Stream()
    ev_fork = torch.cuda.Event()
    ev_join = torch.cuda.Event()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        main = torch.cuda.current_stream()
        ev_fork.record(main)
        side_stream.wait_event(ev_fork)
        with torch.cuda.stream(side_stream):
            mla_bmm(lhs_buf.transpose(0, 1), w_packed, out=out_buf)
            ev_join.record(side_stream)
        main.wait_event(ev_join)

    fresh = torch.randn_like(lhs_buf)
    lhs_buf.copy_(fresh)
    graph.replay()
    torch.accelerator.synchronize()
    ref = torch.bmm(fresh.transpose(0, 1), weight)
    cos = torch.nn.functional.cosine_similarity(
        out_buf.float().reshape(-1), ref.float().reshape(-1), dim=0
    )
    assert cos.item() > 0.997
