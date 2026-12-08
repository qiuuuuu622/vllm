# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm._aiter_ops import rocm_aiter_ops


@pytest.mark.parametrize(
    ("on_950", "state_dtype", "num_seqs", "t_per_seq", "hv", "k", "v", "expected"),
    [
        # Below 256 seq-heads: keep AITER default
        (True, torch.float32, 16, 4, 12, 128, 128, None),
        # At / above 256 seq-heads with T > 1 on gfx950 FP32: override
        (True, torch.float32, 22, 4, 12, 128, 128, {"num_warps": 4, "num_buffers": 8}),
        (True, torch.float32, 32, 4, 12, 128, 128, {"num_warps": 4, "num_buffers": 8}),
        (True, torch.float32, 64, 3, 12, 128, 128, {"num_warps": 4, "num_buffers": 8}),
        # Single-token (T=1) does not hit fused_t_gt1
        (True, torch.float32, 32, 1, 12, 128, 128, None),
        # Non-FP32 state or non-gfx950: keep default
        (True, torch.bfloat16, 32, 4, 12, 128, 128, None),
        (False, torch.float32, 32, 4, 12, 128, 128, None),
        # Unaligned head dims: keep default
        (True, torch.float32, 32, 4, 12, 128, 64, None),
    ],
)
def test_gfx950_kda_spec_decode_config_selection(
    monkeypatch: pytest.MonkeyPatch,
    on_950: bool,
    state_dtype: torch.dtype,
    num_seqs: int,
    t_per_seq: int,
    hv: int,
    k: int,
    v: int,
    expected: dict[str, int] | None,
) -> None:
    monkeypatch.setattr("vllm.platforms.rocm.on_gfx950", lambda: on_950)
    total_tokens = num_seqs * t_per_seq
    q = torch.empty((1, total_tokens, hv, k), dtype=torch.bfloat16)
    v_t = torch.empty((1, total_tokens, hv, v), dtype=torch.bfloat16)
    cu = torch.arange(0, total_tokens + 1, t_per_seq, dtype=torch.int32)
    state = torch.empty((2, hv, v, k), dtype=state_dtype)
    got = rocm_aiter_ops._gfx950_kda_spec_decode_config(q, v_t, cu, state)
    assert got == expected


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
@pytest.mark.parametrize(("num_seqs", "t_per_seq"), [(32, 4), (64, 3)])
def test_gfx950_kda_spec_decode_override_parity_gpu(
    num_seqs: int,
    t_per_seq: int,
) -> None:
    from vllm.platforms import current_platform
    from vllm.platforms.rocm import on_gfx950

    if not current_platform.is_rocm() or not on_gfx950():
        pytest.skip("gfx950-specific KDA Gluon spec decode test")
    if not rocm_aiter_ops.is_kda_gluon_decode_available():
        pytest.skip("AITER KDA Gluon decode unavailable")

    from aiter.ops.triton.attention.kda import fused_recurrent_kda

    torch.manual_seed(17 + num_seqs)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    hv, k, v, w = 12, 128, 128, 4
    total_tokens = num_seqs * t_per_seq

    state_init = (
        torch.randn((total_tokens + 2, hv, v, k), device=device, dtype=torch.float32)
        * 0.05
    )
    conv_init = (
        torch.randn(
            (total_tokens + 2, 3 * hv * k, w - 2 + t_per_seq),
            device=device,
            dtype=dtype,
        )
        * 0.1
    )
    q = torch.randn((1, total_tokens, hv, k), device=device, dtype=dtype) * 0.1
    k_t = torch.randn((1, total_tokens, hv, k), device=device, dtype=dtype) * 0.1
    v_t = torch.randn((1, total_tokens, hv, v), device=device, dtype=dtype) * 0.1
    g = torch.randn((1, total_tokens, hv, k), device=device, dtype=dtype) * 0.5
    beta = torch.randn((1, total_tokens, hv), device=device, dtype=dtype) * 0.5
    a_log = torch.randn((hv,), device=device, dtype=torch.float32) * 0.2
    dt_bias = torch.randn((hv * k,), device=device, dtype=torch.float32) * 0.1
    conv_w = torch.randn((3, w, hv * k), device=device, dtype=torch.float32) * 0.1
    out_gate = torch.randn((1, total_tokens, hv, v), device=device, dtype=dtype) * 0.2
    norm_w = torch.ones((v,), device=device, dtype=dtype)
    cu = torch.arange(0, total_tokens + 1, t_per_seq, device=device, dtype=torch.int32)
    idx = torch.arange(1, total_tokens + 1, device=device, dtype=torch.int32).view(
        num_seqs, t_per_seq
    )
    num_acc = torch.ones((num_seqs,), device=device, dtype=torch.int32)

    st_ref, cst_ref = state_init.clone(), conv_init.clone()
    out_ref = torch.empty((1, total_tokens, hv, v), device=device, dtype=dtype)
    fused_recurrent_kda(
        q=q,
        k=k_t,
        v=v_t,
        g=g,
        beta=beta,
        A_log=a_log,
        dt_bias=dt_bias,
        lower_bound=-5.0,
        initial_state=st_ref,
        cu_seqlens=cu,
        ssm_state_indices=idx,
        num_accepted_tokens=num_acc,
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=True,
        use_beta_sigmoid_in_kernel=True,
        pad_slot_guard=True,
        conv_state=cst_ref,
        conv_weight=conv_w,
        out_gate=out_gate,
        norm_weight=norm_w,
        norm_eps=1e-6,
        out=out_ref,
    )

    st_opt, cst_opt = state_init.clone(), conv_init.clone()
    out_opt = torch.empty((1, total_tokens, hv, v), device=device, dtype=dtype)
    rocm_aiter_ops.kda_fused_recurrent_spec_decode(
        q=q,
        k=k_t,
        v=v_t,
        g=g,
        beta=beta,
        A_log=a_log,
        dt_bias=dt_bias,
        lower_bound=-5.0,
        initial_state=st_opt,
        cu_seqlens=cu,
        ssm_state_indices=idx,
        num_accepted_tokens=num_acc,
        conv_state=cst_opt,
        conv_weight=conv_w,
        out_gate=out_gate,
        norm_weight=norm_w,
        norm_eps=1e-6,
        out=out_opt,
    )
    torch.accelerator.synchronize()

    assert torch.allclose(out_opt.float(), out_ref.float(), atol=1e-3, rtol=1e-3)
    assert torch.allclose(st_opt, st_ref, atol=1e-6, rtol=1e-6)
    assert torch.equal(cst_opt, cst_ref)
