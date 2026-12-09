# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GFX950 Triton batched-GEMM kernels for MLA query absorption (`W_UK` + RoPE
concat) and value up-projection (`W_UV` + optional sigmoid output gate).

hipBLASLt's default batched-GEMM tiles (e.g. MT128x128x128) launch only one
workgroup per local head (12 CTAs on 256 CUs for Kimi-K3.1 TP8). Finer
`(head, M, N)` tiling saturates gfx950 CUs across both decode and prefill,
eliminates the block-diagonal `W_UK_T_cat` zero-padding FLOPs, and fuses the
post-attention sigmoid gate into the `W_UV` epilogue.
"""

import torch

import vllm.envs as envs
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["M"])
def _wuk_bmm_cat_pe_kernel(
    q_ptr,
    w_ptr,
    out_ptr,
    M,
    P: tl.constexpr,
    L: tl.constexpr,
    R: tl.constexpr,
    stride_qm,
    stride_qh,
    stride_qd,
    stride_wh,
    stride_wp,
    stride_wl,
    stride_om,
    stride_oh,
    stride_od,
    HAS_PE: tl.constexpr,
    R_BLOCK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_L: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    pid_h = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_l = tl.program_id(2)
    num_l_tiles = L // BLOCK_L

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = rm[:, None] < M

    if pid_l < num_l_tiles:
        rl = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)
        rp = tl.arange(0, BLOCK_P)
        acc = tl.zeros((BLOCK_M, BLOCK_L), dtype=tl.float32)
        q_ptrs = (
            q_ptr
            + rm[:, None] * stride_qm
            + pid_h * stride_qh
            + rp[None, :] * stride_qd
        )
        w_ptrs = (
            w_ptr
            + pid_h * stride_wh
            + rp[:, None] * stride_wp
            + rl[None, :] * stride_wl
        )
        for _ in range(0, P, BLOCK_P):
            q_tile = tl.load(q_ptrs, mask=m_mask, other=0.0)
            w_tile = tl.load(w_ptrs)
            acc = tl.dot(q_tile, w_tile, acc)
            q_ptrs += BLOCK_P * stride_qd
            w_ptrs += BLOCK_P * stride_wp
        o_l_ptrs = (
            out_ptr
            + rm[:, None] * stride_om
            + pid_h * stride_oh
            + rl[None, :] * stride_od
        )
        tl.store(o_l_ptrs, acc.to(out_ptr.dtype.element_ty), mask=m_mask)
    elif HAS_PE:
        rr = tl.arange(0, R_BLOCK)
        pe_mask = m_mask & (rr[None, :] < R)
        pe_ptrs = (
            q_ptr
            + rm[:, None] * stride_qm
            + pid_h * stride_qh
            + (P + rr[None, :]) * stride_qd
        )
        pe = tl.load(pe_ptrs, mask=pe_mask, other=0.0)
        o_r_ptrs = (
            out_ptr
            + rm[:, None] * stride_om
            + pid_h * stride_oh
            + (L + rr[None, :]) * stride_od
        )
        tl.store(o_r_ptrs, pe, mask=pe_mask)


@triton.jit(do_not_specialize=["M"])
def _wuv_bmm_kernel(
    a_ptr,
    b_ptr,
    g_ptr,
    out_ptr,
    M,
    K: tl.constexpr,
    V: tl.constexpr,
    stride_ah,
    stride_am,
    stride_ak,
    stride_bh,
    stride_bk,
    stride_bv,
    stride_gm,
    stride_om,
    stride_oh,
    stride_ov,
    HAS_GATE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_V: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_h = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_v = tl.program_id(2)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rv = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
    rk = tl.arange(0, BLOCK_K)
    m_mask = rm[:, None] < M
    v_mask = rv[None, :] < V

    acc = tl.zeros((BLOCK_M, BLOCK_V), dtype=tl.float32)
    a_ptrs = (
        a_ptr + pid_h * stride_ah + rm[:, None] * stride_am + rk[None, :] * stride_ak
    )
    b_ptrs = (
        b_ptr + pid_h * stride_bh + rk[:, None] * stride_bk + rv[None, :] * stride_bv
    )
    for _ in range(0, K, BLOCK_K):
        a_tile = tl.load(a_ptrs, mask=m_mask, other=0.0)
        b_tile = tl.load(b_ptrs, mask=v_mask, other=0.0)
        acc = tl.dot(a_tile, b_tile, acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    mask = m_mask & v_mask
    if HAS_GATE:
        g_ptrs = g_ptr + rm[:, None] * stride_gm + (pid_h * V + rv[None, :])
        g_val = tl.load(g_ptrs, mask=mask, other=0.0).to(tl.float32)
        # Preserve BF16 matmul rounding before the FP32 sigmoid gate so fused
        # and unfused paths stay bit-exact.
        acc = acc.to(out_ptr.dtype.element_ty).to(tl.float32) * tl.sigmoid(g_val)
    o_ptrs = (
        out_ptr + rm[:, None] * stride_om + pid_h * stride_oh + rv[None, :] * stride_ov
    )
    tl.store(o_ptrs, acc.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _sigmoid_gate_inplace_kernel(
    x_ptr,
    g_ptr,
    x_stride0,
    g_stride0,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = cols < N
    x_ptrs = x_ptr + row * x_stride0 + cols
    x = tl.load(x_ptrs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + row * g_stride0 + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(x_ptrs, (x * tl.sigmoid(g)).to(x_ptr.dtype.element_ty), mask=mask)


def apply_output_sigmoid_gate_inplace(
    out: torch.Tensor,
    gate: torch.Tensor,
) -> None:
    """Apply `out *= sigmoid(gate)` in place without materializing strided `gate`."""
    if out.shape[0] == 0:
        return
    if (
        out.is_cuda
        and gate.is_cuda
        and out.ndim == 2
        and gate.ndim == 2
        and out.shape == gate.shape
        and out.stride(-1) == 1
        and gate.stride(-1) == 1
    ):
        n = out.shape[1]
        block_n = 256
        _sigmoid_gate_inplace_kernel[(out.shape[0], triton.cdiv(n, block_n))](
            out,
            gate,
            out.stride(0),
            gate.stride(0),
            N=n,
            BLOCK_N=block_n,
            num_warps=4,
        )
        return
    out.mul_(gate.sigmoid())


def maybe_rocm_mla_wuk_bmm_cat_pe(
    mqa_q: torch.Tensor,
    w_uk_t: torch.Tensor,
    out: torch.Tensor,
) -> bool:
    """Compute `out[..., :L] = q_nope @ W_UK_T` and copy `q_pe` into `out[..., L:]`
    in one Triton launch on gfx950 BF16 decode batches."""
    if not current_platform.is_rocm() or envs.VLLM_BATCH_INVARIANT:
        return False
    from vllm.platforms.rocm import on_gfx950

    if not on_gfx950():
        return False
    if (
        not mqa_q.is_cuda
        or not w_uk_t.is_cuda
        or not out.is_cuda
        or mqa_q.dtype != torch.bfloat16
        or w_uk_t.dtype != torch.bfloat16
        or out.dtype != torch.bfloat16
        or mqa_q.ndim != 3
        or w_uk_t.ndim != 3
        or out.ndim != 3
        or mqa_q.stride(-1) != 1
        or out.stride(-1) != 1
    ):
        return False

    b, n, d_in = mqa_q.shape
    n_w, p, l_dim = w_uk_t.shape
    r = d_in - p
    if (
        not (0 < b <= 256)
        or n != n_w
        or out.shape != (b, n, l_dim + r)
        or p <= 0
        or p % 64 != 0
        or l_dim <= 0
        or l_dim % 64 != 0
        or r < 0
        or r > 128
    ):
        return False

    if b <= 64:
        bm, bl, nw = 16, 32, 2
    elif b <= 128:
        bm, bl, nw = 32, 32, 4
    elif b <= 192:
        bm, bl, nw = 32, 64, 2
    else:
        bm, bl, nw = 64, 64, 4

    has_pe = r > 0
    r_block = max(16, triton.next_power_of_2(r)) if has_pe else 16
    grid = (n, triton.cdiv(b, bm), l_dim // bl + int(has_pe))
    _wuk_bmm_cat_pe_kernel[grid](
        mqa_q,
        w_uk_t,
        out,
        b,
        P=p,
        L=l_dim,
        R=r,
        stride_qm=mqa_q.stride(0),
        stride_qh=mqa_q.stride(1),
        stride_qd=mqa_q.stride(2),
        stride_wh=w_uk_t.stride(0),
        stride_wp=w_uk_t.stride(1),
        stride_wl=w_uk_t.stride(2),
        stride_om=out.stride(0),
        stride_oh=out.stride(1),
        stride_od=out.stride(2),
        HAS_PE=has_pe,
        R_BLOCK=r_block,
        BLOCK_M=bm,
        BLOCK_L=bl,
        BLOCK_P=64,
        num_warps=nw,
        num_stages=2,
    )
    return True


def _can_use_rocm_mla_wuv_bmm(
    x: torch.Tensor,
    w_uv: torch.Tensor,
) -> bool:
    if not current_platform.is_rocm() or envs.VLLM_BATCH_INVARIANT:
        return False
    from vllm.platforms.rocm import on_gfx950

    if not on_gfx950():
        return False
    if (
        not x.is_cuda
        or not w_uv.is_cuda
        or x.dtype != torch.bfloat16
        or w_uv.dtype != torch.bfloat16
        or x.ndim != 3
        or w_uv.ndim != 3
    ):
        return False
    n, b, k = x.shape
    n_w, k_w, v = w_uv.shape
    return (
        b > 0
        and n == n_w
        and k == k_w
        and k % 128 == 0
        and 0 < v <= 256
        and v % 32 == 0
    )


def _select_wuv_tile(n: int, b: int, v: int) -> tuple[int, int, int, int]:
    """Return `(block_m, block_v, block_k, num_warps)` for `_wuv_bmm_kernel`."""
    if n >= 48:
        if b <= 64:
            return 16, 64 if v >= 64 else 32, 128, 4
        if b <= 2048:
            return 64, 64 if v >= 64 else 32, 64, 4
        return 64, 128 if v >= 128 else 64, 64, 8
    if b <= 128:
        return 16, 32, 128, 2
    if b <= 256:
        return 16, 64 if v >= 64 else 32, 128, 4
    if b <= 2048:
        return 64, 64 if v >= 64 else 32, 64, 4
    return 64, 128 if v >= 128 else 64, 64, 8


def warm_rocm_mla_wuv_bmm(
    w_uv: torch.Tensor,
    *,
    dcp_world_size: int = 1,
    has_gate: bool = False,
) -> None:
    """Eagerly compile all `(BLOCK_M, BLOCK_V, BLOCK_K, num_warps, HAS_GATE)`
    variants of `_wuv_bmm_kernel` reachable by `w_uv` on gfx950.

    Uses tiny `b=1` scratch buffers against `w_uv`'s real layout strides;
    `_wuv_bmm_kernel` marks `M` as `do_not_specialize` and all live stride
    dimensions (`K % 128 == 0`, `V % 32 == 0`) share the `% 16 == 0` / `== 1`
    specialization class.
    """
    if not current_platform.is_rocm() or envs.VLLM_BATCH_INVARIANT:
        return
    from vllm.platforms.rocm import on_gfx950

    if not on_gfx950():
        return
    if (
        not w_uv.is_cuda
        or w_uv.dtype != torch.bfloat16
        or w_uv.ndim != 3
        or w_uv.shape[1] % 128 != 0
        or not (0 < w_uv.shape[2] <= 256)
        or w_uv.shape[2] % 32 != 0
    ):
        return

    n, k, v = w_uv.shape
    dev = w_uv.device
    x = torch.zeros((n, 1, k), dtype=torch.bfloat16, device=dev)
    out = torch.empty((1, n, v), dtype=torch.bfloat16, device=dev)
    gate = (
        torch.zeros((1, n * v), dtype=torch.bfloat16, device=dev) if has_gate else None
    )

    seen: set[tuple[int, int, int, int, bool]] = set()
    gate_modes = (False, True) if has_gate else (False,)
    head_counts = [n]
    if dcp_world_size > 1:
        head_counts.append(n * dcp_world_size)

    for heads in head_counts:
        sample_bs = (1, 65, 2049) if heads >= 48 else (1, 129, 257, 2049)
        for sample_b in sample_bs:
            bm, bv, bk, nw = _select_wuv_tile(heads, sample_b, v)
            for use_gate in gate_modes:
                if use_gate and heads != n:
                    continue
                key = (bm, bv, bk, nw, use_gate)
                if key in seen:
                    continue
                seen.add(key)
                g_ptr = gate if (use_gate and gate is not None) else out
                g_stride0 = gate.stride(0) if (use_gate and gate is not None) else 0
                grid = (n, 1, triton.cdiv(v, bv))
                _wuv_bmm_kernel[grid](
                    x,
                    w_uv,
                    g_ptr,
                    out,
                    1,
                    K=k,
                    V=v,
                    stride_ah=x.stride(0),
                    stride_am=x.stride(1),
                    stride_ak=x.stride(2),
                    stride_bh=w_uv.stride(0),
                    stride_bk=w_uv.stride(1),
                    stride_bv=w_uv.stride(2),
                    stride_gm=g_stride0,
                    stride_om=out.stride(0),
                    stride_oh=out.stride(1),
                    stride_ov=out.stride(2),
                    HAS_GATE=use_gate,
                    BLOCK_M=bm,
                    BLOCK_V=bv,
                    BLOCK_K=bk,
                    num_warps=nw,
                    num_stages=2,
                )


def maybe_rocm_mla_wuv_bmm(
    x: torch.Tensor,
    w_uv: torch.Tensor,
    out: torch.Tensor,
    output_gate: torch.Tensor | None = None,
) -> bool:
    """Compute `out[b, n, v] = (x[n, b, :] @ w_uv[n, :, v]) * sigmoid(gate)`
    on gfx950 BF16 across decode and prefill batch sizes."""
    if not _can_use_rocm_mla_wuv_bmm(x, w_uv):
        return False

    n, b, k = x.shape
    _, _, v = w_uv.shape
    if (
        not out.is_cuda
        or out.dtype != torch.bfloat16
        or out.ndim != 3
        or out.shape != (b, n, v)
        or out.stride(-1) != 1
    ):
        return False

    has_gate = output_gate is not None
    if has_gate:
        assert output_gate is not None
        if (
            not output_gate.is_cuda
            or output_gate.dtype != torch.bfloat16
            or output_gate.ndim != 2
            or output_gate.shape != (b, n * v)
            or output_gate.stride(-1) != 1
        ):
            return False
        g_ptr = output_gate
        g_stride0 = output_gate.stride(0)
    else:
        g_ptr = out
        g_stride0 = 0

    bm, bv, bk, nw = _select_wuv_tile(n, b, v)

    grid = (n, triton.cdiv(b, bm), triton.cdiv(v, bv))
    _wuv_bmm_kernel[grid](
        x,
        w_uv,
        g_ptr,
        out,
        b,
        K=k,
        V=v,
        stride_ah=x.stride(0),
        stride_am=x.stride(1),
        stride_ak=x.stride(2),
        stride_bh=w_uv.stride(0),
        stride_bk=w_uv.stride(1),
        stride_bv=w_uv.stride(2),
        stride_gm=g_stride0,
        stride_om=out.stride(0),
        stride_oh=out.stride(1),
        stride_ov=out.stride(2),
        HAS_GATE=has_gate,
        BLOCK_M=bm,
        BLOCK_V=bv,
        BLOCK_K=bk,
        num_warps=nw,
        num_stages=2,
    )
    return True


def maybe_rocm_mla_bmm(
    lhs: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Drop-in `(N, B, K) @ (N, K, V) -> (N, B, V)` dispatch for `mla_bmm`."""
    if not _can_use_rocm_mla_wuv_bmm(lhs, weight):
        return None
    if out is None:
        out = lhs.new_empty((lhs.shape[0], lhs.shape[1], weight.shape[2]))
    if maybe_rocm_mla_wuv_bmm(lhs, weight, out.transpose(0, 1)):
        return out
    return None
