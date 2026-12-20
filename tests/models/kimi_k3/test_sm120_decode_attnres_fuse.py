# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for SM120 CUDA-Graph-safe decode Split-D AttnRes + MXFP8 fuse."""

from __future__ import annotations

import ast
import pathlib
from types import SimpleNamespace

import pytest
import torch

REPO = pathlib.Path(__file__).resolve().parents[3]
ATTN_RES_PY = REPO / "vllm/models/kimi_k3/nvidia/ops/attn_res.py"
MODEL_PY = REPO / "vllm/models/kimi_k3/nvidia/model.py"
KDA_PY = REPO / "vllm/models/kimi_k3/nvidia/kda.py"
DSA_PY = REPO / "vllm/models/kimi_k3/nvidia/dsa.py"
MLA_PY = REPO / "vllm/model_executor/layers/mla.py"
DECODE_GEMV_PY = REPO / "vllm/model_executor/kernels/linear/decode_gemv.py"
WARMUP_PY = REPO / "vllm/model_executor/warmup/kimi_k3_triton_warmup.py"
ENVS_PY = REPO / "vllm/envs.py"
COMPILE_FACTORS_PY = REPO / "vllm/envs_compile_factors.py"
L0_SCRIPT = REPO / "scripts/verify_sm120_decode_attnres_fuse.py"

HIDDEN_SIZE = 7168
K_TILES = HIDDEN_SIZE // 128  # 56


def _mxfp8_b12x_128_cpu(vals_f32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact CPU mirror of mxfp8_activation._mxfp8_quantize_b12x_128."""
    n_rows = vals_f32.shape[0]
    vals_g = vals_f32.reshape(n_rows, 4, 32)
    amax = vals_g.abs().amax(dim=-1)
    scaled = amax * (1.0 / 448.0)
    bits = scaled.view(torch.int32)
    mant = bits & 0x7FFFFF
    bits = torch.where(mant != 0, (bits + 0x800000) & 0x7F800000, bits)
    sf = ((bits >> 23) & 0xFF).to(torch.int32)
    sf = torch.where(amax == 0.0, torch.full_like(sf, 127), sf)
    inv_bits = torch.where(
        (sf == 0) | (sf >= 255), torch.zeros_like(sf), (254 - sf) << 23
    ).to(torch.int32)
    inv_scale = inv_bits.view(torch.float32)
    codes_g = (vals_g * inv_scale[..., None]).to(torch.float8_e4m3fn).view(torch.uint8)
    return codes_g.reshape(n_rows, 128), sf.to(torch.uint8)


def _ref_mxfp8_standalone(
    x: torch.Tensor, *, m_pad: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact reference for F8_128x4 swizzled codes/scales + Humming packed i32."""
    num_tokens, width = x.shape
    m_tiles = (m_pad + 127) // 128 if m_pad > 0 else 0
    k_tiles = width // 128
    vals = torch.zeros((m_tiles * 128, width), dtype=torch.float32)
    if num_tokens > 0:
        vals[:num_tokens] = x.to(torch.bfloat16).to(torch.float32)
    codes_all, sf_all = _mxfp8_b12x_128_cpu(vals.view(-1, 128))
    codes = codes_all.view(-1, width)[:m_pad].contiguous().view(torch.float8_e4m3fn)
    sf_u8 = sf_all.view(m_tiles * 128, k_tiles * 4)
    linear_scales_i32 = sf_u8[:num_tokens].contiguous().view(torch.int32)
    if m_tiles * 128 > m_pad:
        sf_u8[m_pad:] = 127
    swizzled = (
        sf_u8.view(m_tiles, 4, 32, k_tiles, 4)
        .permute(0, 3, 2, 1, 4)
        .contiguous()
        .view(-1)
    )
    return codes, swizzled, linear_scales_i32


def _ref_direct_attn_res(
    prefix: torch.Tensor,
    delta: torch.Tensor | None,
    blocks: torch.Tensor,
    norm_weight: torch.Tensor,
    qk_weight: torch.Tensor,
    output_norm_weight: torch.Tensor | None,
    *,
    num_blocks: int,
    eps: float,
    output_norm_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Direct FP32 reference computing `||mixed||^2` directly from `mixed`."""
    updated = (
        (prefix.float() + delta.float()).to(torch.bfloat16)
        if delta is not None
        else prefix.clone()
    )
    if num_blocks == 0:
        mixed = updated.float()
    else:
        sources = torch.cat(
            [blocks[:, :num_blocks, :].float(), updated.unsqueeze(1).float()], dim=1
        )  # [B, nb+1, H]
        q = norm_weight.float() * qk_weight.float()
        ss = (sources * sources).sum(dim=-1)
        dot = (sources * q).sum(dim=-1)
        logits = dot * torch.rsqrt(ss * (1.0 / HIDDEN_SIZE) + eps)
        w = torch.softmax(logits, dim=-1)
        mixed = (w.unsqueeze(-1) * sources).sum(dim=1)
    if output_norm_weight is not None:
        mixed_sq = (mixed * mixed).sum(dim=-1)
        out_rstd = torch.rsqrt(mixed_sq * (1.0 / HIDDEN_SIZE) + output_norm_eps)
        out = (mixed * out_rstd.unsqueeze(-1) * output_norm_weight.float()).to(
            torch.bfloat16
        )
        return out, updated, mixed_sq
    return mixed.to(torch.bfloat16), updated, None


def _cpu_mirror_split_d_attn_res(
    prefix: torch.Tensor,
    delta: torch.Tensor | None,
    blocks: torch.Tensor,
    norm_weight: torch.Tensor,
    qk_weight: torch.Tensor,
    output_norm_weight: torch.Tensor | None,
    *,
    num_blocks: int,
    num_splits: int,
    eps: float,
    output_norm_eps: float,
    m_pad: int | None = None,
    fuse_mxfp8: bool = True,
    emit_humming: bool = True,
):
    """Exact CPU mirror of Pass 1 + Pass 2 Split-D Gram-matrix AttnRes kernels,
    also tracking every written byte offset to prove strict cross-CTA disjointness."""
    num_tokens, hidden = prefix.shape
    assert hidden == HIDDEN_SIZE
    assert K_TILES % num_splits == 0
    d_split = hidden // num_splits
    k_tiles_per_split = d_split // 128
    k_step = 256
    assert d_split % k_step == 0

    eff_m_pad = num_tokens if m_pad is None else m_pad
    m_tiles = (eff_m_pad + 127) // 128 if eff_m_pad > 0 else 0
    apply_norm = output_norm_weight is not None
    num_sources = num_blocks + 1

    # Pass 1: per-(row, split) Gram matrix (exact BF16xBF16->FP32) + dot
    updated = (
        (prefix.float() + delta.float()).to(torch.bfloat16)
        if delta is not None
        else prefix.clone()
    )
    ws_gram = torch.zeros((num_tokens, num_splits, 16, 16), dtype=torch.float32)
    ws_dot = torch.zeros((num_tokens, num_splits, 16), dtype=torch.float32)
    ws_ss = torch.zeros((num_tokens, num_splits, 16), dtype=torch.float32)
    ws_ss0 = torch.zeros((num_tokens, num_splits), dtype=torch.float32)

    q_full = norm_weight.float() * qk_weight.float()
    for row in range(num_tokens):
        for sp in range(num_splits):
            c0 = sp * d_split
            c1 = c0 + d_split
            p_chunk = updated[row, c0:c1]
            if num_blocks > 0:
                v_all = torch.zeros((16, d_split), dtype=torch.bfloat16)
                v_all[:num_blocks] = blocks[row, :num_blocks, c0:c1]
                v_all[num_blocks] = p_chunk
                v_f32 = v_all.float()
                ws_dot[row, sp] = (v_f32 * q_full[c0:c1]).sum(dim=-1)
                if apply_norm:
                    # Exact BF16 x BF16 -> FP32 matmul (mirrors Tensor Core tl.dot)
                    ws_gram[row, sp] = v_all.float() @ v_all.float().T
                else:
                    ws_ss[row, sp] = (v_f32 * v_f32).sum(dim=-1)
            elif apply_norm:
                ws_ss0[row, sp] = (p_chunk.float() ** 2).sum()

    # Pass 2: reduce workspace, recover Gram mixed_sq & weights, store outputs
    output = torch.empty((num_tokens, hidden), dtype=torch.bfloat16)
    mixed_sq_out = torch.empty((num_tokens,), dtype=torch.float32)
    codes_full = torch.full((eff_m_pad, hidden), 0xEE, dtype=torch.uint8)
    scales_u8 = torch.full((m_tiles * K_TILES * 512,), 0xEE, dtype=torch.uint8)
    linear_scales_u8 = torch.full((num_tokens, K_TILES * 4), 0xEE, dtype=torch.uint8)
    code_writes = torch.zeros((eff_m_pad, hidden), dtype=torch.int32)
    scale_writes = torch.zeros((m_tiles * K_TILES * 512,), dtype=torch.int32)
    humming_writes = torch.zeros((num_tokens, K_TILES * 4), dtype=torch.int32)

    for row in range(num_tokens):
        if num_blocks > 0:
            dot_acc = ws_dot[row].sum(dim=0)
            if apply_norm:
                g_acc = ws_gram[row].sum(dim=0)
                ss_acc = torch.diagonal(g_acc)
            else:
                g_acc = None
                ss_acc = ws_ss[row].sum(dim=0)
            rstd = torch.rsqrt(ss_acc * (1.0 / HIDDEN_SIZE) + eps)
            logits = dot_acc * rstd
            logits[num_sources:] = -float("inf")
            max_l = logits.max()
            exp_l = torch.zeros(16, dtype=torch.float32)
            exp_l[:num_sources] = torch.exp(logits[:num_sources] - max_l)
            w = exp_l / exp_l.sum()
            if apply_norm:
                assert g_acc is not None
                mixed_sq = torch.clamp((g_acc * (w[:, None] * w[None, :])).sum(), min=0)
                mixed_sq_out[row] = mixed_sq
                out_rstd = torch.rsqrt(mixed_sq * (1.0 / HIDDEN_SIZE) + output_norm_eps)
            else:
                out_rstd = torch.tensor(1.0, dtype=torch.float32)
            w_blocks = w[:num_blocks]
            w_prefix = w[num_blocks]
        else:
            if apply_norm:
                ss0_total = ws_ss0[row].sum()
                mixed_sq_out[row] = ss0_total
                out_rstd = torch.rsqrt(
                    ss0_total * (1.0 / HIDDEN_SIZE) + output_norm_eps
                )
            else:
                out_rstd = torch.tensor(1.0, dtype=torch.float32)
            w_blocks = None
            w_prefix = None

        m_tile = row // 128
        r4 = (row % 128) // 32
        r32 = row % 32
        for sp in range(num_splits):
            for k_off in range(0, d_split, k_step):
                c0 = sp * d_split + k_off
                c1 = c0 + k_step
                p_val = updated[row, c0:c1].float()
                if num_blocks > 0:
                    assert w_blocks is not None and w_prefix is not None
                    v_b = blocks[row, :num_blocks, c0:c1].float()
                    mixed = (w_blocks[:, None] * v_b).sum(dim=0) + w_prefix * p_val
                else:
                    mixed = p_val
                if apply_norm:
                    assert output_norm_weight is not None
                    out_f32 = mixed * out_rstd * output_norm_weight[c0:c1].float()
                else:
                    out_f32 = mixed
                out_bf16 = out_f32.to(torch.bfloat16)
                output[row, c0:c1] = out_bf16
                if fuse_mxfp8:
                    codes, sf = _mxfp8_b12x_128_cpu(out_bf16.float().view(2, 128))
                    codes_full[row, c0:c1] = codes.reshape(k_step)
                    code_writes[row, c0:c1] += 1
                    kt_base = sp * k_tiles_per_split + (k_off // 128)
                    for kt_l in range(2):
                        s_base = (m_tile * K_TILES + kt_base + kt_l) * 512 + (
                            r32 * 16 + r4 * 4
                        )
                        scales_u8[s_base : s_base + 4] = sf[kt_l]
                        scale_writes[s_base : s_base + 4] += 1
                        if emit_humming:
                            h_base = (kt_base + kt_l) * 4
                            linear_scales_u8[row, h_base : h_base + 4] = sf[kt_l]
                            humming_writes[row, h_base : h_base + 4] += 1

    # Single padding CTA per split (pid_m == num_tokens) when m_tiles * 128 > num_tokens
    if fuse_mxfp8 and m_tiles * 128 > num_tokens:
        m_tile_last = (eff_m_pad - 1) // 128
        base_row = m_tile_last * 128
        for sp in range(num_splits):
            for kt_i in range(k_tiles_per_split):
                kt_abs = sp * k_tiles_per_split + kt_i
                for local_r in range(128):
                    if base_row + local_r >= num_tokens:
                        r4_p = local_r // 32
                        r32_p = local_r % 32
                        s_base = (m_tile_last * K_TILES + kt_abs) * 512 + (
                            r32_p * 16 + r4_p * 4
                        )
                        scales_u8[s_base : s_base + 4] = 127
                        scale_writes[s_base : s_base + 4] += 1
            for pad_r in range(num_tokens, eff_m_pad):
                c0 = sp * d_split
                c1 = c0 + d_split
                codes_full[pad_r, c0:c1] = 0
                code_writes[pad_r, c0:c1] += 1

    return (
        output,
        updated,
        mixed_sq_out if apply_norm else None,
        codes_full.view(torch.float8_e4m3fn),
        scales_u8,
        linear_scales_u8.view(torch.int32),
        code_writes,
        scale_writes,
        humming_writes,
    )


def _extract_fn(path: pathlib.Path, fn_name: str, ns: dict):
    tree = ast.parse(path.read_text(), filename=str(path))
    fn_node = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == fn_name
    )
    mod = ast.Module(body=[fn_node], type_ignores=[])
    ast.fix_missing_locations(mod)
    exec(compile(mod, str(path), "exec"), ns)
    return ns[fn_name]


def _extract_method(path: pathlib.Path, class_name: str, method_name: str, ns: dict):
    tree = ast.parse(path.read_text(), filename=str(path))
    cls_node = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name
    )
    fn_node = next(
        n
        for n in cls_node.body
        if isinstance(n, ast.FunctionDef) and n.name == method_name
    )
    mod = ast.Module(body=[fn_node], type_ignores=[])
    ast.fix_missing_locations(mod)
    exec(compile(mod, str(path), "exec"), ns)
    return ns[method_name]


@pytest.mark.parametrize("num_blocks", [0, 1, 2, 4, 8])
@pytest.mark.parametrize("num_splits", [14, 28])
@pytest.mark.parametrize("apply_output_norm", [True, False])
def test_gram_matrix_output_rstd_and_split_d_equivalence(
    num_blocks: int, num_splits: int, apply_output_norm: bool
):
    """Verify w^T G w == ||sum_j w_j v_j||^2 to <1e-6 relative error across
    all num_blocks in {0,1,2,4,8} and Split-D factors {14,28}."""
    torch.manual_seed(100 + num_blocks * 17 + num_splits)
    num_tokens = 3
    eps = 1e-6

    # Correlated residual stream (matches transformer block evolution) + random row.
    base = torch.randn((num_tokens, HIDDEN_SIZE), dtype=torch.bfloat16)
    blocks = torch.empty((num_tokens, 8, HIDDEN_SIZE), dtype=torch.bfloat16)
    cur = base.clone()
    for b in range(8):
        cur = (cur.float() + 0.15 * torch.randn_like(cur).float()).to(torch.bfloat16)
        blocks[:, b, :] = cur
    prefix = cur.clone()
    delta = (0.2 * torch.randn((num_tokens, HIDDEN_SIZE))).to(torch.bfloat16)
    norm_w = (1.0 + 0.1 * torch.randn(HIDDEN_SIZE)).to(torch.bfloat16)
    qk_w = (torch.randn(HIDDEN_SIZE) / (HIDDEN_SIZE**0.5)).to(torch.bfloat16)
    out_w = (
        (1.0 + 0.1 * torch.randn(HIDDEN_SIZE)).to(torch.bfloat16)
        if apply_output_norm
        else None
    )

    ref_out, ref_prefix, ref_mixed_sq = _ref_direct_attn_res(
        prefix,
        delta,
        blocks,
        norm_w,
        qk_w,
        out_w,
        num_blocks=num_blocks,
        eps=eps,
        output_norm_eps=eps,
    )
    (
        sp_out,
        sp_prefix,
        sp_mixed_sq,
        sp_codes,
        sp_scales,
        sp_humming,
        code_writes,
        scale_writes,
        humming_writes,
    ) = _cpu_mirror_split_d_attn_res(
        prefix,
        delta,
        blocks,
        norm_w,
        qk_w,
        out_w,
        num_blocks=num_blocks,
        num_splits=num_splits,
        eps=eps,
        output_norm_eps=eps,
    )

    assert torch.equal(sp_prefix, ref_prefix)
    if apply_output_norm:
        assert ref_mixed_sq is not None and sp_mixed_sq is not None
        # Check exact algebraic identity in FP64 (w^T G w == ||sum_j w_j v_j||^2)
        if num_blocks > 0:
            srcs64 = torch.cat(
                [blocks[:, :num_blocks, :].double(), ref_prefix.unsqueeze(1).double()],
                dim=1,
            )
            q64 = norm_w.double() * qk_w.double()
            ss64 = (srcs64 * srcs64).sum(dim=-1)
            dot64 = (srcs64 * q64).sum(dim=-1)
            w64 = torch.softmax(dot64 * torch.rsqrt(ss64 / HIDDEN_SIZE + eps), dim=-1)
            g64 = torch.bmm(srcs64, srcs64.transpose(1, 2))
            gram_quad64 = (
                (w64.unsqueeze(1) @ g64 @ w64.unsqueeze(-1)).squeeze(-1).squeeze(-1)
            )
            direct_sq64 = ((w64.unsqueeze(-1) * srcs64).sum(dim=1) ** 2).sum(dim=-1)
            alg_err = (gram_quad64 - direct_sq64).abs() / direct_sq64.clamp(min=1e-12)
            assert float(alg_err.max()) < 1e-12, f"Algebraic Gram err={alg_err}"

        # Check FP32 Split-D output_rstd matches direct FP32 output_rstd to <1e-6
        ref_rstd = torch.rsqrt(ref_mixed_sq * (1.0 / HIDDEN_SIZE) + eps)
        sp_rstd = torch.rsqrt(sp_mixed_sq * (1.0 / HIDDEN_SIZE) + eps)
        rstd_rel_err = (sp_rstd - ref_rstd).abs() / ref_rstd.clamp(min=1e-12)
        assert float(rstd_rel_err.max()) < 1e-6, (
            f"Gram output_rstd rel_err={rstd_rel_err}"
        )

    max_abs = (sp_out.float() - ref_out.float()).abs().max().item()
    assert max_abs <= 0.02, f"BF16 output max_abs={max_abs}"

    # Verify fused F8_128x4 MXFP8 + Humming scales match standalone quant byte-for-byte
    ref_codes, ref_scales, ref_humming = _ref_mxfp8_standalone(sp_out, m_pad=num_tokens)
    assert torch.equal(sp_codes.view(torch.uint8), ref_codes.view(torch.uint8))
    assert torch.equal(sp_scales, ref_scales)
    assert torch.equal(sp_humming, ref_humming)
    # Every byte written EXACTLY once (zero cross-CTA write conflict, zero holes)
    assert torch.all(code_writes == 1)
    assert torch.all(scale_writes == 1)
    assert torch.all(humming_writes == 1)


def test_gram_matrix_adversarial_near_cancellation_no_nan():
    """Verify max(w^T G w, 0) prevents negative rsqrt under adversarial cancellation."""
    torch.manual_seed(42)
    v0 = torch.randn((1, HIDDEN_SIZE), dtype=torch.bfloat16)
    # Near-exact cancellation v1 = -v0 with equal softmax weights (qk_w = 0).
    blocks = torch.zeros((1, 8, HIDDEN_SIZE), dtype=torch.bfloat16)
    blocks[:, 0, :] = v0
    prefix = (-v0.float()).to(torch.bfloat16)
    norm_w = torch.ones(HIDDEN_SIZE, dtype=torch.bfloat16)
    qk_w = torch.zeros(HIDDEN_SIZE, dtype=torch.bfloat16)
    out_w = torch.ones(HIDDEN_SIZE, dtype=torch.bfloat16)

    ref_out, _, ref_sq = _ref_direct_attn_res(
        prefix,
        None,
        blocks,
        norm_w,
        qk_w,
        out_w,
        num_blocks=1,
        eps=1e-6,
        output_norm_eps=1e-6,
    )
    sp_out, _, sp_sq, *_ = _cpu_mirror_split_d_attn_res(
        prefix,
        None,
        blocks,
        norm_w,
        qk_w,
        out_w,
        num_blocks=1,
        num_splits=28,
        eps=1e-6,
        output_norm_eps=1e-6,
    )
    assert torch.isfinite(sp_out).all()
    assert sp_sq is not None and float(sp_sq.min()) >= 0.0
    assert torch.equal(sp_out, ref_out)


@pytest.mark.parametrize("num_splits", [14, 28])
@pytest.mark.parametrize(
    ("num_tokens", "m_pad"),
    [
        (1, 1),
        (4, 4),
        (5, 5),
        (16, 16),
        (17, 17),
        (32, 32),
        (64, 64),
        (128, 128),
        (135, 144),
        (160, 160),
        (256, 256),
    ],
)
def test_f8_128x4_swizzle_tile_disjointness_and_padding(
    num_splits: int, num_tokens: int, m_pad: int
):
    """Verify F8_128x4 swizzle tile ownership is strictly disjoint across all
    Split-D factors S in {14, 28} and matches standalone reference byte-for-byte."""
    assert K_TILES % num_splits == 0
    k_tiles_per_split = K_TILES // num_splits
    owned = [
        set(range(sp * k_tiles_per_split, (sp + 1) * k_tiles_per_split))
        for sp in range(num_splits)
    ]
    union = set().union(*owned)
    assert union == set(range(K_TILES))
    assert sum(len(s) for s in owned) == K_TILES  # pairwise disjoint

    torch.manual_seed(77 + num_tokens + num_splits)
    prefix = torch.randn((num_tokens, HIDDEN_SIZE), dtype=torch.bfloat16)
    prefix[0, :64] = 0.0  # amax == 0 -> sf == 127 edge case
    blocks = torch.zeros((num_tokens, 8, HIDDEN_SIZE), dtype=torch.bfloat16)
    norm_w = torch.ones(HIDDEN_SIZE, dtype=torch.bfloat16)
    qk_w = torch.ones(HIDDEN_SIZE, dtype=torch.bfloat16)
    out_w = torch.ones(HIDDEN_SIZE, dtype=torch.bfloat16)

    (
        sp_out,
        _,
        _,
        sp_codes,
        sp_scales,
        sp_humming,
        code_writes,
        scale_writes,
        humming_writes,
    ) = _cpu_mirror_split_d_attn_res(
        prefix,
        None,
        blocks,
        norm_w,
        qk_w,
        out_w,
        num_blocks=0,
        num_splits=num_splits,
        eps=1e-6,
        output_norm_eps=1e-6,
        m_pad=m_pad,
    )
    ref_codes, ref_scales, ref_humming = _ref_mxfp8_standalone(sp_out, m_pad=m_pad)
    assert torch.equal(sp_codes.view(torch.uint8), ref_codes.view(torch.uint8))
    assert torch.equal(sp_scales, ref_scales)
    assert torch.equal(sp_humming, ref_humming)
    assert torch.all(code_writes == 1)
    assert torch.all(scale_writes == 1)
    assert torch.all(humming_writes == 1)


def test_select_sm120_decode_splits_schedule():
    """Verify zero-regression wave-quantization-aware (188 SMs) split schedule
    for both fused_mxfp8=True and standalone fused_mxfp8=False across all
    (B in [0, 256], nb in [0, 8])."""
    select_splits = _extract_fn(ATTN_RES_PY, "select_sm120_decode_splits", {})
    for nb in range(0, 9):
        assert select_splits(0, nb, fused_mxfp8=True) is None
        assert select_splits(0, nb, fused_mxfp8=False) is None
        for b in range(1, 257):
            s_fused = select_splits(b, nb, fused_mxfp8=True)
            assert s_fused == select_splits(b, nb)  # default fused_mxfp8=True
            assert s_fused in (None, 1, 14, 28)
            if s_fused is not None:
                assert K_TILES % s_fused == 0
                if s_fused > 1:
                    assert (HIDDEN_SIZE // s_fused) % 256 == 0
            if b <= 5:
                assert s_fused == 28
                assert (b + 1) * s_fused <= 188  # 1 wave incl. pad CTA
            elif nb == 0:
                assert s_fused == (14 if b <= 64 else 1)
            elif nb == 1:
                assert s_fused == 1
            elif b <= 32:
                assert s_fused == 14
            else:
                assert s_fused is None

            s_standalone = select_splits(b, nb, fused_mxfp8=False)
            assert s_standalone in (None, 14, 28)
            if nb == 0:
                if b <= 5:
                    assert s_standalone == 28
                elif b <= 64:
                    assert s_standalone == 14
                else:
                    assert s_standalone is None
            elif nb == 1:
                assert s_standalone is None
            else:
                if b <= 5:
                    assert s_standalone == 28
                elif b <= 13:
                    assert s_standalone == 14
                    assert b * s_standalone <= 188  # strictly 1 wave
                else:
                    assert s_standalone is None

            # Whenever fused falls back to stock+q, standalone must also be stock.
            if s_fused is None:
                assert s_standalone is None


def test_attn_res_and_fused_dispatch_schedule_and_fallbacks(monkeypatch):
    """Verify:
    1) Standalone `attn_res` dispatches Split-D only where strictly >1.0x and
       falls back to stock `_attn_res_kernel` elsewhere (zero regressions).
    2) Fused `attn_res_with_mxfp8` uses S=28/14/1 where faster and falls back
       cleanly to stock `attn_res` + `quantize_mxfp8_activation_swizzled` for
       `nb >= 2, B > 32` (returning `humming=None`), identically across eager
       and CUDA Graph warmup/capture even at M=256 with prefill flags also ON.
    3) `_launch_sm120_decode_attn_res(..., num_splits=1)` invokes
       `_attn_res_7168_kernel` (tiled S=1 kernel deleted).
    """
    import sys
    import types

    select_splits = _extract_fn(ATTN_RES_PY, "select_sm120_decode_splits", {})
    calls: list[tuple] = []

    class _FakeKernel:
        def __init__(self, tag: str):
            self.tag = tag

        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                if self.tag == "stock_kernel":
                    calls.append(
                        (
                            self.tag,
                            grid,
                            kwargs["BLOCK_L"],
                            kwargs["num_warps"],
                            kwargs["FUSE_MXFP8"],
                        )
                    )
                else:
                    calls.append(
                        (
                            self.tag,
                            grid,
                            kwargs["num_warps"],
                            kwargs["num_stages"],
                            kwargs["FUSE_MXFP8"],
                        )
                    )

            return _launch

    def _fake_decode_launch(*args, **kwargs):
        calls.append(
            (
                "decode",
                kwargs["num_splits"],
                kwargs["num_blocks"],
                kwargs.get("fuse_mxfp8", False),
            )
        )

    in_graph = SimpleNamespace(value=False)
    envs_stub = SimpleNamespace(
        VLLM_KIMI_K3_ATTN_RES_7168=True,
        VLLM_KIMI_K3_ATTN_RES_MXFP8_FUSE=True,
    )
    ns = {
        "torch": torch,
        "envs": envs_stub,
        "ops": SimpleNamespace(),
        "triton": SimpleNamespace(next_power_of_2=lambda n: 1 << (n - 1).bit_length()),
        "current_platform": SimpleNamespace(is_arch_support_pdl=lambda: False),
        "_validate_attn_res_shapes": lambda *a, **k: None,
        "uses_native_sm100_attn_res": lambda *a, **k: False,
        "_sm120_decode_fuse_eligible": lambda *a, **k: True,
        "_sm120_eager_eligible": lambda *a, **k: not in_graph.value,
        "select_sm120_decode_splits": select_splits,
        "_launch_sm120_decode_attn_res": _fake_decode_launch,
        "_attn_res_7168_kernel": _FakeKernel("7168_kernel"),
        "_attn_res_kernel": _FakeKernel("stock_kernel"),
        "_ATTN_RES_7168_HIDDEN": HIDDEN_SIZE,
        "_ATTN_RES_SM120_DECODE_VALID_SPLITS": (1, 14, 28),
        "_ATTN_RES_SM120_DECODE_WS_GRAM_STRIDE": 160,
        "_ATTN_RES_SM120_DECODE_WS_NONORM_STRIDE": 32,
    }
    attn_res_fn = _extract_fn(ATTN_RES_PY, "attn_res", ns)
    ns["attn_res"] = attn_res_fn
    attn_res_mxfp8_fn = _extract_fn(ATTN_RES_PY, "attn_res_with_mxfp8", ns)
    launch_fn = _extract_fn(ATTN_RES_PY, "_launch_sm120_decode_attn_res", dict(ns))

    # Stub lazy imports inside attn_res_with_mxfp8
    fake_qa_mod = types.ModuleType("vllm.model_executor.layers.fusion.quant_activation")

    class _FakeQA:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    fake_qa_mod.QuantizedActivation = _FakeQA
    fake_mxfp8_mod = types.ModuleType(
        "vllm.model_executor.layers.quantization.utils.mxfp8_activation"
    )
    fake_mxfp8_mod.MXFP8_VALUE_DTYPE = torch.float8_e4m3fn
    fake_mxfp8_mod._resolve_m16_pad = lambda m: ((m + 15) // 16) * 16 if m > 128 else m
    fake_mxfp8_mod.quantize_mxfp8_activation_swizzled = lambda x: (
        calls.append(("stock_quant", tuple(x.shape))) or "stock_qa"
    )
    fake_qu_mod = types.ModuleType(
        "vllm.model_executor.layers.quantization.utils.quant_utils"
    )
    fake_qu_mod.kMxfp8Dynamic = "kMxfp8Dynamic"
    fake_b12x_mod = types.ModuleType("vllm.model_executor.kernels.linear.mxfp8.b12x")
    fake_b12x_mod._attach_m16_padded_2d = lambda *a, **k: None
    for pkg in (
        "vllm",
        "vllm.model_executor",
        "vllm.model_executor.layers",
        "vllm.model_executor.layers.fusion",
        "vllm.model_executor.layers.quantization",
        "vllm.model_executor.layers.quantization.utils",
        "vllm.model_executor.kernels",
        "vllm.model_executor.kernels.linear",
        "vllm.model_executor.kernels.linear.mxfp8",
    ):
        monkeypatch.setitem(sys.modules, pkg, types.ModuleType(pkg))
    monkeypatch.setitem(
        sys.modules, "vllm.model_executor.layers.fusion.quant_activation", fake_qa_mod
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.model_executor.layers.quantization.utils.mxfp8_activation",
        fake_mxfp8_mod,
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.model_executor.layers.quantization.utils.quant_utils",
        fake_qu_mod,
    )
    monkeypatch.setitem(
        sys.modules, "vllm.model_executor.kernels.linear.mxfp8.b12x", fake_b12x_mod
    )

    w = torch.ones(HIDDEN_SIZE, dtype=torch.bfloat16)

    # 1. Standalone attn_res dispatch
    for b, nb, expected in (
        (5, 0, ("decode", 28, 0, False)),
        (6, 0, ("decode", 14, 0, False)),
        (64, 0, ("decode", 14, 0, False)),
        (96, 0, ("stock_kernel", (96,), 1, 4, False)),
        (1, 1, ("stock_kernel", (1,), 1, 4, False)),
        (64, 1, ("stock_kernel", (64,), 1, 4, False)),
        (5, 8, ("decode", 28, 8, False)),
        (6, 4, ("decode", 14, 4, False)),
        (13, 8, ("decode", 14, 8, False)),
        (14, 4, ("stock_kernel", (14,), 4, 8, False)),
        (16, 4, ("stock_kernel", (16,), 4, 8, False)),
        (32, 8, ("stock_kernel", (32,), 4, 8, False)),
        (256, 8, ("stock_kernel", (256,), 1, 4, False)),
    ):
        p = torch.zeros((b, HIDDEN_SIZE), dtype=torch.bfloat16)
        blks = torch.zeros((b, 8, HIDDEN_SIZE), dtype=torch.bfloat16)
        for cg in (False, True):
            in_graph.value = cg
            calls.clear()
            attn_res_fn(p, p, blks, w, w, w, nb, -1, 1e-6, 1e-6)
            assert calls == [expected], (
                f"standalone B={b}, nb={nb}, cg={cg}: "
                f"got {calls}, expected {[expected]}"
            )

    # 2. Fused attn_res_with_mxfp8 dispatch + zero-regression fallback
    for b, nb, expected_calls, expect_humming in (
        (5, 8, [("decode", 28, 8, True)], True),
        (6, 0, [("decode", 14, 0, True)], True),
        (96, 0, [("decode", 1, 0, True)], True),
        (5, 1, [("decode", 28, 1, True)], True),
        (6, 1, [("decode", 1, 1, True)], True),
        (160, 1, [("decode", 1, 1, True)], True),
        (6, 4, [("decode", 14, 4, True)], True),
        (32, 8, [("decode", 14, 8, True)], True),
        (
            33,
            2,
            [("stock_kernel", (33,), 4, 8, False), ("stock_quant", (33, HIDDEN_SIZE))],
            False,
        ),
        (
            64,
            8,
            [("stock_kernel", (64,), 4, 8, False), ("stock_quant", (64, HIDDEN_SIZE))],
            False,
        ),
        (
            256,
            8,
            [
                ("stock_kernel", (256,), 1, 4, False),
                ("stock_quant", (256, HIDDEN_SIZE)),
            ],
            False,
        ),
    ):
        p = torch.zeros((b, HIDDEN_SIZE), dtype=torch.bfloat16)
        blks = torch.zeros((b, 8, HIDDEN_SIZE), dtype=torch.bfloat16)
        for cg in (False, True):
            in_graph.value = cg
            calls.clear()
            _, _, h_qa = attn_res_mxfp8_fn(
                p, p, blks, w, w, w, nb, -1, 1e-6, 1e-6, emit_humming_scales=True
            )
            assert calls == expected_calls, (
                f"fused B={b}, nb={nb}, cg={cg}: got {calls}, expected {expected_calls}"
            )
            assert (h_qa is not None) is expect_humming

    # 3. _launch_sm120_decode_attn_res(S=1) dispatches to _attn_res_7168_kernel
    calls.clear()
    p96 = torch.zeros((96, HIDDEN_SIZE), dtype=torch.bfloat16)
    blks96 = torch.zeros((96, 8, HIDDEN_SIZE), dtype=torch.bfloat16)
    launch_fn(
        p96,
        p96,
        blks96,
        w,
        w,
        w,
        torch.empty_like(p96),
        num_blocks=1,
        block_write_idx=-1,
        eps=1e-6,
        output_norm_eps=1e-6,
        fuse_mxfp8=True,
        num_splits=1,
    )
    assert calls == [("7168_kernel", (128,), 8, 1, True)]


def test_eligibility_guards_and_cudagraph_contract():
    """Verify #67 Rule #3:
    1) `_sm120_eager_eligible` uses `not in_cudagraph_capture_or_warmup()`.
    2) `_sm120_decode_fuse_eligible` is opt-in (default OFF) and IDENTICAL
       across eager, CUDA Graph warmup, and CUDA Graph capture!
    """

    class _FakeTensor:
        def __init__(self, shape, dtype=torch.bfloat16):
            self.shape = shape
            self.ndim = len(shape)
            self.dtype = dtype

    in_graph = SimpleNamespace(value=False)
    is_compiling = SimpleNamespace(value=False)
    cap = SimpleNamespace(value=120)
    envs_stub = SimpleNamespace(
        VLLM_KIMI_K3_SM120_DECODE_ATTN_RES_FUSE=False,
        VLLM_BATCH_INVARIANT=False,
    )
    platform_stub = SimpleNamespace(
        is_cuda=lambda: True,
        is_device_capability=lambda c: c == cap.value,
    )
    torch_stub = SimpleNamespace(
        bfloat16=torch.bfloat16,
        Tensor=object,
        compiler=SimpleNamespace(is_compiling=lambda: is_compiling.value),
    )
    ns = {
        "envs": envs_stub,
        "current_platform": platform_stub,
        "torch": torch_stub,
        "in_cudagraph_capture_or_warmup": lambda: in_graph.value,
        "_ATTN_RES_SM120_MIN_TOKENS": 256,
        "_ATTN_RES_SM120_DECODE_MAX_TOKENS": 256,
        "_ATTN_RES_SM120_DECODE_MAX_BLOCKS": 8,
        "_ATTN_RES_7168_HIDDEN": 7168,
    }
    eager_ok = _extract_fn(ATTN_RES_PY, "_sm120_eager_eligible", ns)
    decode_ok = _extract_fn(ATTN_RES_PY, "_sm120_decode_fuse_eligible", ns)

    p256 = _FakeTensor((256, 7168))
    b256 = _FakeTensor((256, 8, 7168))
    p16 = _FakeTensor((16, 7168))
    b16 = _FakeTensor((16, 8, 7168))

    # 1. Prefill guard honors in_cudagraph_capture_or_warmup()
    assert eager_ok(p256, p256, b256, 4, -1) is True
    in_graph.value = True
    assert eager_ok(p256, p256, b256, 4, -1) is False
    in_graph.value = False

    # 2. Decode guard is strictly OFF by default
    assert decode_ok(p16, p16, b16, 4, -1) is False
    assert decode_ok(p256, p256, b256, 4, -1) is False

    # 3. When opted in, decode guard is IDENTICAL in eager, warmup, and capture
    envs_stub.VLLM_KIMI_K3_SM120_DECODE_ATTN_RES_FUSE = True
    for num_tokens in (1, 16, 64, 160, 256):
        p = _FakeTensor((num_tokens, 7168))
        b = _FakeTensor((num_tokens, 8, 7168))
        in_graph.value = False
        eager_res = decode_ok(p, p, b, 8, -1)
        in_graph.value = True
        graph_res = decode_ok(p, p, b, 8, -1)
        assert eager_res is True
        assert graph_res is True  # ZERO divergence between eager/warmup/capture!
    in_graph.value = False

    # 4. Boundary & negative guards
    assert decode_ok(_FakeTensor((0, 7168)), None, b16, 0, -1) is False
    assert (
        decode_ok(_FakeTensor((257, 7168)), None, _FakeTensor((257, 8, 7168)), 4, -1)
        is False
    )
    assert (
        decode_ok(_FakeTensor((16, 4096)), None, _FakeTensor((16, 8, 4096)), 4, -1)
        is False
    )
    assert decode_ok(p16, p16, _FakeTensor((16, 10, 7168)), 9, -1) is False  # nb > 8
    assert decode_ok(p16, p16, b16, 4, 2) is False  # write_idx < num_blocks

    # Must stay off on SM100 (B300) and SM121
    for other_cap in (90, 100, 103, 121):
        cap.value = other_cap
        assert decode_ok(p16, p16, b16, 4, -1) is False
    cap.value = 120

    envs_stub.VLLM_BATCH_INVARIANT = True
    assert decode_ok(p16, p16, b16, 4, -1) is False
    envs_stub.VLLM_BATCH_INVARIANT = False

    is_compiling.value = True
    assert decode_ok(p16, p16, b16, 4, -1) is False


def test_linear_uses_decode_gemv_policy():
    """Verify linear_uses_decode_gemv respects attachment, max_rows, pairs, zcgemv."""
    fn = _extract_fn(DECODE_GEMV_PY, "linear_uses_decode_gemv", {"torch": torch})
    assert fn(None, 8) is False
    assert fn(SimpleNamespace(), 8) is False

    gemv = SimpleNamespace(
        pairs=False,
        policy=SimpleNamespace(max_rows=24),
        _bypasses_to_b12x_zcgemv=lambda rows, gated=False: False,
    )
    layer = SimpleNamespace(decode_gemv=gemv)
    assert fn(layer, 1) is True
    assert fn(layer, 24) is True
    assert fn(layer, 25) is False
    assert fn(layer, 0) is False

    gemv_bypass = SimpleNamespace(
        pairs=False,
        policy=SimpleNamespace(max_rows=24),
        _bypasses_to_b12x_zcgemv=lambda rows, gated=False: rows <= 12,
    )
    layer_bypass = SimpleNamespace(decode_gemv=gemv_bypass)
    assert fn(layer_bypass, 12) is False
    assert fn(layer_bypass, 16) is True

    gemv_paired = SimpleNamespace(
        pairs=True,
        policy=SimpleNamespace(max_rows=24),
        _bypasses_to_b12x_zcgemv=lambda rows, gated=False: False,
    )
    assert fn(SimpleNamespace(decode_gemv=gemv_paired), 8) is False


def test_model_consumers_cudagraph_parity_and_default_off(monkeypatch):
    """Verify KimiMoE, KimiMLP, KDA, and MLA can_consume_prequantized_mxfp8
    are strictly OFF by default for M<=256 and IDENTICAL across eager/warmup/capture
    when VLLM_KIMI_K3_SM120_DECODE_ATTN_RES_FUSE=1."""
    import sys
    import types

    class _FakeCudaTensor:
        def __init__(self, shape, dtype=torch.bfloat16):
            self.shape = shape
            self.ndim = len(shape)
            self.dtype = dtype
            self.is_cuda = True

        def is_contiguous(self):
            return True

    gemv_fn = _extract_fn(DECODE_GEMV_PY, "linear_uses_decode_gemv", {"torch": torch})
    # Register a lightweight stub module so local imports resolve cleanly on CPU.
    fake_mod = types.ModuleType("vllm.model_executor.kernels.linear.decode_gemv")
    fake_mod.linear_uses_decode_gemv = gemv_fn
    for pkg in (
        "vllm",
        "vllm.model_executor",
        "vllm.model_executor.kernels",
        "vllm.model_executor.kernels.linear",
    ):
        monkeypatch.setitem(sys.modules, pkg, types.ModuleType(pkg))
    monkeypatch.setitem(
        sys.modules, "vllm.model_executor.kernels.linear.decode_gemv", fake_mod
    )

    in_graph = SimpleNamespace(value=False)
    envs_stub = SimpleNamespace(
        VLLM_KIMI_K3_SM120_DECODE_ATTN_RES_FUSE=False,
        VLLM_KIMI_K3_ATTN_RES_MXFP8_FUSE=False,
        VLLM_PREFILL_QUANT_FUSION=True,
        VLLM_BATCH_INVARIANT=False,
    )
    platform_stub = SimpleNamespace(
        is_cuda=lambda: True,
        is_device_capability=lambda c: c == 120,
    )
    torch_stub = SimpleNamespace(
        bfloat16=torch.bfloat16,
        Tensor=object,
        compiler=SimpleNamespace(is_compiling=lambda: False),
    )
    ns = {
        "envs": envs_stub,
        "current_platform": platform_stub,
        "torch": torch_stub,
        "in_cudagraph_capture_or_warmup": lambda: in_graph.value,
    }
    moe_can = _extract_method(MODEL_PY, "KimiMoE", "can_consume_prequantized_mxfp8", ns)
    mlp_can = _extract_method(MODEL_PY, "KimiMLP", "can_consume_prequantized_mxfp8", ns)
    kda_can = _extract_method(
        KDA_PY, "KimiK3DeltaAttention", "can_consume_prequantized_mxfp8", ns
    )
    mla_can = _extract_method(
        MLA_PY, "MultiHeadLatentAttentionWrapper", "can_consume_prequantized_mxfp8", ns
    )

    plain_linear = SimpleNamespace()  # no decode_gemv -> uses b12x MXFP8
    gemv_linear = SimpleNamespace(
        decode_gemv=SimpleNamespace(
            pairs=False,
            policy=SimpleNamespace(max_rows=24),
            _bypasses_to_b12x_zcgemv=lambda rows, gated=False: False,
        )
    )
    moe = SimpleNamespace(
        _can_share_mxfp8_input=True,
        _can_down_proj_mxfp8_input=True,
        _can_share_humming_mxfp8_input=False,
        use_mega_moe=False,
        routed_expert_down_proj=plain_linear,
        shared_experts=SimpleNamespace(gate_up_proj=plain_linear),
    )
    mlp = SimpleNamespace(
        _can_fuse_gate_up_mxfp8_input=True,
        shard_sequence_parallel=False,
        gate_up_proj=plain_linear,
    )
    kda = SimpleNamespace(
        _can_fuse_in_proj_mxfp8=True,
        _projection_events=None,
        _projection_aux_stream=None,
        _projection_overlap_max_tokens=0,
        in_proj_qkvgfab=plain_linear,
    )
    mla = SimpleNamespace(
        q_lora_rank=1536,
        fused_qkv_a_proj=plain_linear,
        g_proj=plain_linear,
        _can_fuse_qkv_a_mxfp8_input=True,
        _can_share_qkv_g_mxfp8_input=True,
    )

    x16 = _FakeCudaTensor((16, 7168))
    x160 = _FakeCudaTensor((160, 7168))
    x256 = _FakeCudaTensor((256, 7168))

    # Default OFF: every consumer returns False for decode sizes
    for fn, obj in ((moe_can, moe), (mlp_can, mlp), (kda_can, kda), (mla_can, mla)):
        assert fn(obj, x16) is False
        assert fn(obj, x160) is False
        assert fn(obj, x256) is False

    # Opt-in ON: every consumer returns True identically in eager & graph warmup/capture
    envs_stub.VLLM_KIMI_K3_SM120_DECODE_ATTN_RES_FUSE = True
    for x in (x16, x160, x256):
        for fn, obj in ((moe_can, moe), (mlp_can, mlp), (kda_can, kda), (mla_can, mla)):
            in_graph.value = False
            res_eager = fn(obj, x)
            in_graph.value = True
            res_graph = fn(obj, x)
            assert res_eager is True
            assert res_graph is True
    in_graph.value = False

    # Even with prefill flag ALSO ON, M=256 takes the decode branch identically
    envs_stub.VLLM_KIMI_K3_ATTN_RES_MXFP8_FUSE = True
    in_graph.value = False
    assert moe_can(moe, x256) is True
    in_graph.value = True
    assert moe_can(moe, x256) is True
    in_graph.value = False

    # When ALL consumers use decode_gemv (M <= 24), stays False to keep fp8_gemv
    kda_gemv = SimpleNamespace(**{**kda.__dict__, "in_proj_qkvgfab": gemv_linear})
    assert kda_can(kda_gemv, x16) is False
    assert kda_can(kda_gemv, x160) is True

    moe_all_gemv = SimpleNamespace(
        **{
            **moe.__dict__,
            "routed_expert_down_proj": gemv_linear,
            "shared_experts": SimpleNamespace(gate_up_proj=gemv_linear),
        }
    )
    assert moe_can(moe_all_gemv, x16) is False
    assert moe_can(moe_all_gemv, x160) is True

    # When one consumer is Humming (no decode_gemv), still fuses at M <= 24!
    moe_humming = SimpleNamespace(
        **{
            **moe_all_gemv.__dict__,
            "_can_share_mxfp8_input": False,
            "_can_share_humming_mxfp8_input": True,
        }
    )
    assert moe_can(moe_humming, x16) is True


def test_source_and_env_invariants():
    """Verify AST validity, env registration, warmup wiring, and zero capture
    branching inside the SM120 decode fuse kernels/guards."""
    for path in (
        ATTN_RES_PY,
        MODEL_PY,
        KDA_PY,
        DSA_PY,
        MLA_PY,
        DECODE_GEMV_PY,
        WARMUP_PY,
        ENVS_PY,
        COMPILE_FACTORS_PY,
        L0_SCRIPT,
    ):
        ast.parse(path.read_text(), filename=str(path))

    envs_src = ENVS_PY.read_text()
    assert "VLLM_KIMI_K3_SM120_DECODE_ATTN_RES_FUSE: bool = False" in envs_src
    assert '"VLLM_KIMI_K3_SM120_DECODE_ATTN_RES_FUSE":' in envs_src

    cf_src = COMPILE_FACTORS_PY.read_text()
    assert '"VLLM_KIMI_K3_SM120_DECODE_ATTN_RES_FUSE":' in cf_src

    attn_src = ATTN_RES_PY.read_text()
    assert "from vllm.forward_context import in_cudagraph_capture_or_warmup" in attn_src
    assert "_ATTN_RES_SM120_DECODE_VALID_SPLITS = (1, 14, 28)" in attn_src
    assert "_attn_res_7168_tiled_kernel" not in attn_src
    assert "is_device_capability_family(120)" not in attn_src
    assert "os.environ" not in attn_src

    tree = ast.parse(attn_src)
    # Zero executable references to is_current_stream_capturing anywhere in attn_res.py
    all_attrs_and_names = {
        node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)
    } | {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    assert "is_current_stream_capturing" not in all_attrs_and_names
    assert "in_cudagraph_capture_or_warmup" in all_attrs_and_names

    for fn_name in (
        "_sm120_decode_fuse_eligible",
        "_attn_res_7168_split_pass1_kernel",
        "_attn_res_7168_split_pass2_kernel",
        "_launch_sm120_decode_attn_res",
    ):
        fn_node = next(
            n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == fn_name
        )
        fn_refs = {
            node.attr for node in ast.walk(fn_node) if isinstance(node, ast.Attribute)
        } | {node.id for node in ast.walk(fn_node) if isinstance(node, ast.Name)}
        assert "is_current_stream_capturing" not in fn_refs
        assert "in_cudagraph_capture_or_warmup" not in fn_refs
        assert "debug_barrier" not in fn_refs

    warmup_src = WARMUP_PY.read_text()
    assert "VLLM_KIMI_K3_SM120_DECODE_ATTN_RES_FUSE" in warmup_src


def test_decoder_layer_pre_and_post_attn_mxfp8_wiring():
    """Verify KimiDecoderLayer.forward routes BOTH pre-attn (KDA/DSA) and
    post-attn (KimiMoE / KimiMLP) through attn_res_with_mxfp8 cleanly."""
    events: list[tuple] = []

    class _FakeSelfAttn:
        def __init__(self, fuse: bool):
            self._fuse = fuse

        def can_consume_prequantized_mxfp8(self, x):
            return self._fuse

        def __call__(self, *, hidden_states, positions, prequantized_mxfp8=None):
            events.append(("self_attn", prequantized_mxfp8))
            return hidden_states

    class _FakeMoE:
        def __init__(self, fuse: bool, humming: bool = False):
            self._fuse = fuse
            self._can_share_humming_mxfp8_input = humming

        def can_consume_prequantized_mxfp8(self, x):
            return self._fuse

        def __call__(
            self,
            hidden_states,
            *,
            prequantized_mxfp8=None,
            prequantized_humming_mxfp8=None,
        ):
            events.append(("moe", prequantized_mxfp8, prequantized_humming_mxfp8))
            return hidden_states

    class _FakeMLP:
        def __init__(self, fuse: bool):
            self._fuse = fuse

        def can_consume_prequantized_mxfp8(self, x):
            return self._fuse

        def __call__(self, x):
            events.append(("mlp", x))
            return x

    ns = {
        "torch": torch,
        "QuantizedActivation": object,
        "KimiMoE": _FakeMoE,
        "KimiMLP": _FakeMLP,
        "try_run_ring_hop_attention": lambda *a, **k: None,
        "sp_all_gather": lambda x: x,
        "sp_reduce_scatter": lambda x: x,
    }
    layer_forward = _extract_method(MODEL_PY, "KimiDecoderLayer", "forward", ns)
    run_self_attn = _extract_method(MODEL_PY, "KimiDecoderLayer", "_run_self_attn", ns)

    def _make_layer(self_attn, mlp):
        layer = SimpleNamespace(
            use_sequence_parallel=False,
            use_attn_res=True,
            self_attn=self_attn,
            mlp=mlp,
        )
        layer._run_self_attn = lambda pos, h, *, prequantized_mxfp8=None: run_self_attn(
            layer, pos, h, prequantized_mxfp8=prequantized_mxfp8
        )
        layer._pre_attn_norm = lambda h, r, p: (
            events.append(("pre_norm_unfused",)) or ("h_pre", p, r)
        )
        layer._pre_attn_norm_mxfp8 = lambda h, r, p: (
            events.append(("pre_norm_fused",)) or ("h_pre", "q_pre", p, r)
        )
        layer._post_attn_norm = lambda h, r, p: (
            events.append(("post_norm_unfused",)) or ("h_post", p, r)
        )
        layer._post_attn_norm_impl = lambda h, r, p, *, fuse_mxfp8: (
            events.append(("post_norm_fused", fuse_mxfp8)) or ("h_post", "q_post", p, r)
        )
        layer._post_attn_norm_dual_mxfp8 = lambda h, r, p: (
            events.append(("post_norm_dual",))
            or ("h_post", "q_post_b12x", "q_post_humming", p, r)
        )
        return layer

    # 1. Both pre-attn (KDA/DSA) and post-attn (MoE b12x) fused
    events.clear()
    layer = _make_layer(_FakeSelfAttn(True), _FakeMoE(True, humming=False))
    layer_forward(layer, "pos", None, "res", "prefix")
    assert events == [
        ("pre_norm_fused",),
        ("self_attn", "q_pre"),
        ("post_norm_fused", True),
        ("moe", "q_post", None),
    ]

    # 2. Both pre-attn and post-attn (MoE Humming dual-output) fused
    events.clear()
    layer = _make_layer(_FakeSelfAttn(True), _FakeMoE(True, humming=True))
    layer_forward(layer, "pos", "delta", "res", "prefix")
    assert events == [
        ("pre_norm_fused",),
        ("self_attn", "q_pre"),
        ("post_norm_dual",),
        ("moe", "q_post_b12x", "q_post_humming"),
    ]

    # 3. Dense layer (KimiMLP) fused
    events.clear()
    layer = _make_layer(_FakeSelfAttn(True), _FakeMLP(True))
    layer_forward(layer, "pos", None, "res", "prefix")
    assert events == [
        ("pre_norm_fused",),
        ("self_attn", "q_pre"),
        ("post_norm_fused", True),
        ("mlp", "q_post"),
    ]

    # 4. Unfused default path
    events.clear()
    layer = _make_layer(_FakeSelfAttn(False), _FakeMoE(False))
    layer_forward(layer, "pos", "delta", "res", "prefix")
    assert events == [
        ("pre_norm_unfused",),
        ("self_attn", None),
        ("post_norm_unfused",),
        ("moe", None, None),
    ]
