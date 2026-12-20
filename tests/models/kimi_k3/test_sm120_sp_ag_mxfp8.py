# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for SM120 decode MXFP8-packed sequence-parallel all_gather
(`VLLM_KIMI_K3_SM120_SP_AG_MXFP8`)."""

from __future__ import annotations

import ast
import pathlib
import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

REPO = pathlib.Path(__file__).resolve().parents[3]
SP_AG_MXFP8_PY = REPO / "vllm/models/kimi_k3/nvidia/ops/sp_ag_mxfp8.py"
ATTN_RES_PY = REPO / "vllm/models/kimi_k3/nvidia/ops/attn_res.py"
MODEL_PY = REPO / "vllm/models/kimi_k3/nvidia/model.py"
KDA_PY = REPO / "vllm/models/kimi_k3/nvidia/kda.py"
DSA_PY = REPO / "vllm/models/kimi_k3/nvidia/dsa.py"
MLA_PY = REPO / "vllm/model_executor/layers/mla.py"
PCIE_IPC_PY = (
    REPO / "vllm/distributed/device_communicators/flashinfer_pcie_ipc_all_reduce.py"
)
WARMUP_PY = REPO / "vllm/model_executor/warmup/kimi_k3_triton_warmup.py"
ENVS_PY = REPO / "vllm/envs.py"
COMPILE_FACTORS_PY = REPO / "vllm/envs_compile_factors.py"

HIDDEN_SIZE = 7168
K_TILES = HIDDEN_SIZE // 128  # 56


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
    # Strip @property decorator when extracting as a plain callable helper.
    fn_node = ast.FunctionDef(
        name=fn_node.name,
        args=fn_node.args,
        body=fn_node.body,
        decorator_list=[],
        returns=fn_node.returns,
        type_comment=fn_node.type_comment,
    )
    mod = ast.Module(body=[fn_node], type_ignores=[])
    ast.fix_missing_locations(mod)
    exec(compile(mod, str(path), "exec"), ns)
    return ns[method_name]


def _cpu_mirror_unpack_sp_mxfp8_swizzled_kernel(
    gathered_i32: torch.Tensor,
    num_tokens: int,
    hidden_size: int,
    orig_dtype: torch.dtype,
    *,
    extra_bf16_cols: int = 0,
):
    """Exact bit-level CPU mirror of `_unpack_sp_mxfp8_swizzled_kernel`,
    tracking per-word write counts across all `(pid_m, pid_kc)` CTAs."""
    k_tiles = hidden_size // 128
    k_tiles_per_chunk = next(c for c in (8, 4, 2, 1) if k_tiles % c == 0)
    num_k_chunks = k_tiles // k_tiles_per_chunk
    chunk_i32 = k_tiles_per_chunk * 32
    h_i32 = hidden_size // 4
    extra_i32 = (extra_bf16_cols * 2) // 4
    m_tiles = (num_tokens + 127) // 128 if num_tokens > 0 else 0

    codes_i32 = torch.full((num_tokens, h_i32), -1, dtype=torch.int32)
    scales_i32 = torch.full((m_tiles * k_tiles * 128,), -1, dtype=torch.int32)
    extra_out_i32 = (
        torch.full((num_tokens, extra_i32), -1, dtype=torch.int32)
        if extra_i32 > 0
        else None
    )

    codes_writes = torch.zeros_like(codes_i32)
    scales_writes = torch.zeros_like(scales_i32)
    extra_writes = (
        torch.zeros_like(extra_out_i32) if extra_out_i32 is not None else None
    )

    has_pad_cta = m_tiles * 128 > num_tokens
    grid_m = num_tokens + (1 if has_pad_cta else 0)

    for pid_m in range(grid_m):
        for pid_kc in range(num_k_chunks):
            if pid_m >= num_tokens:
                m_tile_last = (num_tokens - 1) // 128
                base_row = m_tile_last * 128
                kt_start = pid_kc * k_tiles_per_chunk
                for local_r in range(128):
                    if base_row + local_r >= num_tokens:
                        r4_p = local_r // 32
                        r32_p = local_r % 32
                        for kt_i in range(k_tiles_per_chunk):
                            kt_abs = kt_start + kt_i
                            off = (
                                (m_tile_last * k_tiles + kt_abs) * 128
                                + r32_p * 4
                                + r4_p
                            )
                            scales_i32[off] = 0x7F7F7F7F
                            scales_writes[off] += 1
                continue

            row_idx = pid_m
            c_base = pid_kc * chunk_i32
            codes_i32[row_idx, c_base : c_base + chunk_i32] = gathered_i32[
                row_idx, c_base : c_base + chunk_i32
            ]
            codes_writes[row_idx, c_base : c_base + chunk_i32] += 1

            m_tile = row_idx // 128
            r4 = (row_idx % 128) // 32
            r32 = row_idx % 32
            for kt_i in range(k_tiles_per_chunk):
                kt = pid_kc * k_tiles_per_chunk + kt_i
                off = (m_tile * k_tiles + kt) * 128 + r32 * 4 + r4
                scales_i32[off] = gathered_i32[row_idx, h_i32 + kt]
                scales_writes[off] += 1

            if extra_i32 > 0 and pid_kc == 0:
                assert extra_out_i32 is not None and extra_writes is not None
                extra_out_i32[row_idx, :extra_i32] = gathered_i32[
                    row_idx, h_i32 + k_tiles : h_i32 + k_tiles + extra_i32
                ]
                extra_writes[row_idx, :extra_i32] += 1

    codes = codes_i32.view(torch.uint8).view(torch.float8_e4m3fn)
    scales_u8 = scales_i32.view(torch.uint8)
    extra_bf16 = (
        extra_out_i32.view(orig_dtype) if extra_out_i32 is not None else None
    )
    return codes, scales_u8, extra_bf16, codes_writes, scales_writes, extra_writes


def _cpu_mirror_split_d_packed_attn_res(
    prefix: torch.Tensor,
    delta: torch.Tensor | None,
    blocks: torch.Tensor,
    norm_weight: torch.Tensor,
    qk_weight: torch.Tensor,
    output_norm_weight: torch.Tensor,
    *,
    num_blocks: int,
    num_splits: int,
    eps: float,
    output_norm_eps: float,
    extra_bf16_cols: int = 0,
    write_bf16_out: bool = False,
):
    """Exact CPU mirror of `_attn_res_7168_split_pass1_kernel` +
    `_attn_res_7168_split_pass2_kernel(..., PACKED_MXFP8=True)` with per-byte
    write tracking to verify zero cross-CTA races and untouched BF16 tail."""
    from vllm.models.kimi_k3.nvidia.ops.sp_ag_mxfp8 import (
        packed_mxfp8_row_bytes,
    )

    num_tokens, hidden = prefix.shape
    assert hidden == HIDDEN_SIZE
    d_split = hidden // num_splits
    k_tiles_per_split = d_split // 128
    k_step = 256
    row_bytes = packed_mxfp8_row_bytes(hidden, extra_bf16_cols)

    updated = (
        (prefix.float() + delta.float()).to(torch.bfloat16)
        if delta is not None
        else prefix.clone()
    )
    q_full = norm_weight.float() * qk_weight.float()

    ws_gram = torch.zeros((num_tokens, num_splits, 16, 16), dtype=torch.float32)
    ws_dot = torch.zeros((num_tokens, num_splits, 16), dtype=torch.float32)
    ws_ss0 = torch.zeros((num_tokens, num_splits), dtype=torch.float32)
    for row in range(num_tokens):
        for sp in range(num_splits):
            c0, c1 = sp * d_split, (sp + 1) * d_split
            p_chunk = updated[row, c0:c1]
            if num_blocks > 0:
                v_all = torch.zeros((16, d_split), dtype=torch.bfloat16)
                v_all[:num_blocks] = blocks[row, :num_blocks, c0:c1]
                v_all[num_blocks] = p_chunk
                ws_dot[row, sp] = (v_all.float() * q_full[c0:c1]).sum(dim=-1)
                ws_gram[row, sp] = v_all.float() @ v_all.float().T
            else:
                ws_ss0[row, sp] = (p_chunk.float() ** 2).sum()

    packed_i32 = torch.full((num_tokens, row_bytes // 4), 0x5A5A5A5A, dtype=torch.int32)
    packed_u8 = packed_i32.view(torch.uint8)
    packed_writes = torch.zeros((num_tokens, row_bytes), dtype=torch.int32)
    bf16_out = (
        torch.empty((num_tokens, hidden), dtype=torch.bfloat16)
        if write_bf16_out
        else None
    )

    for row in range(num_tokens):
        if num_blocks > 0:
            dot_acc = ws_dot[row].sum(dim=0)
            g_acc = ws_gram[row].sum(dim=0)
            ss_acc = torch.diagonal(g_acc)
            rstd = torch.rsqrt(ss_acc * (1.0 / HIDDEN_SIZE) + eps)
            logits = dot_acc * rstd
            logits[num_blocks + 1 :] = -float("inf")
            w = torch.softmax(logits[: num_blocks + 1], dim=0)
            w_full = torch.zeros(16, dtype=torch.float32)
            w_full[: num_blocks + 1] = w
            mixed_sq = torch.clamp(
                (g_acc * (w_full[:, None] * w_full[None, :])).sum(), min=0.0
            )
            out_rstd = torch.rsqrt(mixed_sq * (1.0 / HIDDEN_SIZE) + output_norm_eps)
            w_blocks = w[:num_blocks]
            w_prefix = w[num_blocks]
        else:
            ss0_total = ws_ss0[row].sum()
            out_rstd = torch.rsqrt(ss0_total * (1.0 / HIDDEN_SIZE) + output_norm_eps)
            w_blocks = None
            w_prefix = None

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
                out_bf16 = (mixed * out_rstd * output_norm_weight[c0:c1].float()).to(
                    torch.bfloat16
                )
                if bf16_out is not None:
                    bf16_out[row, c0:c1] = out_bf16

                vals_g = out_bf16.float().view(2, 4, 32)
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
                codes = (
                    (vals_g * inv_scale[..., None])
                    .to(torch.float8_e4m3fn)
                    .view(torch.uint8)
                    .reshape(k_step)
                )
                packed_u8[row, c0:c1] = codes
                packed_writes[row, c0:c1] += 1

                kt_base = sp * k_tiles_per_split + (k_off // 128)
                s0 = HIDDEN_SIZE + kt_base * 4
                packed_u8[row, s0 : s0 + 8] = sf.to(torch.uint8).reshape(8)
                packed_writes[row, s0 : s0 + 8] += 1

    return packed_i32, bf16_out, packed_writes


# ---------------------------------------------------------------------------
# 1. Env var registration & COMPILE_FACTORS
# ---------------------------------------------------------------------------


def test_env_and_compile_factors_registration(monkeypatch: pytest.MonkeyPatch):
    import vllm.envs as envs
    from vllm.envs_compile_factors import COMPILE_FACTORS, NOT_COMPILE_FACTORS

    assert "VLLM_KIMI_K3_SM120_SP_AG_MXFP8" in envs.environment_variables
    assert "VLLM_KIMI_K3_SM120_SP_AG_MXFP8" in COMPILE_FACTORS
    assert "VLLM_KIMI_K3_SM120_SP_AG_MXFP8" not in NOT_COMPILE_FACTORS

    monkeypatch.delenv("VLLM_KIMI_K3_SM120_SP_AG_MXFP8", raising=False)
    assert envs.VLLM_KIMI_K3_SM120_SP_AG_MXFP8 is False
    assert envs.compile_factors()["VLLM_KIMI_K3_SM120_SP_AG_MXFP8"] is False

    monkeypatch.setenv("VLLM_KIMI_K3_SM120_SP_AG_MXFP8", "1")
    assert envs.VLLM_KIMI_K3_SM120_SP_AG_MXFP8 is True
    assert envs.compile_factors()["VLLM_KIMI_K3_SM120_SP_AG_MXFP8"] is True

    envs_src = ENVS_PY.read_text()
    assert "VLLM_KIMI_K3_SM120_SP_AG_MXFP8: bool = False" in envs_src


# ---------------------------------------------------------------------------
# 2. Pack / unpack + F8_128x4 swizzle byte-for-byte parity
# ---------------------------------------------------------------------------


def test_packed_layout_dimensions_and_savings():
    from vllm.models.kimi_k3.nvidia.ops.sp_ag_mxfp8 import (
        packed_mxfp8_i32_cols,
        packed_mxfp8_row_bytes,
    )

    bf16_row_bytes = HIDDEN_SIZE * 2  # 14,336 B
    kda_bytes = packed_mxfp8_row_bytes(HIDDEN_SIZE)
    assert kda_bytes == 7392
    assert packed_mxfp8_i32_cols(HIDDEN_SIZE) == 1848
    assert kda_bytes % 16 == 0
    assert (1.0 - kda_bytes / bf16_row_bytes) == pytest.approx(0.484375, abs=1e-6)

    dsa160_bytes = packed_mxfp8_row_bytes(HIDDEN_SIZE, extra_bf16_cols=160)
    assert dsa160_bytes == 7712
    assert packed_mxfp8_i32_cols(HIDDEN_SIZE, extra_bf16_cols=160) == 1928
    assert dsa160_bytes % 16 == 0

    dsa192_bytes = packed_mxfp8_row_bytes(HIDDEN_SIZE, extra_bf16_cols=192)
    assert dsa192_bytes == 7776
    assert packed_mxfp8_i32_cols(HIDDEN_SIZE, extra_bf16_cols=192) == 1944
    assert dsa192_bytes % 16 == 0

    with pytest.raises(AssertionError):
        packed_mxfp8_row_bytes(7168, extra_bf16_cols=4)
    with pytest.raises(AssertionError):
        packed_mxfp8_row_bytes(7104)


@pytest.mark.parametrize("num_tokens", [1, 5, 8, 13, 40, 127, 128, 129, 160, 256])
@pytest.mark.parametrize("tp_size", [4, 8])
@pytest.mark.parametrize("extra_bf16_cols", [0, 160, 192])
def test_pack_ag_unpack_f8_128x4_byte_exact(
    num_tokens: int,
    tp_size: int,
    extra_bf16_cols: int,
):
    from vllm.model_executor.layers.quantization.utils.mxfp8_activation import (
        mxfp8_quantize_b12x_swizzled_reference,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kMxfp8Dynamic,
    )
    from vllm.models.kimi_k3.nvidia.ops.sp_ag_mxfp8 import (
        pack_mxfp8_rows_i32,
        packed_mxfp8_row_bytes,
        sp_all_gather_packed_mxfp8,
        unpack_sp_mxfp8_swizzled,
    )

    gen = torch.Generator().manual_seed(1000 + num_tokens * 31 + extra_bf16_cols)
    x_full = (
        torch.randn((num_tokens, HIDDEN_SIZE), dtype=torch.bfloat16, generator=gen)
        * 3.5
    )
    # Include an all-zero row and an extreme magnitude row to stress UE8M0 unity
    # (amax == 0 -> sf=127) and scale exponent rounding.
    x_full[0].zero_()
    if num_tokens > 1:
        x_full[-1, :32] = torch.tensor(600.0, dtype=torch.bfloat16)

    wkv_weight = (
        torch.randn((extra_bf16_cols, HIDDEN_SIZE), dtype=torch.bfloat16, generator=gen)
        * 0.05
        if extra_bf16_cols > 0
        else None
    )

    # Simulate SP sharding with TP-aligned padding.
    shard_rows = (num_tokens + tp_size - 1) // tp_size
    padded_tokens = shard_rows * tp_size
    x_padded = torch.zeros((padded_tokens, HIDDEN_SIZE), dtype=torch.bfloat16)
    x_padded[:num_tokens] = x_full

    mxfp8_bf16_cols = packed_mxfp8_row_bytes(HIDDEN_SIZE) // 2
    packed_shards = []
    wkv_shards = []
    for r in range(tp_size):
        shard = x_padded[r * shard_rows : (r + 1) * shard_rows].contiguous()
        p_i32 = pack_mxfp8_rows_i32(shard, extra_bf16_cols=extra_bf16_cols)
        if wkv_weight is not None:
            wkv_dst = p_i32.view(torch.bfloat16)[:, mxfp8_bf16_cols:]
            torch.mm(shard, wkv_weight.t(), out=wkv_dst)
            wkv_shards.append(torch.mm(shard, wkv_weight.t()))
        packed_shards.append(p_i32)

    gathered_i32 = torch.cat(packed_shards, dim=0).contiguous()

    # 1. Public API (`sp_all_gather_packed_mxfp8` + `unpack_sp_mxfp8_swizzled`).
    qa, extra_out = sp_all_gather_packed_mxfp8(
        packed_shards[0],
        num_tokens,
        HIDDEN_SIZE,
        torch.bfloat16,
        extra_bf16_cols=extra_bf16_cols,
        all_gather_fn=lambda _: gathered_i32,
    )
    ref_codes, ref_scales = mxfp8_quantize_b12x_swizzled_reference(x_full)

    assert qa.quant_key == kMxfp8Dynamic
    assert qa.orig_dtype == torch.bfloat16
    assert qa.orig_shape == torch.Size((num_tokens, HIDDEN_SIZE))
    assert torch.equal(qa.data.view(torch.uint8), ref_codes.view(torch.uint8))
    assert torch.equal(qa.scale, ref_scales)

    if wkv_weight is not None:
        assert extra_out is not None
        assert extra_out.shape == (num_tokens, extra_bf16_cols)
        assert extra_out.dtype == torch.bfloat16
        expected_sharded_wkv = torch.cat(wkv_shards, dim=0)[:num_tokens]
        assert torch.equal(extra_out, expected_sharded_wkv)
        expected_full_wkv = torch.mm(x_full, wkv_weight.t())
        assert torch.allclose(
            extra_out.float(), expected_full_wkv.float(), atol=1e-2, rtol=1e-2
        )
    else:
        assert extra_out is None

    # 2. Exact Triton kernel CPU mirror: byte-exact + every word written once.
    (
        k_codes,
        k_scales,
        k_extra,
        c_writes,
        s_writes,
        e_writes,
    ) = _cpu_mirror_unpack_sp_mxfp8_swizzled_kernel(
        gathered_i32,
        num_tokens,
        HIDDEN_SIZE,
        torch.bfloat16,
        extra_bf16_cols=extra_bf16_cols,
    )
    assert torch.equal(k_codes.view(torch.uint8), ref_codes.view(torch.uint8))
    assert torch.equal(k_scales, ref_scales)
    assert (c_writes == 1).all()
    assert (s_writes == 1).all()
    if wkv_weight is not None:
        assert k_extra is not None and e_writes is not None
        assert torch.equal(k_extra, extra_out)
        assert (e_writes == 1).all()

    # 3. Zero-token edge case.
    qa0, extra0 = unpack_sp_mxfp8_swizzled(
        gathered_i32[:0].contiguous(),
        0,
        HIDDEN_SIZE,
        torch.bfloat16,
        extra_bf16_cols=extra_bf16_cols,
    )
    assert qa0.data.shape == (0, HIDDEN_SIZE)
    assert qa0.scale.numel() == 0
    if extra_bf16_cols > 0:
        assert extra0 is not None and extra0.shape == (0, extra_bf16_cols)
    else:
        assert extra0 is None


# ---------------------------------------------------------------------------
# 3. Fused AttnRes packed MXFP8 mirror & kernel dispatch
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num_tokens,num_splits", [(1, 28), (5, 28), (8, 14)])
@pytest.mark.parametrize("num_blocks", [0, 1, 2, 8])
@pytest.mark.parametrize("extra_bf16_cols,write_bf16", [(0, False), (160, True)])
def test_fused_split_d_packed_attn_res_disjoint_and_byte_exact(
    num_tokens: int,
    num_splits: int,
    num_blocks: int,
    extra_bf16_cols: int,
    write_bf16: bool,
):
    from vllm.model_executor.layers.quantization.utils.mxfp8_activation import (
        mxfp8_quantize_b12x_swizzled_reference,
    )
    from vllm.models.kimi_k3.nvidia.ops.sp_ag_mxfp8 import unpack_sp_mxfp8_swizzled

    gen = torch.Generator().manual_seed(42 + num_tokens * 7 + num_blocks)
    prefix = torch.randn((num_tokens, HIDDEN_SIZE), dtype=torch.bfloat16, generator=gen)
    delta = (
        torch.randn((num_tokens, HIDDEN_SIZE), dtype=torch.bfloat16, generator=gen)
        if num_blocks > 0
        else None
    )
    blocks = torch.randn(
        (num_tokens, 8, HIDDEN_SIZE), dtype=torch.bfloat16, generator=gen
    )
    norm_w = torch.randn((HIDDEN_SIZE,), dtype=torch.bfloat16, generator=gen)
    qk_w = torch.randn((HIDDEN_SIZE,), dtype=torch.bfloat16, generator=gen)
    out_norm_w = torch.randn((HIDDEN_SIZE,), dtype=torch.bfloat16, generator=gen)

    packed_i32, bf16_out, writes = _cpu_mirror_split_d_packed_attn_res(
        prefix,
        delta,
        blocks,
        norm_w,
        qk_w,
        out_norm_w,
        num_blocks=num_blocks,
        num_splits=num_splits,
        eps=1e-6,
        output_norm_eps=1e-6,
        extra_bf16_cols=extra_bf16_cols,
        write_bf16_out=write_bf16,
    )
    # Every MXFP8 code & scale byte written exactly once; optional tail untouched.
    assert (writes[:, :7392] == 1).all()
    if extra_bf16_cols > 0:
        assert (writes[:, 7392:] == 0).all()
        assert bf16_out is not None
        # Compare unpacked fused packed_i32 against standalone quant of bf16_out.
        qa, _ = unpack_sp_mxfp8_swizzled(
            packed_i32,
            num_tokens,
            HIDDEN_SIZE,
            torch.bfloat16,
            extra_bf16_cols=extra_bf16_cols,
        )
        ref_codes, ref_scales = mxfp8_quantize_b12x_swizzled_reference(bf16_out)
        assert torch.equal(qa.data.view(torch.uint8), ref_codes.view(torch.uint8))
        assert torch.equal(qa.scale, ref_scales)
    else:
        assert bf16_out is None


def test_attn_res_packed_mxfp8_sm120_dispatch_schedule():
    """Verify `attn_res_packed_mxfp8` dispatches Split-D S=28/14, S=1
    (`_attn_res_7168_kernel`), and generic `_attn_res_kernel(..., PACKED_MXFP8=True)`
    with zero padding CTAs and exact `WRITE_BF16_OUT` / `STRIDE_PACKED_U8`."""
    calls: list[tuple] = []

    class _FakeKernel:
        def __init__(self, tag: str):
            self.tag = tag

        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                calls.append(
                    (
                        self.tag,
                        grid,
                        kwargs.get("PACKED_MXFP8"),
                        kwargs.get("WRITE_BF16_OUT"),
                        kwargs.get("STRIDE_PACKED_U8"),
                    )
                )

            return _launch

    select_splits = _extract_fn(ATTN_RES_PY, "select_sm120_decode_splits", {})
    ns = {
        "torch": torch,
        "envs": SimpleNamespace(
            VLLM_KIMI_K3_SM120_SP_AG_MXFP8=True,
            VLLM_BATCH_INVARIANT=False,
        ),
        "triton": SimpleNamespace(next_power_of_2=lambda n: 1 << (n - 1).bit_length()),
        "current_platform": SimpleNamespace(
            is_cuda=lambda: True,
            is_device_capability=lambda c: c == 120,
            is_arch_support_pdl=lambda: True,
        ),
        "_validate_attn_res_shapes": lambda *a, **k: None,
        "_sm120_sp_ag_mxfp8_eligible": lambda *a, **k: True,
        "select_sm120_decode_splits": select_splits,
        "_attn_res_7168_kernel": _FakeKernel("7168_kernel"),
        "_attn_res_7168_split_pass1_kernel": _FakeKernel("split_pass1"),
        "_attn_res_7168_split_pass2_kernel": _FakeKernel("split_pass2"),
        "_attn_res_kernel": _FakeKernel("stock_kernel"),
        "_ATTN_RES_7168_HIDDEN": HIDDEN_SIZE,
        "_ATTN_RES_SM120_DECODE_VALID_SPLITS": (1, 14, 28),
        "_ATTN_RES_SM120_DECODE_WS_GRAM_STRIDE": 160,
        "_ATTN_RES_SM120_DECODE_WS_NONORM_STRIDE": 32,
    }
    ns["_launch_sm120_decode_attn_res"] = _extract_fn(
        ATTN_RES_PY, "_launch_sm120_decode_attn_res", ns
    )
    packed_fn = _extract_fn(ATTN_RES_PY, "attn_res_packed_mxfp8", ns)

    w = torch.ones((HIDDEN_SIZE,), dtype=torch.bfloat16)

    # 1. M_shard=5, nb=2, KDA (extra=0, emit_bf16=False) -> Split-D S=28, no pad CTA.
    p5 = torch.zeros((5, HIDDEN_SIZE), dtype=torch.bfloat16)
    b5 = torch.zeros((5, 8, HIDDEN_SIZE), dtype=torch.bfloat16)
    calls.clear()
    packed, bf16 = packed_fn(
        p5, p5, b5, w, w, w, 2, -1, 1e-6, 1e-6, extra_bf16_cols=0, emit_bf16_out=False
    )
    assert packed.shape == (5, 1848) and packed.dtype == torch.int32
    assert bf16 is None
    assert calls == [
        ("split_pass1", (5, 28), None, None, None),
        ("split_pass2", (5, 28), True, False, 7392),
    ]

    # 2. M_shard=8, nb=1 (layers 1..12!), DSA (extra=160, emit_bf16=True) -> S=1.
    p8 = torch.zeros((8, HIDDEN_SIZE), dtype=torch.bfloat16)
    b8 = torch.zeros((8, 8, HIDDEN_SIZE), dtype=torch.bfloat16)
    calls.clear()
    packed, bf16 = packed_fn(
        p8, p8, b8, w, w, w, 1, -1, 1e-6, 1e-6, extra_bf16_cols=160, emit_bf16_out=True
    )
    assert packed.shape == (8, 1928)
    assert bf16 is not None and bf16.shape == (8, HIDDEN_SIZE)
    assert calls == [("7168_kernel", (8,), True, True, 7712)]

    # 3. M_shard=16, nb=4 -> Split-D S=14.
    p16 = torch.zeros((16, HIDDEN_SIZE), dtype=torch.bfloat16)
    b16 = torch.zeros((16, 8, HIDDEN_SIZE), dtype=torch.bfloat16)
    calls.clear()
    packed_fn(
        p16,
        p16,
        b16,
        w,
        w,
        w,
        4,
        -1,
        1e-6,
        1e-6,
        extra_bf16_cols=0,
        emit_bf16_out=False,
    )
    assert calls == [
        ("split_pass1", (16, 14), None, None, None),
        ("split_pass2", (16, 14), True, False, 7392),
    ]

    # 4. M_shard=64, nb=4 -> generic _attn_res_kernel with PACKED_MXFP8=True.
    p64 = torch.zeros((64, HIDDEN_SIZE), dtype=torch.bfloat16)
    b64 = torch.zeros((64, 8, HIDDEN_SIZE), dtype=torch.bfloat16)
    calls.clear()
    packed_fn(
        p64,
        p64,
        b64,
        w,
        w,
        w,
        4,
        -1,
        1e-6,
        1e-6,
        extra_bf16_cols=192,
        emit_bf16_out=True,
    )
    assert calls == [("stock_kernel", (64,), True, True, 7776)]


# ---------------------------------------------------------------------------
# 4. PCIe IPC warmup width registration & routing (no NCCL fallback)
# ---------------------------------------------------------------------------


def test_pcie_ipc_warmup_widths_and_routing(monkeypatch: pytest.MonkeyPatch):
    from vllm.distributed.device_communicators.flashinfer_pcie_ipc_all_reduce import (
        FlashInferPcieIpcAllGather,
        all_gather_widths,
    )
    from vllm.distributed.device_communicators.pcie_ipc_envelope import (
        EnvelopeDecision,
    )
    from vllm.distributed.device_communicators.pcie_transport import (
        PcieCollectiveRouter,
        TransportContext,
    )

    class _FakeKDA(torch.nn.Module):
        def __init__(self, can_fuse: bool = True):
            super().__init__()
            self._can_fuse_in_proj_mxfp8 = can_fuse

    class _FakeDSA(torch.nn.Module):
        def __init__(
            self,
            *,
            wkv_dim: int = 160,
            supports_wkv: bool = True,
            can_share_g: bool = True,
            is_sparse: bool = True,
            packed: bool = False,
        ):
            super().__init__()
            self._packed = [] if packed else None
            self.dsa_indexer = SimpleNamespace(
                supports_precomputed_wkv=supports_wkv,
                wkv_index=SimpleNamespace(
                    weight=torch.empty((wkv_dim, HIDDEN_SIZE), dtype=torch.bfloat16)
                ),
            )
            self.mla_attn = SimpleNamespace(
                q_lora_rank=1536,
                fused_qkv_a_proj=object(),
                g_proj=object(),
                _can_fuse_qkv_a_mxfp8_input=True,
                _can_share_qkv_g_mxfp8_input=can_share_g,
                is_sparse=is_sparse,
                skip_topk=False,
            )

    envs_stub = SimpleNamespace(
        VLLM_KIMI_K3_SM120_SP_AG_MXFP8=False,
        VLLM_BATCH_INVARIANT=False,
    )
    layer_widths_fn = _extract_method(
        MODEL_PY,
        "KimiDecoderLayer",
        "tp_all_gather_widths",
        {
            "torch": torch,
            "envs": envs_stub,
            "KimiK3DeltaAttention": _FakeKDA,
            "KimiK3DSAAttention": _FakeDSA,
        },
    )
    mlp_widths_fn = _extract_method(
        MODEL_PY,
        "KimiMLP",
        "tp_all_gather_widths",
        {"torch": torch, "envs": envs_stub},
    )

    class _MockLayer(torch.nn.Module):
        def __init__(self, self_attn, *, sp: bool = True, attn_res: bool = True):
            super().__init__()
            self.use_sequence_parallel = sp
            self.use_attn_res = attn_res
            self.hidden_size = HIDDEN_SIZE
            self.self_attn = self_attn

        @property
        def tp_all_gather_widths(self):
            return layer_widths_fn(self)

    class _MockShardedMLP(torch.nn.Module):
        def __init__(self, sharded: bool = True, can_sp_ag: bool = True):
            super().__init__()
            self.shard_sequence_parallel = sharded
            self._can_sp_ag_gate_up_mxfp8 = can_sp_ag

        @property
        def tp_all_gather_widths(self):
            return mlp_widths_fn(self)

    model = torch.nn.Sequential(
        _MockLayer(_FakeKDA(can_fuse=True)),
        _MockLayer(_FakeDSA(wkv_dim=160)),
        _MockLayer(_FakeDSA(wkv_dim=192)),
        _MockLayer(_FakeDSA(wkv_dim=160, supports_wkv=False)),
        _MockLayer(_FakeDSA(wkv_dim=160, can_share_g=False)),
        _MockLayer(_FakeKDA(can_fuse=True), sp=False),
        _MockShardedMLP(sharded=True, can_sp_ag=True),
    )

    # Flag OFF: zero widths registered.
    assert all_gather_widths([model], dtype=torch.bfloat16) == set()

    # Flag ON: (1848, int32)->3696, (1928, int32)->3856, (1944, int32)->3888.
    envs_stub.VLLM_KIMI_K3_SM120_SP_AG_MXFP8 = True
    assert model[0].tp_all_gather_widths == ((1848, torch.int32),)
    assert model[1].tp_all_gather_widths == ((1928, torch.int32),)
    assert model[2].tp_all_gather_widths == ((1944, torch.int32),)
    assert model[3].tp_all_gather_widths == ()
    assert model[4].tp_all_gather_widths == ()
    assert model[5].tp_all_gather_widths == ()
    assert model[6].tp_all_gather_widths == ((1848, torch.int32),)
    assert all_gather_widths([model], dtype=torch.bfloat16) == {3696, 3856, 3888}

    # Verify FlashInferPcieIpcAllGather accepts (5, 1848) & (5, 1928) int32
    # directly via BF16 workspace view and prepares cdiv(num_tokens, tp_size).
    ag = FlashInferPcieIpcAllGather.__new__(FlashInferPcieIpcAllGather)
    ag.disabled = False
    ag.world_size = 8
    ag.rank = 0
    ag.device = torch.device("cpu")
    ag.dtype = torch.bfloat16
    ag.widths = frozenset({3696, 3856})
    ag._prepared_shapes = set()
    ag.ag_envelope = {
        3696: EnvelopeDecision.from_points([(1, True), (64, True)]),
        3856: EnvelopeDecision.from_points([(1, True), (64, True)]),
    }
    ag.max_rows = {3696: 64, 3856: 64}
    prepared_calls: list[list[tuple[int, int]]] = []
    ws = MagicMock()
    ws.max_numel = 567 * 3696
    ws.tuned_launch_config.return_value = "cfg_4p4"
    ws.all_gather.side_effect = lambda shard, config=None: shard.repeat(8, 1)
    ws.prepare.side_effect = lambda shapes, dtype=None: prepared_calls.append(
        list(shapes)
    )
    ag.workspace = ws

    # prepare_for_cudagraph_capture(40) prepares BOTH 40 AND cdiv(40, 8) = 5!
    ag.prepare_for_cudagraph_capture(40, None)
    assert prepared_calls == [[(5, 3696), (5, 3856), (40, 3696), (40, 3856)]]

    for i32_cols, ws_w in ((1848, 3696), (1928, 3856)):
        inp = torch.arange(5 * i32_cols, dtype=torch.int32).view(5, i32_cols)
        cuda_proxy = SimpleNamespace(
            is_cuda=True,
            is_contiguous=lambda: True,
            dim=lambda: 2,
            shape=(5, i32_cols),
            dtype=torch.int32,
            data_ptr=lambda: 0x1000,
        )
        assert ag._workspace_width(cuda_proxy) == ws_w
        assert ag.should_use(cuda_proxy) is True

        # Direct all_gather views int32 -> bfloat16 workspace width and back!
        direct_out = ag.all_gather(inp)
        assert direct_out.shape == (40, i32_cols)
        assert direct_out.dtype == torch.int32
        assert torch.equal(direct_out[:5], inp)
        (seen_shard,), _ = ws.tuned_launch_config.call_args
        assert seen_shard.dtype == torch.bfloat16
        assert seen_shard.shape == (5, ws_w)

        # Route through PcieCollectiveRouter: ar rejects int32, ag handles it!
        ar_stub = SimpleNamespace(
            should_use_all_gather=lambda *a, **k: False,
        )
        ag_router_stub = SimpleNamespace(
            should_use=lambda shard, target=None, *, context=None, _w=ws_w: (
                ag._workspace_width(shard) == _w and shard.shape[0] <= ag.max_rows[_w]
            ),
            all_gather=ag.all_gather,
        )
        router = PcieCollectiveRouter(
            world_size=8, ipc_all_reduce=ar_stub, ipc_all_gather=ag_router_stub
        )
        out = router.ipc_gather(inp, TransportContext.SM_FREE)
        assert out is not None
        assert out.shape == (40, i32_cols)
        assert out.dtype == torch.int32
        assert torch.equal(out[:5], inp)


# ---------------------------------------------------------------------------
# 5. KDA / DSA / MLA / KimiMLP / KimiMoE consumer behavior & DecoderLayer flow
# ---------------------------------------------------------------------------


def test_kda_mla_mlp_eligibility_and_cudagraph_parity(monkeypatch: pytest.MonkeyPatch):
    class _FakeCudaTensor:
        def __init__(self, shape, dtype=torch.bfloat16):
            self.shape = shape
            self.ndim = len(shape)
            self.dtype = dtype
            self.is_cuda = True

        def is_contiguous(self):
            return True

    gemv_fn = _extract_fn(
        REPO / "vllm/model_executor/kernels/linear/decode_gemv.py",
        "linear_uses_decode_gemv",
        {"torch": torch},
    )
    fake_gemv_mod = types.ModuleType("vllm.model_executor.kernels.linear.decode_gemv")
    fake_gemv_mod.linear_uses_decode_gemv = gemv_fn  # type: ignore[attr-defined]
    monkeypatch.setitem(
        sys.modules, "vllm.model_executor.kernels.linear.decode_gemv", fake_gemv_mod
    )

    envs_stub = SimpleNamespace(
        VLLM_KIMI_K3_SM120_SP_AG_MXFP8=False,
        VLLM_BATCH_INVARIANT=False,
    )
    platform_stub = SimpleNamespace(
        is_cuda=lambda: True,
        is_device_capability=lambda c: c == 120,
    )
    torch_stub = SimpleNamespace(
        bfloat16=torch.bfloat16,
        Tensor=_FakeCudaTensor,
        compiler=SimpleNamespace(is_compiling=lambda: False),
    )
    ns = {
        "envs": envs_stub,
        "current_platform": platform_stub,
        "torch": torch_stub,
        "get_tensor_model_parallel_world_size": lambda: 8,
    }
    kda_can = _extract_method(
        KDA_PY, "KimiK3DeltaAttention", "can_consume_sp_ag_mxfp8", ns
    )
    mla_extra = _extract_method(
        MLA_PY, "MultiHeadLatentAttentionWrapper", "sp_ag_mxfp8_extra_wkv_cols", ns
    )
    mlp_can = _extract_method(MODEL_PY, "KimiMLP", "_can_sp_ag_mxfp8", ns)

    plain_linear = SimpleNamespace()
    gemv_linear = SimpleNamespace(
        decode_gemv=SimpleNamespace(
            pairs=False,
            policy=SimpleNamespace(max_rows=24),
            _bypasses_to_b12x_zcgemv=lambda rows, gated=False: False,
        )
    )

    kda = SimpleNamespace(
        _can_fuse_in_proj_mxfp8=True,
        _projection_events=None,
        _projection_aux_stream=None,
        _projection_overlap_max_tokens=0,
        in_proj_qkvgfab=gemv_linear,
    )
    mla_dsa = SimpleNamespace(
        q_lora_rank=1536,
        fused_qkv_a_proj=plain_linear,
        g_proj=plain_linear,
        _can_fuse_qkv_a_mxfp8_input=True,
        _can_share_qkv_g_mxfp8_input=True,
        is_sparse=True,
        skip_topk=False,
        indexer=SimpleNamespace(
            supports_precomputed_wkv=True,
            wkv_index=SimpleNamespace(weight=_FakeCudaTensor((160, 7168))),
        ),
    )
    mlp_sharded = SimpleNamespace(
        shard_sequence_parallel=True,
        _can_sp_ag_gate_up_mxfp8=True,
        gate_up_proj=gemv_linear,
    )

    shard5 = _FakeCudaTensor((5, 7168))
    shard2 = _FakeCudaTensor((2, 7168))

    # Strictly OFF by default.
    assert kda_can(kda, shard5, 40) is False
    assert mla_extra(mla_dsa, shard5, 40) is None
    assert mlp_can(mlp_sharded, shard5) is False

    # Enable flag.
    envs_stub.VLLM_KIMI_K3_SM120_SP_AG_MXFP8 = True

    # KDA checks decode_gemv against full_num_tokens (NOT shard_rows=5!):
    # M=16 (<=24) -> False (uses decode_gemv); M=40 (>24) -> True!
    assert kda_can(kda, shard5, 16) is False
    assert kda_can(kda, shard5, 40) is True

    # DSA returns exact wkv_dim=160; non-sparse returns 0; missing g_proj fusion
    # or unsupported wkv_index returns None (never corrupts dsa_indexer/g_proj!).
    assert mla_extra(mla_dsa, shard5, 40) == 160
    mla_non_sparse = SimpleNamespace(**{**mla_dsa.__dict__, "is_sparse": False})
    assert mla_extra(mla_non_sparse, shard5, 40) == 0
    mla_bad_g = SimpleNamespace(
        **{**mla_dsa.__dict__, "_can_share_qkv_g_mxfp8_input": False}
    )
    assert mla_extra(mla_bad_g, shard5, 40) is None
    mla_bad_wkv = SimpleNamespace(
        **{
            **mla_dsa.__dict__,
            "indexer": SimpleNamespace(
                supports_precomputed_wkv=False,
                wkv_index=SimpleNamespace(weight=_FakeCudaTensor((160, 7168))),
            ),
        }
    )
    assert mla_extra(mla_bad_wkv, shard5, 40) is None
    mla_odd_wkv = SimpleNamespace(
        **{
            **mla_dsa.__dict__,
            "indexer": SimpleNamespace(
                supports_precomputed_wkv=True,
                wkv_index=SimpleNamespace(weight=_FakeCudaTensor((156, 7168))),
            ),
        }
    )
    assert mla_extra(mla_odd_wkv, shard5, 40) is None

    # Sharded KimiMLP checks full_rows = shard_rows * tp_size (2*8=16 <=24 -> False,
    # 5*8=40 >24 -> True).
    assert mlp_can(mlp_sharded, shard2) is False
    assert mlp_can(mlp_sharded, shard5) is True


@pytest.mark.parametrize("sp_ag_enabled", [False, True])
def test_process_weights_after_loading_standalone_sp_ag_mxfp8(
    monkeypatch: pytest.MonkeyPatch,
    sp_ag_enabled: bool,
):
    """Verify KDA, MLA, and sharded KimiMLP `process_weights_after_loading`
    enable prequantized MXFP8 input when `VLLM_KIMI_K3_SM120_SP_AG_MXFP8=1`
    even with `VLLM_KIMI_K3_SM120_DECODE_ATTN_RES_FUSE=0` and
    `VLLM_PREFILL_QUANT_FUSION=0` (and stay OFF when flag=0)."""
    monkeypatch.setattr(
        "vllm.model_executor.layers.fusion.mxfp8_swizzled.swizzled_mxfp8_in_features",
        lambda linear, *, allow_flashinfer_cutlass=None: getattr(
            linear, "_mock_k", None
        ),
    )

    platform_stub = SimpleNamespace(
        is_cuda=lambda: True,
        is_device_capability_family=lambda fam: fam == 120,
    )
    envs_stub = SimpleNamespace(
        VLLM_PREFILL_QUANT_FUSION=False,
        VLLM_SHARED_EXPERTS_SILU_MXFP8=False,
        VLLM_SHARED_EXPERTS_SILU_MXFP8_PAD_K=False,
        VLLM_KIMI_K3_SM120_DECODE_ATTN_RES_FUSE=False,
        VLLM_KIMI_K3_RING_HOP_OVERLAP=False,
        VLLM_KIMI_K3_DEFER_LAST_COMBINE=0,
        VLLM_KIMI_K3_SM120_SP_AG_MXFP8=sp_ag_enabled,
        VLLM_SM120_FLASHINFER_CUTLASS_MXFP8_FUSE=True,
        VLLM_BATCH_INVARIANT=False,
    )

    kda_pwal = _extract_method(
        KDA_PY,
        "KimiK3DeltaAttention",
        "process_weights_after_loading",
        {"envs": envs_stub, "current_platform": platform_stub},
    )
    kda = SimpleNamespace(
        hidden_size=HIDDEN_SIZE,
        head_dim=128,
        local_num_heads=16,
        gemm_rs_ar=None,
        in_proj_qkvgfab=SimpleNamespace(_mock_k=HIDDEN_SIZE),
        o_proj=SimpleNamespace(_mock_k=2048),
        o_norm=SimpleNamespace(bias=None, weight=None, activation="sigmoid"),
    )
    kda_pwal(kda)
    assert kda._can_fuse_in_proj_mxfp8 is sp_ag_enabled
    assert getattr(kda.in_proj_qkvgfab, "prequantized_input", False) is sp_ag_enabled

    mla_pwal = _extract_method(
        MLA_PY,
        "MultiHeadLatentAttentionWrapper",
        "process_weights_after_loading",
        {"envs": envs_stub, "current_platform": platform_stub, "torch": torch},
    )
    mla = SimpleNamespace(
        q_lora_rank=1536,
        is_sparse=True,
        skip_topk=False,
        o_proj=SimpleNamespace(_mock_k=2048),
        fused_qkv_a_proj=SimpleNamespace(_mock_k=HIDDEN_SIZE),
        g_proj=SimpleNamespace(_mock_k=HIDDEN_SIZE),
        indexer=SimpleNamespace(supports_precomputed_wkv=False, wkv_index=None),
    )
    mla_pwal(mla)
    assert mla._can_fuse_qkv_a_mxfp8_input is sp_ag_enabled
    assert mla._can_share_qkv_g_mxfp8_input is sp_ag_enabled
    assert getattr(mla.fused_qkv_a_proj, "prequantized_input", False) is sp_ag_enabled
    assert getattr(mla.g_proj, "prequantized_input", False) is sp_ag_enabled

    mlp_pwal = _extract_method(
        MODEL_PY,
        "KimiMLP",
        "process_weights_after_loading",
        {
            "envs": envs_stub,
            "current_platform": platform_stub,
            "RowParallelLinear": object,
            "SiluAndMul": object,
            "SituAndMul": object,
        },
    )
    mlp = SimpleNamespace(
        shard_sequence_parallel=True,
        gemm_rs_ar=None,
        act_fn=None,
        gate_up_proj=SimpleNamespace(
            _mock_k=HIDDEN_SIZE, bias=None, requires_unquantized_input=False
        ),
        down_proj=SimpleNamespace(),
    )
    mlp_pwal(mlp)
    assert mlp._can_sp_ag_gate_up_mxfp8 is sp_ag_enabled
    assert mlp._can_fuse_gate_up_mxfp8_input is False
    assert getattr(mlp.gate_up_proj, "prequantized_input", False) is sp_ag_enabled


def test_decoder_layer_sp_ag_mxfp8_end_to_end_kda_and_dsa(
    monkeypatch: pytest.MonkeyPatch,
):
    """End-to-end wiring of `KimiDecoderLayer._try_sp_ag_mxfp8_pre_attn_and_attention`
    for KDA (pure MXFP8, no BF16 output) and DSA (packed MXFP8 + exact BF16 wkv)."""
    from vllm.models.kimi_k3.nvidia.ops.sp_ag_mxfp8 import (
        pack_mxfp8_rows_i32,
        packed_mxfp8_row_bytes,
    )

    events: list[tuple] = []
    tp_size = 8
    full_m = 37  # non-multiple of 8 to test SP padding slicing!
    shard_m = (full_m + tp_size - 1) // tp_size  # 5

    bf16_norm_out = torch.randn((shard_m, HIDDEN_SIZE), dtype=torch.bfloat16)

    def _fake_attn_res_packed(
        prefix,
        delta,
        blocks,
        norm_w,
        qk_w,
        out_norm_w,
        *,
        num_blocks,
        block_write_idx,
        eps,
        output_norm_eps,
        extra_bf16_cols=0,
        emit_bf16_out=False,
    ):
        events.append(("attn_res_packed", extra_bf16_cols, emit_bf16_out))
        p_i32 = pack_mxfp8_rows_i32(bf16_norm_out, extra_bf16_cols=extra_bf16_cols)
        return p_i32, (bf16_norm_out.clone() if emit_bf16_out else None)

    def _fake_sp_all_gather(packed_i32: torch.Tensor) -> torch.Tensor:
        events.append(("sp_all_gather", tuple(packed_i32.shape), packed_i32.dtype))
        return packed_i32.repeat(tp_size, 1).contiguous()

    def _fake_sp_reduce_scatter(x: torch.Tensor) -> torch.Tensor:
        events.append(("sp_reduce_scatter", tuple(x.shape)))
        return x[:shard_m]

    monkeypatch.setattr(
        "vllm.models.kimi_k3.nvidia.ops.sp_ag_mxfp8.sp_all_gather",
        _fake_sp_all_gather,
    )

    envs_stub = SimpleNamespace(
        VLLM_KIMI_K3_SM120_SP_AG_MXFP8=False,
        VLLM_KIMI_K3_RING_HOP_OVERLAP=False,
    )
    ns = {
        "torch": torch,
        "envs": envs_stub,
        "_sm120_sp_ag_mxfp8_eligible": lambda *a, **k: True,
        "flush_pending_chunk_combine": lambda: events.append(("flush_combine",)),
        "pop_pending_chunk_combine": lambda h: None,
        "wait_pending_chunk_combine": lambda p: None,
        "attn_res_packed_mxfp8": _fake_attn_res_packed,
        "sp_reduce_scatter": _fake_sp_reduce_scatter,
    }
    try_sp_ag = _extract_method(
        MODEL_PY, "KimiDecoderLayer", "_try_sp_ag_mxfp8_pre_attn_and_attention", ns
    )

    def _make_layer(self_attn):
        w = torch.ones((HIDDEN_SIZE,), dtype=torch.bfloat16)
        return SimpleNamespace(
            self_attn=self_attn,
            block_write_idx=0,
            is_block_write_layer=True,
            prev_valid_blocks=0,
            self_attention_res_norm=SimpleNamespace(weight=w, variance_epsilon=1e-6),
            self_attention_res_proj=SimpleNamespace(weight=w.unsqueeze(0)),
            input_layernorm=SimpleNamespace(weight=w, variance_epsilon=1e-6),
        )

    positions = torch.arange(full_m, dtype=torch.int64)
    prefix = torch.randn((shard_m, HIDDEN_SIZE), dtype=torch.bfloat16)
    residual = torch.zeros((shard_m, 8, HIDDEN_SIZE), dtype=torch.bfloat16)

    # 1. KDA consumer: OFF returns None; ON packs (5, 1848) int32, emits no BF16.
    class _FakeKDAAttn:
        def can_consume_sp_ag_mxfp8(self, shard_h, full_n):
            return shard_h.shape == (shard_m, HIDDEN_SIZE) and full_n == full_m

        def __call__(self, *, hidden_states, positions, prequantized_mxfp8=None):
            assert prequantized_mxfp8 is not None
            assert hidden_states.shape == (full_m, HIDDEN_SIZE)
            assert prequantized_mxfp8.orig_shape == (full_m, HIDDEN_SIZE)
            assert prequantized_mxfp8.orig_dtype == torch.bfloat16
            events.append(("kda_attn", prequantized_mxfp8.data.shape))
            return torch.zeros((full_m, HIDDEN_SIZE), dtype=torch.bfloat16)

    kda_layer = _make_layer(_FakeKDAAttn())
    assert try_sp_ag(kda_layer, positions, None, residual, prefix) is None

    envs_stub.VLLM_KIMI_K3_SM120_SP_AG_MXFP8 = True
    events.clear()
    res = try_sp_ag(kda_layer, positions, None, residual, prefix)
    assert res is not None
    out, out_prefix, out_res = res
    assert out.shape == (shard_m, HIDDEN_SIZE)
    assert out_prefix is prefix and out_res is residual
    assert events == [
        ("flush_combine",),
        ("attn_res_packed", 0, False),
        ("sp_all_gather", (shard_m, 1848), torch.int32),
        ("kda_attn", (full_m, HIDDEN_SIZE)),
        ("sp_reduce_scatter", (full_m, HIDDEN_SIZE)),
    ]

    # 2. DSA consumer: packs (5, 1928) int32 with exact BF16 wkv_index tail!
    wkv_w = torch.randn((160, HIDDEN_SIZE), dtype=torch.bfloat16) * 0.1
    expected_wkv_full = torch.mm(bf16_norm_out, wkv_w.t()).repeat(tp_size, 1)[:full_m]

    class _FakeDSAAttn:
        def sp_ag_mxfp8_extra_wkv_cols(self, shard_h, full_n):
            return 160

        def project_local_wkv(self, bf16_shard, out):
            events.append(
                ("project_local_wkv", tuple(bf16_shard.shape), tuple(out.shape))
            )
            torch.mm(bf16_shard, wkv_w.t(), out=out)

        def __call__(
            self,
            *,
            hidden_states,
            positions,
            prequantized_mxfp8=None,
            precomputed_wkv=None,
        ):
            assert prequantized_mxfp8 is not None
            assert precomputed_wkv is not None
            assert precomputed_wkv.dtype == torch.bfloat16
            assert torch.equal(precomputed_wkv, expected_wkv_full)
            events.append(("dsa_attn", precomputed_wkv.shape))
            return torch.zeros((full_m, HIDDEN_SIZE), dtype=torch.bfloat16)

    dsa_layer = _make_layer(_FakeDSAAttn())
    events.clear()
    res_dsa = try_sp_ag(dsa_layer, positions, prefix, residual, prefix)
    assert res_dsa is not None
    assert events == [
        ("attn_res_packed", 160, True),
        ("project_local_wkv", (shard_m, HIDDEN_SIZE), (shard_m, 160)),
        ("sp_all_gather", (shard_m, 1928), torch.int32),
        ("dsa_attn", (full_m, 160)),
        ("sp_reduce_scatter", (full_m, HIDDEN_SIZE)),
    ]
    assert packed_mxfp8_row_bytes(HIDDEN_SIZE, 160) // 4 == 1928

    # 3. Ring-hop precedence: large prefill shards yield to ring-hop overlap.
    envs_stub.VLLM_KIMI_K3_RING_HOP_OVERLAP = True
    big_prefix = torch.zeros((1024, HIDDEN_SIZE), dtype=torch.bfloat16)
    big_pos = torch.arange(1024 * tp_size, dtype=torch.int64)
    assert try_sp_ag(kda_layer, big_pos, None, residual, big_prefix) is None


def test_kda_forward_uses_prequantized_orig_dtype_and_moe_gate_stays_bf16():
    """Verify KDA forward derives `core_attn_out` dtype from
    `prequantized_mxfp8.orig_dtype` (BF16, not FP8!), and KimiMoE keeps BF16
    inputs for the router gate (no SP all_gather on MoE)."""
    from vllm.model_executor.layers.fusion.quant_activation import (
        QuantizedActivation,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kMxfp8Dynamic,
    )

    captured: dict[str, object] = {}
    kda_fwd = _extract_method(
        KDA_PY,
        "KimiK3DeltaAttention",
        "forward",
        {
            "torch": torch,
            "envs": SimpleNamespace(
                VLLM_PREFILL_QUANT_FUSION=False,
                VLLM_BATCH_INVARIANT=False,
            ),
            "QuantizedActivation": QuantizedActivation,
        },
    )

    m = 16
    local_heads = 2
    head_dim = 128
    local_proj = local_heads * head_dim
    out_cols = 4 * local_proj + head_dim + local_heads

    def _fake_in_proj(inp):
        captured["in_proj_input"] = inp
        return (torch.zeros((m, out_cols), dtype=torch.bfloat16), None)

    def _fake_fb(f_a):
        return (torch.zeros((m, local_proj), dtype=torch.bfloat16), None)

    def _fake_inner(*, mixed_qkv, g1, g2, beta, core_attn_out, skip_o_norm):
        captured["core_attn_out_dtype"] = core_attn_out.dtype
        captured["core_attn_out_shape"] = tuple(core_attn_out.shape)
        return None

    kda_obj = SimpleNamespace(
        hidden_size=HIDDEN_SIZE,
        head_dim=head_dim,
        local_num_heads=local_heads,
        local_projection_size=local_proj,
        in_proj_padding=0,
        _projection_events=None,
        _projection_aux_stream=None,
        _projection_overlap_max_tokens=0,
        _can_fuse_o_norm_o_proj_mxfp8=False,
        gemm_rs_ar=None,
        in_proj_qkvgfab=_fake_in_proj,
        f_b_proj=_fake_fb,
        _forward=_fake_inner,
        o_proj=lambda x: (torch.zeros((m, HIDDEN_SIZE), dtype=torch.bfloat16), None),
    )
    qa = QuantizedActivation(
        data=torch.zeros((m, HIDDEN_SIZE), dtype=torch.float8_e4m3fn),
        scale=torch.full((K_TILES * 512,), 127, dtype=torch.uint8),
        orig_dtype=torch.bfloat16,
        orig_shape=torch.Size((m, HIDDEN_SIZE)),
        quant_key=kMxfp8Dynamic,
    )
    out = kda_fwd(
        kda_obj,
        qa.data,  # FP8 tensor (no BF16 materialization!)
        torch.arange(m),
        prequantized_mxfp8=qa,
    )
    assert captured["in_proj_input"] is qa
    assert captured["core_attn_out_dtype"] == torch.bfloat16
    assert captured["core_attn_out_shape"] == (1, m, local_heads, head_dim)
    assert out.shape == (m, HIDDEN_SIZE)

    # Confirm KimiMoE.forward never calls sp_all_gather and always passes BF16
    # `hidden_states` directly into `_maybe_overlap_router_and_down_proj`.
    model_tree = ast.parse(MODEL_PY.read_text())
    moe_cls = next(
        n
        for n in model_tree.body
        if isinstance(n, ast.ClassDef) and n.name == "KimiMoE"
    )
    moe_src = ast.get_source_segment(MODEL_PY.read_text(), moe_cls)
    assert moe_src is not None
    assert "sp_all_gather" not in moe_src


def test_kimi_mlp_sharded_sp_ag_mxfp8(monkeypatch: pytest.MonkeyPatch):
    """Verify `KimiMLP.forward` with `shard_sequence_parallel=True` stays BF16
    when flag=OFF and uses packed MXFP8 SP all_gather when flag=ON."""
    from vllm.model_executor.layers.fusion.quant_activation import (
        QuantizedActivation,
    )

    events: list[tuple] = []
    tp_size = 8
    shard_m = 5

    monkeypatch.setattr(
        "vllm.models.kimi_k3.nvidia.ops.sp_ag_mxfp8.sp_all_gather",
        lambda p: (
            events.append(("packed_ag", tuple(p.shape), p.dtype))
            or p.repeat(tp_size, 1).contiguous()
        ),
    )

    ns = {
        "torch": torch,
        "QuantizedActivation": QuantizedActivation,
        "get_tensor_model_parallel_world_size": lambda: tp_size,
        "sp_all_gather": lambda x: (
            events.append(("bf16_ag", tuple(x.shape), x.dtype))
            or x.repeat(tp_size, 1)
        ),
        "sp_reduce_scatter": lambda x: (
            events.append(("rs", tuple(x.shape))) or x[:shard_m]
        ),
    }
    mlp_fwd = _extract_method(MODEL_PY, "KimiMLP", "forward", ns)

    def _make_mlp(use_packed: bool):
        return SimpleNamespace(
            shard_sequence_parallel=True,
            gemm_rs_ar=None,
            _can_sp_ag_mxfp8=lambda x: use_packed,
            _forward_gate_up_act=lambda x: (
                events.append(
                    ("gate_up", isinstance(x, QuantizedActivation))
                )
                or torch.zeros((shard_m * tp_size, 1024), dtype=torch.bfloat16)
            ),
            down_proj=lambda x: (
                torch.zeros((shard_m * tp_size, HIDDEN_SIZE), dtype=torch.bfloat16),
                None,
            ),
        )

    x_shard = torch.randn((shard_m, HIDDEN_SIZE), dtype=torch.bfloat16)

    events.clear()
    mlp_fwd(_make_mlp(False), x_shard)
    assert events == [
        ("bf16_ag", (shard_m, HIDDEN_SIZE), torch.bfloat16),
        ("gate_up", False),
        ("rs", (shard_m * tp_size, HIDDEN_SIZE)),
    ]

    events.clear()
    mlp_fwd(_make_mlp(True), x_shard)
    assert events == [
        ("packed_ag", (shard_m, 1848), torch.int32),
        ("gate_up", True),
        ("rs", (shard_m * tp_size, HIDDEN_SIZE)),
    ]


# ---------------------------------------------------------------------------
# 6. #67 Rule #3 AST guard, VETO guard, and warmup wiring
# ---------------------------------------------------------------------------


def test_rule67_no_bare_stream_capturing_and_veto_invariants():
    """#67 Rule #3: zero bare `is_current_stream_capturing()` in all new and
    modified functions, plus VETO compliance and warmup registration."""
    targets: list[tuple[pathlib.Path, str | None, str]] = [
        (SP_AG_MXFP8_PY, None, "packed_mxfp8_row_bytes"),
        (SP_AG_MXFP8_PY, None, "packed_mxfp8_i32_cols"),
        (SP_AG_MXFP8_PY, None, "_pack_mxfp8_rows_i32_kernel"),
        (SP_AG_MXFP8_PY, None, "_unpack_sp_mxfp8_swizzled_kernel"),
        (SP_AG_MXFP8_PY, None, "pack_mxfp8_rows_i32"),
        (SP_AG_MXFP8_PY, None, "unpack_sp_mxfp8_swizzled"),
        (SP_AG_MXFP8_PY, None, "sp_all_gather_packed_mxfp8"),
        (ATTN_RES_PY, None, "_sm120_sp_ag_mxfp8_eligible"),
        (ATTN_RES_PY, None, "_store_chunk_7168"),
        (ATTN_RES_PY, None, "_attn_res_7168_kernel"),
        (ATTN_RES_PY, None, "_attn_res_7168_split_pass2_kernel"),
        (ATTN_RES_PY, None, "_launch_sm120_decode_attn_res"),
        (ATTN_RES_PY, None, "_attn_res_kernel"),
        (ATTN_RES_PY, None, "attn_res_packed_mxfp8"),
        (KDA_PY, "KimiK3DeltaAttention", "process_weights_after_loading"),
        (KDA_PY, "KimiK3DeltaAttention", "can_consume_sp_ag_mxfp8"),
        (DSA_PY, "KimiK3DSAAttention", "sp_ag_mxfp8_extra_wkv_cols"),
        (DSA_PY, "KimiK3DSAAttention", "project_local_wkv"),
        (DSA_PY, "KimiK3DSAAttention", "forward"),
        (MLA_PY, "MultiHeadLatentAttentionWrapper", "process_weights_after_loading"),
        (MLA_PY, "MultiHeadLatentAttentionWrapper", "sp_ag_mxfp8_extra_wkv_cols"),
        (MODEL_PY, "KimiMLP", "process_weights_after_loading"),
        (MODEL_PY, "KimiMLP", "tp_all_gather_widths"),
        (MODEL_PY, "KimiMLP", "_can_sp_ag_mxfp8"),
        (MODEL_PY, "KimiMLP", "forward"),
        (MODEL_PY, "KimiDecoderLayer", "tp_all_gather_widths"),
        (MODEL_PY, "KimiDecoderLayer", "_try_sp_ag_mxfp8_pre_attn_and_attention"),
        (MODEL_PY, "KimiDecoderLayer", "forward"),
        (PCIE_IPC_PY, "FlashInferPcieIpcAllGather", "prepare_for_cudagraph_capture"),
        (WARMUP_PY, None, "_warm_attn_res"),
    ]
    for path, cls_name, fn_name in targets:
        src = path.read_text()
        tree = ast.parse(src, filename=str(path))
        if cls_name is None:
            fn_node = next(
                (
                    n
                    for n in tree.body
                    if isinstance(n, ast.FunctionDef) and n.name == fn_name
                ),
                None,
            )
        else:
            cls_node = next(
                (
                    n
                    for n in tree.body
                    if isinstance(n, ast.ClassDef) and n.name == cls_name
                ),
                None,
            )
            assert cls_node is not None, f"Class {cls_name} not found in {path}"
            fn_node = next(
                (
                    n
                    for n in cls_node.body
                    if isinstance(n, ast.FunctionDef) and n.name == fn_name
                ),
                None,
            )
        assert fn_node is not None, f"{cls_name}.{fn_name} not found in {path}"
        snippet = ast.get_source_segment(src, fn_node)
        assert snippet is not None
        assert "is_current_stream_capturing" not in snippet, (
            f"{path.name}:{cls_name}.{fn_name} calls bare is_current_stream_capturing()"
        )
        assert "cuMemsetD32Async" not in snippet

    # Warmup wires VLLM_KIMI_K3_SM120_SP_AG_MXFP8 + both new ops.
    warmup_src = WARMUP_PY.read_text()
    assert "VLLM_KIMI_K3_SM120_SP_AG_MXFP8" in warmup_src
    assert "attn_res_packed_mxfp8" in warmup_src
    assert "unpack_sp_mxfp8_swizzled" in warmup_src
