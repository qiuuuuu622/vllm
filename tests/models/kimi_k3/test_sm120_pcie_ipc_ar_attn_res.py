# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for SM120 single-kernel lossless BF16 PCIe-IPC
ReduceScatter / AllReduce + AttnRes fusion (`VLLM_KIMI_K3_SM120_IPC_ATTN_RES_FUSE`)."""

from __future__ import annotations

import ast
import pathlib
from types import SimpleNamespace
from typing import Any

import pytest
import torch

import vllm.envs as envs
from vllm.config import (
    CUDAGraphMode,
    DeviceConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.envs_compile_factors import COMPILE_FACTORS, NOT_COMPILE_FACTORS
from vllm.forward_context import cudagraph_capture_warmup
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    MXFP8_BLOCK_SIZE,
    MXFP8_VALUE_DTYPE,
)
from vllm.models.kimi_k3.nvidia.ops import sm120_pcie_ipc_ar_attn_res as ipc_ar_mod
from vllm.models.kimi_k3.nvidia.ops.sm120_pcie_ipc_ar_attn_res import (
    SM120_IPC_ATTN_RES_HIDDEN,
    SM120_IPC_ATTN_RES_MAX_ROWS,
    DeferredCollectiveDelta,
    can_defer_collective_to_attn_res,
    can_defer_mlp_output_collective,
    can_defer_moe_output_collective,
    can_defer_o_proj_all_reduce,
    close_sm120_pcie_ipc_attn_res_workspaces,
    fused_collective_attn_res,
    fused_collective_attn_res_packed_mxfp8,
    fused_collective_attn_res_with_mxfp8,
    get_sm120_pcie_ipc_attn_res_workspace,
    materialize_deferred_collective_delta,
    sm120_pcie_ipc_attn_res_capture,
    sp_pad_for_reduce_scatter,
)
from vllm.models.kimi_k3.nvidia.ops.sp_ag_mxfp8 import (
    _pack_mxfp8_rows_cpu,
    packed_mxfp8_i32_cols,
    packed_mxfp8_row_bytes,
)

REPO = pathlib.Path(__file__).resolve().parents[3]
IPC_AR_PY = REPO / "vllm/models/kimi_k3/nvidia/ops/sm120_pcie_ipc_ar_attn_res.py"
MODEL_PY = REPO / "vllm/models/kimi_k3/nvidia/model.py"
KDA_PY = REPO / "vllm/models/kimi_k3/nvidia/kda.py"
MLA_PY = REPO / "vllm/model_executor/layers/mla.py"
MOE_RUNNER_PY = REPO / "vllm/model_executor/layers/fused_moe/runner/moe_runner.py"
LATENT_MOE_PY = REPO / "vllm/models/kimi_k3/nvidia/latent_moe_runner.py"
CUDA_COMM_PY = REPO / "vllm/distributed/device_communicators/cuda_communicator.py"
KERNEL_WARMUP_PY = REPO / "vllm/model_executor/warmup/kernel_warmup.py"
TRITON_WARMUP_PY = REPO / "vllm/model_executor/warmup/kimi_k3_triton_warmup.py"

HIDDEN = 7168
K_TILES = HIDDEN // 128  # 56
THREADS = 896
WARPS = 28
PACK_ELEMS = 8
QUARTER_PACKS = (HIDDEN // PACK_ELEMS) // 4  # 224


@pytest.fixture(autouse=True)
def _clean_workspace_registry():
    ipc_ar_mod._WORKSPACES.clear()
    ipc_ar_mod._DISABLED_KEYS.clear()
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu"))):
        yield
    ipc_ar_mod._WORKSPACES.clear()
    ipc_ar_mod._DISABLED_KEYS.clear()


class _CudaAlignedTensor(torch.Tensor):
    """CPU-backed tensor reporting `is_cuda=True` with 16-byte aligned `data_ptr`."""

    @property
    def is_cuda(self) -> bool:  # type: ignore[override]
        return True


def _as_cuda(t: torch.Tensor) -> torch.Tensor:
    out = t.contiguous()
    if out.data_ptr() % 16 != 0:
        raw = torch.empty(out.numel() + 16, dtype=out.dtype)
        off = ((-raw.data_ptr()) % 16) // out.element_size()
        aligned = raw[off : off + out.numel()].view(out.shape)
        aligned.copy_(out)
        out = aligned
    assert out.data_ptr() % 16 == 0
    return out.as_subclass(_CudaAlignedTensor)


def _reference_attn_res_f32(
    prefix_in: torch.Tensor | None,
    delta: torch.Tensor,
    blocks: torch.Tensor,
    norm_weight: torch.Tensor,
    qk_weight: torch.Tensor,
    output_norm_weight: torch.Tensor | None,
    *,
    num_blocks: int,
    block_write_idx: int,
    eps: float = 1e-6,
    output_norm_eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact math reference for BF16 AttnRes (+ optional output RMSNorm)."""
    p_new = (
        delta.to(torch.bfloat16)
        if prefix_in is None
        else (prefix_in.to(torch.float32) + delta.to(torch.float32)).to(torch.bfloat16)
    )
    blocks_out = blocks.clone()
    if block_write_idx >= 0:
        blocks_out[:, block_write_idx, :] = p_new

    p_f32 = p_new.to(torch.float32)
    if num_blocks == 0:
        mixed = p_f32
    else:
        qw = norm_weight.to(torch.float32) * qk_weight.to(torch.float32)
        b_active = blocks[:, :num_blocks, :].to(torch.float32)
        candidates = torch.cat([b_active, p_f32.unsqueeze(1)], dim=1)  # [M, nb+1, H]
        rms_inv = torch.rsqrt(candidates.square().mean(dim=-1) + eps)
        dots = (candidates * qw).sum(dim=-1)
        logits = dots * rms_inv
        weights = torch.softmax(logits, dim=-1)
        mixed = (weights.unsqueeze(-1) * candidates).sum(dim=1)

    if output_norm_weight is not None:
        inv_rms = torch.rsqrt(
            mixed.square().mean(dim=-1, keepdim=True) + output_norm_eps
        )
        out_f32 = mixed * inv_rms * output_norm_weight.to(torch.float32)
    else:
        out_f32 = mixed
    return out_f32.to(torch.bfloat16), p_new, blocks_out


def simulate_sm120_pcie_ipc_attn_res_cpu(
    rank_collective_inputs: list[torch.Tensor],
    rank_prefixes: list[torch.Tensor | None],
    rank_delta_locals: list[torch.Tensor | None],
    rank_blocks: list[torch.Tensor],
    norm_weight: torch.Tensor,
    qk_weight: torch.Tensor,
    output_norm_weight: torch.Tensor | None,
    *,
    is_all_reduce: bool,
    ordered_4plus4: bool,
    num_blocks: int,
    block_write_idx: int,
    quant_mode: int = 0,
    m_pad: int = 0,
    extra_bf16_cols: int = 0,
    write_bf16_out: bool = True,
    eps: float = 1e-6,
    output_norm_eps: float = 1e-6,
) -> list[dict[str, torch.Tensor | None]]:
    """Bit-exact multi-rank CPU mirror of `sm120_pcie_ipc_ar_attn_res.cuh`.

    - 896 threads (28 warps x 32 lanes) x 1 `uint4` (8 BF16) = 7,168 cols
    - Flat RS/AR (TP2/TP4/TP8) and 2-stage 4+4 island RS/AR (TP8)
    - 4-lane warp-shuffle UE8M0 MXFP8 quantization + F8_128x4 swizzle +
      0x7F7F7F7F unity tail padding + dual Humming scales + packed_mxfp8.
    """
    world_size = len(rank_collective_inputs)
    assert world_size in (2, 4, 8)
    use_4plus4 = world_size == 8 and ordered_4plus4

    if is_all_reduce:
        rows = int(rank_collective_inputs[0].shape[0])
    else:
        rows = int(rank_collective_inputs[0].shape[0]) // world_size

    eff_m_pad = max(m_pad, rows)

    # 1. Simulate collective stage per rank (matching exact BF16 intermediate
    #    roundings across flat and 4+4 PCIe island decompositions).
    reduced_per_rank: list[torch.Tensor] = []
    if not is_all_reduce:
        if not use_4plus4:
            for r in range(world_size):
                acc = torch.zeros((rows, HIDDEN), dtype=torch.float32)
                for src in range(world_size):
                    shard = rank_collective_inputs[src][r * rows : (r + 1) * rows]
                    acc = acc + shard.to(torch.float32)
                reduced_per_rank.append(acc.to(torch.bfloat16))
        else:
            # Stage 1 + Stage 2: 4-rank intra-island FP32 partial -> BF16 across
            # SYS (slot 8) -> FP32(local_owned_4sum) + FP32(BF16(cross_4sum)).
            cross_partials: dict[int, torch.Tensor] = {}
            for r in range(8):
                island_base = (r // 4) * 4
                cross_owner = r ^ 4
                send_chunk = cross_owner
                cross_acc = torch.zeros((rows, HIDDEN), dtype=torch.float32)
                for s_local in range(4):
                    src_rank = island_base + s_local
                    chunk = rank_collective_inputs[src_rank][
                        send_chunk * rows : (send_chunk + 1) * rows
                    ]
                    cross_acc = cross_acc + chunk.to(torch.float32)
                cross_partials[cross_owner] = cross_acc.to(torch.bfloat16)

            for r in range(8):
                island_base = (r // 4) * 4
                owned_acc = torch.zeros((rows, HIDDEN), dtype=torch.float32)
                for s_local in range(4):
                    src_rank = island_base + s_local
                    chunk = rank_collective_inputs[src_rank][r * rows : (r + 1) * rows]
                    owned_acc = owned_acc + chunk.to(torch.float32)
                owned_acc = owned_acc + cross_partials[r].to(torch.float32)
                reduced_per_rank.append(owned_acc.to(torch.bfloat16))
    else:
        if not use_4plus4:
            for _r in range(world_size):
                acc = torch.zeros((rows, HIDDEN), dtype=torch.float32)
                for src in range(world_size):
                    acc = acc + rank_collective_inputs[src].to(torch.float32)
                reduced_per_rank.append(acc.to(torch.bfloat16))
        else:
            # Canonical 4+4 AllReduce: 4 quarters of 224 packs (1792 BF16 cols).
            q_cols = QUARTER_PACKS * PACK_ELEMS  # 1792
            island_partials: list[list[torch.Tensor]] = [[], []]
            for island in range(2):
                base = island * 4
                for q in range(4):
                    q_acc = torch.zeros((rows, q_cols), dtype=torch.float32)
                    for s_local in range(4):
                        src_rank = base + s_local
                        q_slice = rank_collective_inputs[src_rank][
                            :, q * q_cols : (q + 1) * q_cols
                        ]
                        q_acc = q_acc + q_slice.to(torch.float32)
                    island_partials[island].append(q_acc.to(torch.bfloat16))
            final_quarters: list[torch.Tensor] = []
            for q in range(4):
                # Canonical order: island 0 then island 1 on every rank!
                comb = island_partials[0][q].to(torch.float32) + island_partials[1][
                    q
                ].to(torch.float32)
                final_quarters.append(comb.to(torch.bfloat16))
            full_reduced = torch.cat(final_quarters, dim=1)
            for _r in range(8):
                reduced_per_rank.append(full_reduced.clone())

    # 2. Simulate per-rank 896-thread AttnRes + 4-lane warp-shuffle MXFP8 epilogue.
    results: list[dict[str, torch.Tensor | None]] = []
    for r in range(world_size):
        c_bf16 = reduced_per_rank[r]
        d_loc = rank_delta_locals[r]
        delta_bf16 = (
            (c_bf16.to(torch.float32) + d_loc.to(torch.float32)).to(torch.bfloat16)
            if d_loc is not None
            else c_bf16
        )
        out_bf16, p_new, blocks_out = _reference_attn_res_f32(
            rank_prefixes[r],
            delta_bf16,
            rank_blocks[r],
            norm_weight,
            qk_weight,
            output_norm_weight,
            num_blocks=num_blocks,
            block_write_idx=block_write_idx,
            eps=eps,
            output_norm_eps=output_norm_eps,
        )

        res_entry: dict[str, torch.Tensor | None] = {
            "collective_bf16": c_bf16,
            "prefix_out": p_new,
            "blocks_out": blocks_out,
            "bf16_out": out_bf16 if write_bf16_out else None,
            "mxfp8_codes": None,
            "mxfp8_scales_swizzled": None,
            "mxfp8_scales_linear": None,
            "packed_i32": None,
        }

        if quant_mode != 0:
            # Verify 896-thread (28 warps x 32 lanes) 4-lane shuffle MXFP8 math:
            # Thread `tid = warp_id * 32 + lane` owns columns `[tid*8 : tid*8+8)`.
            # Lanes `[4*g .. 4*g+3]` own columns `[32*g : 32*g+32)` (1 MXFP8 group).
            q_f32 = out_bf16.to(torch.float32).view(rows, WARPS, 32, PACK_ELEMS)
            lane_amax = q_f32.abs().amax(dim=-1)  # [rows, 28, 32]
            # Simulate two `__shfl_xor_sync` steps (mask 1, then mask 2):
            idx = torch.arange(32)
            shfl1 = torch.maximum(lane_amax, lane_amax[:, :, idx ^ 1])
            group_amax = torch.maximum(shfl1, shfl1[:, :, idx ^ 2])  # [rows, 28, 32]

            scaled = group_amax * (1.0 / 448.0)
            bits = scaled.view(torch.int32)
            bits = torch.where(
                (bits & 0x7FFFFF) != 0, (bits + 0x800000) & 0x7F800000, bits
            )
            sf = ((bits >> 23) & 0xFF).to(torch.int32)
            sf = torch.where(group_amax == 0.0, torch.full_like(sf, 127), sf)
            inv_bits = torch.where(
                (sf == 0) | (sf >= 255), torch.zeros_like(sf), (254 - sf) << 23
            ).to(torch.int32)
            inv_scale = inv_bits.view(torch.float32)

            codes_u8 = (
                (q_f32 * inv_scale.unsqueeze(-1))
                .to(MXFP8_VALUE_DTYPE)
                .view(torch.uint8)
                .reshape(rows, HIDDEN)
            )
            # `(lane & 15) == 0` packs `sf` from `{0, 4, 8, 12}` and `{16, 20, 24, 28}`:
            sf_4groups = sf[:, :, 0::4].to(torch.uint8).reshape(rows, HIDDEN // 32)

            if quant_mode == 3:  # kPackedMxfp8
                row_bytes = packed_mxfp8_row_bytes(HIDDEN, extra_bf16_cols)
                # Pre-fill tail sentinel bytes to verify `[7392:)` stays untouched.
                packed_i32 = torch.full(
                    (rows, row_bytes // 4), 0x5A5A5A5A, dtype=torch.int32
                )
                packed_u8 = packed_i32.view(torch.uint8)
                packed_u8[:, :HIDDEN] = codes_u8
                packed_u8[:, HIDDEN : HIDDEN + HIDDEN // 32] = sf_4groups
                res_entry["packed_i32"] = packed_i32
            else:
                codes_full = torch.zeros((eff_m_pad, HIDDEN), dtype=torch.uint8)
                codes_full[:rows] = codes_u8
                m_tiles = (eff_m_pad + 127) // 128
                swizzled_u8 = torch.full(
                    (m_tiles * K_TILES * 512,), 0xEE, dtype=torch.uint8
                )
                write_counts = torch.zeros_like(swizzled_u8, dtype=torch.int32)
                for row in range(rows):
                    for kt in range(K_TILES):
                        group = kt * 4
                        off = ((row // 128) * K_TILES + (group // 4)) * 512 + (
                            (row % 32) * 16 + ((row // 32) % 4) * 4 + (group % 4)
                        )
                        swizzled_u8[off : off + 4] = sf_4groups[
                            row, group : group + 4
                        ]
                        write_counts[off : off + 4] += 1
                padded_rows = m_tiles * 128
                for pad_row in range(rows, padded_rows):
                    for kt in range(K_TILES):
                        group = kt * 4
                        off = ((pad_row // 128) * K_TILES + (group // 4)) * 512 + (
                            (pad_row % 32) * 16
                            + ((pad_row // 32) % 4) * 4
                            + (group % 4)
                        )
                        swizzled_u8[off : off + 4] = 0x7F
                        write_counts[off : off + 4] += 1
                assert torch.all(write_counts == 1), (
                    "Every byte in F8_128x4 swizzled scale buffer must be written "
                    "exactly once with zero multi-CTA overlap"
                )
                res_entry["mxfp8_codes"] = codes_full.view(MXFP8_VALUE_DTYPE)
                res_entry["mxfp8_scales_swizzled"] = swizzled_u8
                if quant_mode == 2:
                    lin_i32 = torch.empty((rows, K_TILES), dtype=torch.int32)
                    lin_i32.view(torch.uint8).copy_(sf_4groups)
                    res_entry["mxfp8_scales_linear"] = lin_i32

        results.append(res_entry)
    return results


# ---------------------------------------------------------------------------
# 1. Env registration, COMPILE_FACTORS, #67 Rule #3 AST audit
# ---------------------------------------------------------------------------


def test_env_registration_compile_factors_and_default_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert envs.VLLM_KIMI_K3_SM120_IPC_ATTN_RES_FUSE is False
    assert "VLLM_KIMI_K3_SM120_IPC_ATTN_RES_FUSE" in COMPILE_FACTORS
    assert "VLLM_KIMI_K3_SM120_IPC_ATTN_RES_FUSE" not in NOT_COMPILE_FACTORS

    monkeypatch.setenv("VLLM_KIMI_K3_SM120_IPC_ATTN_RES_FUSE", "1")
    assert envs.VLLM_KIMI_K3_SM120_IPC_ATTN_RES_FUSE is True
    assert envs.compile_factors()["VLLM_KIMI_K3_SM120_IPC_ATTN_RES_FUSE"] is True

    monkeypatch.setenv("VLLM_KIMI_K3_SM120_IPC_ATTN_RES_FUSE", "0")
    assert envs.VLLM_KIMI_K3_SM120_IPC_ATTN_RES_FUSE is False


def test_rule67_no_bare_is_current_stream_capturing() -> None:
    """`auto-tuning/platform#67` Rule #3: zero bare `is_current_stream_capturing()`
    across `sm120_pcie_ipc_ar_attn_res.py` and all touched functions/methods."""
    full_file_targets = [IPC_AR_PY]
    for path in full_file_targets:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                assert node.attr != "is_current_stream_capturing", (
                    f"Forbidden bare stream capture check in {path}:{node.lineno}"
                )

    scoped_targets: list[tuple[pathlib.Path, str | None, str]] = [
        (MODEL_PY, "KimiMLP", "_defer_output_collective"),
        (MODEL_PY, "KimiMLP", "process_weights_after_loading"),
        (MODEL_PY, "KimiMLP", "can_consume_prequantized_mxfp8"),
        (MODEL_PY, "KimiMLP", "forward_down_proj"),
        (MODEL_PY, "KimiMLP", "forward"),
        (MODEL_PY, "KimiMoE", "process_weights_after_loading"),
        (MODEL_PY, "KimiMoE", "can_consume_prequantized_mxfp8"),
        (MODEL_PY, "KimiMoE", "forward"),
        (MODEL_PY, "KimiDecoderLayer", "_pre_attn_norm_mxfp8"),
        (MODEL_PY, "KimiDecoderLayer", "_pre_attn_norm"),
        (MODEL_PY, "KimiDecoderLayer", "_post_attn_norm_impl"),
        (MODEL_PY, "KimiDecoderLayer", "_post_attn_norm_dual_mxfp8"),
        (MODEL_PY, "KimiDecoderLayer", "_try_sp_ag_mxfp8_pre_attn_and_attention"),
        (MODEL_PY, "KimiDecoderLayer", "forward"),
        (MODEL_PY, "KimiLinearModel", "cudagraph_warmup_breakpoints"),
        (MODEL_PY, "KimiLinearModel", "prepare_for_cudagraph_capture"),
        (KDA_PY, "KimiK3DeltaAttention", "process_weights_after_loading"),
        (KDA_PY, "KimiK3DeltaAttention", "can_consume_prequantized_mxfp8"),
        (MLA_PY, "MultiHeadLatentAttentionWrapper", "process_weights_after_loading"),
        (MLA_PY, "MultiHeadLatentAttentionWrapper", "can_consume_prequantized_mxfp8"),
        (MOE_RUNNER_PY, "MoERunner", "forward"),
        (LATENT_MOE_PY, "LatentMoERunner", "forward"),
        (CUDA_COMM_PY, "CudaCommunicator", "flashinfer_pcie_ipc_capture"),
    ]
    for path, cls_name, fn_name in scoped_targets:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        scope: ast.AST = tree
        if cls_name is not None:
            scope = next(
                n
                for n in tree.body
                if isinstance(n, ast.ClassDef) and n.name == cls_name
            )
        fn_node = next(
            n
            for n in getattr(scope, "body", [])
            if isinstance(n, ast.FunctionDef) and n.name == fn_name
        )
        for node in ast.walk(fn_node):
            if isinstance(node, ast.Attribute):
                assert node.attr != "is_current_stream_capturing", (
                    f"Forbidden bare is_current_stream_capturing in "
                    f"{path.name}:{cls_name}.{fn_name}:{node.lineno}"
                )


# ---------------------------------------------------------------------------
# 2. Thread geometry, lossless BF16 RS/AR math, and 4-lane MXFP8 parity
# ---------------------------------------------------------------------------


def test_896_thread_uint4_geometry_covers_7168_columns_bijectively() -> None:
    """896 threads (28 warps x 32 lanes) x 8 BF16 (`uint4`) = 7,168 columns,
    and 4 adjacent lanes own 1 exact 32-element MXFP8 scaling block."""
    assert WARPS * 32 == THREADS == 896
    assert THREADS * PACK_ELEMS == HIDDEN == 7168
    covered = torch.zeros(HIDDEN, dtype=torch.int32)
    for warp_id in range(WARPS):
        for lane in range(32):
            tid = warp_id * 32 + lane
            col0 = tid * PACK_ELEMS
            covered[col0 : col0 + PACK_ELEMS] += 1
            if (lane & 3) == 0:
                # 4 lanes [tid .. tid+3] must span one 32-element MXFP8 block.
                assert col0 % MXFP8_BLOCK_SIZE == 0
                assert (tid + 4) * PACK_ELEMS - col0 == MXFP8_BLOCK_SIZE
    assert torch.all(covered == 1)


@pytest.mark.parametrize(
    ("world_size", "ordered_4plus4", "is_all_reduce", "rows", "num_blocks"),
    [
        (2, False, False, 5, 0),
        (4, False, True, 8, 3),
        (8, False, False, 4, 8),
        (8, True, False, 1, 1),
        (8, True, False, 17, 7),
        (8, True, False, 73, 4),  # MultiRow (> 64 CTAs)
        (8, True, True, 6, 5),
        (8, True, True, 68, 8),  # MultiRow (> 64 CTAs)
    ],
)
def test_multi_rank_rs_and_ar_attn_res_lossless_bf16_and_canonical_ar(
    world_size: int,
    ordered_4plus4: bool,
    is_all_reduce: bool,
    rows: int,
    num_blocks: int,
) -> None:
    torch.manual_seed(42 + world_size + rows + num_blocks)
    in_rows = rows if is_all_reduce else rows * world_size
    rank_inputs = [
        (torch.randn((in_rows, HIDDEN), dtype=torch.float32) * 0.25).to(torch.bfloat16)
        for _ in range(world_size)
    ]
    shared_prefix = (torch.randn((rows, HIDDEN), dtype=torch.float32) * 0.5).to(
        torch.bfloat16
    )
    rank_prefixes = [shared_prefix.clone() for _ in range(world_size)]
    shared_d_local = (torch.randn((rows, HIDDEN), dtype=torch.float32) * 0.2).to(
        torch.bfloat16
    )
    rank_d_locals = [shared_d_local.clone() for _ in range(world_size)]
    shared_blocks = (torch.randn((rows, 8, HIDDEN), dtype=torch.float32) * 0.3).to(
        torch.bfloat16
    )
    rank_blocks = [shared_blocks.clone() for _ in range(world_size)]
    norm_w = (torch.randn((HIDDEN,), dtype=torch.float32) * 0.1 + 1.0).to(
        torch.bfloat16
    )
    qk_w = (torch.randn((HIDDEN,), dtype=torch.float32) * 0.1).to(torch.bfloat16)
    out_norm_w = (torch.randn((HIDDEN,), dtype=torch.float32) * 0.1 + 1.0).to(
        torch.bfloat16
    )
    write_idx = num_blocks if num_blocks < 8 else -1

    sim = simulate_sm120_pcie_ipc_attn_res_cpu(
        rank_inputs,
        rank_prefixes,
        rank_d_locals,
        rank_blocks,
        norm_w,
        qk_w,
        out_norm_w,
        is_all_reduce=is_all_reduce,
        ordered_4plus4=ordered_4plus4,
        num_blocks=num_blocks,
        block_write_idx=write_idx,
        quant_mode=0,
    )

    if is_all_reduce:
        # Canonical reduction order guarantees 0-ULP bit-identical tensors across
        # every TP rank!
        for r in range(1, world_size):
            assert torch.equal(sim[0]["collective_bf16"], sim[r]["collective_bf16"])
            assert torch.equal(sim[0]["prefix_out"], sim[r]["prefix_out"])
            assert torch.equal(sim[0]["bf16_out"], sim[r]["bf16_out"])

    # Compare against full-FP32 lossless reference (vs INT8 lossy ~1e-2 error):
    for r in range(world_size):
        if is_all_reduce:
            ref_sum = sum(t.to(torch.float32) for t in rank_inputs).to(torch.bfloat16)
        else:
            ref_sum = sum(
                t[r * rows : (r + 1) * rows].to(torch.float32) for t in rank_inputs
            ).to(torch.bfloat16)
        ref_delta = (
            ref_sum.to(torch.float32) + rank_d_locals[r].to(torch.float32)
        ).to(torch.bfloat16)
        ref_out, ref_prefix, ref_blocks = _reference_attn_res_f32(
            rank_prefixes[r],
            ref_delta,
            rank_blocks[r],
            norm_w,
            qk_w,
            out_norm_w,
            num_blocks=num_blocks,
            block_write_idx=write_idx,
        )
        if not ordered_4plus4:
            # Flat RS/AR has 0-ULP parity with single-pass FP32 sum -> BF16!
            assert torch.equal(sim[r]["prefix_out"], ref_prefix)
            assert torch.equal(sim[r]["bf16_out"], ref_out)
            assert torch.equal(sim[r]["blocks_out"], ref_blocks)
        else:
            # 2-stage 4+4 BF16 island sum matches unfused 2-stage PCIe IPC
            # `pcie_ipc::reduce_scatter` / `pcie_ipc::all_reduce` + AttnRes at
            # 0-ULP AND stays within BF16 rounding of single-pass FP32 sum.
            if is_all_reduce:
                i0 = sum(t.to(torch.float32) for t in rank_inputs[:4]).to(
                    torch.bfloat16
                )
                i1 = sum(t.to(torch.float32) for t in rank_inputs[4:]).to(
                    torch.bfloat16
                )
                unfused_4p4 = (i0.to(torch.float32) + i1.to(torch.float32)).to(
                    torch.bfloat16
                )
            else:
                local_4 = sum(
                    t[r * rows : (r + 1) * rows].to(torch.float32)
                    for t in (rank_inputs[:4] if r < 4 else rank_inputs[4:])
                )
                remote_4 = sum(
                    t[r * rows : (r + 1) * rows].to(torch.float32)
                    for t in (rank_inputs[4:] if r < 4 else rank_inputs[:4])
                ).to(torch.bfloat16)
                unfused_4p4 = (local_4 + remote_4.to(torch.float32)).to(
                    torch.bfloat16
                )
            unfused_delta = (
                unfused_4p4.to(torch.float32) + rank_d_locals[r].to(torch.float32)
            ).to(torch.bfloat16)
            unfused_out, unfused_prefix, unfused_blocks = _reference_attn_res_f32(
                rank_prefixes[r],
                unfused_delta,
                rank_blocks[r],
                norm_w,
                qk_w,
                out_norm_w,
                num_blocks=num_blocks,
                block_write_idx=write_idx,
            )
            assert torch.equal(sim[r]["collective_bf16"], unfused_4p4)
            assert torch.equal(sim[r]["prefix_out"], unfused_prefix)
            assert torch.equal(sim[r]["bf16_out"], unfused_out)
            assert torch.equal(sim[r]["blocks_out"], unfused_blocks)
            assert (
                sim[r]["bf16_out"].to(torch.float32) - ref_out.to(torch.float32)
            ).abs().mean().item() < 1.5e-3
            torch.testing.assert_close(
                sim[r]["bf16_out"], ref_out, rtol=3e-2, atol=8e-2
            )


@pytest.mark.parametrize("rows", [1, 5, 17, 32, 129])
@pytest.mark.parametrize("extra_bf16_cols", [0, 160])
def test_4lane_mxfp8_swizzled_dual_and_packed_byte_exact_parity(
    rows: int,
    extra_bf16_cols: int,
) -> None:
    """4-lane warp-shuffle UE8M0 quantization matches `_pack_mxfp8_rows_cpu`
    bit-for-bit across codes, `F8_128x4` swizzled scales (+ unity-127 padding),
    Humming linear scales, and `packed_mxfp8` (+ untouched DSA BF16 tail)."""
    torch.manual_seed(100 + rows + extra_bf16_cols)
    rank_inputs = [
        (torch.randn((2 * rows, HIDDEN), dtype=torch.float32) * 3.0).to(torch.bfloat16)
        for _ in range(2)
    ]
    # Inject an all-zero row to exercise the `max_abs == 0 -> sf = 127` branch.
    rank_inputs[0][0].zero_()
    rank_inputs[1][0].zero_()
    prefixes = [torch.zeros((rows, HIDDEN), dtype=torch.bfloat16) for _ in range(2)]
    blocks = [torch.zeros((rows, 8, HIDDEN), dtype=torch.bfloat16) for _ in range(2)]
    ones_w = torch.ones((HIDDEN,), dtype=torch.bfloat16)

    m_pad = ((rows + 15) // 16) * 16
    sim_dual = simulate_sm120_pcie_ipc_attn_res_cpu(
        rank_inputs,
        prefixes,
        [None, None],
        blocks,
        ones_w,
        ones_w,
        ones_w,
        is_all_reduce=False,
        ordered_4plus4=False,
        num_blocks=0,
        block_write_idx=0,
        quant_mode=2,  # kDualMxfp8
        m_pad=m_pad,
    )
    sim_packed = simulate_sm120_pcie_ipc_attn_res_cpu(
        rank_inputs,
        [p.clone() for p in prefixes],
        [None, None],
        [b.clone() for b in blocks],
        ones_w,
        ones_w,
        ones_w,
        is_all_reduce=False,
        ordered_4plus4=False,
        num_blocks=0,
        block_write_idx=0,
        quant_mode=3,  # kPackedMxfp8
        extra_bf16_cols=extra_bf16_cols,
        write_bf16_out=extra_bf16_cols > 0,
    )

    for r in range(2):
        bf16_out = sim_dual[r]["bf16_out"]
        assert bf16_out is not None
        ref_row_bytes = packed_mxfp8_row_bytes(HIDDEN, extra_bf16_cols)
        ref_packed_u8 = torch.full((rows, ref_row_bytes), 0x5A, dtype=torch.uint8)
        _pack_mxfp8_rows_cpu(bf16_out, ref_packed_u8)

        ref_codes = ref_packed_u8[:, :HIDDEN]
        ref_sf = ref_packed_u8[:, HIDDEN : HIDDEN + HIDDEN // 32]

        # 1. Dual MXFP8 codes + zero-padded `[rows:m_pad]` rows:
        dual_codes_u8 = sim_dual[r]["mxfp8_codes"].view(torch.uint8)
        assert torch.equal(dual_codes_u8[:rows], ref_codes)
        if m_pad > rows:
            assert torch.all(dual_codes_u8[rows:] == 0)

        # 2. Humming linear `[rows, 56]` int32 scales:
        lin_u8 = sim_dual[r]["mxfp8_scales_linear"].view(torch.uint8)
        assert torch.equal(lin_u8, ref_sf)

        # 3. Swizzled `F8_128x4` scales + `127` unity tail padding:
        swiz = sim_dual[r]["mxfp8_scales_swizzled"]
        m_tiles = (m_pad + 127) // 128
        for row in range(m_tiles * 128):
            for group in range(HIDDEN // 32):
                off = ((row // 128) * K_TILES + (group // 4)) * 512 + (
                    (row % 32) * 16 + ((row // 32) % 4) * 4 + (group % 4)
                )
                expected_byte = int(ref_sf[row, group].item()) if row < rows else 127
                assert int(swiz[off].item()) == expected_byte

        # 4. Packed MXFP8 wire layout + preserved `[7392:)` tail for DSA `wkv_index`:
        packed_u8 = sim_packed[r]["packed_i32"].view(torch.uint8)
        assert torch.equal(packed_u8, ref_packed_u8)
        if extra_bf16_cols > 0:
            assert sim_packed[r]["bf16_out"] is not None
            assert torch.equal(sim_packed[r]["bf16_out"], bf16_out)
            assert torch.all(packed_u8[:, HIDDEN + HIDDEN // 32 :] == 0x5A)
        else:
            assert sim_packed[r]["bf16_out"] is None
            assert packed_mxfp8_i32_cols(HIDDEN, 0) == 1848


# ---------------------------------------------------------------------------
# 3. Device-side monotonic epoch & uint32 wraparound CUDA-Graph replay safety
# ---------------------------------------------------------------------------


def test_device_monotonic_epoch_and_generation_wraparound_cudagraph_replay() -> None:
    """Verify `select_staging_slot` and `generation_pending` across 1,024
    replays with varying `gridDim.x` and `uint32_t` wraparound (`0xFFFFFFFE`)."""
    mask32 = 0xFFFFFFFF

    def _generation_pending(observed: int, expected: int) -> bool:
        diff = (observed - expected) & mask32
        if diff & 0x80000000:
            diff -= 0x100000000
        return diff < 0

    call_epoch = 0xFFFFFFFC
    call_blocks_arrived = 0
    peer_generation = 0xFFFFFFFC
    peer_flags = [peer_generation, peer_generation]

    grid_schedule = [1, 5, 32, 64, 1, 17, 64, 8]
    prev_slot: int | None = None
    for step in range(1024):
        grid_dim = grid_schedule[step % len(grid_schedule)]
        observed_slots: list[int] = []
        # Every CTA reads `call_epoch & 1`, then the last arriving CTA bumps
        # `call_epoch` and resets `call_blocks_arrived = 0`.
        epoch_snapshot = call_epoch
        for _cta in range(grid_dim):
            observed_slots.append(epoch_snapshot & 1)
            old_arrived = call_blocks_arrived
            call_blocks_arrived = (call_blocks_arrived + 1) & mask32
            if old_arrived + 1 == grid_dim:
                call_blocks_arrived = 0
                call_epoch = (epoch_snapshot + 1) & mask32

        assert len(set(observed_slots)) == 1
        slot = observed_slots[0]
        if prev_slot is not None:
            assert slot == (prev_slot ^ 1)
        prev_slot = slot
        assert call_blocks_arrived == 0

        # Per-CTA peer barrier generation across `uint32_t` wraparound:
        next_gen = (peer_generation + 1) & mask32
        flag_slot = next_gen & 1
        assert _generation_pending(peer_flags[flag_slot], next_gen) is True
        peer_flags[flag_slot] = next_gen
        assert _generation_pending(peer_flags[flag_slot], next_gen) is False
        peer_generation = next_gen


# ---------------------------------------------------------------------------
# 4. Warmup, capture stream-rebinding, eligibility, and replace_prefix safety
# ---------------------------------------------------------------------------


class _FakeIpcAttnResWorkspace:
    def __init__(self, world_size: int = 8, max_rows: int = 256) -> None:
        self.world_size = world_size
        self.max_rows = max_rows
        self.ordered_4plus4 = world_size == 8
        self.device = torch.device("cpu")
        self.rebind_calls = 0
        self.destroyed = False
        self.launches: list[dict[str, Any]] = []

    def supports_rows(self, rows: int) -> bool:
        return not self.destroyed and 0 < int(rows) <= self.max_rows

    def rebind_stream(self) -> None:
        self.rebind_calls += 1

    def destroy(self) -> None:
        self.destroyed = True

    def launch(self, **kwargs: Any) -> None:
        self.launches.append(kwargs)
        kind = int(kwargs["collective_kind"])
        coll_in: torch.Tensor = kwargs["collective_input"]
        prefix_in: torch.Tensor | None = kwargs["prefix_in"]
        prefix_out: torch.Tensor = kwargs["prefix_out"]
        delta_local: torch.Tensor | None = kwargs["delta_local"]
        blocks: torch.Tensor = kwargs["blocks"]
        rows = int(prefix_out.shape[0])

        if kind == 0:  # REDUCE_SCATTER
            c_bf16 = (
                coll_in.to(torch.float32)
                .view(self.world_size, rows, HIDDEN)
                .sum(dim=0)
                .to(torch.bfloat16)
            )
        else:  # ALL_REDUCE
            c_bf16 = (coll_in.to(torch.float32) * float(self.world_size)).to(
                torch.bfloat16
            )

        delta = (
            (c_bf16.to(torch.float32) + delta_local.to(torch.float32)).to(
                torch.bfloat16
            )
            if delta_local is not None
            else c_bf16
        )
        out_bf16, p_new, blocks_new = _reference_attn_res_f32(
            prefix_in,
            delta,
            blocks[:rows],
            kwargs["norm_weight"],
            kwargs["qk_weight"],
            kwargs["output_norm_weight"],
            num_blocks=int(kwargs["num_blocks"]),
            block_write_idx=int(kwargs["block_write_idx"]),
            eps=float(kwargs["eps"]),
            output_norm_eps=float(kwargs["output_norm_eps"]),
        )
        prefix_out.copy_(p_new)
        if int(kwargs["block_write_idx"]) >= 0:
            blocks[:rows].copy_(blocks_new)
        if kwargs["bf16_out"] is not None:
            kwargs["bf16_out"].copy_(out_bf16)

        qmode = int(kwargs["quant_mode"])
        if qmode == 3:
            packed_u8 = kwargs["mxfp8_codes"].view(torch.uint8)
            _pack_mxfp8_rows_cpu(out_bf16, packed_u8)
        elif qmode in (1, 2):
            m_pad = int(kwargs["m_pad"])
            temp_u8 = torch.zeros((rows, HIDDEN + HIDDEN // 32), dtype=torch.uint8)
            _pack_mxfp8_rows_cpu(out_bf16, temp_u8)
            codes_u8 = kwargs["mxfp8_codes"].view(torch.uint8)
            codes_u8.zero_()
            codes_u8[:rows].copy_(temp_u8[:, :HIDDEN])
            sf_u8 = temp_u8[:, HIDDEN:]
            swiz = kwargs["mxfp8_scales_swizzled"]
            m_tiles = (m_pad + 127) // 128
            for row in range(m_tiles * 128):
                for group in range(HIDDEN // 32):
                    off = ((row // 128) * K_TILES + (group // 4)) * 512 + (
                        (row % 32) * 16 + ((row // 32) % 4) * 4 + (group % 4)
                    )
                    swiz[off] = sf_u8[row, group] if row < rows else 127
            if qmode == 2 and kwargs["mxfp8_scales_linear"] is not None:
                kwargs["mxfp8_scales_linear"].view(torch.uint8).copy_(sf_u8)


def _install_sm120_platform_and_tp(
    monkeypatch: pytest.MonkeyPatch,
    *,
    world_size: int = 8,
    unique_name: str = "tp:0",
    prewarm: bool = True,
) -> tuple[SimpleNamespace, _FakeIpcAttnResWorkspace]:
    monkeypatch.setenv("VLLM_KIMI_K3_SM120_IPC_ATTN_RES_FUSE", "1")
    monkeypatch.setattr(ipc_ar_mod.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        ipc_ar_mod.current_platform,
        "is_device_capability",
        lambda cap: cap == 120,
    )
    tp_group = SimpleNamespace(
        world_size=world_size,
        unique_name=unique_name,
        cpu_group=object(),
        device_communicator=SimpleNamespace(
            unique_name=unique_name,
            device=torch.device("cuda", 0),
        ),
    )
    monkeypatch.setattr(ipc_ar_mod, "get_tp_group", lambda: tp_group)
    monkeypatch.setattr(
        ipc_ar_mod, "get_tensor_model_parallel_world_size", lambda: world_size
    )
    ws = _FakeIpcAttnResWorkspace(world_size=world_size, max_rows=256)
    if prewarm:
        ipc_ar_mod._WORKSPACES[(unique_name, 0)] = ws
    return tp_group, ws


def test_cudagraph_warmup_capture_determinism_and_stream_rebind(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Warmed workspace lookup is identical across eager and
    `cudagraph_capture_warmup()`, cold lookup inside warmup/capture safely
    declines without allocating IPC handles, and `sm120_pcie_ipc_attn_res_capture`
    rebinds streams before & after capture."""
    sync_calls: list[Any] = []
    monkeypatch.setattr(
        torch.accelerator, "synchronize", lambda dev=None: sync_calls.append(dev)
    )

    # 1. Cold lookup inside cudagraph_capture_warmup() must decline cleanly:
    tp_cold, _ = _install_sm120_platform_and_tp(
        monkeypatch, unique_name="tp:cold", prewarm=False
    )
    init_attempts = 0

    def _forbid_cold_init(*args: Any, **kwargs: Any):
        nonlocal init_attempts
        init_attempts += 1
        return None

    monkeypatch.setattr(
        ipc_ar_mod, "warmup_sm120_pcie_ipc_attn_res", _forbid_cold_init
    )
    with cudagraph_capture_warmup(CUDAGraphMode.FULL_DECODE_ONLY):
        assert get_sm120_pcie_ipc_attn_res_workspace(tp_cold) is None
    assert init_attempts == 0

    # 2. Prewarmed workspace returns identically in eager AND cudagraph_capture_warmup:
    tp_warm, ws = _install_sm120_platform_and_tp(
        monkeypatch, unique_name="tp:warm", prewarm=True
    )
    probe = _as_cuda(torch.zeros((32, HIDDEN), dtype=torch.bfloat16))
    eager_ws = get_sm120_pcie_ipc_attn_res_workspace(tp_warm)
    eager_ok = can_defer_collective_to_attn_res(
        probe, 4, is_all_reduce=False, tp_group=tp_warm
    )
    with cudagraph_capture_warmup(CUDAGraphMode.FULL_DECODE_ONLY):
        warm_ws = get_sm120_pcie_ipc_attn_res_workspace(tp_warm)
        warm_ok = can_defer_collective_to_attn_res(
            probe, 4, is_all_reduce=False, tp_group=tp_warm
        )
    assert eager_ws is ws and warm_ws is ws
    assert eager_ok is True and warm_ok is True

    # 3. Capture context manager synchronizes and rebinds before and after:
    with sm120_pcie_ipc_attn_res_capture("tp:warm", torch.device("cpu")):
        assert ws.rebind_calls == 1
    assert ws.rebind_calls == 2
    assert len(sync_calls) == 2

    # 4. Teardown destroys and evicts workspace:
    close_sm120_pcie_ipc_attn_res_workspaces("tp:warm")
    assert ws.destroyed is True
    assert ("tp:warm", 0) not in ipc_ar_mod._WORKSPACES


def test_post_attn_block_write_replace_prefix_preserves_aux_hidden_states_0(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On `is_block_write_layer=True` (`layer_idx % 12 == 0`), `replace_prefix=True`
    allocates a fresh `prefix_sum` so `aux_hidden_states[0]` is NEVER mutated
    in-place by Layer 0's Post-Attn."""
    import sys
    import types

    _install_sm120_platform_and_tp(monkeypatch, world_size=8, prewarm=True)

    # Provide lightweight enum stubs so `flashinfer` need not be installed in vllm venv.
    fi_pkg = types.ModuleType("flashinfer")
    fi_comm = types.ModuleType("flashinfer.comm")
    fi_ar = types.ModuleType("flashinfer.comm.pcie_ipc_attn_res")
    fi_ar.PcieIpcAttnResCollectiveKind = SimpleNamespace(  # type: ignore[attr-defined]
        REDUCE_SCATTER=0, ALL_REDUCE=1
    )
    fi_ar.PcieIpcAttnResQuantMode = SimpleNamespace(  # type: ignore[attr-defined]
        NONE=0, SWIZZLED_MXFP8=1, DUAL_MXFP8=2, PACKED_MXFP8=3
    )
    monkeypatch.setitem(sys.modules, "flashinfer", fi_pkg)
    monkeypatch.setitem(sys.modules, "flashinfer.comm", fi_comm)
    monkeypatch.setitem(sys.modules, "flashinfer.comm.pcie_ipc_attn_res", fi_ar)

    rows = 4
    embed_shard = _as_cuda(torch.randn((rows, HIDDEN), dtype=torch.bfloat16))
    embed_snapshot = embed_shard.clone()
    aux_hidden_states = [embed_shard]
    prefix_sum = embed_shard

    unreduced_o_proj = _as_cuda(torch.randn((rows * 8, HIDDEN), dtype=torch.bfloat16))
    deferred = DeferredCollectiveDelta(
        collective_input=unreduced_o_proj,
        rows=rows,
        delta_local=None,
        is_all_reduce=False,
    )
    blocks = _as_cuda(torch.zeros((rows, 8, HIDDEN), dtype=torch.bfloat16))
    blocks[:, 0, :].copy_(embed_shard)
    w = _as_cuda(torch.ones((HIDDEN,), dtype=torch.bfloat16))

    out_bf16, new_prefix = fused_collective_attn_res(
        prefix_sum,
        deferred,
        blocks,
        w,
        w,
        w,
        num_blocks=1,
        block_write_idx=-1,
        replace_prefix=True,
    )

    # `aux_hidden_states[0]` MUST stay bit-identical to `embed_snapshot`!
    assert torch.equal(aux_hidden_states[0], embed_snapshot)
    assert new_prefix.data_ptr() != embed_shard.data_ptr()
    expected_rs = (
        unreduced_o_proj.to(torch.float32)
        .view(8, rows, HIDDEN)
        .sum(dim=0)
        .to(torch.bfloat16)
    )
    assert torch.equal(new_prefix, expected_rs)
    assert out_bf16.shape == (rows, HIDDEN)


def test_full_layer_chain_186_site_schedule_and_dspark_aux_layer_exactness(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify full SP8 layer chain.

    - Site A (`o_proj -> _post_attn_norm*`) fuses on EVERY layer.
    - Site B (`KimiMLP` / `KimiMoE(unreduced_shared, local_routed)` -> next
      `packed_mxfp8` / `_pre_attn_norm` / final `output_attn_res`) fuses on
      every non-aux boundary and materializes with 0-ULP parity at
      `aux_hidden_state_layers` for DSpark draft context capture.
    """
    import sys
    import types

    _, ws = _install_sm120_platform_and_tp(monkeypatch, world_size=8, prewarm=True)

    fi_pkg = types.ModuleType("flashinfer")
    fi_comm = types.ModuleType("flashinfer.comm")
    fi_ar = types.ModuleType("flashinfer.comm.pcie_ipc_attn_res")
    fi_ar.PcieIpcAttnResCollectiveKind = SimpleNamespace(  # type: ignore[attr-defined]
        REDUCE_SCATTER=0, ALL_REDUCE=1
    )
    fi_ar.PcieIpcAttnResQuantMode = SimpleNamespace(  # type: ignore[attr-defined]
        NONE=0, SWIZZLED_MXFP8=1, DUAL_MXFP8=2, PACKED_MXFP8=3
    )
    monkeypatch.setitem(sys.modules, "flashinfer", fi_pkg)
    monkeypatch.setitem(sys.modules, "flashinfer.comm", fi_comm)
    monkeypatch.setitem(sys.modules, "flashinfer.comm.pcie_ipc_attn_res", fi_ar)

    monkeypatch.setattr(
        ipc_ar_mod,
        "sp_reduce_scatter",
        lambda x: (
            x.to(torch.float32).view(8, -1, HIDDEN).sum(dim=0).to(torch.bfloat16)
        ),
    )

    rows = 3
    # Non-multiple of 8 (`21`) tests `sp_pad_for_reduce_scatter` (pads to 24 = 8*3).
    full_m = 21
    num_layers = 4
    aux_layers = {0, 2}

    w = _as_cuda(torch.ones((HIDDEN,), dtype=torch.bfloat16))
    attn_outs = [
        _as_cuda(torch.randn((full_m, HIDDEN), dtype=torch.bfloat16) * 0.2)
        for _ in range(num_layers)
    ]
    mlp0_out = _as_cuda(torch.randn((rows * 8, HIDDEN), dtype=torch.bfloat16) * 0.2)
    moe_shared_outs = [
        _as_cuda(torch.randn((rows * 8, HIDDEN), dtype=torch.bfloat16) * 0.2)
        for _ in range(num_layers)
    ]
    moe_routed_outs = [
        _as_cuda(torch.randn((rows, HIDDEN), dtype=torch.bfloat16) * 0.2)
        for _ in range(num_layers)
    ]
    embed_init = _as_cuda(torch.randn((rows, HIDDEN), dtype=torch.bfloat16) * 0.3)

    # --- Baseline unfused execution ---
    base_prefix = embed_init.clone()
    base_blocks = _as_cuda(torch.zeros((rows, 8, HIDDEN), dtype=torch.bfloat16))
    base_aux: list[torch.Tensor] = [base_prefix] if 0 in aux_layers else []
    base_hidden: torch.Tensor | None = None

    for idx in range(num_layers):
        is_bw = idx == 0
        bw_idx = 0 if is_bw else -1
        prev_nb = 0 if idx == 0 else 1
        _, base_prefix, base_blocks = _reference_attn_res_f32(
            base_prefix if base_hidden is not None else None,
            base_hidden if base_hidden is not None else base_prefix,
            base_blocks,
            w,
            w,
            w,
            num_blocks=prev_nb,
            block_write_idx=bw_idx,
        )
        attn_rs = ipc_ar_mod.sp_reduce_scatter(
            sp_pad_for_reduce_scatter(attn_outs[idx], 8)
        )
        mlp_nb = prev_nb + int(is_bw)
        if is_bw:
            _, base_prefix, base_blocks = _reference_attn_res_f32(
                None,
                attn_rs,
                base_blocks,
                w,
                w,
                w,
                num_blocks=mlp_nb,
                block_write_idx=-1,
            )
        else:
            _, base_prefix, base_blocks = _reference_attn_res_f32(
                base_prefix,
                attn_rs,
                base_blocks,
                w,
                w,
                w,
                num_blocks=mlp_nb,
                block_write_idx=-1,
            )
        if idx == 0:
            base_hidden = ipc_ar_mod.sp_reduce_scatter(mlp0_out)
        else:
            base_hidden = (
                ipc_ar_mod.sp_reduce_scatter(moe_shared_outs[idx])
                + moe_routed_outs[idx]
            )
        if (idx + 1) in aux_layers:
            base_aux.append(base_prefix + base_hidden)

    assert base_hidden is not None
    base_final, _, _ = _reference_attn_res_f32(
        base_prefix,
        base_hidden,
        base_blocks,
        w,
        w,
        None,
        num_blocks=1,
        block_write_idx=-1,
        output_norm_eps=0.0,
    )

    # --- Fused execution (`VLLM_KIMI_K3_SM120_IPC_ATTN_RES_FUSE=1`) ---
    fused_prefix = embed_init.clone()
    fused_blocks = _as_cuda(torch.zeros((rows, 8, HIDDEN), dtype=torch.bfloat16))
    fused_aux: list[torch.Tensor] = [fused_prefix] if 0 in aux_layers else []
    fused_hidden: torch.Tensor | DeferredCollectiveDelta | None = None

    for idx in range(num_layers):
        is_bw = idx == 0
        bw_idx = 0 if is_bw else -1
        prev_nb = 0 if idx == 0 else 1
        # Pre-Attn site (`packed_mxfp8` when deferred, matching `!71` SP_AG_MXFP8):
        if isinstance(fused_hidden, DeferredCollectiveDelta):
            packed_i32, bf16_dsa = fused_collective_attn_res_packed_mxfp8(
                fused_prefix,
                fused_hidden,
                fused_blocks,
                w,
                w,
                w,
                num_blocks=prev_nb,
                block_write_idx=bw_idx,
                extra_bf16_cols=160,
                emit_bf16_out=True,
            )
            assert packed_i32.shape == (rows, 1928)
            assert bf16_dsa is not None and bf16_dsa.shape == (rows, HIDDEN)
        else:
            _, fused_prefix, fused_blocks = _reference_attn_res_f32(
                fused_prefix if fused_hidden is not None else None,
                fused_hidden if fused_hidden is not None else fused_prefix,
                fused_blocks,
                w,
                w,
                w,
                num_blocks=prev_nb,
                block_write_idx=bw_idx,
            )

        # Site A: `o_proj` deferred RS -> fused Post-Attn (+ dual MXFP8 on MoE):
        assert can_defer_collective_to_attn_res(
            attn_outs[idx], rows, is_all_reduce=False
        )
        deferred_attn = DeferredCollectiveDelta(
            collective_input=_as_cuda(sp_pad_for_reduce_scatter(attn_outs[idx], 8)),
            rows=rows,
            delta_local=None,
            is_all_reduce=False,
        )
        mlp_nb = prev_nb + int(is_bw)
        if idx == 0:
            _, qa, fused_prefix = fused_collective_attn_res_with_mxfp8(
                fused_prefix,
                deferred_attn,
                fused_blocks,
                w,
                w,
                w,
                num_blocks=mlp_nb,
                block_write_idx=-1,
                replace_prefix=is_bw,
            )
            assert isinstance(qa, QuantizedActivation)
        else:
            _, qa, hum_qa, fused_prefix = fused_collective_attn_res_with_mxfp8(
                fused_prefix,
                deferred_attn,
                fused_blocks,
                w,
                w,
                w,
                num_blocks=mlp_nb,
                block_write_idx=-1,
                replace_prefix=is_bw,
                emit_humming_scales=True,
            )
            assert isinstance(qa, QuantizedActivation)
            assert isinstance(hum_qa, QuantizedActivation)

        # Site B: defer output collective EXCEPT at `(idx + 1) in aux_layers`!
        allow_defer = (idx + 1) not in aux_layers
        if allow_defer:
            if idx == 0:
                fused_hidden = DeferredCollectiveDelta(
                    collective_input=mlp0_out,
                    rows=rows,
                    delta_local=None,
                    is_all_reduce=False,
                )
            else:
                fused_hidden = DeferredCollectiveDelta(
                    collective_input=moe_shared_outs[idx],
                    rows=rows,
                    delta_local=moe_routed_outs[idx],
                    is_all_reduce=False,
                )
        else:
            if idx == 0:
                fused_hidden = ipc_ar_mod.sp_reduce_scatter(mlp0_out)
            else:
                fused_hidden = (
                    ipc_ar_mod.sp_reduce_scatter(moe_shared_outs[idx])
                    + moe_routed_outs[idx]
                )

        if (idx + 1) in aux_layers:
            mat = materialize_deferred_collective_delta(fused_hidden)
            assert isinstance(mat, torch.Tensor)
            fused_aux.append(fused_prefix + mat)

    assert isinstance(fused_hidden, DeferredCollectiveDelta)
    fused_final, _ = fused_collective_attn_res(
        fused_prefix,
        fused_hidden,
        fused_blocks,
        w,
        w,
        None,
        num_blocks=1,
        block_write_idx=-1,
        output_norm_eps=0.0,
    )

    # 4 Site-A launches + 3 non-aux Site-B launches (layers 0->1, 2->3, 3->final) = 7!
    assert len(ws.launches) == 7
    assert torch.equal(fused_final, base_final)
    assert len(fused_aux) == len(base_aux) == 2
    for f_aux, b_aux in zip(fused_aux, base_aux):
        assert torch.equal(f_aux, b_aux)


def test_eligibility_guards_for_mlp_moe_and_o_proj(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_sm120_platform_and_tp(monkeypatch, world_size=8, prewarm=True)
    probe = _as_cuda(torch.zeros((8, HIDDEN), dtype=torch.bfloat16))

    # 1. SP & non-SP KimiMLP eligibility:
    sp_mlp = SimpleNamespace(
        gemm_rs_ar=None,
        shard_sequence_parallel=True,
        down_proj=SimpleNamespace(reduce_results=False, tp_size=8),
    )
    assert can_defer_mlp_output_collective(sp_mlp, 8, use_sequence_parallel=True)
    assert not can_defer_mlp_output_collective(sp_mlp, 300, use_sequence_parallel=True)

    tp_mlp = SimpleNamespace(
        gemm_rs_ar=None,
        shard_sequence_parallel=False,
        down_proj=SimpleNamespace(reduce_results=True, tp_size=8),
    )
    assert can_defer_mlp_output_collective(tp_mlp, 8, use_sequence_parallel=False)

    # 2. SP & non-SP KimiMoE eligibility:
    sp_moe = SimpleNamespace(
        use_mega_moe=False,
        use_sequence_parallel=True,
        tp_size=8,
        shared_experts=SimpleNamespace(
            gemm_rs_ar=None, shard_sequence_parallel=True
        ),
        experts=SimpleNamespace(
            moe_config=SimpleNamespace(skip_final_all_reduce=False)
        ),
    )
    assert can_defer_moe_output_collective(sp_moe, 16)
    replicated_sp_moe = SimpleNamespace(
        use_mega_moe=False,
        use_sequence_parallel=True,
        tp_size=8,
        shared_experts=SimpleNamespace(
            gemm_rs_ar=None, shard_sequence_parallel=False
        ),
        experts=SimpleNamespace(
            moe_config=SimpleNamespace(skip_final_all_reduce=False)
        ),
    )
    assert not can_defer_moe_output_collective(replicated_sp_moe, 16)

    # 3. Non-SP o_proj AllReduce eligibility:
    attn = SimpleNamespace(
        gemm_rs_ar=None,
        o_proj=SimpleNamespace(reduce_results=True, tp_size=8),
    )
    assert can_defer_o_proj_all_reduce(attn, probe)
    attn_gemm_ar = SimpleNamespace(
        gemm_rs_ar=object(),
        o_proj=SimpleNamespace(reduce_results=True, tp_size=8),
    )
    assert not can_defer_o_proj_all_reduce(attn_gemm_ar, probe)
    assert SM120_IPC_ATTN_RES_MAX_ROWS == 256
    assert SM120_IPC_ATTN_RES_HIDDEN == 7168


def test_kimi_mlp_defer_output_collective_context_manager() -> None:
    """`KimiMLP._defer_output_collective` skips `sp_reduce_scatter` in SP mode
    and temporarily suppresses `down_proj.reduce_results` in non-SP TP mode,
    restoring flags cleanly even on exception."""
    from vllm.models.kimi_k3.nvidia.model import KimiMLP

    dummy = SimpleNamespace(
        shard_sequence_parallel=False,
        _skip_output_collective=False,
        down_proj=SimpleNamespace(reduce_results=True),
    )
    with (
        pytest.raises(RuntimeError, match="boom"),
        KimiMLP._defer_output_collective(dummy),  # type: ignore[arg-type]
    ):
            assert dummy._skip_output_collective is True
            assert dummy.down_proj.reduce_results is False
            raise RuntimeError("boom")
    assert dummy._skip_output_collective is False
    assert dummy.down_proj.reduce_results is True


def test_moe_runner_return_unreduced_shared_and_routed_sp_and_non_sp() -> None:
    """Verify `MoERunner.forward(..., return_unreduced_shared_and_routed=True)`
    returns `(unreduced_shared, transformed_routed)` when routed output is
    reduced (or SP) and `(unreduced_shared + transformed_routed, None)` when
    neither branch is reduced."""
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner

    shared_t = torch.randn((24, HIDDEN), dtype=torch.bfloat16)
    routed_latent = torch.randn((3, 1024), dtype=torch.bfloat16)
    up_w = torch.randn((HIDDEN, 1024), dtype=torch.bfloat16) * 0.05

    class _StubMoE:
        routed_output_transform = staticmethod(lambda x: torch.mm(x, up_w.t()))
        _quant_method = SimpleNamespace(has_unpadded_output=False)
        moe_config = SimpleNamespace(hidden_dim_unpadded=0, is_sequence_parallel=True)
        _fused_output_is_reduced = True

        def apply_routed_input_transform(self, h):
            return h, h

        def _maybe_pad_hidden_states(self, s, h):
            return h, None, None

        def supports_accumulate_into_shared_output(self):
            return False

        def _supports_chunk_pipeline_accumulate_shared_output(self):
            return False

        def _supports_expert_pipeline_accumulate_shared_output(self):
            return False

        def _supports_agrs_pipeline_combine_shared(self):
            return False

        def supports_padded_output_rows(self):
            return False

        def _forward_impl(
            self,
            h,
            r,
            s,
            i,
            *,
            combine_shared_output: bool = False,
            output_row_multiple: int = 1,
        ):
            assert combine_shared_output is False
            assert output_row_multiple == 1
            return shared_t, routed_latent

        def _maybe_reduce_routed_output_before_transform(self, f, is_red):
            return f, is_red

        def _maybe_apply_routed_scale_to_output(self, s, f):
            return s, f

        def apply_routed_output_transform(self, f, residual=None):
            assert residual is None
            return torch.mm(f, up_w.t())

        def _maybe_add_zero_expert_output(self, r):
            return r

    stub = _StubMoE()
    unred_s, loc_r = MoERunner.forward(  # type: ignore[misc]
        stub,  # type: ignore[arg-type]
        routed_latent,
        torch.zeros((3, 16)),
        shared_experts_input=torch.zeros((3, HIDDEN), dtype=torch.bfloat16),
        return_unreduced_shared_and_routed=True,
    )
    assert unred_s is shared_t
    assert loc_r is not None
    assert torch.equal(loc_r, torch.mm(routed_latent, up_w.t()))

    # Non-SP unreduced-both case (`is_sequence_parallel=False`, unreduced routed):
    shared_non_sp = torch.randn((3, HIDDEN), dtype=torch.bfloat16)

    class _StubUnreducedMoE(_StubMoE):
        moe_config = SimpleNamespace(hidden_dim_unpadded=0, is_sequence_parallel=False)
        _fused_output_is_reduced = False

        def _forward_impl(self, h, r, s, i, **kw):
            return shared_non_sp, routed_latent

    stub2 = _StubUnreducedMoE()
    comb_unred, none_r = MoERunner.forward(  # type: ignore[misc]
        stub2,  # type: ignore[arg-type]
        routed_latent,
        torch.zeros((3, 16)),
        shared_experts_input=torch.zeros((3, HIDDEN), dtype=torch.bfloat16),
        return_unreduced_shared_and_routed=True,
    )
    assert none_r is None
    assert torch.equal(comb_unred, shared_non_sp + torch.mm(routed_latent, up_w.t()))
