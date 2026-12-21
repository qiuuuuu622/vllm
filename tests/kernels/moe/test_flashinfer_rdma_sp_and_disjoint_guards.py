# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Focused unit tests for SM120 RDMA SP-collective 4x CTA/SM guard and
N-wave expert-pipeline disjoint GreenCtx legacy SM floor pre-check.

Runnable directly under full vLLM pytest OR standalone CPU pytest without torch.
"""

from __future__ import annotations

import ast
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[3]


def _exec_ast_defs(
    rel_path: str,
    *,
    names: set[str],
    initial_ns: dict[str, Any] | None = None,
) -> dict[str, Any]:
    src = (_REPO_ROOT / rel_path).read_text()
    tree = ast.parse(src)
    ns: dict[str, Any] = dict(initial_ns or {})
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name in names:
                exec(
                    compile(ast.Module(body=[node], type_ignores=[]), rel_path, "exec"),
                    ns,
                )
        elif isinstance(node, ast.Assign):
            targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if any(t in names for t in targets):
                exec(
                    compile(ast.Module(body=[node], type_ignores=[]), rel_path, "exec"),
                    ns,
                )
        elif (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id in names
        ):
            exec(
                compile(ast.Module(body=[node], type_ignores=[]), rel_path, "exec"),
                ns,
            )
    return ns


def _exec_class_methods(
    rel_path: str,
    class_name: str,
    method_names: set[str],
    initial_ns: dict[str, Any] | None = None,
) -> dict[str, Any]:
    src = (_REPO_ROOT / rel_path).read_text()
    tree = ast.parse(src)
    ns: dict[str, Any] = dict(initial_ns or {})
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name in method_names:
                    exec(
                        compile(
                            ast.Module(body=[item], type_ignores=[]),
                            f"{rel_path}:{class_name}.{item.name}",
                            "exec",
                        ),
                        ns,
                    )
            return ns
    raise AssertionError(f"Class {class_name} not found in {rel_path}")


def _load_sp_guard_ns() -> dict[str, Any]:
    rel = "vllm/model_executor/layers/fused_moe/prepare_finalize/flashinfer_rdma.py"
    consts = _exec_ast_defs(
        rel,
        names={
            "_NVFP4_LOCAL_PARTIAL_REDUCTION",
            "_NVFP4_LOCAL_PARTIAL_PLANNED_REDUCTION",
            "_NVFP4_LOCAL_PARTIAL_REDUCTIONS",
            "_PCIE_IPC_MAX_BLOCKS",
            "_DEFAULT_1WAVE_SP_COMBINE_SMS",
            "_DEFAULT_1WAVE_SP_DISPATCH_SMS",
        },
    )
    methods = _exec_class_methods(
        rel,
        "FlashInferRdmaPrepareAndFinalize",
        {"_comm_op_safe_for_sp_collective_overlap"},
        initial_ns={
            **consts,
            "Any": Any,
            "torch": SimpleNamespace(device=Any),
        },
    )
    return {**consts, **methods}


def _load_disjoint_floor_fn() -> Any:
    gctx_ns = _exec_ast_defs(
        "vllm/utils/cuda_green_ctx.py",
        names={
            "FLASHINFER_RDMA_LEGACY_MAX_WARP_GROUPS",
            "min_comm_sms_for_rdma_legacy",
        },
        initial_ns={"math": math},
    )
    utils_ns = _exec_ast_defs(
        "vllm/model_executor/layers/fused_moe/all2all_utils.py",
        names={"_ep_disjoint_legacy_sm_floor_exceeded"},
        initial_ns={
            "cuda_green_ctx": SimpleNamespace(
                min_comm_sms_for_rdma_legacy=gctx_ns["min_comm_sms_for_rdma_legacy"]
            )
        },
    )
    return utils_ns["_ep_disjoint_legacy_sm_floor_exceeded"]


class _FakePF:
    def __init__(self, device_sms: int | None = 188) -> None:
        self._device_sms = device_sms

    def _resolve_device_num_sms(self, _device: Any) -> int | None:
        return self._device_sms


@pytest.mark.parametrize(
    ("op", "sms", "reduction", "green_sms", "device_sms", "expected"),
    [
        # Invalid / missing SM budgets fail closed.
        ("dispatch", None, "fp32", None, 188, False),
        ("dispatch", 0, "fp32", None, 188, False),
        ("dispatch", True, "fp32", None, 188, False),
        ("combine", None, "fp32", None, 188, False),
        ("combine", -4, "fp32", None, 188, False),
        # 1 CTA/SM legacy combine on 188-SM SM120: ceiling = 188 - 64 = 124 SMs.
        ("combine", 64, "fp32", None, 188, True),
        ("combine", 124, "fp32", None, 188, True),
        ("combine", 125, "fp32", None, 188, False),
        ("combine", 124, "bf16_local_partial", None, 188, True),
        ("combine", 125, "bf16_local_partial", None, 188, False),
        # 4 CTAs/SM (__launch_bounds__(256, 4)) nvfp4_local_partial combine
        # without GreenCtx: floor(124 / 4) = 31 SMs max.
        ("combine", 24, "nvfp4_local_partial", None, 188, True),
        ("combine", 31, "nvfp4_local_partial", None, 188, True),
        ("combine", 32, "nvfp4_local_partial", None, 188, False),
        ("combine", 48, "nvfp4_local_partial", None, 188, False),
        ("combine", 60, "nvfp4_local_partial", None, 188, False),
        ("combine", 31, "nvfp4_local_partial_planned", None, 188, True),
        ("combine", 32, "nvfp4_local_partial_planned", None, 188, False),
        # GreenCtx-confined nvfp4_local_partial combine: bounded by green_ctx_sms.
        ("combine", 64, "nvfp4_local_partial", 64, 188, True),
        ("combine", 64, "nvfp4_local_partial", 124, 188, True),
        ("combine", 64, "nvfp4_local_partial", 128, 188, False),
        # Oversized GreenCtx (140 SMs) must NOT mask 4*40=160 -> min(160,140)=140!
        ("combine", 40, "nvfp4_local_partial", 140, 188, False),
        ("combine", 31, "nvfp4_local_partial", 140, 188, True),
        # 4 CTAs/SM (__launch_bounds__(256, 4)) rank-packet dispatch without
        # GreenCtx: floor(124 / 4) = 31 SMs max on SM120.
        ("dispatch", 24, "fp32", None, 188, True),
        ("dispatch", 30, "fp32", None, 188, True),
        ("dispatch", 31, "fp32", None, 188, True),
        ("dispatch", 32, "fp32", None, 188, False),
        ("dispatch", 48, "fp32", None, 188, False),
        ("dispatch", 62, "fp32", None, 188, False),
        ("dispatch", 64, "fp32", None, 188, False),
        # GreenCtx-confined dispatch: bounded by min(min(256, 4*sms), green_ctx_sms).
        ("dispatch", 64, "fp32", 32, 188, True),
        ("dispatch", 64, "fp32", 124, 188, True),
        ("dispatch", 64, "fp32", 128, 188, False),
        ("dispatch", 40, "fp32", 140, 188, False),
        ("dispatch", 31, "fp32", 140, 188, True),
        # Mock/CPU device (device_sms=None) falls back to conservative 188 SMs.
        ("dispatch", 31, "fp32", None, None, True),
        ("dispatch", 32, "fp32", None, None, False),
        # Large GPU (> 256 + 64 = 320 SMs): CTA cap of 256 applies cleanly.
        ("dispatch", 80, "fp32", None, 320, True),
        ("dispatch", 80, "fp32", None, 319, False),
    ],
)
def test_comm_op_safe_for_sp_collective_overlap_4cta_guard(
    op: str,
    sms: int | bool | None,
    reduction: str,
    green_sms: int | None,
    device_sms: int | None,
    expected: bool,
) -> None:
    ns = _load_sp_guard_ns()
    guard = ns["_comm_op_safe_for_sp_collective_overlap"]
    pf = _FakePF(device_sms=device_sms)
    buf = SimpleNamespace(
        combine_reduction=reduction,
        config=SimpleNamespace(
            dispatch_num_sms=sms if op == "dispatch" else 188,
            combine_num_sms=sms if op == "combine" else 188,
        ),
    )
    assert (
        guard(pf, buf, op=op, device=SimpleNamespace(), green_ctx_sms=green_sms)
        is expected
    )


def test_default_1wave_sp_dispatch_sms_is_4cta_safe_on_sm120() -> None:
    ns = _load_sp_guard_ns()
    guard = ns["_comm_op_safe_for_sp_collective_overlap"]
    default_disp_sms = ns["_DEFAULT_1WAVE_SP_DISPATCH_SMS"]
    pf = _FakePF(device_sms=188)
    buf = SimpleNamespace(
        combine_reduction="fp32",
        config=SimpleNamespace(
            dispatch_num_sms=default_disp_sms,
            combine_num_sms=ns["_DEFAULT_1WAVE_SP_COMBINE_SMS"],
        ),
    )
    assert guard(pf, buf, op="dispatch", device=SimpleNamespace()) is True
    assert guard(pf, buf, op="combine", device=SimpleNamespace()) is True


@pytest.mark.parametrize(
    (
        "wave_counts",
        "disjoint_req",
        "capacity",
        "dispatch_dtype",
        "comm_mode",
        "dispatch_mode",
        "combine_mode",
        "combine_reduction",
        "expected",
    ),
    [
        # Normal capacity > 32 with fp8/mxfp8 rank-packet dispatch + nvfp4
        # combine: zero regression, disjoint (8, 16) stays active!
        (
            (128, 128, 128),
            (8, 16),
            64,
            "mxfp8",
            "auto",
            None,
            None,
            "nvfp4_local_partial",
            None,
        ),
        (
            (136, 136, 128),
            (8, 16),
            64,
            "fp8",
            "legacy",
            None,
            None,
            "nvfp4_local_partial_planned",
            None,
        ),
        # Normal capacity > 32 with legacy combine where comb floor (10) <= 16:
        # dispatch is rank-packet (exempt), combine fits -> stays disjoint!
        (
            (128, 128, 128),
            (8, 16),
            64,
            "fp8",
            "auto",
            None,
            None,
            "fp32",
            None,
        ),
        # Combine legacy floor exceeded: ceil(256 / 14) = 19 > 16 -> downgrade.
        (
            (256, 256, 128),
            (16, 16),
            64,
            "mxfp8",
            "auto",
            None,
            None,
            "fp32",
            ("combine", 19, (256, 256), 16),
        ),
        # Low-cap capacity <= 32 fp8 dispatch falls back from rank-packet to
        # expert-tiled legacy: ceil(128 / 14) = 10 > 8 -> downgrade on dispatch!
        (
            (128, 128, 128),
            (8, 16),
            32,
            "fp8",
            "auto",
            None,
            None,
            "nvfp4_local_partial",
            ("dispatch", 10, (128, 128, 128), 8),
        ),
        (
            (128, 128, 128),
            (8, 16),
            16,
            "fp8",
            "legacy",
            None,
            None,
            "nvfp4_local_partial",
            ("dispatch", 10, (128, 128, 128), 8),
        ),
        # Low-cap capacity <= 32 where disp_sms (16) >= ceil(128 / 14) = 10:
        # fits disjoint partition -> stays disjoint!
        (
            (128, 128, 128),
            (16, 16),
            32,
            "fp8",
            "auto",
            None,
            None,
            "nvfp4_local_partial",
            None,
        ),
        # Low-cap capacity <= 32 mxfp8 with comm_mode="auto" and no dispatch
        # override: _build_config promotes to "coalesced" (opaque_small_cap),
        # so no legacy floor applies -> stays disjoint!
        (
            (128, 128, 128),
            (8, 16),
            32,
            "mxfp8",
            "auto",
            None,
            None,
            "nvfp4_local_partial",
            None,
        ),
        # Low-cap capacity <= 32 mxfp8 with explicit dispatch_mode="legacy":
        # opaque_small_cap is False -> expert-tiled legacy floor applies!
        (
            (128, 128, 128),
            (8, 16),
            32,
            "mxfp8",
            "auto",
            "legacy",
            None,
            "nvfp4_local_partial",
            ("dispatch", 10, (128, 128, 128), 8),
        ),
        # Explicit coalesced dispatch mode is exempt even at capacity <= 32.
        (
            (128, 128, 128),
            (8, 16),
            32,
            "fp8",
            "auto",
            "coalesced",
            None,
            "nvfp4_local_partial",
            None,
        ),
        # Non-fp8/mxfp8 dtype (bf16) uses expert-tiled legacy dispatch even for
        # capacity > 32, and tail wave counts are checked for dispatch.
        (
            (96, 96, 144),
            (8, 16),
            64,
            "bf16",
            "auto",
            None,
            None,
            "nvfp4_local_partial",
            ("dispatch", 11, (96, 96, 144), 8),
        ),
    ],
)
def test_ep_disjoint_legacy_sm_floor_exceeded(
    wave_counts: tuple[int, ...],
    disjoint_req: tuple[int, int],
    capacity: int,
    dispatch_dtype: str,
    comm_mode: str | None,
    dispatch_mode: str | None,
    combine_mode: str | None,
    combine_reduction: str | None,
    expected: tuple[str, int, tuple[int, ...], int] | None,
) -> None:
    check_fn = _load_disjoint_floor_fn()
    res = check_fn(
        wave_global_counts=wave_counts,
        disjoint_req=disjoint_req,
        capacity=capacity,
        dispatch_dtype=dispatch_dtype,
        comm_mode=comm_mode,
        dispatch_mode=dispatch_mode,
        combine_mode=combine_mode,
        combine_reduction=combine_reduction,
    )
    assert res == expected


def test_all2all_utils_wires_disjoint_floor_helper_before_green_ctx_create() -> None:
    src = (
        _REPO_ROOT / "vllm/model_executor/layers/fused_moe/all2all_utils.py"
    ).read_text()
    helper_pos = src.find("_ep_disjoint_legacy_sm_floor_exceeded(")
    create_pos = src.find("comm_group_sms=disjoint_req,")
    assert helper_pos != -1
    assert create_pos != -1
    assert helper_pos < create_pos


def test_disjoint_dispatch_floor_matches_all2all_clamp_num_sms_matrix() -> None:
    """Verify `_ep_disjoint_legacy_sm_floor_exceeded` agrees with
    `FlashInferRdmaAll2AllManager.clamp_num_sms` across dispatch dtypes,
    capacities, and launch modes so disjoint GreenCtx downgrades iff post-clamp
    dispatch SMs would exceed `disjoint_req[0]`."""
    check_fn = _load_disjoint_floor_fn()
    a2a_ns = _exec_class_methods(
        "vllm/distributed/device_communicators/all2all.py",
        "FlashInferRdmaAll2AllManager",
        {"clamp_num_sms"},
        initial_ns={"math": math},
    )
    fake_cls = SimpleNamespace(_LEGACY_MAX_EXPERTS_PER_SM=14)
    clamp_fn = a2a_ns["clamp_num_sms"].__func__

    for dispatch_dtype in ("mxfp8", "fp8", "bf16", "nvfp4"):
        for capacity in (16, 32, 33, 64):
            for comm_mode in ("auto", "legacy", "coalesced"):
                for dispatch_mode in (None, "legacy", "coalesced"):
                    for wave_e in (96, 128, 256):
                        disp_part = 8
                        eff_comm = "legacy" if comm_mode == "auto" else comm_mode
                        opaque_small = (
                            dispatch_dtype == "mxfp8"
                            and capacity <= 32
                            and comm_mode == "auto"
                            and dispatch_mode is None
                        )
                        eff_disp = (
                            "coalesced" if opaque_small else (dispatch_mode or eff_comm)
                        )
                        rank_pkt = (
                            dispatch_dtype in ("fp8", "mxfp8")
                            and eff_disp == "legacy"
                            and capacity > 32
                            and wave_e >= 2
                        )
                        clamped = clamp_fn(
                            fake_cls,
                            disp_part,
                            num_experts=wave_e,
                            comm_mode=eff_disp,
                            device_num_sms=188,
                            expert_tiled=not rank_pkt,
                        )
                        hit = check_fn(
                            wave_global_counts=(wave_e, wave_e, wave_e),
                            disjoint_req=(disp_part, 16),
                            capacity=capacity,
                            dispatch_dtype=dispatch_dtype,
                            comm_mode=comm_mode,
                            dispatch_mode=dispatch_mode,
                            combine_mode=None,
                            combine_reduction="nvfp4_local_partial",
                        )
                        assert (hit is not None) == (clamped > disp_part), (
                            dispatch_dtype,
                            capacity,
                            comm_mode,
                            dispatch_mode,
                            wave_e,
                            clamped,
                            hit,
                        )
