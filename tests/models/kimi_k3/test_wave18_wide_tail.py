# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit & invariant tests for Wave 18 wide-M KimiK3LatentMoETailOp:

- `VLLM_KIMI_K3_B300_WIDE_MOE_TAIL_SCHEDULE` env default & compile-factor entry.
- Multi-regime wide schedule resolution (`_resolve_tail_schedule`) & explicit
  tiler parser (`_parse_explicit_tiler_schedule`).
- `KimiK3LatentMoETailOp._contract_and_group` narrow vs wide vs legacy defaults.
- `AdaptiveUpProjectionKernel.schedule_for_m` boundary routing across M.
- `WideFlatAllReduceRMSNormWithReduceScatter` invariants (non-cluster, 448
  threads, 28 KiB double-buffered SoA SMEM, `sm_count // 2` deadlock-proof CTA
  cap, deterministic FP32 reduction with zero NVLS BF16 `multimem.ld_reduce`).
- `WideMoE.__init__` wiring of `VLLM_KIMI_K3_B300_WIDE_MOE_TAIL_SCHEDULE`.
"""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import vllm.envs as envs
from vllm.envs_compile_factors import COMPILE_FACTORS
from vllm.models.kimi_k3.nvidia.ops import latent_moe_tail as lmt

ROOT = Path(__file__).resolve().parents[3]
KIMI = ROOT / "vllm/models/kimi_k3/nvidia"
COLL_PATH = (
    KIMI
    / "ops/cute_dsl/latent_moe_tail/allreduce_rmsnorm_reduce_scatter_early_exit.py"
)
GEMM_PATH = KIMI / "ops/cute_dsl/latent_moe_tail/fused_add_multicast_gemm.py"
WIDE_PATH = KIMI / "specialized_decode/cutedsl/moe/wide.py"
BENCH_PATH = ROOT / "scripts/verify_b300_wave18_wide_tail.py"


def test_wave18_env_default_and_compile_factor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert "VLLM_KIMI_K3_B300_WIDE_MOE_TAIL_SCHEDULE" in COMPILE_FACTORS
    monkeypatch.delenv("VLLM_KIMI_K3_B300_WIDE_MOE_TAIL_SCHEDULE", raising=False)
    assert envs.VLLM_KIMI_K3_B300_WIDE_MOE_TAIL_SCHEDULE == ""
    monkeypatch.setenv("VLLM_KIMI_K3_B300_WIDE_MOE_TAIL_SCHEDULE", " 128x64@2x2 ")
    assert envs.VLLM_KIMI_K3_B300_WIDE_MOE_TAIL_SCHEDULE == "128x64@2x2"


def test_resolve_tail_schedule_narrow_wide_and_overrides() -> None:
    # Narrow default (max_m <= 128): 100% untouched stock schedule.
    wide_min, scheds = lmt._resolve_tail_schedule(
        "",
        max_num_tokens=128,
        tp_size=8,
        latent_size=3584,
        hidden_size=7168,
        experts_per_token=16,
    )
    assert wide_min == 0
    assert scheds == ((128, (64, 32), (1, 8)),)

    # Strict opt-in: empty "" keeps stock legacy schedule even for wide max_m!
    wide_min_empty, scheds_empty = lmt._resolve_tail_schedule(
        "",
        max_num_tokens=576,
        tp_size=8,
        latent_size=3584,
        hidden_size=7168,
        experts_per_token=0,
    )
    assert wide_min_empty == 0
    assert scheds_empty == ((576, (64, 32), (1, 8)),)

    # Explicit "auto" on wide TP=8 (max_m=576, experts_per_token=0): unified
    # 64x64@2x2 for all m > 128 (won 7/7 B300 L0 batches 192..576 over 128x64).
    wide_min, scheds = lmt._resolve_tail_schedule(
        "auto",
        max_num_tokens=576,
        tp_size=8,
        latent_size=3584,
        hidden_size=7168,
        experts_per_token=0,
    )
    assert wide_min == 129
    assert scheds == (
        (128, (64, 32), (1, 8)),
        (576, (64, 64), (2, 2)),
    )

    # Explicit "auto" capped at 240: 2-tier schedule.
    wide_min, scheds = lmt._resolve_tail_schedule(
        "auto",
        max_num_tokens=240,
        tp_size=8,
        latent_size=3584,
        hidden_size=7168,
        experts_per_token=0,
    )
    assert wide_min == 129
    assert scheds == (
        (128, (64, 32), (1, 8)),
        (240, (64, 64), (2, 2)),
    )

    # Legacy override forces old collective + 64x32@1x8 even for wide max_m.
    wide_min, scheds = lmt._resolve_tail_schedule(
        "legacy",
        max_num_tokens=576,
        tp_size=8,
        latent_size=3584,
        hidden_size=7168,
        experts_per_token=0,
    )
    assert wide_min == 0
    assert scheds == ((576, (64, 32), (1, 8)),)

    # flat-legacy isolates WideFlat collective with legacy GEMM tiler.
    wide_min, scheds = lmt._resolve_tail_schedule(
        "flat-legacy",
        max_num_tokens=576,
        tp_size=8,
        latent_size=3584,
        hidden_size=7168,
        experts_per_token=0,
    )
    assert wide_min == 129
    assert scheds == ((576, (64, 32), (1, 8)),)

    # Explicit wide tiler override.
    wide_min, scheds = lmt._resolve_tail_schedule(
        "128x128@1x1",
        max_num_tokens=576,
        tp_size=8,
        latent_size=3584,
        hidden_size=7168,
        experts_per_token=0,
    )
    assert wide_min == 129
    assert scheds == (
        (128, (64, 32), (1, 8)),
        (576, (128, 128), (1, 1)),
    )

    # TP=16 or deferred top_k=16 keeps stock schedule safely.
    wide_min_tp16, scheds_tp16 = lmt._resolve_tail_schedule(
        "",
        max_num_tokens=576,
        tp_size=16,
        latent_size=3584,
        hidden_size=7168,
        experts_per_token=0,
    )
    assert wide_min_tp16 == 0
    assert scheds_tp16 == ((576, (64, 32), (1, 8)),)

    # Invalid schedule specs fail fast.
    for bad in ("bogus", "256x64@2x2", "128x48@2x2", "128x64@3x2", "128x64@4x8"):
        with pytest.raises(ValueError):
            lmt._resolve_tail_schedule(
                bad,
                max_num_tokens=576,
                tp_size=8,
                latent_size=3584,
                hidden_size=7168,
                experts_per_token=0,
            )


def test_contract_wide_threads_and_schedule_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_group = object()
    fake_tp = SimpleNamespace(
        device_group=fake_group,
        device=torch.device("cpu"),
    )
    monkeypatch.setattr(lmt, "get_tp_group", lambda: fake_tp)
    monkeypatch.setattr(lmt.dist, "get_world_size", lambda _g: 8)

    c_narrow, _ = lmt.KimiK3LatentMoETailOp._contract_and_group(
        hidden_size=7168,
        latent_size=3584,
        dtype=torch.bfloat16,
        device=torch.device("cpu"),
        rms_eps=1e-6,
    )
    assert c_narrow.lamport_copy_ctas == 32
    assert c_narrow.lamport_copy_threads == 128
    assert c_narrow.tail_schedule == ""

    # Strict opt-in: wide default ("") keeps legacy 128T copy & legacy schedule.
    c_wide_default, _ = lmt.KimiK3LatentMoETailOp._contract_and_group(
        hidden_size=7168,
        latent_size=3584,
        dtype=torch.bfloat16,
        device=torch.device("cpu"),
        rms_eps=1e-6,
        max_num_tokens=576,
        skinny_max_m=0,
    )
    assert c_wide_default.lamport_copy_ctas == 128
    assert c_wide_default.lamport_copy_threads == 128
    assert c_wide_default.tail_schedule == ""

    c_legacy, _ = lmt.KimiK3LatentMoETailOp._contract_and_group(
        hidden_size=7168,
        latent_size=3584,
        dtype=torch.bfloat16,
        device=torch.device("cpu"),
        rms_eps=1e-6,
        max_num_tokens=576,
        skinny_max_m=0,
        tail_schedule="legacy",
    )
    assert c_legacy == c_wide_default

    # flat-legacy keeps 128T LamportCopy to isolate WideFlat collective cleanly.
    c_flat_leg, _ = lmt.KimiK3LatentMoETailOp._contract_and_group(
        hidden_size=7168,
        latent_size=3584,
        dtype=torch.bfloat16,
        device=torch.device("cpu"),
        rms_eps=1e-6,
        max_num_tokens=576,
        skinny_max_m=0,
        tail_schedule="flat-legacy",
    )
    assert c_flat_leg.lamport_copy_threads == 128
    assert c_flat_leg.tail_schedule == "flat-legacy"
    assert c_flat_leg != c_wide_default

    # Explicit "auto" enables WideFlat + adaptive 2x2 tilers + 256T LamportCopy.
    c_auto, _ = lmt.KimiK3LatentMoETailOp._contract_and_group(
        hidden_size=7168,
        latent_size=3584,
        dtype=torch.bfloat16,
        device=torch.device("cpu"),
        rms_eps=1e-6,
        max_num_tokens=576,
        skinny_max_m=0,
        tail_schedule="AUTO",
    )
    assert c_auto.lamport_copy_ctas == 128
    assert c_auto.lamport_copy_threads == 256
    assert c_auto.tail_schedule == "auto"
    assert c_auto != c_wide_default


def test_adaptive_up_projection_schedule_routing() -> None:
    src = GEMM_PATH.read_text()
    tree = ast.parse(src)
    cls_node = next(
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "AdaptiveUpProjectionKernel"
    )
    fn_node = next(
        n
        for n in cls_node.body
        if isinstance(n, ast.FunctionDef) and n.name == "schedule_for_m"
    )
    mod = ast.Module(body=[fn_node], type_ignores=[])
    ast.fix_missing_locations(mod)
    ns: dict[str, object] = {}
    exec(compile(mod, str(GEMM_PATH), "exec"), ns)
    schedule_for_m = ns["schedule_for_m"]

    dummy = SimpleNamespace(
        max_m=576,
        _dynamic_schedules=(
            (128, (64, 32), (1, 8)),
            (256, (64, 64), (2, 2)),
            (576, (128, 64), (2, 2)),
        ),
    )
    assert schedule_for_m(dummy, 1) == ((64, 32), (1, 8))
    assert schedule_for_m(dummy, 128) == ((64, 32), (1, 8))
    assert schedule_for_m(dummy, 129) == ((64, 64), (2, 2))
    assert schedule_for_m(dummy, 192) == ((64, 64), (2, 2))
    assert schedule_for_m(dummy, 240) == ((64, 64), (2, 2))
    assert schedule_for_m(dummy, 256) == ((64, 64), (2, 2))
    assert schedule_for_m(dummy, 257) == ((128, 64), (2, 2))
    assert schedule_for_m(dummy, 384) == ((128, 64), (2, 2))
    assert schedule_for_m(dummy, 480) == ((128, 64), (2, 2))
    assert schedule_for_m(dummy, 576) == ((128, 64), (2, 2))
    with pytest.raises(ValueError):
        schedule_for_m(dummy, 577)


def test_wide_flat_collective_invariants_and_no_nvls_bf16_reduce() -> None:
    coll_src = COLL_PATH.read_text()
    # Non-cluster 448-thread 2-phase kernel with sm_count // 2 residency cap.
    assert "class WideFlatAllReduceRMSNormWithReduceScatter:" in coll_src
    assert "_WIDE_FLAT_THREADS = 448" in coll_src
    assert "self._wide_flat_token_ctas = min(max_m, max(1, sm_count // 2))" in coll_src
    assert "smem=_WIDE_FLAT_SMEM_FLOATS * 4" in coll_src
    # Strict release/acquire pairing on flags[8] arrival counter.
    assert "load_acquire_gpu_u32(access_counter)" in coll_src
    prim_src = (
        ROOT / "vllm/models/common/ops/moe_tail_fusion/primitives.py"
    ).read_text()
    assert "ld.acquire.gpu.global.u32" in prim_src
    # Deterministic FP32 software reduction (anti-sm103-nvls-bf16-rounding-drift).
    assert "multimem.ld_reduce" not in coll_src
    # WideMoE wires the optional schedule override cleanly.
    wide_src = WIDE_PATH.read_text()
    assert "tail_schedule=envs.VLLM_KIMI_K3_B300_WIDE_MOE_TAIL_SCHEDULE" in wide_src
