# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for Wave 14A B300 (SM103) Kimi-K3.1-Pro deep decode opts.

14A-1: `KimiK3LatentMoETailOp` extended max_num_tokens / skinny_max_m /
       lamport_copy_ctas + `WideMoE.tail()` fused tail dispatch.
14A-2: `VLLM_KIMI_K3_B300_WIDE_MOE_ENGINES` crossover override & validation.
14A-3: `ShardedMarkov` fused sharded logits scatter + wide Lamport top-1
       exchange (`VLLM_KIMI_K3_B300_SHARDED_MARKOV_FUSED_SCATTER`).
14A-4: `Scheduler` dynamic spec ladder crossing guard for `pad_spec_decode`
       (`VLLM_KIMI_K3_B300_PAD_SPEC_LADDER_GUARD`).
"""

from __future__ import annotations

import ast
import pathlib
from types import SimpleNamespace

import pytest
import torch

import vllm.envs as envs
from vllm.distributed.device_communicators.nvlink_fabric import (
    SymmetricMemoryTopology,
)
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.models.kimi_k3.nvidia.ops import latent_moe_tail as lmt
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.policy import (
    batch_table,
)
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.spec_decode.dynamic.utils import build_dynamic_sd_schedule_lookup

ROOT = pathlib.Path(__file__).resolve().parents[3]
KIMI = ROOT / "vllm/models/kimi_k3/nvidia"
SD = KIMI / "specialized_decode"
WIDE_PATH = SD / "cutedsl/moe/wide.py"
MARKOV_PATH = SD / "drafter/markov.py"


def _extract_defs(
    path: pathlib.Path,
    names: tuple[str, ...],
    *,
    class_methods: dict[str, tuple[str, ...]] | None = None,
    extra_globals: dict | None = None,
) -> dict:
    """Compile selected functions/constants/methods from `path` without importing
    CUDA/CUTLASS runtime dependencies on CPU-only hosts."""
    tree = ast.parse(path.read_text())
    selected: list[ast.stmt] = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            selected.append(node)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in names:
                    selected.append(node)
                    break
        elif (
            class_methods
            and isinstance(node, ast.ClassDef)
            and node.name in class_methods
        ):
            want = set(class_methods[node.name])
            methods = [
                stmt
                for stmt in node.body
                if isinstance(stmt, ast.FunctionDef) and stmt.name in want
            ]
            selected.append(
                ast.ClassDef(
                    name=node.name,
                    bases=[],
                    keywords=[],
                    body=methods,
                    decorator_list=[],
                )
            )
    mod = ast.Module(body=selected, type_ignores=[])
    ast.fix_missing_locations(mod)
    ns: dict = {
        "torch": torch,
        "envs": envs,
        "batch_table": batch_table,
        "UnquantizedLinearMethod": UnquantizedLinearMethod,
        "SymmetricMemoryTopology": SymmetricMemoryTopology,
    }
    if extra_globals:
        ns.update(extra_globals)
    exec(compile(mod, str(path), "exec"), ns)
    return ns


# ---------------------------------------------------------------------------
# 14A-0: All Wave 14A env flags registered and default-off
# ---------------------------------------------------------------------------


def test_wave14a_envs_registered_and_default_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in (
        "VLLM_KIMI_K3_B300_WIDE_MOE_TAIL_FUSION_MAX",
        "VLLM_KIMI_K3_B300_WIDE_MOE_ENGINES",
        "VLLM_KIMI_K3_B300_SHARDED_MARKOV_FUSED_SCATTER",
        "VLLM_KIMI_K3_B300_PAD_SPEC_LADDER_GUARD",
    ):
        monkeypatch.delenv(name, raising=False)
    assert envs.VLLM_KIMI_K3_B300_WIDE_MOE_TAIL_FUSION_MAX == 0
    assert envs.VLLM_KIMI_K3_B300_WIDE_MOE_ENGINES == ""
    assert envs.VLLM_KIMI_K3_B300_SHARDED_MARKOV_FUSED_SCATTER is False
    assert envs.VLLM_KIMI_K3_B300_PAD_SPEC_LADDER_GUARD is False


# ---------------------------------------------------------------------------
# 14A-1: KimiK3LatentMoETailOp wide contract + WideMoE.tail() fusion
# ---------------------------------------------------------------------------


def test_latent_moe_tail_contract_defaults_and_wide(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_group = object()
    fake_tp = SimpleNamespace(
        device_group=fake_group,
        device=torch.device("cpu"),
    )
    monkeypatch.setattr(lmt, "get_tp_group", lambda: fake_tp)
    monkeypatch.setattr(lmt.dist, "get_world_size", lambda _g: 8)

    c_default, _ = lmt.KimiK3LatentMoETailOp._contract_and_group(
        hidden_size=7168,
        latent_size=3584,
        dtype=torch.bfloat16,
        device=torch.device("cpu"),
        rms_eps=1e-6,
        experts_per_token=16,
    )
    assert c_default.max_num_tokens == 128
    assert c_default.skinny_max_m == 5
    assert c_default.lamport_copy_ctas == 32

    c_wide, _ = lmt.KimiK3LatentMoETailOp._contract_and_group(
        hidden_size=7168,
        latent_size=3584,
        dtype=torch.bfloat16,
        device=torch.device("cpu"),
        rms_eps=1e-6,
        experts_per_token=0,
        max_num_tokens=480,
        skinny_max_m=0,
    )
    assert c_wide.max_num_tokens == 480
    assert c_wide.skinny_max_m == 0
    assert c_wide.lamport_copy_ctas == lmt._WIDE_LAMPORT_COPY_CTAS == 128
    assert c_wide != c_default

    with pytest.raises(ValueError, match="max_num_tokens"):
        lmt.KimiK3LatentMoETailOp._contract_and_group(
            hidden_size=7168,
            latent_size=3584,
            dtype=torch.bfloat16,
            device=torch.device("cpu"),
            rms_eps=1e-6,
            max_num_tokens=0,
        )
    with pytest.raises(ValueError, match="skinny_max_m"):
        lmt.KimiK3LatentMoETailOp._contract_and_group(
            hidden_size=7168,
            latent_size=3584,
            dtype=torch.bfloat16,
            device=torch.device("cpu"),
            rms_eps=1e-6,
            max_num_tokens=4,
            skinny_max_m=5,
        )
    with pytest.raises(ValueError, match="lamport_copy_ctas"):
        lmt.KimiK3LatentMoETailOp._contract_and_group(
            hidden_size=7168,
            latent_size=3584,
            dtype=torch.bfloat16,
            device=torch.device("cpu"),
            rms_eps=1e-6,
            lamport_copy_ctas=0,
        )


def _make_fake_wide_module(
    *,
    up_dtype: torch.dtype = torch.bfloat16,
    up_quant: object | None = None,
    up_shape: tuple[int, int] = (7168, 3584),
    norm_dtype: torch.dtype = torch.bfloat16,
) -> SimpleNamespace:
    return SimpleNamespace(
        routed_expert_up_proj=SimpleNamespace(
            quant_method=UnquantizedLinearMethod() if up_quant is None else up_quant,
            weight=torch.empty(up_shape, dtype=up_dtype),
        ),
        routed_expert_norm=SimpleNamespace(
            weight=torch.ones(3584, dtype=norm_dtype),
            variance_epsilon=1e-6,
        ),
    )


def test_wide_tail_fusion_cap_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    state = {
        "is_cuda": True,
        "sm100": True,
        "ubatch": False,
        "topo": SymmetricMemoryTopology.CROSS_NODE_NVLINK,
    }
    ns = _extract_defs(
        WIDE_PATH,
        (
            "_SHARDED_FRONT_LATENT",
            "_SHARDED_FRONT_HIDDEN",
            "_wide_tail_fusion_cap",
        ),
        extra_globals={
            "current_platform": SimpleNamespace(
                is_cuda=lambda: state["is_cuda"],
                is_device_capability_family=lambda cap: cap == 100 and state["sm100"],
            ),
            "get_current_vllm_config": lambda: SimpleNamespace(
                parallel_config=SimpleNamespace(use_ubatching=state["ubatch"]),
            ),
            "get_tp_group": lambda: SimpleNamespace(cpu_group=object()),
            "get_symmetric_memory_topology": lambda _g: state["topo"],
        },
    )
    cap_fn = ns["_wide_tail_fusion_cap"]
    module = _make_fake_wide_module()

    # Default off -> 0.
    monkeypatch.delenv("VLLM_KIMI_K3_B300_WIDE_MOE_TAIL_FUSION_MAX", raising=False)
    assert cap_fn(module, 8, (192, 320, 480, 640)) == 0

    # Opt-in 512 caps cleanly to largest eligible batch (480).
    monkeypatch.setenv("VLLM_KIMI_K3_B300_WIDE_MOE_TAIL_FUSION_MAX", "512")
    assert cap_fn(module, 8, (192, 320, 480, 640)) == 480
    assert cap_fn(module, 16, (192, 320)) == 320

    # Unsupported TP -> 0.
    assert cap_fn(module, 4, (192, 320)) == 0

    # Non-SM100 -> 0.
    state["sm100"] = False
    assert cap_fn(module, 8, (192, 320)) == 0
    state["sm100"] = True

    # Ubatching -> 0.
    state["ubatch"] = True
    assert cap_fn(module, 8, (192, 320)) == 0
    state["ubatch"] = False

    # Unsupported symm-mem topology -> 0.
    state["topo"] = SymmetricMemoryTopology.UNSUPPORTED
    assert cap_fn(module, 8, (192, 320)) == 0
    state["topo"] = SymmetricMemoryTopology.CROSS_NODE_NVLINK

    # Quantized or non-BF16 up_proj -> 0.
    assert cap_fn(_make_fake_wide_module(up_quant=object()), 8, (192, 320)) == 0
    assert cap_fn(_make_fake_wide_module(up_dtype=torch.float16), 8, (192, 320)) == 0


def test_wide_moe_tail_dispatch_fused_and_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    waited: list[object] = []
    stock_ar_calls: list[int] = []

    class FakeStream:
        def wait_event(self, ev: object) -> None:
            waited.append(ev)

    monkeypatch.setattr(torch.cuda, "current_stream", lambda _dev: FakeStream())
    ns = _extract_defs(
        WIDE_PATH,
        (),
        class_methods={"WideMoE": ("tail",)},
        extra_globals={
            "tensor_model_parallel_all_reduce": lambda x: (
                stock_ar_calls.append(x.shape[0]),
                x,
            )[1],
        },
    )
    WideMoE = ns["WideMoE"]

    fused_calls: list[tuple[int, tuple[int, ...], tuple[int, ...]]] = []

    def fake_tail_op(routed, shared, gamma, up_full):
        fused_calls.append((routed.shape[0], tuple(gamma.shape), tuple(up_full.shape)))
        return shared + 1.0

    fake_tail_op.contract = SimpleNamespace(max_num_tokens=320)  # type: ignore[attr-defined]

    ev2 = object()
    inst = object.__new__(WideMoE)
    inst.state = SimpleNamespace(device=torch.device("cpu"), events=[None, None, ev2])
    inst.tail_op = fake_tail_op
    inst.norm = SimpleNamespace(weight=torch.ones(3584, dtype=torch.bfloat16))
    inst.up_full = torch.zeros((7168, 3584), dtype=torch.bfloat16)
    inst.up = inst.up_full[:896]
    inst.columns = (0, 896)
    inst.module = SimpleNamespace(
        experts=SimpleNamespace(
            allreduce_norm_latent_out=lambda r, _n: r,
        )
    )

    # Within cap (M=240 <= 320) -> fused tail op + wait on events[2].
    routed_ok = torch.zeros((240, 3584), dtype=torch.bfloat16)
    shared_ok = torch.zeros((240, 7168), dtype=torch.bfloat16)
    out_fused = inst.tail(routed_ok, shared_ok)
    assert out_fused.shape == (240, 7168)
    assert fused_calls == [(240, (3584,), (7168, 3584))]
    assert waited == [ev2]
    assert stock_ar_calls == []

    # Above cap (M=480 > 320) -> stock fallback.
    routed_hi = torch.zeros((480, 3584), dtype=torch.bfloat16)
    shared_hi = torch.zeros((480, 7168), dtype=torch.bfloat16)
    out_stock = inst.tail(routed_hi, shared_hi)
    assert out_stock.shape == (480, 7168)
    assert len(fused_calls) == 1
    assert stock_ar_calls == [480]
    assert waited == [ev2, ev2]


# ---------------------------------------------------------------------------
# 14A-2: WideMoE ENGINES crossover env override
# ---------------------------------------------------------------------------


def test_wide_moe_engines_env_override_and_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logs: list[tuple] = []
    ns = _extract_defs(
        WIDE_PATH,
        (
            "ENGINES",
            "_VALID_WIDE_MOE_ENGINES",
            "_wide_moe_engines_spec",
            "_wide_moe_engine_table",
            "engine",
        ),
        extra_globals={"logger": SimpleNamespace(info_once=lambda *a: logs.append(a))},
    )
    engine_fn = ns["engine"]

    monkeypatch.delenv("VLLM_KIMI_K3_B300_WIDE_MOE_ENGINES", raising=False)
    assert engine_fn(192, defers=False) == "spec"
    assert engine_fn(320, defers=False) == "spec"
    assert engine_fn(321, defers=False) == "trtllm"
    assert engine_fn(480, defers=True) == "spec"
    assert logs == []

    # Whitespace around spans/engines is stripped cleanly by batch_table.
    monkeypatch.setenv(
        "VLLM_KIMI_K3_B300_WIDE_MOE_ENGINES",
        " 65-160 : spec , 161-1024 : trtllm ",
    )
    assert engine_fn(160, defers=False) == "spec"
    assert engine_fn(192, defers=False) == "trtllm"
    assert engine_fn(288, defers=False) == "trtllm"
    assert engine_fn(192, defers=True) == "spec"
    assert len(logs) == 1 and "trtllm" in logs[0][0]

    monkeypatch.setenv("VLLM_KIMI_K3_B300_WIDE_MOE_ENGINES", "65-512:bogus")
    with pytest.raises(ValueError, match="unsupported engines"):
        engine_fn(192, defers=False)


# ---------------------------------------------------------------------------
# 14A-3: ShardedMarkov fused sharded scatter + wide Lamport top-1 exchange
# ---------------------------------------------------------------------------


def test_sharded_scatter_bit_exact_cpu_reference() -> None:
    """Verify exact 0-bit equivalence between stock [TP, M, vs] -> permute ->
    [M, V] scatter and direct sharded scatter [TP, M, vs] -> cache."""
    tp = 8
    num_reqs = 11
    k = 3
    vs = 128
    vocab = tp * vs
    rows = num_reqs * k

    g = torch.Generator().manual_seed(42)
    per_rank = [
        torch.randn((rows, vs), generator=g, dtype=torch.bfloat16) for _ in range(tp)
    ]
    ag_buf = torch.stack(per_rank, dim=0)  # [TP, rows, vs]

    # Stock _gather_logits (dim=-1 all-gather).
    full = ag_buf.permute(1, 0, 2).reshape(rows, vocab).contiguous()

    num_cache_rows = 8
    row_mapping = torch.tensor(
        [0, -1, 3, 2, -1, 5, 1, 7, -1, 4, 6], dtype=torch.int32
    )
    idx_map = (
        torch.arange(num_reqs, dtype=torch.int32)[:, None]
        .expand(num_reqs, k)
        .clone()
    )
    idx_map[2, 1] = -1  # invalid req slot

    cache_ref = torch.full((num_cache_rows, k, vocab), -7.0, dtype=torch.bfloat16)
    for flat in range(rows):
        r, step = divmod(flat, k)
        req = int(idx_map[r, step])
        crow = int(row_mapping[req]) if req >= 0 else -1
        if req >= 0 and crow >= 0:
            cache_ref[crow, step, :] = full[flat, :]

    cache_fused = torch.full((num_cache_rows, k, vocab), -7.0, dtype=torch.bfloat16)
    for flat in range(rows):
        r, step = divmod(flat, k)
        req = int(idx_map[r, step])
        crow = int(row_mapping[req]) if req >= 0 else -1
        if req >= 0 and crow >= 0:
            for rank in range(tp):
                cache_fused[crow, step, rank * vs : (rank + 1) * vs] = ag_buf[
                    rank, flat, :
                ]

    assert torch.equal(cache_ref, cache_fused)


def test_sharded_markov_init_exchange_cap_and_kernel_presence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Verify _markov_cache_scatter_sharded_kernel exists in AST with expected
    # 3D rank-sharded indexing.
    src = MARKOV_PATH.read_text()
    tree = ast.parse(src)
    fn_names = {
        node.name for node in tree.body if isinstance(node, ast.FunctionDef)
    }
    assert "_markov_cache_scatter_sharded_kernel" in fn_names
    assert "tl.program_id(2)" in src

    lamport_shapes: list[tuple[int, ...]] = []
    compiled_caps: list[int] = []

    class FakeLamport:
        def __init__(self, _group, _device, shape, _sentinel):
            lamport_shapes.append(shape)

    class FakeTriton:
        @staticmethod
        def cdiv(a: int, b: int) -> int:
            return (a + b - 1) // b

        @staticmethod
        def next_power_of_2(x: int) -> int:
            return 1 << (x - 1).bit_length() if x > 0 else 1

    # Stub relative import `from .comm import ...` via synthetic package module.
    import sys
    import types

    pkg = types.ModuleType("_fake_markov_pkg")
    comm_sub = types.ModuleType("_fake_markov_pkg.comm")
    comm_sub.PAIR_SENT = 0x80000000  # type: ignore[attr-defined]
    comm_sub.ROWS_CAP = 64  # type: ignore[attr-defined]
    comm_sub.LamportRows = FakeLamport  # type: ignore[attr-defined]
    comm_sub.compile_gather = (  # type: ignore[attr-defined]
        lambda _tp, _words, cap, *_args: (compiled_caps.append(cap), object())[1]
    )
    monkeypatch.setitem(sys.modules, "_fake_markov_pkg", pkg)
    monkeypatch.setitem(sys.modules, "_fake_markov_pkg.comm", comm_sub)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda _dev: None)
    monkeypatch.setattr(torch.distributed, "barrier", lambda group=None: None)

    ns = _extract_defs(
        MARKOV_PATH,
        ("SHARD_VB", "SHARDED_MARKOV_MAX_CAP", "_sharded_markov_max_rows"),
        class_methods={"ShardedMarkov": ("__init__",)},
        extra_globals={
            "__package__": "_fake_markov_pkg",
            "triton": FakeTriton,
        },
    )
    ShardedMarkov = ns["ShardedMarkov"]
    fake_comm = SimpleNamespace(group=object(), tp=8, rank=0)

    # Default off -> exchange_cap stays ROWS_CAP=64, ag_flat allocated.
    monkeypatch.setenv("VLLM_KIMI_K3_B300_SHARDED_MARKOV_MAX_REQS", "160")
    monkeypatch.delenv(
        "VLLM_KIMI_K3_B300_SHARDED_MARKOV_FUSED_SCATTER", raising=False
    )
    sm_off = ShardedMarkov(fake_comm, vocab=1024, max_rows=160, device="cpu")
    assert sm_off.fused_scatter is False
    assert sm_off.exchange_cap == 64
    assert sm_off.ag_flat is not None
    assert lamport_shapes == [(64, 32), (64, 32)]
    assert compiled_caps == [64]

    # Opt-in on -> exchange_cap grows to max_rows=160, ag_flat unnecessary.
    lamport_shapes.clear()
    compiled_caps.clear()
    monkeypatch.setenv("VLLM_KIMI_K3_B300_SHARDED_MARKOV_FUSED_SCATTER", "1")
    sm_on = ShardedMarkov(fake_comm, vocab=1024, max_rows=160, device="cpu")
    assert sm_on.fused_scatter is True
    assert sm_on.exchange_cap == 160
    assert sm_on.ag_flat is None
    assert lamport_shapes == [(160, 32), (160, 32)]
    assert compiled_caps == [160]


# ---------------------------------------------------------------------------
# 14A-4 (B1): Dynamic spec ladder crossing guard for pad_spec_decode
# ---------------------------------------------------------------------------


def test_pad_spec_ladder_guard_predicate_and_two_step_transition(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ladder = [[1, 64, 3], [65, 128, 2], [129, 256, 1]]
    lookup = build_dynamic_sd_schedule_lookup(
        ladder, vllm_max_batch_size=256, vllm_num_speculative_tokens=3
    )

    sched = object.__new__(Scheduler)
    sched.dynamic_sd_lookup = lookup
    sched.num_spec_tokens = 3
    sched.dynamic_spec_controller = None

    # Default off -> never defers.
    monkeypatch.delenv("VLLM_KIMI_K3_B300_PAD_SPEC_LADDER_GUARD", raising=False)
    assert envs.VLLM_KIMI_K3_B300_PAD_SPEC_LADDER_GUARD is False
    assert sched._pad_spec_exceeds_dynamic_ladder(65, 3) is False

    # Opt-in on -> blocks crossing 64->65 at K=3 and 128->129 at K=2,
    # allows staying within each rung.
    monkeypatch.setenv("VLLM_KIMI_K3_B300_PAD_SPEC_LADDER_GUARD", "1")
    assert sched._pad_spec_exceeds_dynamic_ladder(64, 3) is False
    assert sched._pad_spec_exceeds_dynamic_ladder(65, 3) is True
    assert sched._pad_spec_exceeds_dynamic_ladder(65, 2) is False
    assert sched._pad_spec_exceeds_dynamic_ladder(128, 2) is False
    assert sched._pad_spec_exceeds_dynamic_ladder(129, 2) is True
    assert sched._pad_spec_exceeds_dynamic_ladder(129, 1) is False
    assert sched._pad_spec_exceeds_dynamic_ladder(256, 1) is False

    # Simulate the exact 2-step ladder transition (no starvation, no graph miss):
    # Step 1: 64 running reqs at K=3, 2 waiting 1-token NIXL handoffs arrive.
    running = [SimpleNamespace(request_id=f"r{i}") for i in range(64)]
    num_sched = {r.request_id: 4 for r in running}
    spec_toks = {r.request_id: [-1, -1, -1] for r in running}
    new_reqs: list[SimpleNamespace] = []
    waiting = [SimpleNamespace(request_id="w0"), SimpleNamespace(request_id="w1")]

    deferred = 0
    while waiting:
        pad_k = sched._resolve_pad_spec_tokens(running, new_reqs, num_sched, spec_toks)
        assert pad_k == 3
        next_n = len(running) + len(new_reqs) + 1
        if sched._pad_spec_exceeds_dynamic_ladder(next_n, pad_k):
            deferred += 1
            break
        w = waiting.pop(0)
        new_reqs.append(w)
    # Step 1 keeps 64 reqs @ q=4 (FULL CG hit) and lowers next-step K to 2.
    assert len(new_reqs) == 0
    assert deferred == 1
    next_k = lookup[min(len(lookup) - 1, len(running) + deferred)]
    assert next_k == 2

    # Step 2: all 64 running reqs now carry K=2; both waiting reqs admit at q=3.
    num_sched = {r.request_id: 3 for r in running}
    spec_toks = {r.request_id: [-1, -1] for r in running}
    deferred = 0
    while waiting:
        pad_k = sched._resolve_pad_spec_tokens(running, new_reqs, num_sched, spec_toks)
        assert pad_k == 2
        next_n = len(running) + len(new_reqs) + 1
        if sched._pad_spec_exceeds_dynamic_ladder(next_n, pad_k):
            deferred += 1
            break
        w = waiting.pop(0)
        new_reqs.append(w)
        num_sched[w.request_id] = 1 + pad_k
        spec_toks[w.request_id] = [-1] * pad_k
    assert deferred == 0
    assert len(waiting) == 0
    assert len(running) + len(new_reqs) == 66
    assert all(v == 3 for v in num_sched.values())

    # DP>1 synced dynamic spec tokens bypasses the local ladder guard (no livelock).
    sched._dp_sync_dynamic_sd = True
    sched._dp_synced_num_spec_tokens = 3
    assert sched._pad_spec_exceeds_dynamic_ladder(65, 3) is False
    sched._dp_synced_num_spec_tokens = None
    assert sched._pad_spec_exceeds_dynamic_ladder(65, 3) is True


def test_redteam_p0_p1_p2_hardening_invariants() -> None:
    # P0-1: Persistent tile 1+ in fused_add_multicast_gemm must only run B-prime
    # and a_fill_state on tile_sched.num_tiles_executed == 0 (prevents M>320
    # mbarrier slot mismatch deadlock when k_tile_cnt % num_ab_stage != 0).
    gemm_src = (
        KIMI / "ops/cute_dsl/latent_moe_tail/fused_add_multicast_gemm.py"
    ).read_text()
    assert "if tile_sched.num_tiles_executed == 0:" in gemm_src
    assert "for _ in cutlass.range(0, k_tile_cnt, 1, unroll=1):" in gemm_src

    # P1-3: Scheduler deferring waiting admission preserves async_kv_waiting path.
    sched_src = (ROOT / "vllm/v1/core/sched/scheduler.py").read_text()
    idx = sched_src.index("ladder_deferred_waiting_reqs += 1")
    snippet = sched_src[idx : idx + 900]
    assert "request_queue is self.async_kv_waiting" in snippet
    assert "skip_prefill_admissions = True" in snippet

    # P2: WideMoE tail checks bias, ShardedMarkov guards use_all_gather in `if`,
    # and KdaCommitF32 aligns 1D int32 plan buffers to 4 bytes (FULL_DECODE_ONLY).
    assert 'getattr(up_proj, "bias", None) is not None' in WIDE_PATH.read_text()
    markov_src = MARKOV_PATH.read_text()
    assert "assert model is not None and bool(" not in markov_src
    assert "and bool(model.logits_processor.use_all_gather)" in markov_src
    commit_src = (SD / "cutedsl/kda/commit.py").read_text()
    assert "fake((cute.sym_int(),), (1,), i32, align=4)" in commit_src


def test_scheduler_mamba_boundary_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.v1.core.sched.scheduler import Scheduler

    sched = object.__new__(Scheduler)
    sched.cache_config = SimpleNamespace(block_size=1152)
    sched.mamba_partial_cache_hit = False
    sched.hash_block_size = 1152

    monkeypatch.delenv("VLLM_KIMI_K3_B300_PAD_SPEC_LADDER_GUARD", raising=False)
    req_in_block = SimpleNamespace(num_computed_tokens=2300)
    assert sched._pad_spec_skips_mamba_block_split(req_in_block, 3) is False

    monkeypatch.setenv("VLLM_KIMI_K3_B300_PAD_SPEC_LADDER_GUARD", "1")
    assert (
        sched._pad_spec_skips_mamba_block_split(
            SimpleNamespace(num_computed_tokens=2300), 3
        )
        is True
    )
    assert (
        sched._pad_spec_skips_mamba_block_split(
            SimpleNamespace(num_computed_tokens=2301), 3
        )
        is False
    )
    assert (
        sched._pad_spec_skips_mamba_block_split(
            SimpleNamespace(num_computed_tokens=2303), 3
        )
        is False
    )
    assert (
        sched._pad_spec_skips_mamba_block_split(
            SimpleNamespace(num_computed_tokens=2304), 3
        )
        is True
    )
