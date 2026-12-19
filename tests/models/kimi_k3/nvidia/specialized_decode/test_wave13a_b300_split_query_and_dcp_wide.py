# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU regression tests for Kimi K3.1 B300 SM103 Decode Wave 13A patches:

- 13A-1: Opt-in `VLLM_KIMI_K3_B300_FP8_DS_MLA_SPLIT_QUERY` unlocking Split Query
  (`QueryNorm + Q_B + MlaAbsorb`) for `fp8_ds_mla` (BF16 query, 656B KV insert,
  and BF16 DCP q-mailbox multicast) across `batch >= SPLIT_FROM (21)` for both
  `DCP=1` and `DCP=8`, fixing `compile_absorb` BF16 `query` shape `(batch, heads,
  576)` with stride `(QUERY_HEADS * 576, 576, 1)`, guarding `bmm` to `fp8` only,
  and passing explicit `split` into `@cache`'d `compile_core`.
- 13A-2: Opt-in `VLLM_KIMI_K3_B300_DCP_WIDE_UNLOCK` unlocking independent
  `VLLM_KIMI_K3_B300_WIDE_ATTENTION_MAX` (up to 1024), `VLLM_KIMI_K3_B300_WIDE_MOE_MAX`
  (up to 1024), and `dcp_box` mailbox cap under `DCP > 1`, keeping fail-closed
  `ATTENTION_MAX=480` clamping when default-off.
"""

from __future__ import annotations

import ast
import pathlib
from types import SimpleNamespace

import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[5]
SD = ROOT / "vllm/models/kimi_k3/nvidia/specialized_decode"


def _extract_defs(
    path: pathlib.Path,
    names: tuple[str, ...],
    extra_globals: dict | None = None,
) -> dict:
    """Compile selected top-level functions/classes from `path` without importing
    CUDA/CUTLASS runtime dependencies on CPU-only hosts."""
    tree = ast.parse(path.read_text())
    selected: list[ast.stmt] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
            selected.append(node)
    mod = ast.Module(body=selected, type_ignores=[])
    ns: dict = {"torch": torch}
    if extra_globals:
        ns.update(extra_globals)
    exec(compile(mod, str(path), "exec"), ns)
    return ns


# ---------------------------------------------------------------------------
# Env registration & default-off checks
# ---------------------------------------------------------------------------


def test_wave13a_envs_registered_and_default_off():
    import vllm.envs as envs
    from vllm.envs_compile_factors import COMPILE_FACTORS

    assert envs.VLLM_KIMI_K3_B300_FP8_DS_MLA_SPLIT_QUERY is False
    assert envs.VLLM_KIMI_K3_B300_DCP_WIDE_UNLOCK is False
    assert "VLLM_KIMI_K3_B300_FP8_DS_MLA_SPLIT_QUERY" in COMPILE_FACTORS
    assert "VLLM_KIMI_K3_B300_DCP_WIDE_UNLOCK" in COMPILE_FACTORS


# ---------------------------------------------------------------------------
# 13A-1: fp8_ds_mla Split Query gating, compile_absorb shape & overlap routing
# ---------------------------------------------------------------------------


def test_13a1_runs_split_gating_default_off_and_opt_in():
    fake_envs = SimpleNamespace(VLLM_KIMI_K3_B300_FP8_DS_MLA_SPLIT_QUERY=False)
    ns = _extract_defs(
        SD / "cutedsl/dsa/query_stage.py",
        ("runs_split",),
        {
            "envs": fake_envs,
            "QUERY_HEADS": 64,
            "split_query": lambda heads, batch, dcp=0: heads >= 64 or batch >= 21,
        },
    )
    runs_split = ns["runs_split"]

    # Default off: fp8=False, heads=12 stays off for all batches (DCP=0 and DCP=8).
    for dcp in (0, 8):
        for batch in (1, 16, 20, 21, 64, 240, 480, 768):
            assert runs_split(12, batch, dcp, False) is False

    # FlashInfer fp8=True behavior unchanged.
    assert runs_split(12, 20, 8, True) is False
    assert runs_split(12, 21, 8, True) is True
    assert runs_split(96, 4, 0, True) is True

    # Opt-in ON: fp8=False unlocks split query from batch >= 21 for heads <= 64.
    fake_envs.VLLM_KIMI_K3_B300_FP8_DS_MLA_SPLIT_QUERY = True
    for dcp in (0, 8):
        assert runs_split(12, 1, dcp, False) is False
        assert runs_split(12, 20, dcp, False) is False
        for batch in (21, 48, 160, 240, 480, 576, 768):
            assert runs_split(12, batch, dcp, False) is True
        # TP16 (6 heads) also eligible.
        assert runs_split(6, 21, dcp, False) is True

    # Explicit override keyword argument works regardless of env.
    assert runs_split(12, 64, 8, False, allow_fp8_ds_mla=False) is False
    fake_envs.VLLM_KIMI_K3_B300_FP8_DS_MLA_SPLIT_QUERY = False
    assert runs_split(12, 64, 8, False, allow_fp8_ds_mla=True) is True


def test_13a1_compile_query_and_compile_absorb_fp8_ds_mla_shapes_and_modes():
    fake_envs = SimpleNamespace(VLLM_KIMI_K3_B300_FP8_DS_MLA_SPLIT_QUERY=True)
    recorded_fakes: list[tuple] = []
    recorded_absorbs: list[dict] = []
    compiled_calls: list[tuple] = []
    norm_calls: list[tuple] = []

    def fake_tensor(shape, stride=None, dtype=torch.bfloat16, align=16):
        spec = ("fake", shape, stride, dtype, align)
        recorded_fakes.append(spec)
        return spec

    class DummyMlaAbsorb:
        def __init__(
            self,
            heads,
            batch,
            *,
            dsa=True,
            fp8=False,
            nvfp4=False,
            release=True,
            dcp=0,
            q_heads=0,
        ):
            self.cfg = dict(
                kind="MlaAbsorb",
                heads=heads,
                batch=batch,
                dsa=dsa,
                fp8=fp8,
                nvfp4=nvfp4,
                release=release,
                dcp=dcp,
                q_heads=q_heads,
            )
            recorded_absorbs.append(self.cfg)

    class DummyMlaQuant(DummyMlaAbsorb):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.cfg["kind"] = "MlaQuant"

    class DummyCute:
        @staticmethod
        def compile(kernel, *args):
            compiled_calls.append((kernel, args))
            return ("compiled", kernel, args)

    class DummyCutlass:
        @staticmethod
        def Float32(v):
            return ("f32", v)

        @staticmethod
        def Int64(v):
            return ("i64", v)

        @staticmethod
        def Int32(v):
            return ("i32", v)

    def dummy_compile_norm(batch, heads, pitch):
        tok = ("norm", batch, heads, pitch)
        norm_calls.append(tok)
        return tok

    ns = _extract_defs(
        SD / "cutedsl/dsa/query_stage.py",
        ("runs_split", "WideQuery", "compile_query", "compile_absorb"),
        {
            "envs": fake_envs,
            "QUERY_HEADS": 64,
            "split_query": lambda heads, batch, dcp=0: heads >= 64 or batch >= 21,
            "absorb_bmm": lambda heads, batch: heads >= 64 and batch >= 160,
            "fi_heads": lambda heads: 128 if 64 < heads < 128 else heads,
            "fake": fake_tensor,
            "compile_norm": dummy_compile_norm,
            "MlaAbsorb": DummyMlaAbsorb,
            "MlaQuant": DummyMlaQuant,
            "cute": DummyCute,
            "cutlass": DummyCutlass,
            "make_fake_stream": lambda: "stream",
        },
    )
    compile_query = ns["compile_query"]
    WideQuery = ns["WideQuery"]

    fakes = ("qnorm", "kvnorm", "qb", "uk", "kv")

    # 1. DCP=8, fp8=False, batch=160, overlap="fork": norm=None, BF16 query
    # shape (160, 12, 576) with stride (64*576, 576, 1), mailbox (768, 128, 1152).
    wq_fork = compile_query(
        160,
        12,
        3808,
        fakes,
        0,
        dcp=8,
        q_heads=128,
        fp8=False,
        overlap="fork",
        cap=768,
    )
    assert isinstance(wq_fork, WideQuery)
    assert wq_fork.norm is None
    assert wq_fork.bmm is False
    assert recorded_absorbs[-1] == {
        "kind": "MlaAbsorb",
        "heads": 12,
        "batch": 160,
        "dsa": True,
        "fp8": False,
        "nvfp4": False,
        "release": True,
        "dcp": 8,
        "q_heads": 128,
    }
    _, _, compiled_args = wq_fork.absorb
    # args layout: 10 q_args + query (idx 10) + mailbox (11) + mc (12) + rank (13) + s
    query_fake = compiled_args[10]
    mailbox_fake = compiled_args[11]
    assert query_fake == (
        "fake",
        (160, 12, 576),
        (64 * 576, 576, 1),
        torch.bfloat16,
        16,
    )
    assert mailbox_fake == ("fake", (768, 128, 1152), None, torch.uint8, 16)

    # 2. DCP=8, fp8=False, batch=480, overlap="wait": norm compiled!
    wq_wait = compile_query(
        480,
        12,
        3808,
        fakes,
        0,
        dcp=8,
        q_heads=128,
        fp8=False,
        overlap="wait",
        cap=768,
    )
    assert isinstance(wq_wait, WideQuery)
    assert wq_wait.norm == ("norm", 480, 12, 3808)
    assert wq_wait.bmm is False

    # 3. DCP=1 (dcp=0), fp8=False, batch=320, overlap="fork": no mailbox publish args.
    wq_tp = compile_query(
        320,
        12,
        3808,
        fakes,
        0,
        dcp=0,
        q_heads=0,
        fp8=False,
        overlap="fork",
        cap=64,
    )
    assert isinstance(wq_tp, WideQuery)
    assert wq_tp.norm is None
    assert wq_tp.bmm is False
    assert len(wq_tp.absorb[2]) == 12  # 10 q_args + query + stream

    # 4. Fail-closed checks preserved:
    # (a) DCP with serial overlap refused (split query doesn't poll)
    with pytest.raises(AssertionError, match="does not poll"):
        compile_query(
            160, 12, 3808, fakes, 0, dcp=8, q_heads=128, fp8=False, overlap="serial"
        )
    # (b) pdl=False refused
    with pytest.raises(AssertionError, match="launches with PDL"):
        compile_query(
            160,
            12,
            3808,
            fakes,
            0,
            dcp=8,
            q_heads=128,
            fp8=False,
            overlap="fork",
            pdl=False,
        )
    # (c) fp8=False with heads > QUERY_HEADS (e.g. 96) refused fail-closed
    with pytest.raises(AssertionError, match="heads <= 64"):
        compile_query(160, 96, 3808, fakes, 0, dcp=0, fp8=False, overlap="fork")

    # 5. Even with heads == QUERY_HEADS (64) and batch >= 160, fp8=False keeps bmm=False
    # (MlaQuant is FP8-only).
    wq_64 = compile_query(160, 64, 3808, fakes, 0, dcp=0, fp8=False, overlap="fork")
    assert wq_64.bmm is False
    assert recorded_absorbs[-1]["kind"] == "MlaAbsorb"


def test_13a1_overlap_routing_and_compile_core_cache_key_signature():
    # Verify overlap_for routes DCP split batches: 21..239 -> fork, 240..768 -> wait,
    # and TP split batches: 21..768 -> fork.
    policy_ns = _extract_defs(
        SD / "cutedsl/common/policy.py",
        ("batch_table",),
    )
    overlap_ns = _extract_defs(
        SD / "cutedsl/dsa/overlap.py",
        ("overlap_for",),
        {
            "batch_table": policy_ns["batch_table"],
            "QUERY_OVERLAP": {
                "tp": "1-20:late_front,21-1024:fork",
                "dcp": "1-1024:front",
                "dcp_split": "1-239:fork,240-1024:wait",
                "tp1": "1-1024:fork",
            },
            "MODES": ("serial", "fork", "wait", "front", "late", "late_front"),
            "WIDE_MODES": ("serial", "fork"),
        },
    )
    overlap_for = overlap_ns["overlap_for"]

    # DCP=8 with split=True
    assert overlap_for(20, None, dcp=True, wide=False, split=False) == "front"
    assert overlap_for(21, None, dcp=True, wide=False, split=True) == "fork"
    assert overlap_for(192, None, dcp=True, wide=False, split=True) == "fork"
    assert overlap_for(239, None, dcp=True, wide=False, split=True) == "fork"
    assert overlap_for(240, None, dcp=True, wide=False, split=True) == "wait"
    assert overlap_for(480, None, dcp=True, wide=False, split=True) == "wait"
    assert overlap_for(768, None, dcp=True, wide=False, split=True) == "wait"

    # DCP=1 (TP8) with split=True
    assert overlap_for(21, None, dcp=False, wide=False, split=True) == "fork"
    assert overlap_for(480, None, dcp=False, wide=False, split=True) == "fork"
    assert overlap_for(768, None, dcp=False, wide=False, split=True) == "fork"

    # Verify compile_core takes explicit `split` argument (cache key isolation)
    # and PreparedDsa.prepare_cache passes `split=self.split[batch, q]`.
    prepared_src = (SD / "cutedsl/dsa/prepared.py").read_text()
    tree = ast.parse(prepared_src)
    compile_core_fn = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "compile_core"
    )
    arg_names = [a.arg for a in compile_core_fn.args.args]
    assert "split" in arg_names
    assert "split=self.split[batch, q]" in prepared_src


# ---------------------------------------------------------------------------
# 13A-2: DCP > 1 WideAttention / WideMoE / DcpBox unlock
# ---------------------------------------------------------------------------


def test_13a2_dcp_wide_unlock_all_quadrants_and_fail_closed_default():
    fake_envs = SimpleNamespace(
        VLLM_KIMI_K3_B300_WIDE_ATTENTION_MAX=768,
        VLLM_KIMI_K3_B300_WIDE_MOE_MAX=1024,
        VLLM_KIMI_K3_B300_DCP_WIDE_UNLOCK=False,
    )
    ns = _extract_defs(
        SD / "runtime/providers.py",
        ("wide_attention_max", "wide_moe_max", "wide_caps"),
        {
            "envs": fake_envs,
            "ATTENTION_MAX": 480,
            "MOE_WIDE_ROWS": 1024,
            "WIDE_ROWS": {
                ("dsa", False): 480,
                ("dsa", True): 480,
                ("mla", False): 0,
                ("mla", True): 0,
            },
            "KDA_WIDE_ROWS": {True: 480, False: 0},
        },
    )
    wide_attention_max = ns["wide_attention_max"]
    wide_moe_max = ns["wide_moe_max"]
    wide_caps = ns["wide_caps"]

    # Default off (DCP_WIDE_UNLOCK=False): DCP=8 strictly clamped to 480.
    assert wide_attention_max(8) == 480
    assert wide_moe_max(8, default_cap=480) == 480
    assert wide_moe_max(8, default_cap=768) == 480
    assert wide_moe_max(8, default_cap=0) == 0
    # DCP=1 still works without DCP_WIDE_UNLOCK.
    assert wide_attention_max(1) == 768
    assert wide_moe_max(1, default_cap=768) == 1024

    # Opt-in ON (DCP_WIDE_UNLOCK=True): all 4 quadrants independent under DCP=8!
    fake_envs.VLLM_KIMI_K3_B300_DCP_WIDE_UNLOCK = True

    # Q1: (0, 0) -> (480, 480)
    fake_envs.VLLM_KIMI_K3_B300_WIDE_ATTENTION_MAX = 0
    fake_envs.VLLM_KIMI_K3_B300_WIDE_MOE_MAX = 0
    assert (wide_attention_max(8), wide_moe_max(8, default_cap=480)) == (480, 480)
    assert wide_moe_max(8, default_cap=0) == 0

    # Q2: (0, 1024) -> (480, 1024) (pure WideMoE unlock past 480 under DCP=8)
    fake_envs.VLLM_KIMI_K3_B300_WIDE_ATTENTION_MAX = 0
    fake_envs.VLLM_KIMI_K3_B300_WIDE_MOE_MAX = 1024
    assert (wide_attention_max(8), wide_moe_max(8, default_cap=480)) == (480, 1024)

    # Q3: (768, 0) -> (768, 480) (pure WideAttention unlock under DCP=8)
    fake_envs.VLLM_KIMI_K3_B300_WIDE_ATTENTION_MAX = 768
    fake_envs.VLLM_KIMI_K3_B300_WIDE_MOE_MAX = 0
    assert (wide_attention_max(8), wide_moe_max(8, default_cap=768)) == (768, 480)
    assert wide_caps(True, recoverssm=True, attn_max=768) == {
        "mla": 0,  # dense MLA stays at 0 -> mla dcp_box stays at cap=64!
        "dsa": 768,
        "kda": 768,
    }
    assert wide_caps(True, recoverssm=False, attn_max=768) == {
        "mla": 0,
        "dsa": 768,
        "kda": 0,
    }

    # Q4: (768, 1024) -> (768, 1024), and clamping bounds [480, 1024] respected.
    fake_envs.VLLM_KIMI_K3_B300_WIDE_ATTENTION_MAX = 768
    fake_envs.VLLM_KIMI_K3_B300_WIDE_MOE_MAX = 1024
    assert (wide_attention_max(8), wide_moe_max(8, default_cap=768)) == (768, 1024)

    fake_envs.VLLM_KIMI_K3_B300_WIDE_ATTENTION_MAX = 2048
    fake_envs.VLLM_KIMI_K3_B300_WIDE_MOE_MAX = 2048
    assert (wide_attention_max(8), wide_moe_max(8, default_cap=1024)) == (1024, 1024)

    fake_envs.VLLM_KIMI_K3_B300_WIDE_ATTENTION_MAX = 256
    fake_envs.VLLM_KIMI_K3_B300_WIDE_MOE_MAX = 256
    assert (wide_attention_max(8), wide_moe_max(8, default_cap=480)) == (480, 480)


def test_13a2_dcp_box_respects_wide_attention_max():
    providers_src = (SD / "runtime/providers.py").read_text()
    assert "max_cap = wide_attention_max(runtime.dcp)" in providers_src
    assert "if cap > max_cap:" in providers_src
    # Ensure DcpBox partials table covers up to 1024 for DSA.
    dcp_src = (SD / "cutedsl/mla/dcp.py").read_text()
    assert '"dsa": "1-159:bf16,160-1024:proj"' in dcp_src
