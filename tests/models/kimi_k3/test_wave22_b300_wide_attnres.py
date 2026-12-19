# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit & invariant tests for Wave 22 B300 #1 (WideAttnRes + WideOprojFusion)."""

from __future__ import annotations

import ast
import importlib
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import vllm.envs as envs
from vllm.envs_compile_factors import COMPILE_FACTORS

REPO_ROOT = Path(__file__).resolve().parents[3]
KIMI_NVIDIA = REPO_ROOT / "vllm/models/kimi_k3/nvidia"
WIDE_AR_PATH = KIMI_NVIDIA / "specialized_decode/cutedsl/attn_res/wide.py"
PREPARED_AR_PATH = KIMI_NVIDIA / "specialized_decode/cutedsl/attn_res/prepared.py"
DECODE_PATH = KIMI_NVIDIA / "specialized_decode/runtime/decode.py"
PROVIDERS_PATH = KIMI_NVIDIA / "specialized_decode/runtime/providers.py"
VERIFY_SCRIPT_PATH = REPO_ROOT / "scripts/verify_b300_wave22_wide_attnres.py"


def _install_fake_cutlass_full(monkeypatch: pytest.MonkeyPatch) -> None:
    """Install lightweight cutlass/cuda/primitives stubs for CPU-only tests."""
    fake_cutlass = types.ModuleType("cutlass")
    fake_cute = types.ModuleType("cutlass.cute")
    fake_cute.jit = lambda fn: fn
    fake_cute.kernel = lambda fn: fn
    fake_cute.runtime = types.SimpleNamespace(make_fake_stream=lambda: None)
    fake_cutlass.cute = fake_cute
    for attr in (
        "Float16",
        "Float32",
        "Float8E4M3FN",
        "Int32",
        "Int64",
        "Uint8",
        "Uint16",
        "Uint32",
        "Uint64",
        "BFloat16",
    ):
        setattr(fake_cutlass, attr, lambda x=0: x)

    class _Constexpr:
        def __class_getitem__(cls, item):
            return item

    fake_cutlass.Constexpr = _Constexpr

    fake_cuda = types.ModuleType("cuda")
    fake_bindings = types.ModuleType("cuda.bindings")
    fake_driver = types.ModuleType("cuda.bindings.driver")
    fake_driver.CUstream = object
    fake_cuda.bindings = fake_bindings
    fake_bindings.driver = fake_driver

    fake_primitives = types.ModuleType(
        "vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.primitives"
    )
    for name in (
        "add_rn",
        "alloc",
        "at",
        "attn_res_rstd",
        "bf16x2",
        "bits_float",
        "float_bits",
        "fma",
        "launch",
        "load_volatile",
        "load_words",
        "multicast_words",
        "named_barrier",
        "no_neg_zero",
        "pack_pair",
        "rcp_approx",
        "rms_norm_rstd",
        "scatter_reduce",
        "smem_words",
        "store_relaxed",
        "store_shared_words",
        "store_words",
        "unpack_bf16",
        "warp_sum",
        "zeros",
    ):
        setattr(fake_primitives, name, lambda *a, **k: None)
    fake_primitives.asm = lambda *a, **k: (lambda fn: fn)

    fake_mailbox = types.ModuleType(
        "vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.mailbox"
    )
    fake_mailbox.poll = lambda *a, **k: None
    fake_mailbox.rearm = lambda *a, **k: None

    fake_host = types.ModuleType(
        "vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.host"
    )
    for name in (
        "architecture",
        "check_residency",
        "dynamic_fake",
        "dynamic_view",
        "fake",
        "stream",
        "to_cute",
    ):
        setattr(fake_host, name, lambda *a, **k: None)
    fake_host.architecture = lambda dev: "sm_103a"
    fake_host.to_cute = lambda t, *a, **k: ("cute", t)
    fake_host.dynamic_view = lambda t, *a, **k: ("dyn", t)

    fake_kernel = types.ModuleType(
        "vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.attn_res.kernel"
    )
    fake_kernel.ClusterAttnRes = object

    monkeypatch.setitem(sys.modules, "cutlass", fake_cutlass)
    monkeypatch.setitem(sys.modules, "cutlass.cute", fake_cute)
    monkeypatch.setitem(sys.modules, "cutlass.cute.runtime", fake_cute.runtime)
    monkeypatch.setitem(sys.modules, "cuda", fake_cuda)
    monkeypatch.setitem(sys.modules, "cuda.bindings", fake_bindings)
    monkeypatch.setitem(sys.modules, "cuda.bindings.driver", fake_driver)
    monkeypatch.setitem(
        sys.modules,
        "vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.primitives",
        fake_primitives,
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.mailbox",
        fake_mailbox,
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.host",
        fake_host,
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.attn_res.kernel",
        fake_kernel,
    )
    for mod_name in (
        "vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.attn_res.wide",
        "vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.attn_res.prepared",
    ):
        sys.modules.pop(mod_name, None)


def _load_decode_helpers():
    """AST-extract Wave 22 helpers and `SpecializedDecode.run_wide` from decode.py."""
    src = DECODE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(DECODE_PATH))
    wanted_fns = {
        "_wide_attn_res_enabled",
        "_wide_oproj_fusion_enabled",
        "_can_use_wide_oproj_fusion",
    }
    nodes: list[ast.stmt] = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id.startswith("_WIDE_"):
                    nodes.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in wanted_fns:
            nodes.append(node)
        elif isinstance(node, ast.ClassDef) and node.name == "SpecializedDecode":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "run_wide":
                    nodes.append(item)
    mod = ast.Module(body=nodes, type_ignores=[])
    ast.fix_missing_locations(mod)
    return mod


def test_wave22_env_flags_default_off_and_compile_factors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in (
        "VLLM_KIMI_K3_B300_WIDE_ATTN_RES",
        "VLLM_KIMI_K3_B300_WIDE_OPROJ_FUSION",
    ):
        monkeypatch.delenv(name, raising=False)
        assert name in envs.environment_variables
        assert name in COMPILE_FACTORS

    assert envs.VLLM_KIMI_K3_B300_WIDE_ATTN_RES is False
    assert envs.VLLM_KIMI_K3_B300_WIDE_OPROJ_FUSION is False

    monkeypatch.setenv("VLLM_KIMI_K3_B300_WIDE_ATTN_RES", "1")
    monkeypatch.setenv("VLLM_KIMI_K3_B300_WIDE_OPROJ_FUSION", "true")
    assert envs.VLLM_KIMI_K3_B300_WIDE_ATTN_RES is True
    assert envs.VLLM_KIMI_K3_B300_WIDE_OPROJ_FUSION is True


def test_wave22_sm120_and_eligibility_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load_decode_helpers()

    class _FakeUnquantized:
        pass

    symm_topo = SimpleNamespace(UNSUPPORTED="unsupported", SUPPORTED="supported")
    state = {
        "is_cuda": True,
        "cap_family": 120,
        "ubatch": False,
        "topo": symm_topo.SUPPORTED,
    }
    ns: dict[str, object] = {
        "envs": envs,
        "torch": torch,
        "UnquantizedLinearMethod": _FakeUnquantized,
        "SymmetricMemoryTopology": symm_topo,
        "current_platform": SimpleNamespace(
            is_cuda=lambda: state["is_cuda"],
            is_device_capability_family=lambda fam: state["cap_family"] == fam,
        ),
        "get_current_vllm_config": lambda: SimpleNamespace(
            parallel_config=SimpleNamespace(use_ubatching=state["ubatch"])
        ),
        "get_tp_group": lambda: SimpleNamespace(cpu_group="cpu_g"),
        "get_symmetric_memory_topology": lambda _g: state["topo"],
    }
    exec(compile(mod, str(DECODE_PATH), "exec"), ns)
    wide_ar_enabled = ns["_wide_attn_res_enabled"]
    wide_oproj_enabled = ns["_wide_oproj_fusion_enabled"]
    can_use_oproj = ns["_can_use_wide_oproj_fusion"]

    monkeypatch.setenv("VLLM_KIMI_K3_B300_WIDE_ATTN_RES", "1")
    monkeypatch.setenv("VLLM_KIMI_K3_B300_WIDE_OPROJ_FUSION", "1")

    # SM120 (c33) MUST remain 100% unaffected even when env flags are set.
    assert wide_ar_enabled() is False
    assert wide_oproj_enabled(8) is False
    assert wide_oproj_enabled(16) is False

    # SM100/SM103 enables cleanly.
    state["cap_family"] = 100
    assert wide_ar_enabled() is True
    assert wide_oproj_enabled(8) is True
    assert wide_oproj_enabled(16) is True
    assert wide_oproj_enabled(4) is False
    assert wide_oproj_enabled(1) is False

    # Ubatching or unsupported NVLink symmetric memory fails closed.
    state["ubatch"] = True
    assert wide_oproj_enabled(8) is False
    state["ubatch"] = False
    state["topo"] = symm_topo.UNSUPPORTED
    assert wide_oproj_enabled(8) is False
    state["topo"] = symm_topo.SUPPORTED

    # Default OFF disables both on SM100 too.
    monkeypatch.setenv("VLLM_KIMI_K3_B300_WIDE_ATTN_RES", "0")
    monkeypatch.setenv("VLLM_KIMI_K3_B300_WIDE_OPROJ_FUSION", "0")
    assert wide_ar_enabled() is False
    assert wide_oproj_enabled(8) is False

    # Per-layer o_proj eligibility checks.
    def _decoder(tp=8, *, quant=None, bias=None, reduce_results=True, gemm_rs=None,
                 dtype=torch.bfloat16, use_ar=True, cols=None):
        w = torch.empty(
            (7168, cols if cols is not None else 12288 // tp), dtype=dtype
        )
        o_proj = SimpleNamespace(
            quant_method=quant if quant is not None else _FakeUnquantized(),
            bias=bias,
            reduce_results=reduce_results,
            weight=w,
        )
        return SimpleNamespace(
            use_attn_res=use_ar,
            self_attn=SimpleNamespace(o_proj=o_proj, gemm_rs_ar=gemm_rs),
        )

    assert can_use_oproj(_decoder(8), 8) is True
    assert can_use_oproj(_decoder(16), 16) is True
    assert can_use_oproj(_decoder(8, use_ar=False), 8) is False
    assert can_use_oproj(_decoder(8, gemm_rs=object()), 8) is False
    assert can_use_oproj(_decoder(8, quant=object()), 8) is False
    assert can_use_oproj(_decoder(8, bias=torch.zeros(7168)), 8) is False
    assert can_use_oproj(_decoder(8, reduce_results=False), 8) is False
    assert can_use_oproj(_decoder(8, dtype=torch.float16), 8) is False
    assert can_use_oproj(_decoder(8, cols=1024), 8) is False


def test_wave22_wide_attn_res_geometry_smem_and_no_nvls_bf16_reduce(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_cutlass_full(monkeypatch)
    wide_mod = importlib.import_module(
        "vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.attn_res.wide"
    )

    assert wide_mod.WIDE_ATTN_RES_HIDDEN == 7168
    assert wide_mod.WIDE_ATTN_RES_THREADS == 448
    assert wide_mod.WIDE_ATTN_RES_WARPS == 14
    assert wide_mod.WIDE_ATTN_RES_MIN_M == 65
    assert wide_mod.WIDE_ATTN_RES_MAX_M == 768
    assert wide_mod.WIDE_ATTN_RES_K_PRE * 148 >= 768

    assert wide_mod.wide_attn_res_eligible_batch(64) is False
    for m in (65, 256, 384, 480, 576, 768):
        assert wide_mod.wide_attn_res_eligible_batch(m) is True
    assert wide_mod.wide_attn_res_eligible_batch(769) is False

    # Verify SMEM stays strictly <= 184 KiB (well below B300 227 KiB limit)
    # across all nb, slots, final, and TP8/TP16 TwoShot configs.
    for nb in range(9):
        k_ord = wide_mod.WideAttnRes(nb, max_ctas=148, slots=0)
        assert k_ord.smem_bytes() <= 184 * 1024
        if nb == 0:
            assert k_ord.k_pre == 0
            assert k_ord.smem_bytes() < 2048
        else:
            assert k_ord.k_pre == 6
        k_ring = wide_mod.WideAttnRes(nb, max_ctas=148, slots=1, final=(nb == 8))
        assert k_ring.smem_bytes() <= 184 * 1024
        for tp in (8, 16):
            k_ts = wide_mod.WideAttnRes(nb, max_ctas=148, twoshot=True, tp=tp)
            assert k_ts.smem_bytes() <= 184 * 1024
            assert k_ts.n_subs * k_ts.w_vecs == 448
            assert k_ts.n_subs * 2 == tp

    # Invalid configurations fail fast.
    with pytest.raises(ValueError):
        wide_mod.WideAttnRes(9)
    with pytest.raises(ValueError):
        wide_mod.WideAttnRes(4, slots=1, twoshot=True)
    with pytest.raises(ValueError):
        wide_mod.WideAttnRes(4, twoshot=True, tp=4)

    # Static kernel invariants:
    # 1. Strictly ZERO NVLS multimem.ld_reduce (anti-sm103-nvls-bf16-rounding-drift).
    # 2. Strictly non-cluster persistent grid (no 7-CTA cluster DSMEM).
    # 3. Pre-PDL saved-block batch precedes griddepcontrol_wait for slots==0.
    # 4. Early launch_dependents guarded by write < 0 (mr-324 residual bank safety).
    # 5. Lamport -0.0 sanitization in twoshot_push & policy="latent" in twoshot_reduce.
    src = WIDE_AR_PATH.read_text(encoding="utf-8")
    assert "multimem.ld_reduce" not in src
    assert "cluster_arrive" not in src
    assert "cluster_wait" not in src
    assert "push_float" not in src
    assert "no_neg_zero" in src
    assert 'policy="latent"' in src
    assert "add_rn(" in src
    assert "if cutlass.const_expr(self.write < 0):" in src
    pre_idx = src.index("self.run_pre_batch(")
    wait_idx = src.index("if cutlass.const_expr(self.slots == 0):")
    assert pre_idx < wait_idx


def test_wave22_prepared_attn_res_and_prepared_wide_wiring(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_cutlass_full(monkeypatch)
    wide_mod = importlib.import_module(
        "vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.attn_res.wide"
    )
    prep_mod = importlib.import_module(
        "vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.attn_res.prepared"
    )

    # PreparedAttnRes.bind_wide_ring switches between ClusterAttnRes & WideAttnRes.
    wide_compiled: list[tuple] = []
    cluster_compiled: list[tuple] = []
    monkeypatch.setattr(
        wide_mod,
        "compile_wide_consumer",
        lambda *args: (wide_compiled.append(args) or ("wide_code", args)),
    )

    def _make_prep():
        p = object.__new__(prep_mod.PreparedAttnRes)
        p.device = torch.device("cpu")
        p.views = ()
        p.key = (4, True, -1, False)
        p.eps = ()
        p.code = ("ordinary",)
        p.ring = None
        p.aux = None
        p.wide_ring = None
        p.wide_aux = None
        p.wide_uses_persistent = False
        p.stats = None
        p._compile = lambda slots, cap, aux=False, stats=0: (
            cluster_compiled.append((slots, cap, aux, stats))
            or ("cluster_code", slots, cap, aux)
        )
        return p

    mb = torch.empty((1, 576, 7168), dtype=torch.bfloat16)
    # Default use_wide_attn_res=False keeps ClusterAttnRes.
    p_stock = _make_prep()
    p_stock.bind_wide_ring(mb)
    assert p_stock.wide_ring[0][0] == "cluster_code"
    assert len(wide_compiled) == 0

    # use_wide_attn_res=True uses WideAttnRes (order-independent with bind_aux).
    p_w1 = _make_prep()
    p_w1.bind_wide_ring(mb, use_wide_attn_res=True)
    assert p_w1.wide_ring[0][0] == "wide_code"
    assert p_w1.wide_aux is None
    p_w1.bind_aux()
    assert p_w1.wide_aux[0] == "wide_code"
    assert p_w1.wide_aux[1][-1] is True  # aux=True

    p_w2 = _make_prep()
    p_w2.bind_aux()
    p_w2.bind_wide_ring(mb, use_wide_attn_res=True)
    assert p_w2.wide_aux[0] == "wide_code"
    assert p_w2.wide_aux[1][-1] is True

    # PreparedWideAttnRes.for_post_attn & bind_twoshot wiring.
    w = torch.ones((7168,), dtype=torch.bfloat16)
    decoder_norm = SimpleNamespace(
        mlp_res_norm=SimpleNamespace(weight=w, variance_epsilon=1e-6),
        mlp_res_proj=SimpleNamespace(weight=w.unsqueeze(0)),
        post_attention_layernorm=SimpleNamespace(weight=w, variance_epsilon=1e-6),
        prev_valid_blocks=3,
        is_block_write_layer=False,
    )
    decoder_write = SimpleNamespace(
        mlp_res_norm=SimpleNamespace(weight=w, variance_epsilon=1e-6),
        mlp_res_proj=SimpleNamespace(weight=w.unsqueeze(0)),
        post_attention_layernorm=SimpleNamespace(weight=w, variance_epsilon=1e-6),
        prev_valid_blocks=3,
        is_block_write_layer=True,
    )

    p_post_norm = wide_mod.PreparedWideAttnRes.for_post_attn(decoder_norm)
    assert p_post_norm.key == (3, True, -1, False)
    p_post_write = wide_mod.PreparedWideAttnRes.for_post_attn(
        decoder_write, compile_ordinary=False
    )
    assert p_post_write.key == (4, False, -1, False)
    assert p_post_write.code is None

    fake_twoshot = SimpleNamespace(
        tp=8,
        rank=2,
        views=lambda parity: (
            torch.empty((8, 576, 896), dtype=torch.bfloat16),
            torch.zeros((8,), dtype=torch.int64),
            torch.empty((1, 576, 7168), dtype=torch.bfloat16),
            0x10000 + parity * 0x1000,
        ),
    )
    p_post_write.bind_twoshot(fake_twoshot, parity=1)
    assert p_post_write.twoshot is not None
    assert p_post_write.twoshot[2] == (576, 8)
    ts_calls: list[tuple] = []
    p_post_write.twoshot = (
        lambda *args: ts_calls.append(args),
        p_post_write.twoshot[1],
        p_post_write.twoshot[2],
    )
    x = torch.zeros((480, 7168), dtype=torch.bfloat16)
    blks = torch.zeros((480, 8, 7168), dtype=torch.bfloat16)
    out = torch.empty_like(x)
    p_post_write.run_twoshot(x, x, blks, out)
    assert len(ts_calls) == 1
    # (source, prefix, blocks, norm, query, out_norm, out, eps, out_eps,
    #  recv, peers, gather, mc, rank, stream)
    assert len(ts_calls[0]) == 15


def test_wave22_run_wide_routing_part_a_part_b_and_shape_bounds() -> None:
    mod = _load_decode_helpers()
    stock_final_calls: list[int] = []
    ns: dict[str, object] = {
        "torch": torch,
        "caches_of": lambda _m: (),
        "attn_res": lambda pref, delta, *a, **k: (
            stock_final_calls.append(pref.shape[0]) or pref + delta
        ),
    }
    exec(compile(mod, str(DECODE_PATH), "exec"), ns)
    run_wide = ns["run_wide"]

    def _run_scenario(batch_size: int, *, enable_part_a: bool, enable_part_b: bool):
        events: list[str] = []
        o_proj_w = torch.eye(7168, 1536, dtype=torch.bfloat16)

        def _make_layer(idx: int):
            layer = SimpleNamespace(
                layer_idx=idx,
                self_attn=SimpleNamespace(o_proj=SimpleNamespace(weight=o_proj_w)),
            )

            def _pre(h, res, pref, _i=idx):
                events.append(f"stock_pre:{_i}")
                return (pref if h is None else h), pref, res

            def _attn(pos, h, _i=idx):
                events.append(f"stock_attn:{_i}")
                return h + 1.0

            def _post(h, res, pref, _i=idx):
                events.append(f"stock_post:{_i}")
                return h, pref, res

            def _mlp(h, _i=idx):
                events.append(f"dense:{_i}")
                return h + 2.0

            layer._pre_attn_norm = _pre
            layer._run_self_attn = _attn
            layer._post_attn_norm = _post
            layer.mlp = _mlp
            return layer

        layers = (_make_layer(0), _make_layer(1))
        backbone = SimpleNamespace(
            start_layer=0,
            num_attn_res_blocks=2,
            aux_hidden_state_layers=(0,),
            _capture_aux_hidden_stream=lambda idx, p, h, r: p + h,
            output_attn_res_norm=SimpleNamespace(weight=None, variance_epsilon=1e-6),
            output_attn_res_proj=SimpleNamespace(weight=torch.zeros((1, 7168))),
        )

        def _make_wide_ar(tag: str):
            def _run(delta, pref, blk, out, aux=None):
                events.append(f"{tag}:M={delta.shape[0]}")
                pref.add_(0.5)
                out.copy_(delta)
                return out

            def _run_ts(partial, pref, blk, out, aux=None):
                events.append(f"{tag}_twoshot:M={partial.shape[0]}")
                pref.add_(0.5)
                out.copy_(partial)
                return out

            return SimpleNamespace(run=_run, run_twoshot=_run_ts)

        def _make_attn(idx: int):
            return SimpleNamespace(
                wide=(65, 256, 480, 576, 768, 769),
                run_wide=lambda h, c, m, s, q, _i=idx: (
                    events.append(f"attn_wide:{_i}") or (h + 1.0)
                ),
                run_wide_local=lambda h, c, m, s, q, _i=idx: (
                    events.append(f"attn_local:{_i}") or h[:, :1536].contiguous()
                ),
            )

        def _moe_run(h, *, consume=None):
            events.append(f"moe_run:consume={consume is not None}")
            return consume() if consume is not None else (h + 3.0)

        def _tail_ring(pref, blk, out, aux=None):
            events.append(f"tail_ring:M={pref.shape[0]}")
            pref.add_(0.5)
            out.copy_(pref)
            return out

        final_consumer = SimpleNamespace(run_wide_ring=_tail_ring)
        sd = SimpleNamespace(
            backbone=backbone,
            layers=layers,
            attention={0: _make_attn(0), 1: _make_attn(1)},
            aux_layers=(0,),
            final=final_consumer,
            wide_moe={1: SimpleNamespace(serves=lambda b: True, run=_moe_run)},
            wide_fused_before={1: final_consumer} if enable_part_a else {},
            wide_pre_attn={1: _make_wide_ar("wide_pre:1")} if enable_part_a else {},
            wide_post_attn=(
                {0: _make_wide_ar("wide_post:0"), 1: _make_wide_ar("wide_post:1")}
                if enable_part_a
                else {}
            ),
            wide_post_oproj=(
                {0: _make_wide_ar("wide_oproj:0"), 1: _make_wide_ar("wide_oproj:1")}
                if enable_part_b
                else {}
            ),
            wide_final=_make_wide_ar("wide_final") if enable_part_a else None,
            wide_hidden=torch.empty((768, 7168), dtype=torch.bfloat16),
            wide_post_hidden=torch.empty((768, 7168), dtype=torch.bfloat16),
            wide_oproj_partial=torch.empty((768, 7168), dtype=torch.bfloat16),
            normalize=lambda out: out,
        )
        x = torch.ones((batch_size, 7168), dtype=torch.bfloat16)
        step = SimpleNamespace(
            q=2,
            metadata=(None, None),
            slot_mapping=None,
            positions=torch.arange(batch_size),
        )
        out = run_wide(sd, step, input_ids=None, inputs_embeds=x)
        return out, x, events

    # Part A + Part B at M=480 (in 65..768):
    # hits run_wide_local + twoshot + wide_pre + tail_ring!
    (hidden_ab, aux_ab), x_ab, ev_ab = _run_scenario(
        480, enable_part_a=True, enable_part_b=True
    )
    assert torch.all(x_ab == 1.0)  # external inputs_embeds untouched
    assert torch.all(aux_ab[0] == 1.0)  # aux[0] untouched
    assert hidden_ab.shape == (480, 7168)
    assert ev_ab == [
        "stock_pre:0",
        "attn_local:0",
        "wide_oproj:0_twoshot:M=480",
        "dense:0",
        "wide_pre:1:M=480",
        "attn_local:1",
        "wide_oproj:1_twoshot:M=480",
        "moe_run:consume=True",
        "tail_ring:M=480",
    ]

    # Part A only at M=576: hits attn_wide + wide_post + wide_pre + tail_ring!
    _, x_a, ev_a = _run_scenario(576, enable_part_a=True, enable_part_b=False)
    assert torch.all(x_a == 1.0)
    assert ev_a == [
        "stock_pre:0",
        "attn_wide:0",
        "wide_post:0:M=576",
        "dense:0",
        "wide_pre:1:M=576",
        "attn_wide:1",
        "wide_post:1:M=576",
        "moe_run:consume=True",
        "tail_ring:M=576",
    ]

    # Part B only at M=768 (no Part A): hits attn_local + twoshot, stock pre/final!
    stock_final_calls.clear()
    _, x_b, ev_b = _run_scenario(768, enable_part_a=False, enable_part_b=True)
    assert torch.all(x_b == 1.0)
    assert ev_b == [
        "stock_pre:0",
        "attn_local:0",
        "wide_oproj:0_twoshot:M=768",
        "dense:0",
        "stock_pre:1",
        "attn_local:1",
        "wide_oproj:1_twoshot:M=768",
        "moe_run:consume=False",
    ]
    assert stock_final_calls == [768]

    # Out-of-window shapes M=64 and M=769 fall back to stock pre/post/attn!
    for out_m in (64, 769):
        _, _, ev_oob = _run_scenario(out_m, enable_part_a=True, enable_part_b=True)
        assert "wide_pre:1" not in " ".join(ev_oob)
        assert "wide_post:0" not in " ".join(ev_oob)
        assert "wide_oproj:0" not in " ".join(ev_oob)
        assert "attn_local:0" not in " ".join(ev_oob)


def test_wave22_providers_run_wide_local_and_verify_script_math() -> None:
    prov_src = PROVIDERS_PATH.read_text(encoding="utf-8")
    assert "def run_wide_local(self, x, caches, metadata, slot_mapping, q):" in prov_src

    # Syntax-check and unit-test pure CPU math helpers in the L0 verify script.
    script_src = VERIFY_SCRIPT_PATH.read_text(encoding="utf-8")
    tree = ast.parse(script_src, filename=str(VERIFY_SCRIPT_PATH))
    math_nodes = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name in ("bf16_ulp_diff", "cosine_sim", "ref_attn_res_fp32")
    ]
    mod = ast.Module(body=math_nodes, type_ignores=[])
    ast.fix_missing_locations(mod)
    ns: dict[str, object] = {"torch": torch, "EPS": 1e-6}
    exec(compile(mod, str(VERIFY_SCRIPT_PATH), "exec"), ns)
    bf16_ulp_diff = ns["bf16_ulp_diff"]
    ref_attn_res_fp32 = ns["ref_attn_res_fp32"]

    z_pos = torch.tensor([0.0], dtype=torch.bfloat16)
    z_neg = torch.tensor([-0.0], dtype=torch.bfloat16)
    assert bf16_ulp_diff(z_pos, z_neg) == 0
    one = torch.tensor([1.0], dtype=torch.bfloat16)
    one_plus = torch.nextafter(one, torch.tensor([2.0], dtype=torch.bfloat16))
    assert bf16_ulp_diff(one, one_plus) == 1

    # Smoke-check ref_attn_res_fp32 for nb=0,1,4,8 and final/write/reset modes.
    pref = torch.randn(4, 32, dtype=torch.bfloat16)
    delta = torch.randn(4, 32, dtype=torch.bfloat16)
    blks = torch.randn(4, 8, 32, dtype=torch.bfloat16)
    w = torch.ones(32, dtype=torch.bfloat16)
    for nb in (0, 1, 4, 8):
        out, new_p, new_b = ref_attn_res_fp32(
            pref, delta, blks, w, w, w, nb=nb, write=(nb if nb < 8 else -1)
        )
        assert out.shape == (4, 32) and torch.isfinite(out).all()
        assert torch.equal(new_p, (pref.float() + delta.float()).to(torch.bfloat16))
        if nb < 8:
            assert torch.equal(new_b[:, nb], new_p)
    out_reset, new_p_reset, _ = ref_attn_res_fp32(
        pref, delta, blks, w, w, w, nb=4, has_delta=False, final=True
    )
    assert out_reset.shape == (4, 32) and torch.isfinite(out_reset).all()
    assert torch.equal(new_p_reset, delta)


def test_wave22_compile_wide_consumer_arg_contracts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_cutlass_full(monkeypatch)
    wide_mod = importlib.import_module(
        "vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.attn_res.wide"
    )
    wide_mod.compile_wide_consumer.cache_clear()

    recorded: list[tuple] = []
    monkeypatch.setattr(
        wide_mod.cute,
        "compile",
        lambda kernel, *args, **kwargs: (
            recorded.append((kernel, args, kwargs)) or ("compiled", kernel.twoshot)
        ),
        raising=False,
    )

    # Ordinary (slots=0, aux=False): 9 kernel args + 1 stream = 10
    wide_mod.compile_wide_consumer(4, True, -1, False, 0, 0, 148, "sm_103a", False)
    k0, args0, kw0 = recorded[-1]
    assert k0.slots == 0 and k0.twoshot is False and k0.max_ctas == 148
    assert len(args0) == 10 and kw0["options"] == "--gpu-arch=sm_103a"

    # Lamport mailbox (slots=1, aux=True): 9 + 1 aux + 1 stream = 11
    wide_mod.compile_wide_consumer(8, True, 3, False, 1, 576, 148, "sm_103a", True)
    k1, args1, _ = recorded[-1]
    assert k1.slots == 1 and k1.write == 3 and k1.twoshot is False
    assert len(args1) == 11

    # TwoShot FP32-exact AR (twoshot=True, tp=8, aux=False): 9 + 5 ts + 1 stream = 15
    wide_mod.compile_wide_consumer(
        8, False, -1, False, 0, 768, 148, "sm_103a", False, True, 8
    )
    k2, args2, _ = recorded[-1]
    assert k2.twoshot is True and k2.tp == 8 and k2.has_delta is False
    assert len(args2) == 15


def test_wave22_decode_init_wires_wide_attn_res_and_wide_oproj_opt_in() -> None:
    src = DECODE_PATH.read_text(encoding="utf-8")
    # Default-off env checks and SM100 family gating are present in decode.py.
    assert "VLLM_KIMI_K3_B300_WIDE_ATTN_RES" in src
    assert "VLLM_KIMI_K3_B300_WIDE_OPROJ_FUSION" in src
    assert "use_wide_attn_res=use_wide_attn_res" in src
    assert "PreparedWideAttnRes.for_post_attn(" in src
    assert "PreparedWideAttnRes.for_target(" in src
    assert "post_ar.bind_twoshot(self.wide_twoshot, layer.layer_idx % 2)" in src
    assert "attention.run_wide_local(" in src
    assert "post_oproj.run_twoshot(" in src
    assert "wide_post_attn.get(layer.layer_idx)" in src
    assert "wide_pre_attn.get(layer.layer_idx)" in src
    assert "wide_final.run(" in src
    # Never uses NVLS multimem.ld_reduce anywhere in decode or providers.
    assert "multimem.ld_reduce" not in src
    assert "multimem.ld_reduce" not in PROVIDERS_PATH.read_text(encoding="utf-8")

