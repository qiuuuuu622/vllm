# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit & invariant tests for B300 Kimi-K3.1 wide residual AR fusion and
DSA DCP=8 chain fusion (`VLLM_KIMI_K3_B300_WIDE_RESIDUAL_AR_FUSION` and
`VLLM_KIMI_K3_B300_DSA_DCP_CHAIN_FUSION`)."""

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
SD = KIMI_NVIDIA / "specialized_decode"
DECODE_PATH = SD / "runtime/decode.py"
DCP_PATH = SD / "cutedsl/mla/dcp.py"
OVERLAP_PATH = SD / "cutedsl/dsa/overlap.py"
TOPK_EXCHANGE_PATH = SD / "cutedsl/dsa/topk_exchange.py"
PREPARED_DSA_PATH = SD / "cutedsl/dsa/prepared.py"


class _FakeConstexpr:
    def __class_getitem__(cls, item):
        return item


def _install_fake_cutlass(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_cutlass = types.ModuleType("cutlass")
    fake_cutlass.__path__ = []
    fake_cute = types.ModuleType("cutlass.cute")
    fake_cute.__path__ = []
    fake_cute.jit = lambda fn: fn
    fake_cute.kernel = lambda fn: fn
    fake_cute.struct = lambda cls: cls
    for attr in ("Tensor", "ComposedLayout", "CopyAtom", "TiledMma", "Pointer"):
        setattr(fake_cute, attr, object)
    fake_cute_runtime = types.ModuleType("cutlass.cute.runtime")
    fake_cute_runtime.make_fake_stream = lambda **kw: None
    fake_cute_nvgpu = types.ModuleType("cutlass.cute.nvgpu")
    fake_cute_nvgpu.cpasync = object()
    fake_cute_nvgpu.tcgen05 = object()
    fake_cute.runtime = fake_cute_runtime
    fake_cute.nvgpu = fake_cute_nvgpu
    fake_cute.compile = lambda kernel, *args, **kw: ("compiled", kernel)
    fake_cutlass.cute = fake_cute
    fake_cutlass.pipeline = types.ModuleType("cutlass.pipeline")
    fake_cutlass.utils = types.ModuleType("cutlass.utils")
    fake_cutlass.utils.__path__ = []
    fake_bh = types.ModuleType("cutlass.utils.blackwell_helpers")
    for attr in (
        "Float16",
        "Float32",
        "Float8E4M3FN",
        "Int16",
        "Int32",
        "Int64",
        "Uint8",
        "Uint16",
        "Uint32",
        "Uint64",
        "BFloat16",
    ):
        setattr(fake_cutlass, attr, lambda x=0: x)
    fake_cutlass.Constexpr = _FakeConstexpr

    fake_cute_utils = types.ModuleType("vllm.cute_utils")
    fake_cute_utils.recast_val = lambda x, *a, **k: x

    fake_cuda = types.ModuleType("cuda")
    fake_cuda.__path__ = []
    fake_bindings = types.ModuleType("cuda.bindings")
    fake_bindings.__path__ = []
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
        "bf16x2",
        "bits_float",
        "copy_scale",
        "div_rn",
        "fence_tmem",
        "float_bits",
        "fma",
        "fma2",
        "launch",
        "load_bf16x8",
        "load_volatile",
        "load_words",
        "mma_into",
        "mul2",
        "multicast_words",
        "named_barrier",
        "no_neg_zero",
        "pack_pair",
        "published",
        "query_norm_rsqrt",
        "shared_address",
        "sigmoid",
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

    fake_host = types.ModuleType(
        "vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.host"
    )
    fake_host.CANONICAL_CACHE_BLOCKS = 1 << 24
    fake_host.CANONICAL_SCRATCH_ELEMS = 1 << 30
    fake_host.canonical_cache_shape = lambda shape, *a, **k: tuple(shape)
    for name in (
        "architecture",
        "cache_layout",
        "dynamic_fake",
        "dynamic_view",
        "fake",
        "layout",
        "prepare_shared_carveout",
        "stream",
        "to_cute",
    ):
        setattr(fake_host, name, lambda *a, **k: ("fake", a))

    fake_index = types.ModuleType(
        "vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa.index"
    )
    fake_index.FP4_ENTRY = 68
    fake_index.fp4_query_views = lambda *a, **k: (None, None)
    fake_index.is_fp4_cache = lambda *a, **k: False

    fake_symm = types.ModuleType(
        "vllm.models.kimi_k3.nvidia.specialized_decode.symm"
    )
    fake_symm.multicast_rendezvous = lambda *a, **k: (None, 1)
    fake_symm.peer_rendezvous = lambda *a, **k: None

    fake_mla_query = types.ModuleType(
        "vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.mla.query"
    )
    fake_mla_query.Q_SENT = 0xFFFFFFFF
    fake_mla_query.tiled_from = lambda heads: 5 if heads <= 16 else 9

    for name, mod in (
        ("cutlass", fake_cutlass),
        ("cutlass.cute", fake_cute),
        ("cutlass.cute.runtime", fake_cute_runtime),
        ("cutlass.cute.nvgpu", fake_cute_nvgpu),
        ("cutlass.pipeline", fake_cutlass.pipeline),
        ("cutlass.utils", fake_cutlass.utils),
        ("cutlass.utils.blackwell_helpers", fake_bh),
        ("vllm.cute_utils", fake_cute_utils),
        ("cuda", fake_cuda),
        ("cuda.bindings", fake_bindings),
        ("cuda.bindings.driver", fake_driver),
        (fake_primitives.__name__, fake_primitives),
        (fake_host.__name__, fake_host),
        (fake_index.__name__, fake_index),
        (fake_symm.__name__, fake_symm),
        (fake_mla_query.__name__, fake_mla_query),
    ):
        monkeypatch.setitem(sys.modules, name, mod)


def _load_decode_helpers():
    tree = ast.parse(DECODE_PATH.read_text(encoding="utf-8"))
    wanted = {
        "_wide_residual_ar_fusion_enabled",
        "_can_use_wide_dense_mlp_fusion",
    }
    nodes: list[ast.stmt] = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id.startswith("_WIDE_"):
                    nodes.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in wanted:
            nodes.append(node)
        elif isinstance(node, ast.ClassDef) and node.name == "SpecializedDecode":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "run_wide":
                    nodes.append(item)
    mod = ast.Module(body=nodes, type_ignores=[])
    ast.fix_missing_locations(mod)
    return mod


def test_b300_new_envs_default_off_and_compile_factors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in (
        "VLLM_KIMI_K3_B300_WIDE_RESIDUAL_AR_FUSION",
        "VLLM_KIMI_K3_B300_DSA_DCP_CHAIN_FUSION",
    ):
        monkeypatch.delenv(name, raising=False)
        assert name in envs.environment_variables
        assert name in COMPILE_FACTORS
        assert getattr(envs, name) is False
        monkeypatch.setenv(name, "1")
        assert getattr(envs, name) is True


def test_wide_residual_ar_gates_and_run_wide_fusion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _Unquant:
        pass

    symm_topo = SimpleNamespace(UNSUPPORTED="no", SUPPORTED="ok")
    state = {"cap": 120, "ubatch": False, "topo": symm_topo.SUPPORTED}
    ns: dict[str, object] = {
        "envs": envs,
        "torch": torch,
        "UnquantizedLinearMethod": _Unquant,
        "SymmetricMemoryTopology": symm_topo,
        "current_platform": SimpleNamespace(
            is_cuda=lambda: True,
            is_device_capability_family=lambda f: state["cap"] == f,
        ),
        "get_current_vllm_config": lambda: SimpleNamespace(
            parallel_config=SimpleNamespace(use_ubatching=state["ubatch"])
        ),
        "get_tp_group": lambda: SimpleNamespace(cpu_group="g"),
        "get_symmetric_memory_topology": lambda _g: state["topo"],
        "caches_of": lambda _a: ("kv",),
        "attn_res": lambda *a, **k: a[0],
    }
    exec(compile(_load_decode_helpers(), str(DECODE_PATH), "exec"), ns)
    enabled = ns["_wide_residual_ar_fusion_enabled"]
    can_dense = ns["_can_use_wide_dense_mlp_fusion"]
    run_wide = ns["run_wide"]

    monkeypatch.setenv("VLLM_KIMI_K3_B300_WIDE_RESIDUAL_AR_FUSION", "1")
    assert enabled(8) is False  # SM120 fails closed
    state["cap"] = 100
    assert enabled(8) is True and enabled(16) is True and enabled(4) is False

    w_down = torch.randn((7168, 256), dtype=torch.bfloat16)
    dense_layer = SimpleNamespace(
        layer_idx=0,
        is_moe_layer=False,
        use_attn_res=True,
        self_attn=SimpleNamespace(),
        mlp=SimpleNamespace(
            shard_sequence_parallel=False,
            gemm_rs_ar=None,
            _forward_gate_up_act=lambda h: h[:, :256],
            down_proj=SimpleNamespace(
                quant_method=_Unquant(),
                bias=None,
                reduce_results=True,
                input_is_parallel=True,
                weight=w_down,
            ),
        ),
        _pre_attn_norm=lambda *a: (_ for _ in ()).throw(
            AssertionError("Layer 0 _pre_attn_norm should be fused into embed!")
        ),
        _post_attn_norm=lambda h, r, p: (h, p, r),
    )
    assert can_dense(dense_layer, 8) is True
    moe_layer = SimpleNamespace(**{**dense_layer.__dict__, "is_moe_layer": True})
    assert can_dense(moe_layer, 8) is False

    # Simulate 2-layer run_wide (Layer 0 dense MLP -> Layer 1 MoE) at M=96.
    b = 96
    calls: list[str] = []
    embed_table = torch.randn((32, 7168), dtype=torch.bfloat16)

    def _gather(ids, weight, out, start, vocab):
        calls.append("embed_gather")
        out.copy_(weight[ids])

    def _embed_twoshot(partial, prefix, residual, out, aux=None):
        calls.append("embed_twoshot")
        prefix.copy_(partial)
        residual[:, 0, :].copy_(partial)
        if aux is not None:
            aux.copy_(partial)
        out.copy_(partial * 0.5)
        return out

    def _dense_twoshot(partial, prefix, residual, out, aux=None):
        calls.append("dense_twoshot")
        prefix.add_(partial)
        if aux is not None:
            aux.copy_(prefix)
        out.copy_(prefix)
        return out

    layer1 = SimpleNamespace(
        layer_idx=1,
        is_moe_layer=True,
        self_attn=SimpleNamespace(),
        _pre_attn_norm=lambda *a: (_ for _ in ()).throw(
            AssertionError("Layer 1 _pre_attn_norm should be skipped via pre_ready!")
        ),
        _post_attn_norm=lambda h, r, p: (h, p, r),
        mlp=lambda h: h,
    )
    runtime = SimpleNamespace(
        backbone=SimpleNamespace(
            start_layer=0,
            num_attn_res_blocks=4,
            embed_input_ids=lambda _ids: (_ for _ in ()).throw(
                AssertionError("Unfused embed_input_ids must not run!")
            ),
        ),
        layers=(dense_layer, layer1),
        aux_layers=(0, 1),
        attention={
            0: SimpleNamespace(wide=(b,), run_wide=lambda h, *a: h),
            1: SimpleNamespace(wide=(b,), run_wide=lambda h, *a: h),
        },
        wide_moe={1: SimpleNamespace(serves=lambda m: m == b, run=lambda h: h)},
        wide_fused_before={},
        wide_pre_attn={},
        wide_post_attn={},
        wide_post_oproj={},
        wide_dense_fused_before={0: SimpleNamespace(run_twoshot=_dense_twoshot)},
        wide_embed_pre_attn=SimpleNamespace(run_twoshot=_embed_twoshot),
        wide_final=SimpleNamespace(run=lambda h, p, r, out: out.copy_(h)),
        wide_hidden=torch.empty((128, 7168), dtype=torch.bfloat16),
        wide_post_hidden=torch.empty((128, 7168), dtype=torch.bfloat16),
        wide_oproj_partial=torch.empty((128, 7168), dtype=torch.bfloat16),
        embedding=SimpleNamespace(
            weight=embed_table,
            start=0,
            vocab=32,
            kernels={torch.int32: _gather},
        ),
    )
    ids = torch.arange(b, dtype=torch.int32) % 32
    step = SimpleNamespace(q=3, metadata=[{}, {}], slot_mapping={}, positions=ids)
    out, aux = run_wide(runtime, step, ids, None)
    assert calls == ["embed_gather", "embed_twoshot", "dense_twoshot"]
    assert len(aux) == 2 and torch.equal(aux[0], embed_table[ids])
    expected_mlp = torch.mm((embed_table[ids] * 0.5)[:, :256], w_down.t())
    assert torch.allclose(out, embed_table[ids] + expected_mlp)


def test_dsa_dcp_chain_fusion_dcp_value_query_norm_and_topk_pad(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_cutlass(monkeypatch)
    cutedsl_mods = (
        "vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.mla.dcp",
        "vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa.overlap",
        "vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa.topk_exchange",
        "vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa.indexer",
    )
    for mod in cutedsl_mods:
        sys.modules.pop(mod, None)
    try:
        dcp_mod = importlib.import_module(cutedsl_mods[0])
        ov_mod = importlib.import_module(cutedsl_mods[1])
        te_mod = importlib.import_module(cutedsl_mods[2])
        idx_mod = importlib.import_module(cutedsl_mods[3])
        monkeypatch.setattr(
            "vllm.platforms.current_platform.is_cuda", lambda: True
        )
        monkeypatch.setattr(
            "vllm.platforms.current_platform.is_device_capability_family",
            lambda fam: fam == 100,
        )

        # 1. Default OFF: stock 96 push + 48 merge CTAs, 8-row QueryNorm.
        monkeypatch.setenv("VLLM_KIMI_K3_B300_DSA_DCP_CHAIN_FUSION", "0")
        v_stock = dcp_mod.DcpValue(
            12, 8, 220, sms=148, q=3, partials="proj", preprojected=True
        )
        assert v_stock.unified_preproj is False
        assert v_stock.grid == (12, 12, 1)  # 8 push + 4 merge = 48 merge CTAs
        qn_stock = ov_mod.QueryNorm(12, 220)
        assert (qn_stock.rows_per_cta, qn_stock.threads, qn_stock.grid) == (
            8,
            256,
            28,
        )

        # 2. Opt-in ON: unified 144 merge CTAs (3x), 2-row QueryNorm (110 CTAs).
        monkeypatch.setenv("VLLM_KIMI_K3_B300_DSA_DCP_CHAIN_FUSION", "1")
        v_opt = dcp_mod.DcpValue(
            12, 8, 220, sms=148, q=3, partials="proj", preprojected=True
        )
        assert v_opt.unified_preproj is True
        assert v_opt.grid == (12, 12, 1)  # all 144 CTAs merge (12 tiles/wave)
        pushed_gh = [
            d * 12 + h
            for h in range(12)
            for y in range(v_opt.grid[1])
            for step in range(-(-8 // v_opt.grid[1]))
            if (d := y + step * v_opt.grid[1]) < 8
        ]
        assert sorted(pushed_gh) == list(range(96))
        merged_tiles = {
            h: sorted(
                t
                for y in range(v_opt.grid[1])
                for t in range(y, v_opt.tiles, v_opt.grid[1])
            )
            for h in range(12)
        }
        assert all(tiles == list(range(14)) for tiles in merged_tiles.values())

        qn_opt = ov_mod.QueryNorm(12, 220)
        assert (qn_opt.rows_per_cta, qn_opt.threads, qn_opt.grid) == (
            2,
            64,
            110,
        )

        # 3. TopkExchange skip_pad_fill fail-closed gating + compile_exchange.
        compiled_calls: list[bool] = []

        def _fake_compile_merge(*args, **kwargs):
            compiled_calls.append(kwargs.get("skip_pad_fill", args[-1]))
            return ("compiled_merge", args, kwargs)

        monkeypatch.setattr(te_mod, "compile_merge", _fake_compile_merge)
        monkeypatch.setenv(
            "VLLM_KIMI_K3_B300_TOPK_EXCHANGE_DIGITS_MAX_ROWS", "576"
        )
        ex = SimpleNamespace(
            rows=576,
            local_topk=512,
            world=8,
            rank=0,
            recv=SimpleNamespace(device=SimpleNamespace(index=0)),
        )
        ws = SimpleNamespace(
            max_rows=576, topk=2048, local_topk=512, world_size=8, rank=0
        )
        m_off = te_mod.ExchangeMerge(
            ex, ws, 220, 2048, 64, skip_pad_fill=False
        )
        m_on = te_mod.ExchangeMerge(ex, ws, 220, 2048, 64, skip_pad_fill=True)
        m_ids = te_mod.ExchangeMerge(
            ex, ws, 220, 2048, 64, emit_ids=True, skip_pad_fill=True
        )
        assert m_off.skip_pad_fill is False
        assert m_on.skip_pad_fill is True
        assert m_ids.skip_pad_fill is False
        assert compiled_calls == [False, True, False]

        monkeypatch.setattr(
            idx_mod, "compile_indexer", lambda *a, **kw: (None, "fake_local")
        )
        fi = object.__new__(idx_mod.FusedIndexer)
        fi.logits = SimpleNamespace(shape=(819200,))
        fi.keys = SimpleNamespace(
            shape=(64, 128, 16), stride=lambda: (128, 1, 8192)
        )
        fi.scales = SimpleNamespace(shape=(16, 64), stride=lambda: (64, 1))
        fi.tops = SimpleNamespace(shape=(102400,))
        fi.topk = 512
        fi.ctas = 148
        fi.device = SimpleNamespace(index=0)
        fi.pitch = 16384
        fi.page = 64
        fi.fp4 = False
        fi.interleave = 1
        fi.exchange = ex
        fi.workspace = ws
        fi.indexer = SimpleNamespace(topk_tokens=2048)
        fi.skip_pad_shapes = frozenset({(220, 3)})
        _, merge_opt = fi.compile_exchange(220, 3)
        _, merge_ids = fi.compile_exchange(220, 3, emit_ids=True)
        _, merge_other = fi.compile_exchange(220, 4)
        assert merge_opt.skip_pad_fill is True
        assert merge_ids.skip_pad_fill is False
        assert merge_other.skip_pad_fill is False
    finally:
        for mod in cutedsl_mods:
            sys.modules.pop(mod, None)

    # 4. Drafter wide embedding + RMSNorm gate & AST hygiene.
    draft_mod = importlib.import_module(
        "vllm.models.kimi_k3.nvidia.specialized_decode.drafter.model"
    )
    monkeypatch.setattr(
        "vllm.distributed.get_tensor_model_parallel_world_size", lambda: 8
    )
    monkeypatch.setenv("VLLM_KIMI_K3_B300_WIDE_RESIDUAL_AR_FUSION", "0")
    assert draft_mod._wide_draft_embed_ar_fusion_enabled() is False
    monkeypatch.setenv("VLLM_KIMI_K3_B300_WIDE_RESIDUAL_AR_FUSION", "1")
    assert draft_mod._wide_draft_embed_ar_fusion_enabled() is True

    touched = (
        DECODE_PATH,
        DCP_PATH,
        OVERLAP_PATH,
        TOPK_EXCHANGE_PATH,
        PREPARED_DSA_PATH,
    )
    for path in touched:
        src = path.read_text(encoding="utf-8")
        ast.parse(src, filename=str(path))
    assert "griddepcontrol_launch_dependents()" in TOPK_EXCHANGE_PATH.read_text()
    assert "split_front" in PREPARED_DSA_PATH.read_text()
