# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for Wave 17A (B300 high-batch decode + SM120 prefill fixes)."""

from __future__ import annotations

import ast
import importlib
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import torch

import vllm.envs as envs
from vllm.envs_compile_factors import COMPILE_FACTORS

REPO_ROOT = Path(__file__).resolve().parents[3]
DECODE_PATH = (
    REPO_ROOT
    / "vllm/models/kimi_k3/nvidia/specialized_decode/runtime/decode.py"
)


def _install_fake_cutlass(monkeypatch) -> None:
    """Install minimal cutlass/cuda stubs when running CPU-only tests."""
    if "cutlass" in sys.modules:
        return
    try:
        importlib.import_module("cutlass")
        return
    except ModuleNotFoundError:
        pass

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
        setattr(fake_cutlass, attr, int)

    class _Constexpr:
        def __class_getitem__(cls, item):
            return item

    fake_cutlass.Constexpr = _Constexpr
    fake_cute_utils = types.ModuleType("vllm.cute_utils")
    fake_cute_utils.recast_val = lambda *a, **k: None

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
        "alloc",
        "at",
        "launch",
        "load_volatile",
        "load_words",
        "named_barrier",
        "smem_words",
        "store_relaxed",
        "store_words",
        "warp_sum",
        "zeros",
    ):
        setattr(fake_primitives, name, lambda *a, **k: None)
    fake_primitives.asm = lambda *a, **k: (lambda fn: fn)

    fake_host = types.ModuleType(
        "vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.host"
    )
    for name in (
        "architecture",
        "dynamic_fake",
        "dynamic_view",
        "fake",
        "stream",
        "to_cute",
    ):
        setattr(fake_host, name, lambda *a, **k: None)

    fake_symm = types.ModuleType(
        "vllm.models.kimi_k3.nvidia.specialized_decode.symm"
    )
    fake_symm.peer_rendezvous = lambda *a, **k: None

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
        "vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.host",
        fake_host,
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.models.kimi_k3.nvidia.specialized_decode.symm",
        fake_symm,
    )
    monkeypatch.setitem(sys.modules, "vllm.cute_utils", fake_cute_utils)


def test_wave17a_env_vars_registered_and_default_off(monkeypatch):
    for name in (
        "VLLM_KIMI_K3_B300_TOPK_EXCHANGE_DIGITS_MAX_ROWS",
        "VLLM_KIMI_K3_B300_WIDE_MOE_TAIL_FUSE_ATTN_RES",
        "VLLM_HUMMING_PREFILL_2CTA_MIN_M",
    ):
        monkeypatch.delenv(name, raising=False)
        assert name in envs.environment_variables
        assert name in COMPILE_FACTORS

    assert envs.VLLM_KIMI_K3_B300_TOPK_EXCHANGE_DIGITS_MAX_ROWS == 0
    assert envs.VLLM_KIMI_K3_B300_WIDE_MOE_TAIL_FUSE_ATTN_RES is False
    assert envs.VLLM_HUMMING_PREFILL_2CTA_MIN_M == 4097

    monkeypatch.setenv("VLLM_KIMI_K3_B300_TOPK_EXCHANGE_DIGITS_MAX_ROWS", "576")
    monkeypatch.setenv("VLLM_KIMI_K3_B300_WIDE_MOE_TAIL_FUSE_ATTN_RES", "1")
    monkeypatch.setenv("VLLM_HUMMING_PREFILL_2CTA_MIN_M", "1536")
    assert envs.VLLM_KIMI_K3_B300_TOPK_EXCHANGE_DIGITS_MAX_ROWS == 576
    assert envs.VLLM_KIMI_K3_B300_WIDE_MOE_TAIL_FUSE_ATTN_RES is True
    assert envs.VLLM_HUMMING_PREFILL_2CTA_MIN_M == 1536


def test_wave17a1_topk_exchange_digits_unlock(monkeypatch):
    _install_fake_cutlass(monkeypatch)
    sys.modules.pop(
        "vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa.topk_exchange",
        None,
    )
    te = importlib.import_module(
        "vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa.topk_exchange"
    )
    monkeypatch.setattr(te, "DIGITS_HALF", False)
    monkeypatch.delenv("VLLM_KIMI_K3_B300_TOPK_EXCHANGE_DIGITS_MAX_ROWS", raising=False)

    # Stock default (override=0, DIGITS_HALF=False): radix for all DCP=8 rows.
    assert te._digits_half_max_rows() == 48
    assert te.digits_half(8) is False
    assert te.merge_select(32, 2048, 384, 8, False) == "radix"
    assert te.merge_select(384, 2048, 384, 8, False) == "radix"
    assert te.merge_settle_all(384, 8, False) is False

    # Stock LOW_LATENCY_DECODE (DIGITS_HALF=True, override=0): digits up to 48 only.
    monkeypatch.setattr(te, "DIGITS_HALF", True)
    assert te.digits_half(8) is True
    assert te.merge_select(48, 2048, 384, 8, False) == "digits"
    assert te.merge_settle_all(48, 8, True) is True
    assert te.merge_select(49, 2048, 384, 8, False) == "radix"
    assert te.merge_select(48, 2048, 384, 8, True) == "radix"  # emit_ids disables

    # Wave 17A-1 override=576 unlocks digits even when DIGITS_HALF=False, while
    # Wave 20 keeps settle_all=True strictly for small rows <= DIGITS_HALF_ROWS
    # (48) so large M (192..576) avoids the 4x NVLink sys-scope polling storm.
    monkeypatch.setattr(te, "DIGITS_HALF", False)
    monkeypatch.setenv("VLLM_KIMI_K3_B300_TOPK_EXCHANGE_DIGITS_MAX_ROWS", "576")
    assert te._digits_half_max_rows() == 576
    assert te.digits_half(8) is True
    assert te.digits_half(16) is False
    assert te.merge_select(48, 2048, 384, 8, False) == "digits"
    assert te.merge_settle_all(48, 8, True) is True
    assert te.merge_use_pdl(48) is True
    assert te.merge_use_pdl(148) is True
    assert te.merge_use_pdl(149) is False
    for rows in (192, 240, 288, 320, 384, 480, 576):
        assert te.merge_select(rows, 2048, 384, 8, False) == "digits"
        assert te.merge_settle_all(rows, 8, True) is False
        assert te.merge_use_pdl(rows) is False
        assert te.merge_select(rows, 2048, 384, 8, True) == "radix"
    assert te.merge_select(577, 2048, 384, 8, False) == "radix"
    assert te.merge_settle_all(577, 8, True) is False


def test_wave17a3_tail_op_run_to_mailbox_and_wide_import():
    # Regression guard for Wave 14A wide.py:698 import depth bug.
    from vllm.models.kimi_k3.nvidia.ops.latent_moe_tail import KimiK3LatentMoETailOp

    op = object.__new__(KimiK3LatentMoETailOp)
    op.rank = 0
    op.contract = SimpleNamespace(tp_size=8, hidden_size=7168, latent_size=3584)
    op._validate_inputs = MagicMock()
    op._collective = MagicMock(return_value=("latent_out", "shared_shard"))
    op._up_projection = MagicMock(return_value="mailbox_tensor")
    copied = torch.ones(1, 16, 7168, dtype=torch.bfloat16)
    op._lamport_copy = MagicMock(return_value=copied)

    routed = torch.zeros(16, 3584, dtype=torch.bfloat16)
    shared = torch.zeros(16, 7168, dtype=torch.bfloat16)
    rms_w = torch.ones(3584, dtype=torch.bfloat16)
    up_w = torch.zeros(7168, 3584, dtype=torch.bfloat16)

    mb = op.run_to_mailbox(routed, shared, rms_w, up_w)
    assert mb == "mailbox_tensor"
    op._lamport_copy.assert_not_called()

    out = op(routed, shared, rms_w, up_w)
    assert out.shape == (16, 7168)
    op._lamport_copy.assert_called_once_with("mailbox_tensor", m=16)


def test_wave17a3_prepared_attn_res_wide_ring_order_independent(monkeypatch):
    _install_fake_cutlass(monkeypatch)
    fake_kernel = types.ModuleType(
        "vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.attn_res.kernel"
    )
    fake_kernel.ClusterAttnRes = object
    monkeypatch.setitem(
        sys.modules,
        "vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.attn_res.kernel",
        fake_kernel,
    )
    sys.modules.pop(
        "vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.attn_res.prepared", None
    )
    ar_mod = importlib.import_module(
        "vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.attn_res.prepared"
    )

    compiled: list[tuple] = []
    launched: list[tuple] = []

    def _make_prepared():
        p = object.__new__(ar_mod.PreparedAttnRes)
        p.device = torch.device("cpu")
        p.views = ()
        p.key = (4, True, -1, False)
        p.eps = ()
        p.code = ("ordinary",)
        p.ring = None
        p.aux = None
        p.wide_ring = None
        p.wide_aux = None
        p.stats = ("sentinel_stats",)

        def _compile(slots, cap, aux=False, stats=0):
            tag = (slots, cap, aux, stats)
            compiled.append(tag)
            return tag

        p._compile = _compile
        p._launch = lambda code, src, pref, blk, out, aux, stats: (
            launched.append((code, src, aux, stats)) or out
        )
        return p

    mb = torch.empty((1, 512, 7168), dtype=torch.bfloat16)

    # Order A: bind_wide_ring before bind_aux
    p1 = _make_prepared()
    p1.bind_wide_ring(mb)
    assert p1.wide_ring[2] == (1, 512)
    assert p1.wide_aux is None
    assert p1.ring is None
    p1.bind_aux()
    assert p1.wide_aux == (1, 512, True, 0)
    assert p1.stats == ("sentinel_stats",)

    # Order B: bind_aux before bind_wide_ring
    p2 = _make_prepared()
    p2.bind_aux()
    p2.bind_wide_ring(mb)
    assert p2.wide_aux == (1, 512, True, 0)

    # Dispatch isolates wide_ring from stats
    out = torch.empty((4, 7168), dtype=torch.bfloat16)
    aux = torch.empty((4, 7168), dtype=torch.bfloat16)
    p1.run_wide_ring(out, out, out)
    p1.run_wide_ring(out, out, out, aux=aux)
    assert launched[0][0] == (1, 512, False, 0) and launched[0][3] == ()
    assert launched[1][0] == (1, 512, True, 0) and launched[1][2] is aux


def test_wave17a_sm120_mixed_prefill_gather_token_offset(monkeypatch):
    from vllm.v1.attention.backends.mla import flashinfer_mla_sparse_sm120 as sm120

    assert sm120.FlashInferMLASparseSM120Impl.supports_dcp_prefill_gather is True
    assert sm120.FlashInferMLASparseSM120Impl.supports_dcp_mixed_prefill_gather is True

    impl = object.__new__(sm120.FlashInferMLASparseSM120Impl)
    impl.dcp_world_size = 8
    impl.dcp_rank = 0
    impl.topk_indices_buffer = torch.arange(10 * 4, dtype=torch.int32).view(10, 4)
    impl.index_group = MagicMock()
    impl.index_group.convert_dcp_gathered_topk.side_effect = AssertionError(
        "index_group must not run when token_offset > 0"
    )

    shard = torch.zeros((16, 656), dtype=torch.uint8)
    gathered = torch.zeros((128, 656), dtype=torch.uint8)
    impl.dcp_gather_workspace = SimpleNamespace(
        get_slot=lambda uid, rows: (shard, gathered)
    )
    captured: dict[str, torch.Tensor] = {}

    def _fake_convert(req_ids, block_table, topk, **kwargs):
        captured["req_ids"] = req_ids.clone()
        captured["topk"] = topk.clone()
        return topk

    monkeypatch.setattr(sm120, "dbo_current_ubatch_id", lambda: 0)
    monkeypatch.setattr(sm120, "dbo_token_rows", lambda t: t)
    monkeypatch.setattr(sm120, "dbo_comm_handoff", lambda fn, *a, **k: None)
    monkeypatch.setattr(
        sm120, "get_dcp_group", lambda: SimpleNamespace(all_gather_into=lambda *a: None)
    )
    monkeypatch.setattr(
        sm120, "triton_convert_req_index_to_global_index", _fake_convert
    )
    impl._run_sparse_kernel = lambda q, kv, topk, **kw: (q[..., :512], None)

    n_dec, n_pf = 3, 5
    q_pf = torch.zeros((n_pf, 12, 576), dtype=torch.bfloat16)
    kv_cache = torch.zeros((2, 64, 656), dtype=torch.uint8)
    gather = SimpleNamespace(
        shard_rows=16,
        num_rows=8,
        num_decode_tokens=n_dec,
        workspace_starts=torch.tensor([0, 0, 0, 0], dtype=torch.int32),
        local_row_indices=lambda stride: torch.arange(8, dtype=torch.int64),
    )
    attn_md = SimpleNamespace(
        block_size=64,
        topk_start=0,
        req_id_per_token=torch.tensor([0, 0, 1, 2, 2, 2, 3, 3], dtype=torch.int32),
        block_table=torch.zeros((4, 2), dtype=torch.int32),
        cp_kv_cache_interleave_size=1,
    )
    out = impl.forward_mqa_dcp_gathered(q_pf, kv_cache, attn_md, gather, None)
    assert out.shape == (n_pf, 12, 512)
    assert torch.equal(
        captured["req_ids"], torch.tensor([2, 2, 2, 3, 3], dtype=torch.int32)
    )
    assert torch.equal(captured["topk"], impl.topk_indices_buffer[n_dec : n_dec + n_pf])


def test_wave17a_humming_prefill_2cta_min_m_cutoff(monkeypatch):
    import vllm.utils.humming as vh
    from vllm.model_executor.layers.fused_moe.experts import fused_humming_moe as fhm

    class _FakeGemmType:
        GROUPED_MASKED = "grouped_masked"
        GROUPED_CONTIGUOUS = "grouped_contiguous"
        INDEXED = "indexed"

    monkeypatch.setitem(vh.__dict__, "GemmType", _FakeGemmType)
    monkeypatch.setattr(fhm, "has_humming", lambda: True)
    monkeypatch.setattr(
        fhm,
        "current_platform",
        SimpleNamespace(
            is_cuda=lambda: True,
            is_device_capability_family=lambda fam: fam == 120,
        ),
    )
    monkeypatch.setattr(fhm, "_validate_sm120_mxfp8_mxfp4_cfg", lambda *a, **k: True)
    monkeypatch.setenv("VLLM_HUMMING_SM120_TUNE", "all")
    monkeypatch.setenv("VLLM_HUMMING_MASKED_TUNE", "1")
    monkeypatch.setenv("VLLM_HUMMING_MASKED_PREFILL_2CTA", "1")

    base_cfg = {
        "mma_type": "mxmma",
        "block_shape": (64, 256, 64),
        "warp_shape": (64, 64, 64),
    }
    tuning_in = [[1, 100000, dict(base_cfg)]]

    def _lc(num_experts: int):
        return SimpleNamespace(
            num_experts=num_experts,
            a_dtype=SimpleNamespace(is_floating_point_type=True, num_bits=8),
            b_dtype=SimpleNamespace(is_floating_point_type=True, num_bits=4),
        )

    def _cfg_at_m(intervals, m):
        for lo, hi, cfg in intervals:
            if lo <= m < hi:
                return cfg
        raise AssertionError(f"M={m} not covered")

    # Default 4097: M=2048 stays off 2-CTA prefill; M=4097 hits 48x256x128 c=2.
    monkeypatch.delenv("VLLM_HUMMING_PREFILL_2CTA_MIN_M", raising=False)
    out_default = fhm._refine_sm120_grouped_masked_mxfp8_mxfp4_tuning_config(
        _lc(19),
        tuning_in,
        gemm_type=_FakeGemmType.GROUPED_CONTIGUOUS,
        use_f16_accum=False,
        use_batch_invariant=False,
    )
    assert _cfg_at_m(out_default, 2048)["block_shape"] != (48, 256, 128)
    assert _cfg_at_m(out_default, 4097)["block_shape"] == (48, 256, 128)
    assert _cfg_at_m(out_default, 4097)["num_ctas_per_sm"] == 2

    # Override 1536 for E=19 <= 32: M=1536 and M=2048 hit 48x256x128 c=2!
    monkeypatch.setenv("VLLM_HUMMING_PREFILL_2CTA_MIN_M", "1536")
    out_1536 = fhm._refine_sm120_grouped_masked_mxfp8_mxfp4_tuning_config(
        _lc(19),
        tuning_in,
        gemm_type=_FakeGemmType.GROUPED_CONTIGUOUS,
        use_f16_accum=False,
        use_batch_invariant=False,
    )
    assert _cfg_at_m(out_1536, 1535)["block_shape"] != (48, 256, 128)
    assert _cfg_at_m(out_1536, 1536)["block_shape"] == (48, 256, 128)
    assert _cfg_at_m(out_1536, 2048)["num_ctas_per_sm"] == 2

    # E=64 > 32 ignores override and keeps stock max(4096, 128*64)+1 = 8193.
    out_e64 = fhm._refine_sm120_grouped_masked_mxfp8_mxfp4_tuning_config(
        _lc(64),
        tuning_in,
        gemm_type=_FakeGemmType.GROUPED_CONTIGUOUS,
        use_f16_accum=False,
        use_batch_invariant=False,
    )
    assert _cfg_at_m(out_e64, 2048)["block_shape"] != (48, 256, 128)
    assert _cfg_at_m(out_e64, 8193)["block_shape"] == (48, 256, 128)


def _load_run_wide_method():
    """Extract `SpecializedDecode.run_wide` via AST for CPU-only testing."""
    tree = ast.parse(DECODE_PATH.read_text(encoding="utf-8"), filename=str(DECODE_PATH))
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "SpecializedDecode":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "run_wide":
                    mod = ast.Module(body=[item], type_ignores=[])
                    ast.fix_missing_locations(mod)
                    ns: dict[str, object] = {
                        "torch": torch,
                        "caches_of": lambda m: (),
                        "attn_res": MagicMock(
                            side_effect=AssertionError("stock final attn_res called")
                        ),
                    }
                    exec(compile(mod, str(DECODE_PATH), "exec"), ns)
                    return ns["run_wide"]
    raise AssertionError("SpecializedDecode.run_wide not found")


def test_wave17a3_run_wide_fusion_and_aux_clone_safety():
    run_wide = _load_run_wide_method()
    events: list[str] = []

    def _make_layer(idx: int):
        layer = SimpleNamespace(layer_idx=idx)

        def _pre(h, res, pref, _i=idx):
            events.append(f"pre:{_i}")
            return (pref if h is None else h), pref, res

        def _attn(pos, h, _i=idx):
            events.append(f"attn:{_i}")
            return h + 1.0

        def _post(h, res, pref, _i=idx):
            events.append(f"post:{_i}")
            return h, pref, res

        def _mlp(h, _i=idx):
            events.append(f"dense:{_i}")
            return h

        layer._pre_attn_norm = _pre
        layer._run_self_attn = _attn
        layer._post_attn_norm = _post
        layer.mlp = _mlp
        return layer

    # Layer 0 = dense MLP (NOT in wide_fused_before); Layer 1 = MoE fused into
    # final ClusterAttnRes; start_layer=0 and end=2 both in aux_layers!
    layers = (_make_layer(0), _make_layer(1))
    backbone = SimpleNamespace(
        start_layer=0,
        num_attn_res_blocks=2,
        aux_hidden_state_layers=(0, 2),
        _capture_aux_hidden_stream=MagicMock(
            side_effect=AssertionError("stock aux capture should be skipped")
        ),
        output_attn_res_norm=MagicMock(
            side_effect=AssertionError("stock final attn_res should be skipped")
        ),
    )

    def _run_wide_ring(prefix, blocks, out, aux=None):
        events.append(f"wide_ring:aux={aux is not None}")
        prefix.add_(10.0)  # Mutates prefix_sum in place like ClusterAttnRes!
        out.copy_(prefix)
        if aux is not None:
            aux.copy_(prefix)
        return out

    final_consumer = SimpleNamespace(run_wide_ring=_run_wide_ring)

    def _moe_run(h, *, consume=None):
        events.append(f"moe_run:consume={consume is not None}")
        return consume() if consume is not None else h

    sd = SimpleNamespace(
        backbone=backbone,
        layers=layers,
        attention={},
        aux_layers=(0, 2),
        wide_moe={1: SimpleNamespace(serves=lambda b: True, run=_moe_run)},
        wide_fused_before={1: final_consumer},
    )

    x = torch.ones((4, 7168), dtype=torch.bfloat16)
    step = SimpleNamespace(
        q=2,
        metadata=(None, None),
        slot_mapping=None,
        positions=torch.arange(4),
    )
    hidden, aux = run_wide(sd, step, input_ids=None, inputs_embeds=x)

    # aux[0] MUST still equal original x (1.0), NOT mutated to 11.0!
    assert len(aux) == 2
    assert torch.all(aux[0] == 1.0)
    assert torch.all(aux[1] == 11.0)
    assert torch.all(hidden == 11.0)
    assert events == [
        "pre:0",
        "attn:0",
        "post:0",
        "dense:0",
        "pre:1",
        "attn:1",
        "post:1",
        "moe_run:consume=True",
        "wide_ring:aux=True",
    ]

    # P1 regression: external inputs_embeds MUST NOT be mutated even when
    # start_layer is NOT in aux_layers, and mid-layer uses static wide_hidden[:b].
    mid_targets: list[torch.Tensor] = []

    def _mid_ring(prefix, blocks, out, aux=None):
        mid_targets.append(out)
        prefix.add_(5.0)
        out.copy_(prefix)
        return out

    mid_consumer = SimpleNamespace(run_wide_ring=_mid_ring)
    wide_hidden = torch.empty((16, 7168), dtype=torch.bfloat16)
    sd2 = SimpleNamespace(
        backbone=SimpleNamespace(
            start_layer=0,
            num_attn_res_blocks=2,
            aux_hidden_state_layers=(),
            _capture_aux_hidden_stream=MagicMock(),
            output_attn_res_norm=MagicMock(),
        ),
        layers=(_make_layer(0), _make_layer(1)),
        attention={},
        aux_layers=(),
        final=final_consumer,
        wide_hidden=wide_hidden,
        wide_moe={
            0: SimpleNamespace(serves=lambda b: True, run=_moe_run),
            1: SimpleNamespace(serves=lambda b: True, run=_moe_run),
        },
        wide_fused_before={0: mid_consumer, 1: final_consumer},
    )
    ext_embeds = torch.ones((4, 7168), dtype=torch.bfloat16)
    out2 = run_wide(sd2, step, input_ids=None, inputs_embeds=ext_embeds)
    assert torch.all(ext_embeds == 1.0), "external inputs_embeds mutated in place!"
    assert len(mid_targets) == 1
    assert mid_targets[0].data_ptr() == wide_hidden.data_ptr()
    assert out2.data_ptr() != wide_hidden.data_ptr()
