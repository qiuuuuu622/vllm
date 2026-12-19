# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit & invariant tests for Wave 20 TOP 2: B300 Native 96-head
`fp8_ds_mla` (656 B KV) CuTeDSL `tcgen05` sparse decode (`DsMla96Decode`)."""

from __future__ import annotations

import ast
import importlib
import math
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import vllm.envs as envs
from vllm.envs_compile_factors import COMPILE_FACTORS
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa.attn_ds import (
    flat_fp8_ds_mla_rows,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
ATTN_DS_96H_PY = (
    REPO_ROOT
    / "vllm/models/kimi_k3/nvidia/specialized_decode/cutedsl/dsa/attn_ds_96h.py"
)
ATTN_DS_PY = (
    REPO_ROOT / "vllm/models/kimi_k3/nvidia/specialized_decode/cutedsl/dsa/attn_ds.py"
)
PREPARED_PY = (
    REPO_ROOT / "vllm/models/kimi_k3/nvidia/specialized_decode/cutedsl/dsa/prepared.py"
)
L0_SCRIPT_PY = REPO_ROOT / "scripts/verify_b300_wave20_native_96head_dsmla.py"


class _FakeConstexpr:
    """Subscriptable `cutlass.Constexpr[T]` stub for cutlass-free CPU envs."""

    def __class_getitem__(cls, item):
        return item


def _install_fake_cutlass(
    monkeypatch: pytest.MonkeyPatch, *, force: bool = False
) -> None:
    if not force:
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
    fake_cutlass.Constexpr = _FakeConstexpr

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
        "bf16x2",
        "bits_float",
        "copy_g2s",
        "copy_s2cluster",
        "div_rn",
        "fence_tmem",
        "float_bits",
        "launch",
        "ldmatrix",
        "load_tmem",
        "load_words",
        "mma_into",
        "named_barrier",
        "no_neg_zero",
        "pack_fp8",
        "push_float",
        "release_tmem",
        "shared_address",
        "store_relaxed",
        "store_shared_words",
        "store_words",
        "wait",
        "zeros",
    ):
        setattr(fake_primitives, name, lambda *a, **k: None)
    fake_primitives.asm = lambda *a, **k: lambda fn: fn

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

    fake_dcp = types.ModuleType(
        "vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.mla.dcp"
    )
    fake_dcp.EMPTY_LSE = -3.0e38
    fake_dcp.Q_SENT = 0xFFFFFFFF
    fake_dcp.TCS_ON = False
    fake_dcp.TCS_PAIR_OWN = {}
    fake_dcp.TCS_ROWS = {}
    fake_dcp.TCS_WIDE_ROWS = {}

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
        "vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.mla.dcp",
        fake_dcp,
    )
    monkeypatch.setitem(sys.modules, "vllm.cute_utils", fake_cute_utils)


def _pack_fp8_ds_mla_rows(
    k_nope_bf16: torch.Tensor, k_rope_bf16: torch.Tensor
) -> torch.Tensor:
    """Pack `[N, 512]` BF16 NoPE + `[N, 64]` BF16 RoPE into `[N, 656]` uint8
    matching `flashmla_sparse.py` (512B E4M3FN + 16B 4xFP32 scales + 128B RoPE)."""
    n = k_nope_bf16.shape[0]
    blocks = k_nope_bf16.float().view(n, 4, 128)
    amax = blocks.abs().amax(dim=-1).clamp(min=1e-4 * 448.0)
    scales = torch.exp2(torch.ceil(torch.log2(amax / 448.0))).to(torch.float32)
    q_fp8 = (blocks / scales.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    out = torch.empty((n, 656), dtype=torch.uint8)
    out[:, :512] = q_fp8.view(n, 512).view(torch.uint8)
    out[:, 512:528] = scales.contiguous().view(torch.uint8)
    out[:, 528:656] = k_rope_bf16.contiguous().view(torch.uint8)
    return out


def test_wave20_96h_env_registration_and_compile_factor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    name = "VLLM_KIMI_K3_B300_NATIVE_96HEAD_DS_MLA"
    assert name in envs.environment_variables
    assert name in COMPILE_FACTORS
    monkeypatch.delenv(name, raising=False)
    assert envs.VLLM_KIMI_K3_B300_NATIVE_96HEAD_DS_MLA is False
    monkeypatch.setenv(name, "1")
    assert envs.VLLM_KIMI_K3_B300_NATIVE_96HEAD_DS_MLA is True
    monkeypatch.setenv(name, "0")
    assert envs.VLLM_KIMI_K3_B300_NATIVE_96HEAD_DS_MLA is False


def test_wave20_96h_descriptors_smem_layout_and_tmem(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Force fake cutlass stub to verify cutlass-free CPU imports (P1-1).
    _install_fake_cutlass(monkeypatch, force=True)
    for mod_name in (
        "vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa.attn_sparse",
        "vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa.attn_ds_96h",
    ):
        monkeypatch.delitem(sys.modules, mod_name, raising=False)
    mod = importlib.import_module(
        "vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa.attn_ds_96h"
    )

    # Exact tcgen05 kind::f16 instruction descriptors (M=128, BF16 A/B, FP32 D).
    qk = mod.ds_bf16_instruction(32, False)
    assert ((qk >> 4) & 0x3) == 1  # FP32 D
    assert ((qk >> 7) & 0x7) == 1  # BF16 A
    assert ((qk >> 10) & 0x7) == 1  # BF16 B
    assert ((qk >> 15) & 0x1) == 0  # A K-major
    assert ((qk >> 16) & 0x1) == 0  # B K-major
    assert ((qk >> 17) & 0x3F) == (32 >> 3)
    assert ((qk >> 24) & 0x1F) == (128 >> 4)

    pv256 = mod.ds_bf16_instruction(256, True)
    assert ((pv256 >> 16) & 0x1) == 1  # B MN-major
    assert ((pv256 >> 17) & 0x3F) == (256 >> 3)
    assert ((pv256 >> 24) & 0x1F) == (128 >> 4)

    pv128 = mod.ds_bf16_instruction(128, True)
    assert ((pv128 >> 16) & 0x1) == 1
    assert ((pv128 >> 17) & 0x3F) == (128 >> 3)

    with pytest.raises(AssertionError):
        mod.ds_bf16_instruction(12, False)
    with pytest.raises(AssertionError):
        mod.ds_bf16_instruction(264, True)

    # SMEM layout: 1024 B alignment, dedicated 4 KiB Q tail pad + OFF_HEAD_OK.
    assert mod.OFF_Q == 0
    assert mod.OFF_Q_PAD == 110592
    assert mod.OFF_KV0 == 114688 and mod.OFF_KV0 % 1024 == 0
    assert mod.OFF_KV1 == 151552 and mod.OFF_KV1 % 1024 == 0
    assert mod.OFF_P == 188416 and mod.OFF_P % 1024 == 0
    assert mod.OFF_PP % 8 == 0 and mod.OFF_HEAD_OK % 4 == 0
    assert mod.DS_SMEM_BYTES + 2048 <= 232448
    # TMEM columns fit cleanly within 512 columns.
    assert mod.TMEM_O0 == 0
    assert mod.TMEM_O1 == 256
    assert mod.TMEM_S == 384 and mod.TMEM_S + mod.DS_BN <= 512
    assert mod.TMEM_O2 == 384 and mod.TMEM_O2 + 128 == 512

    # Kernel constructor invariants (push=None and push=(12, 8, 576)).
    k_nopush = mod.DsMla96Decode(384, 128, 2048, push=None)
    assert k_nopush.grid == (384, 1, 1)
    assert k_nopush.heads == 96
    k_push = mod.DsMla96Decode(48, 128, 2048, push=(12, 8, 576))
    assert k_push.grid == (48, 1, 1)
    with pytest.raises(AssertionError):
        mod.DsMla96Decode(48, 64, 2048)


def test_wave20_96h_reference_and_flat_kv_helper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_cutlass(monkeypatch, force=True)
    for mod_name in (
        "vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa.attn_sparse",
        "vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa.attn_ds_96h",
    ):
        monkeypatch.delitem(sys.modules, mod_name, raising=False)
    mod = importlib.import_module(
        "vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa.attn_ds_96h"
    )

    # flat_fp8_ds_mla_rows accepts contiguous [P, 64, 656],
    # rejects non-contiguous tensors or wrong row width.
    pages = torch.zeros((4, 64, 656), dtype=torch.uint8)
    flat = flat_fp8_ds_mla_rows(pages)
    assert flat is not None and flat.shape == (256, 656)
    assert flat_fp8_ds_mla_rows(pages[::2]) is None
    assert flat_fp8_ds_mla_rows(torch.zeros((4, 64, 576), dtype=torch.uint8)) is None

    # Exact 656 B reference check across empty row, multi-tile row, all-(-1) row,
    # tile-0-all-(-1) + tile-1-valid row, and interior -1 holes.
    torch.manual_seed(2026)
    num_kv = 128
    k_nope = torch.randn((num_kv, 512), dtype=torch.bfloat16)
    k_nope[:, 128:256] *= 8.0
    k_nope[:, 256:384] *= 0.125
    k_nope[:, 384:512] *= 32.0
    k_rope = torch.randn((num_kv, 64), dtype=torch.bfloat16) * 2.0
    kv_u8 = _pack_fp8_ds_mla_rows(k_nope, k_rope)

    batch, width = 6, 96
    q = torch.randn((batch, 96, 576), dtype=torch.bfloat16) * 0.2
    slots = torch.full((batch, width), -1, dtype=torch.int32)
    valid = torch.tensor([0, 1, 37, 70, 64, 64], dtype=torch.int32)
    slots[1, 0] = 5
    slots[2, :37] = torch.arange(37, dtype=torch.int32)
    slots[3, :70] = torch.arange(10, 80, dtype=torch.int32)
    slots[3, 17] = -1  # interior hole
    # Row 4: valid=64, ALL slots == -1 (all-hole row!)
    # Row 5: valid=64, tile 0 (0..31) ALL -1, tile 1 (32..63) valid!
    slots[5, 32:64] = torch.arange(20, 52, dtype=torch.int32)
    scale = 1.0 / math.sqrt(576.0)

    out, lse = mod.ds_mla_656_reference(q, kv_u8, slots, valid, scale)
    assert out.shape == (batch, 96, 512) and out.dtype == torch.bfloat16
    assert lse.shape == (batch, 96) and lse.dtype == torch.float32
    # Row 0 (valid=0) and Row 4 (valid=64, all -1): exact zero output and -inf LSE.
    for empty_r in (0, 4):
        assert torch.all(out[empty_r] == 0)
        assert torch.all(torch.isneginf(lse[empty_r]))
    # Row 5 (tile 0 all -1, tile 1 valid) must equal dense attention over 20..51.
    dense_slots = torch.arange(20, 52, dtype=torch.int32).unsqueeze(0)
    dense_valid = torch.tensor([32], dtype=torch.int32)
    ref5_out, ref5_lse = mod.ds_mla_656_reference(
        q[5:6], kv_u8, dense_slots, dense_valid, scale
    )
    assert torch.equal(out[5:6], ref5_out)
    assert torch.allclose(lse[5:6], ref5_lse, atol=1e-6)
    # Non-empty rows -> finite outputs & LSE.
    for live_r in (1, 2, 3, 5):
        assert torch.isfinite(out[live_r]).all()
        assert torch.isfinite(lse[live_r]).all()

    # Verify row 1 (single key = row 5) output equals exact dequantized V[5]!
    raw5 = kv_u8[5:6]
    v5_fp8 = raw5[:, :512].contiguous().view(torch.float8_e4m3fn)
    s5 = raw5[:, 512:528].contiguous().view(torch.float32)
    v5 = (v5_fp8.float().view(4, 128) * s5.view(4, 1)).to(torch.bfloat16).view(512)
    assert torch.equal(out[1, 0], v5)
    assert torch.equal(out[1, 95], v5)


def test_wave20_96h_p0_1_width_discovery_without_dcp_rows() -> None:
    """P0-1 regression: `prepare_cache` must not crash when `indexer_stage` has
    no `dcp_rows` attribute (`VLLM_KIMI_K3_B300_DCP8_TOPK_EXCHANGE=0`), and must
    collect both `TOPK`, `indexer_stage.topk`, and `dcp_rows.shape[1]`."""
    src = PREPARED_PY.read_text()
    assert 'getattr(self.indexer_stage, "dcp_rows", None)' in src
    assert 'getattr(self.indexer_stage, "topk", None)' in src

    # Execute the exact width collection logic against both stage variants.
    def _collect_widths(stage: SimpleNamespace, topk_const: int = 2048) -> set[int]:
        ds_widths = {topk_const}
        stage_topk = getattr(stage, "topk", None)
        if stage_topk is not None:
            ds_widths.add(int(stage_topk))
        dcp_rows = getattr(stage, "dcp_rows", None)
        if dcp_rows is not None:
            ds_widths.add(int(dcp_rows.shape[1]))
        return ds_widths

    # Case 1: DCP8 TopkExchange OFF -> no `dcp_rows` attribute at all.
    stage_no_merge = SimpleNamespace(topk=2048)
    assert not hasattr(stage_no_merge, "dcp_rows")
    assert _collect_widths(stage_no_merge) == {2048}

    # Case 2: Custom topk without `dcp_rows`.
    assert _collect_widths(SimpleNamespace(topk=1024)) == {1024, 2048}

    # Case 3: DCP8 TopkExchange ON -> `dcp_rows` present with merged width.
    stage_merge = SimpleNamespace(topk=2048, dcp_rows=torch.empty((16, 1536)))
    assert _collect_widths(stage_merge) == {1536, 2048}


def test_wave20_96h_p0_2_bijection_and_p1_3_pipeline_invariants() -> None:
    """Verify P0-2 (per-head push bijection), P1-3 (PDL in epilogue, signed
    row load/store), and main-loop PV <-> load_kv(t+1) overlap invariants."""
    for path in (ATTN_DS_96H_PY, ATTN_DS_PY, PREPARED_PY, L0_SCRIPT_PY):
        ast.parse(path.read_text(), filename=str(path))

    tree = ast.parse(ATTN_DS_96H_PY.read_text(), filename=str(ATTN_DS_96H_PY))
    cls_node = next(
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "DsMla96Decode"
    )
    methods = {n.name: n for n in cls_node.body if isinstance(n, ast.FunctionDef)}

    # P1-3: `griddepcontrol_launch_dependents` must live in `epilogue`, NOT `kernel`.
    kernel_src = ast.unparse(methods["kernel"])
    epilogue_src = ast.unparse(methods["epilogue"])
    assert "griddepcontrol_launch_dependents" not in kernel_src
    assert "griddepcontrol_launch_dependents" in epilogue_src

    # P0-2: `epilogue` must gate `store_relaxed` on per-head `OFF_HEAD_OK`
    # (no single-head `h == 0` row_valid shortcut).
    assert "OFF_HEAD_OK" in epilogue_src
    assert "h == 0" not in epilogue_src
    assert "hh_ok" in epilogue_src

    # P1-3: `load_kv_tile` must use `recast_val(row, Uint32)` and `s32` / `Int32`.
    kv_src = ast.unparse(methods["load_kv_tile"])
    assert "recast_val(row, Uint32)" in kv_src
    assert "word_type='s32'" in kv_src or 'word_type="s32"' in kv_src

    # Perf-2: in `work`, `BAR_P_FULL` arrival precedes `load_kv_tile` prefetch
    # so `PV(t)` overlaps `load_kv_tile(t + 1)`.
    work_src = ast.unparse(methods["work"])
    p_arrive_pos = work_src.index("BAR_P_FULL")
    prefetch_pos = work_src.rindex("self.load_kv_tile")
    o_wait_pos = work_src.index("BAR_O_FULL")
    assert p_arrive_pos < prefetch_pos < o_wait_pos

    # Perf-3: `x32` TMEM rescale present in `work`.
    assert "range_constexpr(0, 192, 32)" in work_src
    assert "load_tmem(o_at, 32)" in work_src

    # Extract PreparedDsa.pushes to verify dsmla96 push policy matches sparse.
    ptree = ast.parse(PREPARED_PY.read_text(), filename=str(PREPARED_PY))
    pcls = next(
        n for n in ptree.body if isinstance(n, ast.ClassDef) and n.name == "PreparedDsa"
    )
    fn_node = next(
        n for n in pcls.body if isinstance(n, ast.FunctionDef) and n.name == "pushes"
    )
    ns: dict = {"PROJECTED": "proj"}
    mod_ast = ast.Module(body=[fn_node], type_ignores=[])
    ast.fix_missing_locations(mod_ast)
    exec(compile(mod_ast, str(PREPARED_PY), "exec"), ns)
    pushes = ns["pushes"]

    fake_box = SimpleNamespace(
        mailbox=lambda b: SimpleNamespace(format="proj" if b >= 160 else "bf16")
    )
    dsa = SimpleNamespace(
        box=fake_box,
        cores={(48, 3): "dsmla96", (288, 3): "dsmla96", (288, 2): "dcp"},
    )
    assert pushes(dsa, 48, 3) is True
    assert pushes(dsa, 288, 3) is False
    assert pushes(dsa, 288, 2) is False
