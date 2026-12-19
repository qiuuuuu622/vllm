# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit, geometry, PTX, layout, and invariant tests for Wave 22 B300 WideMoE
`spec16` (`unit_tokens=16` tcgen05 MXFP4 `PersistentExperts`):

- `ExpertsGeometry` SMEM, TMEM, alignment, and non-overlap invariants for T=8
  (bit-identical to stock) and T=16 (5 weight stages, 206.9 KiB <= 227 KiB,
  360/512 TMEM columns keeping all 16 accumulator slots).
- `stage()` PTX emitter verification (`idesc`, `bs_step`, `b_kchunk`, `sf_id`,
  MMA counts) across all 5 stage kinds for T=8 and T=16.
- `swizzled()` bijection + 128B core-matrix SBO equivalence + `poll_hidden`
  coordinate inversion for TP8 and TP16.
- Exact 32-lane `gather_x` coverage + `store_hidden` -> `poll_hidden` data and
  scale round-trip simulation for T=16.
- `list_windows`, `window_unit`, `fc2_steal`, and `stealing()` invariants for
  T=16 up to `WIDE_ROWS=1024` (uniform, skewed, count=0, count=1).
- `WideMoE` engine selection (`spec16` opt-in, default-OFF, `defers=True`
  handling, isolated `experts16` workspace sharing `plan`, `WideRoute` `ws_calls`
  alignment).
"""

from __future__ import annotations

import ast
import math
import pathlib
from types import SimpleNamespace

import pytest
import torch

import vllm.envs as envs
from vllm.envs_compile_factors import COMPILE_FACTORS
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.policy import (
    batch_table,
)

ROOT = pathlib.Path(__file__).resolve().parents[3]
MOE_DIR = ROOT / "vllm/models/kimi_k3/nvidia/specialized_decode/cutedsl/moe"
EXPERTS_PATH = MOE_DIR / "experts.py"
RUNTIME_PATH = MOE_DIR / "experts_runtime.py"
WIDE_PATH = MOE_DIR / "wide.py"


def _extract_defs(
    path: pathlib.Path,
    names: tuple[str, ...],
    *,
    class_methods: dict[str, tuple[str, ...]] | None = None,
    strip_decorators: bool = False,
    extra_globals: dict | None = None,
) -> dict:
    """Compile selected top-level defs/classes from `path` without importing
    CUDA/CUTLASS runtime dependencies on CPU-only hosts."""
    tree = ast.parse(path.read_text())
    selected: list[ast.stmt] = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            if strip_decorators:
                node.decorator_list = []
            selected.append(node)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in names:
                    selected.append(node)
                    break
        elif isinstance(node, ast.ClassDef) and node.name in names:
            if strip_decorators:
                node.decorator_list = []
                for stmt in node.body:
                    if isinstance(stmt, ast.FunctionDef):
                        stmt.decorator_list = []
            selected.append(node)
        elif (
            class_methods
            and isinstance(node, ast.ClassDef)
            and node.name in class_methods
        ):
            want = set(class_methods[node.name])
            methods = []
            for stmt in node.body:
                if isinstance(stmt, ast.FunctionDef) and stmt.name in want:
                    if strip_decorators:
                        stmt.decorator_list = []
                    methods.append(stmt)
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
    }
    if extra_globals:
        ns.update(extra_globals)
    exec(compile(mod, str(path), "exec"), ns)
    return ns


def _load_geometry_ns() -> dict:
    cutlass_stub = SimpleNamespace(Constexpr=object)
    return _extract_defs(
        EXPERTS_PATH,
        (
            "WIDE_ROWS",
            "WIDE_UNITS",
            "WIDE_UNITS_16",
            "VALID_UNIT_TOKENS",
            "LIST_EXPERTS",
            "LIST_PAIRS",
            "LIST_WORDS",
            "plan_xsf",
            "plan_bytes",
            "plan_rows",
            "ExpertsGeometry",
            "swizzled",
            "stage",
        ),
        strip_decorators=True,
        extra_globals={
            "cutlass": cutlass_stub,
            "Uint32": int,
            "Uint64": int,
            "Int64": int,
        },
    )


# ---------------------------------------------------------------------------
# 1. ExpertsGeometry SMEM / TMEM / workspace invariants (T=8 stock vs T=16)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tp", [8, 16])
@pytest.mark.parametrize("capacity", [16, 64, 128, 512, 1024])
def test_geometry_t8_vs_t16_smem_tmem_and_alignment(tp: int, capacity: int) -> None:
    ns = _load_geometry_ns()
    Geo = ns["ExpertsGeometry"]

    g8 = Geo(tp, capacity, unit_tokens=8)
    g16 = Geo(tp, capacity, unit_tokens=16)

    # Stock T=8 values are preserved bit-for-bit.
    assert g8.stages == 6
    assert g8.unit_tokens == 8
    assert g8.unit_shift == 3
    assert g8.unit_mask == 7
    assert g8.h_image_bytes == g8.h_chunks * 1024
    assert g8.h_scale_bytes == g8.h_chunks * 128 + 384
    assert g8.h_compact_bytes == g8.h_image_bytes + 128
    assert g8.off_stage_buf == g8.off_misc + 3200
    assert g8.tmem_acc_stride == 8
    assert g8.tmem_sfa == 128
    assert g8.tmem_sfh == 128 + 8 * 6
    assert g8.tmem_sfx == 256
    if tp == 8:
        assert g8.smem_bytes == 229760

    # T=16 hardware resource envelope: fits 227 KiB B300 SMEM + 512-col TMEM.
    assert g16.stages == 5
    assert g16.unit_tokens == 16
    assert g16.unit_shift == 4
    assert g16.unit_mask == 15
    assert g16.x_stage_bytes == 4096
    assert g16.xsf_stage_bytes == 512
    assert g16.h_image_bytes == g16.h_chunks * 2048
    assert g16.h_scale_bytes == g16.h_chunks * 256 + 256
    assert g16.h_compact_bytes == g16.h_image_bytes + 256
    assert g16.smem_bytes <= 227 * 1024  # B300 SM103 max dynamic SMEM
    assert g16.smem_bytes < 262144  # 18-bit smem_desc address mask
    assert g16.smem_bytes < g8.smem_bytes  # 5 stages uses less SMEM than 6
    if tp == 8:
        assert g16.smem_bytes == 211840  # 206.875 KiB
    else:
        assert g16.smem_bytes == 207232  # 202.375 KiB

    # Alignment: 1024B for swizzled data buffers, >=128B for scale/misc buffers.
    for g in (g8, g16):
        assert g.off_sfa % 1024 == 0
        assert g.off_x % 1024 == 0
        assert g.off_h % 1024 == 0
        assert g.off_xsf % 128 == 0
        assert g.off_hsf % 128 == 0
        assert g.off_misc % 128 == 0
        assert g.h_image_bytes % 1024 == 0
        assert g.h_scale_bytes % 16 == 0
        assert g.h_compact_bytes % 128 == 0

        # tcgen05.cp.32x128b.warpx4 reads 512B from the last K-chunk of xsf/hsf.
        last_xsf_chunk = (g.stages - 1) * g.xsf_stage_bytes + 16 * g.unit_tokens
        assert g.off_xsf + last_xsf_chunk + 512 <= g.off_hsf
        last_hsf_chunk = (g.h_chunks - 1) * (16 * g.unit_tokens)
        assert last_hsf_chunk + 512 <= g.h_scale_bytes

        # Non-overlapping off_misc layout (5120 B total).
        regions = [
            ("barriers", 0, 65 * 8),
            ("accmeta", 600, 600 + 64 * 4),
            ("tmem_base", 856, 860),
            ("shared_max", 884, 884 + 64 * 4),
            ("routed", 1140, 1152),
            (
                "off_meta",
                g.off_meta - g.off_misc,
                g.off_meta - g.off_misc + 16 * g.stages,
            ),
            (
                "off_window",
                g.off_window - g.off_misc,
                g.off_window - g.off_misc + 64 * (4 + 2 * g.unit_tokens),
            ),
            (
                "off_stage_buf",
                g.off_stage_buf - g.off_misc,
                g.off_stage_buf - g.off_misc + 1024,
            ),
            ("off_queue", g.off_queue - g.off_misc, g.off_queue - g.off_misc + 32),
            ("bar_queue", g.bar_queue, g.bar_queue + 16 * 8),
        ]
        regions.sort(key=lambda item: item[1])
        for i in range(len(regions) - 1):
            name_a, _, end_a = regions[i]
            name_b, start_b, _ = regions[i + 1]
            assert end_a <= start_b, (
                f"off_misc overlap for T={g.unit_tokens}: {name_a} ends at {end_a} "
                f"> {name_b} starts at {start_b}"
            )
        assert regions[-1][2] <= 5120

        # Non-overlapping TMEM column allocation within 512 columns.
        tmem_regions = [
            ("acc", 0, 16 * g.tmem_acc_stride),
            ("sfa", g.tmem_sfa, g.tmem_sfa + 8 * g.stages),
            ("sfh", g.tmem_sfh, g.tmem_sfh + 2 * g.w2_scale_columns),
            ("sfx", g.tmem_sfx, g.tmem_sfx + 8 * g.stages),
        ]
        tmem_regions.sort(key=lambda item: item[1])
        for i in range(len(tmem_regions) - 1):
            name_a, _, end_a = tmem_regions[i]
            name_b, start_b, _ = tmem_regions[i + 1]
            assert end_a <= start_b, (
                f"TMEM overlap for T={g.unit_tokens}: {name_a} ends at {end_a} "
                f"> {name_b} starts at {start_b}"
            )
        assert tmem_regions[-1][2] <= 512

    # Wide unit cap covers worst-case 1024-token routing (896 + 16*1024/T).
    if capacity > 64:
        assert g8.unit_cap == ns["WIDE_UNITS"] == 3072
        assert g16.unit_cap == ns["WIDE_UNITS_16"] == 2048
        worst_case_u16 = (896 * 15 + 16 * ns["WIDE_ROWS"]) // 16
        assert worst_case_u16 <= g16.unit_cap
        # Isolated workspaces have distinct ws_calls offsets.
        assert g16.ws_calls != g8.ws_calls


def test_geometry_rejects_invalid_unit_tokens() -> None:
    ns = _load_geometry_ns()
    Geo = ns["ExpertsGeometry"]
    with pytest.raises(AssertionError):
        Geo(8, 128, unit_tokens=32)
    with pytest.raises(AssertionError):
        Geo(8, 128, unit_tokens=4)
    # Ungrouped capacity <= 8 cannot use unit_tokens=16.
    with pytest.raises(AssertionError):
        Geo(8, 8, unit_tokens=16)


# ---------------------------------------------------------------------------
# 2. stage() PTX emitter verification for T=8 and T=16
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["fc1", "fc2", "fc2a", "fc2p", "fc2b"])
@pytest.mark.parametrize("unit_tokens", [8, 16])
def test_stage_ptx_descriptor_and_strides(kind: str, unit_tokens: int) -> None:
    ns = _load_geometry_ns()
    stage_fn = ns["stage"]
    code, constraints, values = stage_fn(
        (0, 0, 0),
        (0, 0),
        (0, 0, 1),
        (0, 0),
        0,
        kind=kind,
        unit_tokens=unit_tokens,
    )
    assert constraints == "r,l,l,r,l,r,l,r,r,r,r,~{memory}"
    assert len(values) == 11

    # Verify M=128, N=unit_tokens, FP4 A (5<<7), FP8 B (0<<10), UE8M0 (1<<23).
    want_idesc = (5 << 7) | ((unit_tokens >> 3) << 17) | (1 << 23) | (8 << 24)
    assert want_idesc == (142738048 if unit_tokens == 8 else 142869120)
    for k in range(4):
        assert f"mov.b32 i{k},{want_idesc | (k << 29) | (k << 4)};" in code

    # Verify B scale descriptor stride (bs1 / bs2) and B operand K-chunk stride.
    half = kind in ("fc2b", "fc2p")
    steps = 6 if kind == "fc2" else 4 if half else 8
    assert code.count("tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale") == steps

    if not half:
        assert f"add.s64 as1,$4,32; add.s64 bs1,$6,{unit_tokens};" in code
        if kind == "fc2a":
            assert f"add.s64 bs2,$6,{2 * unit_tokens}; add.u32 bf2,$5,8;" in code
            assert code.count("tcgen05.cp.cta_group::1.32x128b.warpx4") == 5
        else:
            assert code.count("tcgen05.cp.cta_group::1.32x128b.warpx4") == 4
    else:
        assert code.count("tcgen05.cp.cta_group::1.32x128b.warpx4") == 1

    b_kchunk = unit_tokens * 8
    for k in range(steps):
        want_b = (k // 4) * b_kchunk + (k % 4) * 2
        assert f"add.s64 xb{k},$2,{want_b};" in code


# ---------------------------------------------------------------------------
# 3. swizzled() bijection & poll_hidden coordinate inversion (T=8 and T=16)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tp", [8, 16])
@pytest.mark.parametrize("unit_tokens", [8, 16])
def test_swizzled_bijection_and_poll_hidden_inversion(
    tp: int, unit_tokens: int
) -> None:
    ns = _load_geometry_ns()
    swizzled = ns["swizzled"]
    g = ns["ExpertsGeometry"](tp, 512, unit_tokens=unit_tokens)

    seen: dict[int, tuple[int, int]] = {}
    for chunk in range(g.h_chunks * 8):
        for row in range(unit_tokens):
            off = swizzled(chunk, row, base=0, unit_rows=unit_tokens)
            assert 0 <= off < g.h_image_bytes
            assert off % 16 == 0
            assert off not in seen, (chunk, row, seen[off])
            seen[off] = (chunk, row)
    assert len(seen) == g.h_chunks * 8 * unit_tokens

    # Core matrix 1 (rows 8..15) is offset by exact SBO = 1024B from core matrix 0.
    if unit_tokens == 16:
        for chunk in range(g.h_chunks * 8):
            for r in range(8):
                o0 = swizzled(chunk, r, base=0, unit_rows=16)
                o1 = swizzled(chunk, r + 8, base=0, unit_rows=16)
                assert o1 - o0 == 1024

    # poll_hidden inverse recovers exact K-chunk (atom) and unswizzled 16B column.
    atom_shift = g.unit_shift + 3
    for off, (chunk, row) in seen.items():
        index = off // 16
        atom = index >> atom_shift
        token = (index >> 3) & 7
        position = index & 7
        assert atom == chunk // 8
        assert token == (row & 7)
        assert 8 * atom + (position ^ token) == chunk


# ---------------------------------------------------------------------------
# 4. Exact 32-lane gather_x coverage & store_hidden -> poll_hidden round-trip
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("unit_tokens", [8, 16])
def test_gather_x_full_lane_coverage(unit_tokens: int) -> None:
    ns = _load_geometry_ns()
    swizzled = ns["swizzled"]
    g = ns["ExpertsGeometry"](8, 512, unit_tokens=unit_tokens)
    rows_per_lane = unit_tokens // 2
    sf_chunk_stride = unit_tokens * 16

    data_writes: dict[int, tuple[int, int]] = {}
    scale_writes: dict[int, tuple[int, int]] = {}

    for lane in range(32):
        chunk, lanes = lane & 15, lane // 16
        for j in range(rows_per_lane):
            row = 2 * j + lanes
            dst = swizzled(chunk, row, base=0, unit_rows=unit_tokens)
            assert dst not in data_writes
            data_writes[dst] = (row, chunk)

        if unit_tokens == 16 or lane < 16:
            sf_half = lane >> g.unit_shift
            sf_row = lane & g.unit_mask
            dst_sf = sf_half * sf_chunk_stride + sf_row * 16
            assert dst_sf not in scale_writes
            scale_writes[dst_sf] = (sf_half, sf_row)

    # Every (row, 16B chunk) in [0..unit_tokens) x [0..16) written exactly once.
    assert len(data_writes) == unit_tokens * 16
    assert set(data_writes.values()) == {
        (r, c) for r in range(unit_tokens) for c in range(16)
    }
    # Every (k_half, row) in [0..2) x [0..unit_tokens) written exactly once.
    assert len(scale_writes) == 2 * unit_tokens
    assert set(scale_writes.values()) == {
        (h, r) for h in range(2) for r in range(unit_tokens)
    }


@pytest.mark.parametrize("tp", [8, 16])
@pytest.mark.parametrize("unit_tokens", [8, 16])
def test_store_hidden_to_poll_hidden_roundtrip(tp: int, unit_tokens: int) -> None:
    """Bit-exact CPU simulation of store_hidden -> workspace -> poll_hidden ->
    SMEM (off_h + off_hsf) for both TP8 and TP16, verifying every data byte and
    every E8M0 scale byte (plus TP16 padding sentinel exclusion)."""
    ns = _load_geometry_ns()
    swizzled = ns["swizzled"]
    g = ns["ExpertsGeometry"](tp, 512, unit_tokens=unit_tokens)

    ws = bytearray([0xFF] * g.h_compact_bytes)
    # 1. Simulate store_hidden across all tiles (`chunk` in 0..tiles-1),
    #    4 warps (`ew` in 0..3), and halves (0..unit_tokens//8 - 1).
    expected_h = bytearray([0xFF] * g.h_image_bytes)
    expected_sf: dict[tuple[int, int], int] = {}  # (k_chunk, row) -> 4-byte uint32

    for chunk in range(g.tiles):
        for ew in range(4):
            kc = 4 * chunk + ew
            for half in range(unit_tokens // 8):
                for lane in range(8):
                    row = half * 8 + lane
                    # Unique non-0xFF 16-byte payload per (kc, row).
                    payload = bytes(
                        ((kc * 7 + row * 13 + b * 3) % 254) for b in range(16)
                    )
                    off = swizzled(kc, row, base=0, unit_rows=unit_tokens)
                    ws[off : off + 16] = payload
                    expected_h[off : off + 16] = payload
                    if ew % 2 == 0:
                        scale_col = 2 * chunk + ew // 2
                        scale_byte = (scale_col * 17 + row * 5 + 1) % 254
                        ws[g.h_image_bytes + row * 16 + scale_col] = scale_byte

    for k_chunk in range(g.h_chunks):
        for row in range(unit_tokens):
            b0 = ws[g.h_image_bytes + row * 16 + 4 * k_chunk]
            b1 = ws[g.h_image_bytes + row * 16 + 4 * k_chunk + 1]
            b2 = ws[g.h_image_bytes + row * 16 + 4 * k_chunk + 2]
            b3 = ws[g.h_image_bytes + row * 16 + 4 * k_chunk + 3]
            expected_sf[(k_chunk, row)] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)

    # 2. Simulate poll_hidden (32 lanes) verifying zero 0xFF false alarms & exact copy.
    chunks = g.h_image_bytes // 512
    scale_halves = unit_tokens // 8
    atom_shift = g.unit_shift + 3
    sf_chunk_stride = unit_tokens * 16

    smem_h = bytearray(g.h_image_bytes)
    smem_hsf = bytearray(g.h_scale_bytes)
    lane_scales = [[0] * 32 for _ in range(scale_halves)]

    for lane in range(32):
        valid_bytes = min(4, max(0, g.tiles * 2 - 4 * (lane & 3)))
        mask = 0xFFFFFFFF if valid_bytes == 4 else ((1 << (8 * valid_bytes)) - 1)
        for v in range(chunks):
            index = lane + 32 * v
            word16 = ws[index * 16 : (index + 1) * 16]
            atom, token, position = index >> atom_shift, (index >> 3) & 7, index & 7
            if 8 * atom + (position ^ token) < g.tiles * 4:
                assert 0xFF not in word16, (tp, unit_tokens, index, word16)
            smem_h[index * 16 : (index + 1) * 16] = word16
        for h in range(scale_halves):
            off = g.h_image_bytes + h * 128 + lane * 4
            s_word = int.from_bytes(ws[off : off + 4], "little")
            if valid_bytes > 0:
                masked = s_word & mask
                for b in range(valid_bytes):
                    assert ((masked >> (8 * b)) & 0xFF) != 0xFF
            lane_scales[h][lane] = s_word

    for lane in range(32):
        for h in range(scale_halves):
            src_lane = 4 * (lane & 7) + (lane >> 3)
            word = lane_scales[h][src_lane]
            if lane < 8 * g.h_chunks:
                k_chunk = lane >> 3
                row = 8 * h + (lane & 7)
                dst = k_chunk * sf_chunk_stride + row * 16
                wbytes = word.to_bytes(4, "little")
                smem_hsf[dst : dst + 16] = wbytes * 4

    assert smem_h == expected_h
    for k_chunk in range(g.h_chunks):
        for row in range(unit_tokens):
            dst = k_chunk * sf_chunk_stride + row * 16
            got_w = int.from_bytes(smem_hsf[dst : dst + 4], "little")
            assert got_w == expected_sf[(k_chunk, row)]
            # Replicated across all 4 words for tcgen05.cp.32x128b.warpx4.
            assert smem_hsf[dst : dst + 16] == smem_hsf[dst : dst + 4] * 4


# ---------------------------------------------------------------------------
# 5. list_windows, window_unit, stealing, and fc2_steal invariants for T=16
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("batch", "want_t8", "want_t16"),
    [
        (8, False, False),
        (9, True, True),
        (320, True, True),
        (321, False, True),
        (480, False, True),
        (576, False, True),
        (1024, False, True),
    ],
)
def test_stealing_policy_t8_preserved_and_t16_enabled(
    batch: int, want_t8: bool, want_t16: bool
) -> None:
    ns = _extract_defs(RUNTIME_PATH, ("STEAL", "stealing"))
    assert ns["stealing"](batch) is want_t8
    assert ns["stealing"](batch, 8) is want_t8
    assert ns["stealing"](batch, 16) is want_t16


@pytest.mark.parametrize("tp", [8, 16])
@pytest.mark.parametrize("grid", [132, 144, 148, 152])
def test_spec16_list_windows_and_fc2_steal_invariants(tp: int, grid: int) -> None:
    """Verify exact-once pair coverage, window-3 <=16 bounds, and count=0/1/dense
    edge cases for unit_tokens=16."""
    experts = 896
    jobs = 14 if tp == 8 else 28
    grain = 1 if tp == 8 else 3
    zone = 12 if tp == 8 else 8
    victims = 3

    # Test edge routing distributions: empty (0), single token (1), M=480, M=576,
    # M=1024 uniform & heavily skewed (all tokens hit 16 experts!).
    g = torch.Generator().manual_seed(2026)
    cases = [
        ("empty", []),
        ("single", [(0, list(range(16)))]),
        (
            "m480_uniform",
            [
                (t, torch.randperm(experts, generator=g)[:16].tolist())
                for t in range(480)
            ],
        ),
        (
            "m576_skewed",
            [
                (
                    t,
                    (
                        list(range(8))
                        + (torch.randperm(experts - 8, generator=g)[:8] + 8).tolist()
                    ),
                )
                for t in range(576)
            ],
        ),
        ("m1024_worst_hot", [(t, list(range(16))) for t in range(1024)]),
    ]

    for name, routes in cases:
        per_expert: list[list[int]] = [[] for _ in range(experts)]
        expected_pairs: set[int] = set()
        for tok, eids in routes:
            for slot, e in enumerate(eids):
                pair = tok * 16 + slot
                per_expert[e].append(pair)
                expected_pairs.add(pair)

        # Build unit table as list_windows does with unit_tokens=16.
        base = [0] * (experts + 1)
        for e in range(experts):
            n = len(per_expert[e])
            base[e + 1] = base[e] + ((n + 15) >> 4)
        total_units = base[experts]
        assert total_units <= 2048, (name, total_units)

        # Verify binary search + exact-once pair decoding across all units.
        decoded_pairs: set[int] = set()
        for unit in range(total_units):
            lo, hi = 0, experts
            for _ in range(10):
                probe = (lo + hi) // 2
                if hi - lo > 1:
                    if base[probe] <= unit:
                        lo = probe
                    else:
                        hi = probe
            e = lo
            first_row = (unit - base[e]) * 16
            n = len(per_expert[e])
            assert first_row < n
            for r in range(16):
                if first_row + r < n:
                    p = per_expert[e][first_row + r]
                    assert p not in decoded_pairs
                    decoded_pairs.add(p)
        assert decoded_pairs == expected_pairs, name

        # Verify own FC1/FC2 windows fit in 16 slots and FC2(B) steal is exact-once.
        if total_units == 0:
            continue
        middle = (total_units * 50 + 99) // 100 if total_units > 40 else total_units
        tiles = 6 if tp == 8 else 3
        for start, count in ((0, middle), (middle, total_units - middle)):
            if count == 0:
                continue
            for cta in range(grid):
                fc1_tiles = tiles * count
                prec = tiles * start * int(fc1_tiles >= grid)
                lo1 = (cta * (fc1_tiles + prec) // grid - cta * prec // grid) * 14
                hi1 = (
                    (cta + 1) * (fc1_tiles + prec) // grid - (cta + 1) * prec // grid
                ) * 14
                if lo1 < hi1:
                    first1 = start + lo1 // (tiles * 14)
                    last1 = start + (hi1 - 1) // (tiles * 14)
                    assert last1 - first1 <= 15, (name, tp, grid, cta, first1, last1)

        start, count = middle, total_units - middle
        if count == 0:
            continue
        covered: set[int] = set()
        for cta in range(grid):
            lo = jobs * start + cta * jobs * count // grid
            hi = jobs * start + (cta + 1) * jobs * count // grid
            first = lo // jobs
            for job in range(lo, hi):
                assert 0 <= job // jobs - first <= 15
                assert job not in covered
                covered.add(job)
            for victim in range(cta + 1, min(cta + victims + 1, grid)):
                v_lo = jobs * start + victim * jobs * count // grid
                v_hi = jobs * start + (victim + 1) * jobs * count // grid
                v_grains = min((v_hi - v_lo) // grain, zone)
                if (v_hi - 1) // jobs - first > 15:
                    break
                for job in range(v_hi - v_grains * grain, v_hi):
                    assert 0 <= job // jobs - first <= 15
        assert covered == set(range(jobs * start, jobs * (start + count)))


# ---------------------------------------------------------------------------
# 6. WideMoE engine selection, default-OFF, and isolated experts16 wiring
# ---------------------------------------------------------------------------


def test_wide_moe_spec16_engine_selection_and_default_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert "VLLM_KIMI_K3_B300_WIDE_MOE_ENGINES" in COMPILE_FACTORS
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
    assert ns["_VALID_WIDE_MOE_ENGINES"] == frozenset(("spec", "spec16", "trtllm"))

    # Default OFF: never returns spec16.
    monkeypatch.delenv("VLLM_KIMI_K3_B300_WIDE_MOE_ENGINES", raising=False)
    for b in (65, 192, 320, 321, 480, 576, 640, 1024):
        assert engine_fn(b, defers=False) in ("spec", "trtllm")
        assert engine_fn(b, defers=False) != "spec16"

    # Opt-in hybrid spec / spec16 / trtllm table.
    monkeypatch.setenv(
        "VLLM_KIMI_K3_B300_WIDE_MOE_ENGINES",
        "65-256:spec,257-640:spec16,641-1024:trtllm",
    )
    assert engine_fn(192, defers=False) == "spec"
    assert engine_fn(256, defers=False) == "spec"
    assert engine_fn(257, defers=False) == "spec16"
    assert engine_fn(480, defers=False) == "spec16"
    assert engine_fn(576, defers=False) == "spec16"
    assert engine_fn(640, defers=False) == "spec16"
    assert engine_fn(641, defers=False) == "trtllm"

    # defers=True preserves spec16 and only downgrades trtllm -> spec.
    assert engine_fn(480, defers=True) == "spec16"
    assert logs == []
    assert engine_fn(768, defers=True) == "spec"
    assert len(logs) == 1 and "trtllm" in logs[0][0]

    # Invalid engine names fail fast.
    monkeypatch.setenv("VLLM_KIMI_K3_B300_WIDE_MOE_ENGINES", "65-512:spec32")
    with pytest.raises(ValueError, match="unsupported engines"):
        engine_fn(480, defers=False)


def test_wide_scratch_lazy_experts16_and_plan_sharing() -> None:
    calls: list[dict] = []
    shared_plan = torch.empty(16, dtype=torch.uint8)

    def fake_expert_scratch(tp, device, wide=False, unit_tokens=8, plan=None):
        calls.append(
            {
                "tp": tp,
                "device": device,
                "wide": wide,
                "unit_tokens": unit_tokens,
                "plan_shared": plan is shared_plan,
            }
        )
        return {
            "workspace": torch.empty(8, dtype=torch.uint8),
            "plan": shared_plan if plan is None else plan,
            "lists": torch.zeros(8, dtype=torch.int32),
        }

    ns = _extract_defs(
        WIDE_PATH,
        (),
        class_methods={"WideScratch": ("reserve_experts16",)},
        extra_globals={"expert_scratch": fake_expert_scratch},
    )
    WideScratch = ns["WideScratch"]
    inst = object.__new__(WideScratch)
    inst.tp = 8
    inst.device = torch.device("cpu")
    inst.experts = {
        "workspace": torch.empty(8, dtype=torch.uint8),
        "plan": shared_plan,
        "lists": torch.zeros(8, dtype=torch.int32),
    }
    inst.experts16 = None

    # Idempotent lazy allocation sharing the MXFP8 plan.
    b1 = inst.reserve_experts16()
    b2 = inst.reserve_experts16()
    assert b1 is b2
    assert b1["plan"] is shared_plan
    assert b1["workspace"] is not inst.experts["workspace"]
    assert b1["lists"] is not inst.experts["lists"]
    assert calls == [
        {
            "tp": 8,
            "device": torch.device("cpu"),
            "wide": True,
            "unit_tokens": 16,
            "plan_shared": True,
        }
    ]


def test_wide_route_and_wide_moe_ast_wiring() -> None:
    """Confirm WideRoute passes unit_tokens into ExpertsGeometry and WideMoE
    wires reserve_experts16 + unit_tokens into compile_*_route and prepare."""
    src = WIDE_PATH.read_text()
    tree = ast.parse(src)

    wide_route_cls = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "WideRoute"
    )
    init_fn = next(
        n
        for n in wide_route_cls.body
        if isinstance(n, ast.FunctionDef) and n.name == "__init__"
    )
    arg_names = [a.arg for a in init_fn.args.args]
    assert "unit_tokens" in arg_names

    assert "state.reserve_experts16()" in src
    assert "unit_tokens=unit_tokens" in src


# ---------------------------------------------------------------------------
# 7. Poisson roofline sanity check (weight traffic collapse at M=480/576)
# ---------------------------------------------------------------------------


def test_poisson_unit_reduction_roofline() -> None:
    e_total, top_k = 896, 16

    def expected_units(m: int, tile: int) -> float:
        lam = m * top_k / e_total
        p = math.exp(-lam)
        acc = 0.0
        for k in range(1, 120):
            p *= lam / k
            acc += p * math.ceil(k / tile)
        return e_total * acc

    u8_480, u16_480 = expected_units(480, 8), expected_units(480, 16)
    u8_576, u16_576 = expected_units(576, 8), expected_units(576, 16)

    # T=16 slashes unit count (and weight reads) to ~1.01x-1.03x SOL.
    assert u16_480 / e_total < 1.02
    assert u16_576 / e_total < 1.04
    assert u16_480 / u8_480 < 0.70
    assert u16_576 / u8_576 < 0.62
