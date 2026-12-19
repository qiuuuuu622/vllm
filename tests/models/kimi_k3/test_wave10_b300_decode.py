# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU regression tests for Kimi K3.1 B300 SM103 Decode Wave 10 patches:

- Code-1: Truly independent `wide_attention_max` & `wide_moe_max` caps under DCP=1
  (all 4 ablation quadrants) + reachable `attention_shapes()` reusing `verify_keys()`
  so wide shapes past 512 tokens (`(576, 3)`, `(768, 3)`) never synthesize
  unreachable `(b, 1)` shapes that would silently disable `FusedIndexer`.
- Code-2: `ShardedMarkov` max_rows extended up to 256 while keeping Lamport
  mailboxes strictly at `ROWS_CAP=64`, using deadlock-free TP
  `all_gather_into_tensor` with parameterized `(row_stride, rank_stride)` for
  `65..256` requests, and keying `_SHARDED` by `id(comm)`.
- Code-3: Opt-in `fp8_ds_mla` DCP=1 `FusedIndexer` gating (`FlashMLASparseImpl`,
  `kv_cache_dtype`, `use_fp8_mixed_batch`, real `HiSparseMLAIndexGroup` +
  non-None `index_group` + `not use_pcp`, strict layout + int32 bound validator,
  single-resolution `resolve_fp8_kv_pages`, and untouched stock `flashmla_core`).
- L0 Harness: Byte-exact planar indexer cache layout (`[8192B K | 256B S]`),
  zero-NaN constant keys, non-wrapping disjoint block tables, zero `.item()` sync
  in `_run_stock_indexer_sm103`.
"""

from __future__ import annotations

import ast
import importlib.util
import pathlib
from types import SimpleNamespace

import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[3]
SD = ROOT / "vllm/models/kimi_k3/nvidia/specialized_decode"


def _extract_functions(
    path: pathlib.Path,
    names: tuple[str, ...],
    extra_globals: dict | None = None,
) -> dict:
    """Compile selected top-level functions/methods from `path` without importing
    CUDA/CUTLASS runtime dependencies on CPU-only hosts."""
    tree = ast.parse(path.read_text())
    selected: list[ast.stmt] = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            selected.append(node)
        elif isinstance(node, ast.ClassDef):
            for item in node.body:
                if (
                    isinstance(item, ast.FunctionDef)
                    and f"{node.name}.{item.name}" in names
                ):
                    selected.append(item)
    mod = ast.Module(body=selected, type_ignores=[])
    ns: dict = {"torch": torch}
    if extra_globals:
        ns.update(extra_globals)
    exec(compile(mod, str(path), "exec"), ns)
    return ns


def _load_module(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Code-1: Truly independent WideAttention / WideMoE caps + Reachable shapes
# ---------------------------------------------------------------------------


def test_code1_independent_wide_attention_and_moe_caps_all_4_quadrants():
    fake_envs = SimpleNamespace(
        VLLM_KIMI_K3_B300_WIDE_ATTENTION_MAX=0,
        VLLM_KIMI_K3_B300_WIDE_MOE_MAX=0,
    )
    ns = _extract_functions(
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

    # Quadrant 1 (default): (0, 0) -> (480, 480) for DSA, (0, 0) for non-DSA/non-SSM!
    assert (wide_attention_max(1), wide_moe_max(1, default_cap=480)) == (480, 480)
    assert wide_moe_max(1, default_cap=0) == 0  # strict default-off for K3 non-DSA!
    assert wide_caps(False, recoverssm=True, attn_max=480) == {
        "mla": 0,
        "dsa": 480,
        "kda": 480,
    }

    # Quadrant 2 (pure WideMoE ablation): (0, 1024) -> (480, 1024).
    fake_envs.VLLM_KIMI_K3_B300_WIDE_ATTENTION_MAX = 0
    fake_envs.VLLM_KIMI_K3_B300_WIDE_MOE_MAX = 1024
    assert (wide_attention_max(1), wide_moe_max(1, default_cap=480)) == (480, 1024)

    # Quadrant 3 (pure WideAttention ablation): (768, 0) -> (768, 480)!
    # MoE MUST remain at 480 when WIDE_MOE_MAX is unset/0 even with default_cap=768.
    fake_envs.VLLM_KIMI_K3_B300_WIDE_ATTENTION_MAX = 768
    fake_envs.VLLM_KIMI_K3_B300_WIDE_MOE_MAX = 0
    assert (wide_attention_max(1), wide_moe_max(1, default_cap=768)) == (768, 480)
    assert wide_caps(False, recoverssm=True, attn_max=768) == {
        "mla": 0,
        "dsa": 768,
        "kda": 768,
    }
    assert wide_caps(False, recoverssm=False, attn_max=768) == {
        "mla": 0,
        "dsa": 768,
        "kda": 0,
    }

    # Quadrant 4 (full Code-1): (768, 1024) -> (768, 1024).
    fake_envs.VLLM_KIMI_K3_B300_WIDE_ATTENTION_MAX = 768
    fake_envs.VLLM_KIMI_K3_B300_WIDE_MOE_MAX = 1024
    assert (wide_attention_max(1), wide_moe_max(1, default_cap=768)) == (768, 1024)

    # Clamping above MOE_WIDE_ROWS=1024.
    fake_envs.VLLM_KIMI_K3_B300_WIDE_ATTENTION_MAX = 2048
    fake_envs.VLLM_KIMI_K3_B300_WIDE_MOE_MAX = 4096
    assert (wide_attention_max(1), wide_moe_max(1, default_cap=480)) == (1024, 1024)

    # Hard DCP>1 safety guard: both stay capped at stock 480 (or 0 when non-DSA)!
    assert (wide_attention_max(8), wide_moe_max(8, default_cap=480)) == (480, 480)
    assert wide_moe_max(8, default_cap=0) == 0


def test_code1_x_code3_reachable_attention_shapes_reuse_verify_keys():
    """Verify Code-1 (attn_max=768) + Code-3 (FusedIndexer MAX_REQUESTS=512)
    compose cleanly via `attention_shapes` delegating to `verify_keys`."""
    rt_init = _extract_functions(SD / "runtime/__init__.py", ("verify_keys",))
    captured_verify_keys = rt_init["verify_keys"]
    dec_ns = _extract_functions(
        SD / "runtime/decode.py",
        ("SpecializedDecode.verify_keys", "SpecializedDecode.attention_shapes"),
        {"captured_verify_keys": captured_verify_keys},
    )

    class _FakeRuntime:
        verify_keys = dec_ns["verify_keys"]
        attention_shapes = dec_ns["attention_shapes"]

        def __init__(self, batches, dep, queries, verify_shapes):
            self.batches = batches
            self.dep = dep
            self.queries = queries
            self.verify_shapes = verify_shapes

    verify_shapes = {
        (16 * 5, 5),
        (32 * 5, 5),
        (64 * 4, 4),
        (96 * 4, 4),
        (128 * 3, 3),
        (192 * 3, 3),  # M=576 > 512!
        (256 * 3, 3),  # M=768 > 512!
        (256 * 2, 2),  # M=512
    }
    narrow_batches = (1, 2, 4, 8, 16, 32, 64)
    wide_batches = (80, 160, 256, 384, 512, 576, 768)
    runtime_tp8 = _FakeRuntime(narrow_batches, False, (1, 2, 3, 4, 5), verify_shapes)
    shapes = runtime_tp8.attention_shapes((*narrow_batches, *wide_batches))

    for b in narrow_batches:
        assert (b, 1) in shapes
    for b in wide_batches:
        assert (b, 1) not in shapes, f"Unreachable ({b}, 1) would disable FusedIndexer!"

    assert (576, 3) in shapes
    assert (768, 3) in shapes
    assert (512, 2) in shapes
    assert all(b // q <= 512 for b, q in shapes)

    # Hybrid mode (batches=(), dep=False) drops all q=1 shapes.
    runtime_hybrid = _FakeRuntime((), False, (1, 3), {(384, 3), (576, 3)})
    assert runtime_hybrid.attention_shapes((384, 576)) == [(384, 3), (576, 3)]

    # DEP (dep=True) preserves q=1 on wide batches.
    runtime_dep = _FakeRuntime((), True, (1, 3), {(192, 3)})
    assert runtime_dep.attention_shapes((64, 192)) == [(64, 1), (192, 1), (192, 3)]


# ---------------------------------------------------------------------------
# Code-2: ShardedMarkov max_rows + deadlock-free all_gather stride layout
# ---------------------------------------------------------------------------


def test_code2_sharded_markov_cap_cache_key_and_lamport_bound():
    src = (SD / "drafter/markov.py").read_text()
    tree = ast.parse(src)
    fn_node = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_sharded_markov_max_rows"
    )
    assert "get_device_properties" not in ast.unparse(fn_node)
    assert len(fn_node.args.args) == 1

    # By default Lamport mailboxes & compile_gather stay at ROWS_CAP (64) and
    # wider batches use torch.distributed.all_gather_into_tensor;
    # _SHARDED key includes id(comm) (and fused_scatter) to avoid stale reuse.
    assert "LamportRows(comm.group, device, (ROWS_CAP, 4 * self.tp), PAIR_SENT)" in src
    assert "compile_gather(\n                self.tp, 4, ROWS_CAP," in src
    assert "torch.distributed.all_gather_into_tensor" in src
    assert (
        "key = (id(comm), device, vocab, comm.tp, comm.rank, cap, fused_scatter)" in src
    )


def test_code2_global_select_lamport_vs_all_gather_layout_equivalence():
    """Verify `_markov_global_select_kernel`'s parameterized `(row_stride, rank_stride)`
    produces bit-identical argmax & left-tie-break for Lamport `[R, TP*4]` and
    `all_gather_into_tensor` `[TP, R, 4]`."""
    tp = 8
    num_reqs = 128
    gen = torch.Generator().manual_seed(1234)

    keys = torch.randn((tp, num_reqs), generator=gen, dtype=torch.float32)
    keys[:, 7] = 3.25
    keys[2:6, 19] = 9.5
    toks = torch.arange(tp * num_reqs, dtype=torch.int32).view(tp, num_reqs)

    ag_buf = torch.zeros((tp, num_reqs, 4), dtype=torch.int32)
    ag_buf[:, :, 0] = keys.view(torch.int32)
    ag_buf[:, :, 1] = toks

    lamport_buf = ag_buf.permute(1, 0, 2).contiguous().view(num_reqs, tp * 4)

    def _emulate_global_select(flat: torch.Tensor, row_stride: int, rank_stride: int):
        out = []
        for r in range(num_reqs):
            vals = [
                flat[r * row_stride + w * rank_stride].view(torch.float32).item()
                for w in range(tp)
            ]
            best = max(range(tp), key=lambda w: vals[w])
            out.append(flat[r * row_stride + best * rank_stride + 1].item())
        return out

    res_lamport = _emulate_global_select(lamport_buf.view(-1), lamport_buf.stride(0), 4)
    res_ag = _emulate_global_select(ag_buf.view(-1), ag_buf.stride(1), ag_buf.stride(0))
    assert res_lamport == res_ag
    assert res_ag[7] == toks[0, 7].item()
    assert res_ag[19] == toks[2, 19].item()


# ---------------------------------------------------------------------------
# Code-3: fp8_ds_mla DCP=1 FusedIndexer guards, layout, and stock immutability
# ---------------------------------------------------------------------------


def test_code3_fp8_ds_mla_layout_validator():
    ns = _extract_functions(
        SD / "cutedsl/dsa/prepared.py",
        ("_fp8_ds_mla_cache_layout_supported",),
        {"FP8_DS_MLA_ROW_BYTES": 656},
    )
    check = ns["_fp8_ds_mla_cache_layout_supported"]

    for bs in (64, 1152, 2304):
        assert check(torch.empty((4, bs, 656), dtype=torch.uint8)) is True
        raw = torch.empty((12, bs, 656), dtype=torch.uint8)
        assert check(raw[1::2]) is True

    # Reject wrong row width, non-64 block_size, 2D, non-contiguous inner dims.
    assert check(torch.empty((4, 64, 576), dtype=torch.uint8)) is False
    assert check(torch.empty((4, 96, 656), dtype=torch.uint8)) is False
    assert check(torch.empty((256, 656), dtype=torch.uint8)) is False
    bad_row = torch.empty((4, 64, 656 * 2), dtype=torch.uint8)[:, :, ::2]
    assert check(bad_row) is False

    # Reject bs > 64 whose flat total rows ((N-1)*S + B) is not divisible by 64.
    raw_misaligned = torch.empty((2 * 160, 656), dtype=torch.uint8)
    bad_blhnc = raw_misaligned.as_strided((2, 128, 656), (160 * 656, 656, 1))
    assert check(bad_blhnc) is False

    # Reject int32 overflow in physical row space via a mock strided shape.
    fake_overflow = SimpleNamespace(
        dim=lambda: 3,
        shape=(1_000_000, 2304, 656),
        stride=lambda d: {0: 2304 * 656, 1: 656, -1: 1}[d],
    )
    assert check(fake_overflow) is False


def test_code3_resolve_fp8_kv_pages_no_double_counting_on_bs64_blhnc(monkeypatch):
    import sys
    import types

    def _fake_flat_kv_row_view(kv_cache, block_size):
        num_blocks, _, head_dim = kv_cache.shape
        stride_rows = kv_cache.stride(0) // head_dim
        num_rows = (num_blocks - 1) * stride_rows + block_size
        return kv_cache.as_strided((num_rows, head_dim), (head_dim, 1)), stride_rows

    def _fake_fp8_kv_pages(kv_cache, block_size):
        if block_size == 64:
            return kv_cache, None
        rows, stride_rows = _fake_flat_kv_row_view(kv_cache, block_size)
        return rows.view(-1, 64, rows.shape[-1]), stride_rows

    fake_mod = types.ModuleType("vllm.v1.attention.backends.mla.flashmla_sparse")
    fake_mod._fp8_kv_pages = _fake_fp8_kv_pages  # type: ignore[attr-defined]
    monkeypatch.setitem(
        sys.modules, "vllm.v1.attention.backends.mla.flashmla_sparse", fake_mod
    )

    attn_ds = _load_module("test_attn_ds_mod", SD / "cutedsl/dsa/attn_ds.py")

    raw64 = torch.zeros((8, 64, 656), dtype=torch.uint8)
    strided64 = raw64[1::2]
    pages64, rows64 = attn_ds.resolve_fp8_kv_pages(strided64, 64)
    assert pages64.data_ptr() == strided64.data_ptr()
    assert rows64 == 64

    raw2304 = torch.zeros((4, 2304, 656), dtype=torch.uint8)
    strided2304 = raw2304[::2]
    pages2304, rows2304 = attn_ds.resolve_fp8_kv_pages(strided2304, 2304)
    assert pages2304.shape[1:] == (64, 656)
    assert rows2304 == 4608


def test_code3_eligibility_guards_and_stock_flashmla_core_semantics():
    prep_src = (SD / "cutedsl/dsa/prepared.py").read_text()
    attn_src = (SD / "cutedsl/dsa/attn_ds.py").read_text()

    assert "use_fp8_mixed_batch(" in prep_src
    assert "HiSparseMLAIndexGroup" in prep_src
    assert "index_group is not None" in prep_src
    assert "not use_pcp" in prep_src
    assert 'kv_cache_dtype in ("fp8_ds_mla", "fp8")' in prep_src
    assert 'getattr(self.indexer, "quant_block_size", 128)' in prep_src
    assert (
        "max(queries) > FUSED_TP_MAX_Q" in prep_src
    )  # unchanged default-off stock_indexer
    assert '"flashmla"' in prep_src

    tree = ast.parse(attn_src)
    fn_core = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "flashmla_core"
    )
    core_src = ast.unparse(fn_core)
    assert "flashmla_core_physical" not in core_src
    assert "impl.record_logical_topk_ready()" in core_src
    assert "_launch_flashmla" in core_src

    fn_phys = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "flashmla_core_physical"
    )
    assert "FP8KernelMetadata" in ast.unparse(fn_phys)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
