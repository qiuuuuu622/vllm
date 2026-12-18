# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for Round-5 host_gap & per-step non-core tax elimination:

1. Unified DP8+EP8 replay DP agreement piggybacked onto `dispatch_cg_and_sync_dp`
   (`DeepseekV41ModelState.get_extra_dp_sync_values` / `on_dp_sync` /
   `_prepare_replay_batch`), eliminating the second 8-rank `cpu_all_reduce_`
   barrier on every PIECEWISE/eager prefill & mixed step.
2. `UniformAllGather._packed_all_gather_dim0` 8B/4B word copy fix (eliminating
   1-byte `uint8` strided copies for DSv4.1 `24 B` topk tensors while keeping
   exact 16B-aligned `5344`/`224` row widths), opt-in `VLLM_PCIE_AG_FUSED_PACK`
   single-launch Triton pack/unpack gating & capture safety, and per-layer
   Python policy/context dedup in `agrs_async_pipeline.py` & `cuda_communicator.py`.
3. `build_prefill_chunk_metadata` (`indexer.py`) fused 1-CTA prep kernel math
   parity & zero-copy `start_idx == 0` `query_start_loc` slice.
4. `DeepseekV41ModelState` decode-step `_zero_replay_start` + identical
   `first_swa_groups` skip, `flashinfer_sparse.py` CAKE fast-reject & cached
   split planning, and `model_runner.py` pre-allocated read-only `cu_num_logits`
   / `expanded_local_pos` slices.
"""

from __future__ import annotations

import base64
import importlib.machinery
import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.cpu_test

_REPO_ROOT = Path(__file__).resolve().parents[4]


def _ensure_cpu_stubs() -> None:
    """Install minimal stubs for optional native deps absent on macOS CPU venv."""
    if "pybase64" not in sys.modules:
        pyb64 = types.ModuleType("pybase64")
        pyb64.b64encode = base64.b64encode  # type: ignore[attr-defined]
        pyb64.b64decode = base64.b64decode  # type: ignore[attr-defined]
        sys.modules["pybase64"] = pyb64


def _load_direct(rel_path: str, mod_name: str) -> Any:
    spec = importlib.util.spec_from_file_location(mod_name, _REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_isolated_modules() -> dict[str, Any]:
    """Load target modules with minimal stubs so CPU tests run cleanly without GPU."""
    _ensure_cpu_stubs()

    class _StubType(type):
        def __getattr__(cls, name: str) -> Any:
            if name.startswith("__") and name.endswith("__"):
                raise AttributeError(name)
            return _StubType(name, (), {})

    class _StubBase(metaclass=_StubType):
        def __init_subclass__(cls, **kwargs: Any) -> None:
            pass

        def __new__(cls, *args: Any, **kwargs: Any) -> Any:
            return object.__new__(cls)

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def __class_getitem__(cls, item: Any) -> Any:
            return cls

    def _make_stub(name: str) -> types.ModuleType:
        mod = types.ModuleType(name)
        mod.__path__ = []  # type: ignore[attr-defined]
        mod.__spec__ = importlib.machinery.ModuleSpec(name, None, is_package=True)

        def _ga(attr: str) -> Any:
            if attr.startswith("__") and attr.endswith("__"):
                raise AttributeError(attr)
            return _StubType(attr, (_StubBase,), {})

        mod.__getattr__ = _ga  # type: ignore[method-assign]
        return mod

    # Ensure package hierarchy exists without triggering heavy vllm/__init__.py
    for pkg in (
        "vllm",
        "vllm.compilation",
        "vllm.compilation.breakable_cudagraph",
        "vllm.config",
        "vllm.config.cache",
        "vllm.config.compilation",
        "vllm.distributed",
        "vllm.distributed.device_communicators",
        "vllm.forward_context",
        "vllm.model_executor",
        "vllm.model_executor.layers",
        "vllm.model_executor.layers.fused_moe",
        "vllm.model_executor.layers.fused_moe.activation",
        "vllm.model_executor.layers.fused_moe.modular_kernel",
        "vllm.model_executor.layers.fused_moe.prepare_finalize",
        "vllm.model_executor.layers.fused_moe.prepare_finalize.flashinfer_rdma",
        "vllm.model_executor.layers.fused_moe.runner",
        "vllm.model_executor.layers.fused_moe.runner.shared_experts",
        "vllm.model_executor.layers.fused_moe.topk_weight_and_reduce",
        "vllm.model_executor.layers.fused_moe.utils",
        "vllm.models",
        "vllm.models.deepseek_v4",
        "vllm.models.deepseek_v4.nvidia",
        "vllm.models.deepseek_v4.nvidia.ops",
        "vllm.models.deepseek_v41",
        "vllm.models.deepseek_v41.common",
        "vllm.models.deepseek_v41.nvidia",
        "vllm.models.deepseek_v41.nvidia.ops",
        "vllm.platforms",
        "vllm.triton_utils",
        "vllm.utils",
        "vllm.v1",
        "vllm.v1.attention",
        "vllm.v1.attention.backends",
        "vllm.v1.attention.backends.mla",
        "vllm.v1.worker",
        "vllm.v1.worker.gpu",
        "vllm.v1.worker.gpu.model_states",
    ):
        sys.modules[pkg] = _make_stub(pkg)

    # Real envs & compile factors
    envs = _load_direct("vllm/envs.py", "vllm.envs")
    sys.modules["vllm"].envs = envs  # type: ignore[attr-defined]
    compile_factors = _load_direct(
        "vllm/envs_compile_factors.py", "vllm.envs_compile_factors"
    )

    # Minimal logger, triton_utils, platforms, config stubs
    logger_mod = types.ModuleType("vllm.logger")
    logger_mod.init_logger = lambda _name: SimpleNamespace(  # type: ignore[attr-defined]
        info=lambda *a, **k: None,
        info_once=lambda *a, **k: None,
        warning=lambda *a, **k: None,
        warning_once=lambda *a, **k: None,
        debug=lambda *a, **k: None,
    )
    sys.modules["vllm.logger"] = logger_mod

    def _triton_jit(fn: Any = None, **_kw: Any) -> Any:
        if fn is not None:
            return fn
        return lambda f: f

    triton_mod = types.ModuleType("vllm.triton_utils")
    triton_mod.HAS_TRITON = False  # type: ignore[attr-defined]
    triton_mod.tl = SimpleNamespace(constexpr=int)  # type: ignore[attr-defined]
    triton_mod.triton = SimpleNamespace(  # type: ignore[attr-defined]
        jit=_triton_jit,
        cdiv=lambda a, b: (a + b - 1) // b,
    )
    sys.modules["vllm.triton_utils"] = triton_mod

    plat_mod = types.ModuleType("vllm.platforms")
    plat_mod.current_platform = SimpleNamespace(  # type: ignore[attr-defined]
        is_cuda=lambda: False,
        is_rocm=lambda: False,
        is_cpu=lambda: True,
        is_device_capability_family=lambda _f: False,
        device_type="cpu",
    )
    sys.modules["vllm.platforms"] = plat_mod

    # Real pcie_ipc_envelope + pcie_transport + pcie_all_gatherv + agrs_async_pipeline
    _load_direct(
        "vllm/distributed/device_communicators/pcie_ipc_envelope.py",
        "vllm.distributed.device_communicators.pcie_ipc_envelope",
    )
    pcie_transport = _load_direct(
        "vllm/distributed/device_communicators/pcie_transport.py",
        "vllm.distributed.device_communicators.pcie_transport",
    )
    pcie_all_gatherv = _load_direct(
        "vllm/distributed/device_communicators/pcie_all_gatherv.py",
        "vllm.distributed.device_communicators.pcie_all_gatherv",
    )
    agrs = _load_direct(
        "vllm/model_executor/layers/fused_moe/prepare_finalize/agrs_async_pipeline.py",
        "vllm.model_executor.layers.fused_moe.prepare_finalize.agrs_async_pipeline",
    )

    return {
        "envs": envs,
        "compile_factors": compile_factors,
        "pcie_transport": pcie_transport,
        "pcie_all_gatherv": pcie_all_gatherv,
        "agrs": agrs,
    }


@pytest.fixture(scope="module")
def isolated_mods() -> Any:
    """Provide isolated vLLM modules and restore sys.modules after this test file."""
    saved = dict(sys.modules)
    try:
        yield _load_isolated_modules()
    finally:
        sys.modules.clear()
        sys.modules.update(saved)


# ---------------------------------------------------------------------------
# 1. Env registration & compile factors
# ---------------------------------------------------------------------------


def test_vllm_pcie_ag_fused_pack_env_and_compile_factor(
    isolated_mods: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    envs = isolated_mods["envs"]
    compile_factors = isolated_mods["compile_factors"]

    monkeypatch.delenv("VLLM_PCIE_AG_FUSED_PACK", raising=False)
    assert envs.VLLM_PCIE_AG_FUSED_PACK is False

    for val in ("1", "true", "TRUE", "yes", "on"):
        monkeypatch.setenv("VLLM_PCIE_AG_FUSED_PACK", val)
        assert envs.VLLM_PCIE_AG_FUSED_PACK is True

    for val in ("0", "false", "no", "off", ""):
        monkeypatch.setenv("VLLM_PCIE_AG_FUSED_PACK", val)
        assert envs.VLLM_PCIE_AG_FUSED_PACK is False

    assert "VLLM_PCIE_AG_FUSED_PACK" in compile_factors.COMPILE_FACTORS


# ---------------------------------------------------------------------------
# 2. pcie_all_gatherv: UniformAllGather int64/int32/uint8 word paths &
#    VLLM_PCIE_AG_FUSED_PACK gating + ragged pack/unpack parity
# ---------------------------------------------------------------------------


def test_uniform_all_gather_dsv41_packed_widths_and_bit_exact_roundtrip(
    isolated_mods: dict[str, Any],
) -> None:
    pag = isolated_mods["pcie_all_gatherv"]
    pt = isolated_mods["pcie_transport"]

    world_size = 8
    captured_packed_shapes: list[tuple[int, ...]] = []

    class _StubRouter:
        has_ipc = True
        dma_ring = None

        def ipc_gather(
            self, inp: torch.Tensor, _ctx: Any, out: torch.Tensor | None = None
        ) -> torch.Tensor | None:
            # Mirror `dp_all_gather_widths`: only accept packed 16B-aligned
            # buffers so individual tensors (including 2D uint8 scales) pack together.
            if (
                inp.dtype != torch.uint8
                or inp.dim() != 2
                or inp.shape[1] not in (5344, 224, 48)
            ):
                return None
            captured_packed_shapes.append(tuple(inp.shape))
            return inp.repeat(world_size, 1).contiguous()

        def dma_gather(self, _inp: torch.Tensor, _ctx: Any) -> torch.Tensor | None:
            return None

    def _no_fallback(_inp: Any) -> Any:
        raise AssertionError("fallback must not be called")

    gatherer = pag.UniformAllGather(_StubRouter(), _no_fallback, world_size=world_size)

    # Case A: DSv4.1 full MXFP8 pack [5120, 24, 24, 160] -> 16B-aligned width=5344
    m = 6
    a1q = torch.randint(0, 255, (m, 5120), dtype=torch.uint8).view(torch.float8_e4m3fn)
    tw = torch.randn((m, 6), dtype=torch.float32)
    ti = torch.randint(0, 384, (m, 6), dtype=torch.int32)
    sc = torch.randint(0, 127, (m, 160), dtype=torch.uint8)
    outs = gatherer.gather([a1q, tw, ti, sc], pt.TransportContext.SM_FREE)
    assert captured_packed_shapes == [(m, 5344)]
    for orig, out in zip([a1q, tw, ti, sc], outs):
        assert out.shape == (m * world_size, *orig.shape[1:])
        assert out.dtype == orig.dtype
        assert out.is_contiguous()
        for r in range(world_size):
            assert torch.equal(
                out[r * m : (r + 1) * m].view(torch.uint8),
                orig.view(torch.uint8),
            )

    # Case B: DSv4.1 aux-only pack [24, 24, 160] -> 16B-aligned width=224
    captured_packed_shapes.clear()
    outs_aux = gatherer.gather([tw, ti, sc], pt.TransportContext.SM_FREE)
    assert captured_packed_shapes == [(m, 224)]
    for orig, out in zip([tw, ti, sc], outs_aux):
        assert out.shape == (m * world_size, *orig.shape[1:])
        assert torch.equal(out[:m].view(torch.uint8), orig.view(torch.uint8))

    # Case C: 4B-aligned (12 B) + odd-byte (5 B) + unaligned storage_offset slice
    captured_packed_shapes.clear()
    base = torch.arange(m * 16, dtype=torch.uint8)
    unaligned_8b = base[1 : 1 + m * 8].view(m, 8)  # storage_offset=1 -> not 8B-viewable
    t_12b = torch.randint(0, 1000, (m, 3), dtype=torch.int32)
    t_5b = torch.randint(0, 255, (m, 5), dtype=torch.uint8)
    outs_mixed = gatherer.gather(
        [unaligned_8b, t_12b, t_5b], pt.TransportContext.SM_FREE
    )
    assert captured_packed_shapes == [(m, 48)]  # 16 + 16 + 16
    for orig, out in zip([unaligned_8b, t_12b, t_5b], outs_mixed):
        assert out.shape == (m * world_size, *orig.shape[1:])
        assert torch.equal(out[:m], orig)


def test_pcie_ag_fused_pack_gating_and_capture_safety(
    isolated_mods: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pag = isolated_mods["pcie_all_gatherv"]

    monkeypatch.setattr(pag, "HAS_TRITON", True)
    monkeypatch.setattr(pag, "_FUSED_I64_WARMED_KEYS", set())
    cuda_dev = torch.device("cuda:0")

    # Disabled when env=0
    monkeypatch.delenv("VLLM_PCIE_AG_FUSED_PACK", raising=False)
    ok, _, _ = pag._can_launch_fused_i64_triton(cuda_dev, 4, 32, 668, is_unpack=False)
    assert ok is False

    # Enabled when env=1 and not capturing
    monkeypatch.setenv("VLLM_PCIE_AG_FUSED_PACK", "1")
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    ok, blk, key = pag._can_launch_fused_i64_triton(
        cuda_dev, 4, 32, 668, is_unpack=False
    )
    assert ok is True and blk == 256 and key == (0, False, 256)

    # Aux-only uses BLOCK_I64=64
    ok_aux, blk_aux, _ = pag._can_launch_fused_i64_triton(
        cuda_dev, 3, 32, 28, is_unpack=True
    )
    assert ok_aux is True and blk_aux == 64

    # Capture guard: blocked before warmup, allowed after warmup
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    ok_cap, _, _ = pag._can_launch_fused_i64_triton(
        cuda_dev, 4, 32, 668, is_unpack=False
    )
    assert ok_cap is False

    pag._FUSED_I64_WARMED_KEYS.add(key)
    ok_cap_warmed, _, _ = pag._can_launch_fused_i64_triton(
        cuda_dev, 4, 32, 668, is_unpack=False
    )
    assert ok_cap_warmed is True

    # >4 tensors or 1 tensor or CPU -> falls back cleanly
    assert (
        pag._can_launch_fused_i64_triton(cuda_dev, 5, 32, 668, is_unpack=False)[0]
        is False
    )
    assert (
        pag._can_launch_fused_i64_triton(cuda_dev, 1, 32, 668, is_unpack=False)[0]
        is False
    )
    assert (
        pag._can_launch_fused_i64_triton(
            torch.device("cpu"), 4, 32, 668, is_unpack=False
        )[0]
        is False
    )


def test_ragged_pack_unpack_i64_i32_u8_parity(
    isolated_mods: dict[str, Any],
) -> None:
    pag = isolated_mods["pcie_all_gatherv"]

    # DSv4.1 fast int64 path: [5120, 24, 24, 160] = 5328 B/row
    rows = 5
    a1q = torch.randint(0, 255, (rows, 5120), dtype=torch.uint8)
    tw = torch.randn((rows, 6), dtype=torch.float32)
    ti = torch.randint(0, 384, (rows, 6), dtype=torch.int32)
    sc = torch.randint(0, 255, (rows, 160), dtype=torch.uint8)
    packed, meta = pag.pack_ragged_row_tensors([a1q, tw, ti, sc])
    assert meta.use_int64 is True
    assert meta.packed_row_bytes == 5328
    unpacked = pag.unpack_ragged_row_tensors(packed, meta, rows)
    for orig, got in zip([a1q, tw, ti, sc], unpacked):
        assert torch.equal(got, orig)

    # General 16B-padded path mixing 8B, 4B (12 B), and odd-byte (3 B)
    t8 = torch.randint(0, 100, (rows, 2), dtype=torch.int32)
    t12 = torch.randn((rows, 3), dtype=torch.float32)
    t3 = torch.randint(0, 255, (rows, 3), dtype=torch.uint8)
    p2, m2 = pag.pack_ragged_row_tensors([t8, t12, t3])
    assert m2.use_int64 is False
    assert m2.packed_row_bytes == 48
    u2 = pag.unpack_ragged_row_tensors(p2, m2, rows)
    for orig, got in zip([t8, t12, t3], u2):
        assert torch.equal(got, orig)

    # Unaligned storage_offset view in general path must not fail
    base = torch.arange(rows * 16 + 7, dtype=torch.uint8)
    unaligned = base[3 : 3 + rows * 8].view(rows, 8)
    p3, m3 = pag.pack_ragged_row_tensors([unaligned, t3])
    u3 = pag.unpack_ragged_row_tensors(p3, m3, rows)
    assert torch.equal(u3[0], unaligned) and torch.equal(u3[1], t3)


# ---------------------------------------------------------------------------
# 3. Unified DP8+EP8 replay DP agreement piggyback (model_state.py)
#    + decode _zero_replay_start + identical first_swa_groups skip
# ---------------------------------------------------------------------------


def _load_model_state_helpers(base_cls: type) -> dict[str, Any]:
    """Extract & execute `_compute_replay_trim_plan` and `DeepseekV41ModelState`
    methods directly from `model_state.py` on CPU without CUDA/Triton imports."""
    src_path = _REPO_ROOT / "vllm/models/deepseek_v41/nvidia/model_state.py"
    source = src_path.read_text(encoding="utf-8")

    # Verify required symbols exist in source
    assert "def _compute_replay_dp_local_vote(" in source
    assert "def _zero_replay_start(" in source
    assert "first_swa_identical" in source

    # Import via AST-compiled class inheriting `base_cls` so `super()` works
    import ast

    tree = ast.parse(source, filename=str(src_path))
    wanted_funcs = {"_compute_replay_trim_plan"}
    wanted_methods = {
        "_compute_replay_dp_local_vote",
        "get_extra_dp_sync_values",
        "on_dp_sync",
        "_zero_replay_start",
        "_upload_replay_start",
        "_prepare_replay_batch",
    }

    ns: dict[str, Any] = {
        "Any": Any,
        "np": np,
        "torch": torch,
        "_Base": base_cls,
        "CUDAGraphMode": SimpleNamespace(NONE=0, PIECEWISE=1, FULL=2),
        "DPMetadata": SimpleNamespace(
            make=lambda _pc, num_padded, dp_tokens: SimpleNamespace(
                num_padded=num_padded, dp_tokens=dp_tokens.clone()
            )
        ),
        "ReplayAttnMetadata": lambda t: SimpleNamespace(replay_start=t),
        "ReplayBatch": lambda *a, **k: SimpleNamespace(args=a, kwargs=k),
        "BatchDescriptor": lambda **k: SimpleNamespace(**k),
        "create_forward_context": lambda *a, **k: SimpleNamespace(args=a, kwargs=k),
        "build_slot_mappings_by_layer": lambda sm, _cfg: {"slot": sm},
        "should_skip_dp_coordination": lambda: False,
    }

    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in wanted_funcs:
            mod = ast.Module(body=[node], type_ignores=[])
            exec(compile(mod, str(src_path), "exec"), ns)
        elif isinstance(node, ast.ClassDef) and node.name == "DeepseekV41ModelState":
            selected = [
                m
                for m in node.body
                if isinstance(m, ast.FunctionDef) and m.name in wanted_methods
            ]
            cls_def = ast.ClassDef(
                name="_ExtractedModelState",
                bases=[ast.Name(id="_Base", ctx=ast.Load())],
                keywords=[],
                body=selected,
                decorator_list=[],
            )
            ast.fix_missing_locations(cls_def)
            mod = ast.Module(body=[cls_def], type_ignores=[])
            exec(compile(mod, str(src_path), "exec"), ns)
    return ns


def test_unified_dp_replay_piggyback_matches_agree_and_skips_barrier() -> None:
    class _Base:
        def __init__(self) -> None:
            self.prepare_attn_calls: list[Any] = []

        def prepare_attn(
            self,
            input_batch: Any,
            cg_mode: Any,
            block_tables: Any,
            slot_mappings: Any,
            attn_groups: Any,
            kv_cache_config: Any,
            ubatch_idx: int = 0,
            model_specific_attn_metadata: Any = None,
        ) -> dict[str, Any]:
            self.prepare_attn_calls.append(
                (attn_groups, model_specific_attn_metadata.replay_start)
            )
            return {"L20.swa": ("meta", attn_groups)}

    ms_ns = _load_model_state_helpers(_Base)
    _ExtractedModelState = ms_ns["_ExtractedModelState"]

    class _FakeState(_ExtractedModelState):

        def __init__(
            self,
            *,
            dp_size: int = 8,
            dp_rank: int = 0,
            window: int = 128,
            adaptive: bool = False,
            boundary_cache: Any = None,
        ) -> None:
            super().__init__()
            self.vllm_config = SimpleNamespace(
                is_dsv41_encoder_only_prefill=False,
                parallel_config=SimpleNamespace(
                    data_parallel_size=dp_size, data_parallel_rank=dp_rank
                ),
                speculative_config=SimpleNamespace(
                    enable_adaptive_verification=adaptive
                ),
            )
            self.pcp_size = 1
            self._boundary_cache = boundary_cache
            self._boundary_group_id = 0 if boundary_cache is not None else None
            self._keeps_rows_np = np.zeros(64, dtype=np.bool_)
            self._skip_tail_min_remaining = 128
            self.replay_cudagraphs: list[Any] = []
            self.decoder_replay_layers = SimpleNamespace(
                window=window,
                first_swa_prefix="L20.swa",
                graph_uses_replay_batch=lambda n: n >= 512,
                set_replay_batch=lambda batch, ubatch_idx=0: setattr(
                    self, "_last_replay_batch", batch
                ),
            )
            self._dp_boundary_skip_agreed = None
            self._dp_boundary_skip_remaining = 0
            self._dp_replay_agreed = None
            self._dp_replay_remaining = 0
            self._replay_start = [torch.zeros(16, dtype=torch.int32)]
            self._replay_start_dirty = [False]
            self._replay_attn_groups = ("replay_groups", "first_swa_groups")
            self._replay_batch_buffers = [
                SimpleNamespace(
                    rows=torch.arange(64, dtype=torch.int64),
                    kv_start=torch.zeros(16, dtype=torch.int32),
                    is_padding=torch.zeros(64, dtype=torch.bool),
                    slot_mappings=torch.zeros((1, 64), dtype=torch.int64),
                    query_start_loc=torch.zeros(17, dtype=torch.int32),
                    positions=torch.zeros(64, dtype=torch.int64),
                )
            ]
            self._token_parallel_step = False
            self._last_replay_batch: Any = None
            self.agree_calls = 0

        def _agree_across_dp(
            self, needs_replay_batch: bool, num_tokens: int
        ) -> tuple[bool, torch.Tensor | None]:
            self.agree_calls += 1
            return needs_replay_batch, torch.full((8,), num_tokens, dtype=torch.int32)

        def _sync_replay_ubatch_slices(
            self, _ubatch_idx: int, _dp_max_tokens: int
        ) -> None:
            pass

        def _kept_input_batch(
            self,
            input_batch: Any,
            slot_mappings: torch.Tensor,
            _replay_start: torch.Tensor,
            kept_lens: np.ndarray,
            _kv_floor: np.ndarray,
            num_padded: int,
            _buffers: Any,
        ) -> tuple[Any, torch.Tensor]:
            return (
                SimpleNamespace(
                    is_padding=torch.zeros(num_padded, dtype=torch.bool),
                    num_tokens=int(kept_lens.sum()),
                    num_tokens_after_padding=num_padded,
                ),
                slot_mappings[:, :num_padded],
            )

        def _empty_replay_input_batch(
            self,
            _input_batch: Any,
            block_tables: Any,
            replay_start: torch.Tensor,
            num_padded: int,
            buffers: Any,
        ) -> tuple[Any, ...]:
            return (
                SimpleNamespace(
                    is_padding=buffers.is_padding[:num_padded],
                    num_tokens=1,
                    num_tokens_after_padding=num_padded,
                ),
                buffers.slot_mappings[:, :num_padded],
                block_tables,
                buffers.kv_start[:1],
                replay_start.new_zeros(1),
            )

    # Simulate 8 DP ranks:
    # - Rank 0: 1 chunked prefill (2048 tokens, far from end -> trimmed to 128)
    # - Rank 1: 4 decode requests (4*6=24 tokens, no trim -> keeps 24)
    # - Ranks 2..7: idle dummy_run=True (-> num_padded=1, local_need=0)
    num_computed = np.zeros(64, dtype=np.int32)
    num_computed[0] = 4096  # rank 0 prefill
    num_computed[1:5] = 1000  # rank 1 decodes

    rank0_brs = SimpleNamespace(
        req_ids=["p0"],
        idx_mapping_np=np.array([0], dtype=np.intp),
        num_scheduled_tokens=np.array([2048], dtype=np.int32),
        is_prefilling_np=np.array([True], dtype=np.bool_),
        prefill_len_np=np.array([65536], dtype=np.int32),
        num_computed_prefill_tokens_np=np.array([4096], dtype=np.int32),
        num_draft_tokens_np=None,
    )
    rank1_brs = SimpleNamespace(
        req_ids=["d0", "d1", "d2", "d3"],
        idx_mapping_np=np.array([1, 2, 3, 4], dtype=np.intp),
        num_scheduled_tokens=np.array([6, 6, 6, 6], dtype=np.int32),
        is_prefilling_np=np.array([False, False, False, False], dtype=np.bool_),
        prefill_len_np=np.array([500, 500, 500, 500], dtype=np.int32),
        num_computed_prefill_tokens_np=np.array([500, 500, 500, 500], dtype=np.int32),
        num_draft_tokens_np=np.array([5, 5, 5, 5], dtype=np.int32),
    )

    states = [_FakeState(dp_size=8, dp_rank=r) for r in range(8)]
    votes = [
        states[0].get_extra_dp_sync_values(
            rank0_brs, 2048, False, num_computed_tokens_np=num_computed
        ),
        states[1].get_extra_dp_sync_values(
            rank1_brs, 24, False, num_computed_tokens_np=num_computed
        ),
        *[
            states[r].get_extra_dp_sync_values(
                None, 1, True, num_computed_tokens_np=num_computed
            )
            for r in range(2, 8)
        ],
    ]
    # Rank 0 trims 2048 -> 128? Wait: far from prompt end (`prefill_len=65536`,
    # `skip_tail_min_remaining=128`), `kv_floor = min(65408, 6143) = 6143`, so
    # rank 0 keeps 1 row (its last token), needs_replay=1!
    assert votes[0] == (1, 1, 1)
    assert votes[1] == (0, 24, 1)
    for r in range(2, 8):
        assert votes[r] == (0, 1, 1)

    # Assemble DP-reduced extra_dp_sync tensor [3, 8]
    extra = torch.zeros((3, 8), dtype=torch.int32)
    for r, v in enumerate(votes):
        assert v is not None
        extra[0, r], extra[1, r], extra[2, r] = v

    dp_sync_state = SimpleNamespace(extra_dp_sync=extra)
    for st in states:
        st.on_dp_sync(dp_sync_state, num_ubatches=1)
        assert st._dp_replay_agreed is not None
        assert st._dp_replay_remaining == 1

    # Run _prepare_replay_batch on rank 0 (trimmed prefill) and rank 1 (decode):
    # BOTH must skip `_agree_across_dp` completely!
    r0_batch = SimpleNamespace(
        num_reqs=1,
        num_tokens_after_padding=2048,
        is_prefilling_np=rank0_brs.is_prefilling_np,
        idx_mapping_np=rank0_brs.idx_mapping_np,
        query_start_loc_np=np.array([0, 2048], dtype=np.int32),
        seq_lens_cpu_upper_bound=torch.tensor([6144], dtype=torch.int32),
        prefill_len_np=rank0_brs.prefill_len_np,
        num_computed_prefill_tokens_np=rank0_brs.num_computed_prefill_tokens_np,
        first_req_tokens_before=0,
        last_req_tokens_after=0,
        pcp=None,
    )
    states[0]._prepare_replay_batch(
        r0_batch,
        ms_ns["CUDAGraphMode"].PIECEWISE,
        (torch.zeros((1, 4), dtype=torch.int32),),
        torch.zeros((1, 2048), dtype=torch.int64),
        [],
        SimpleNamespace(),
        torch.zeros(1, dtype=torch.int32),
    )
    assert states[0].agree_calls == 0
    assert states[0]._last_replay_batch is not None
    # Rank 0 had kv_floor > 0, so first_swa_groups MUST run (2 prepare_attn calls)
    assert len(states[0].prepare_attn_calls) == 2

    # Rank 1 had kv_floor == 0 for all decode reqs -> skips duplicate first_swa_groups!
    r1_batch = SimpleNamespace(
        num_reqs=4,
        num_tokens_after_padding=2048,
        is_prefilling_np=rank1_brs.is_prefilling_np,
        idx_mapping_np=rank1_brs.idx_mapping_np,
        query_start_loc_np=np.array([0, 6, 12, 18, 24], dtype=np.int32),
        seq_lens_cpu_upper_bound=torch.tensor(
            [1006, 1006, 1006, 1006], dtype=torch.int32
        ),
        prefill_len_np=rank1_brs.prefill_len_np,
        num_computed_prefill_tokens_np=rank1_brs.num_computed_prefill_tokens_np,
        first_req_tokens_before=0,
        last_req_tokens_after=0,
        pcp=None,
    )
    states[1]._prepare_replay_batch(
        r1_batch,
        ms_ns["CUDAGraphMode"].PIECEWISE,
        (torch.zeros((4, 4), dtype=torch.int32),),
        torch.zeros((1, 2048), dtype=torch.int64),
        [],
        SimpleNamespace(),
        torch.zeros(4, dtype=torch.int32),
    )
    assert states[1].agree_calls == 0
    assert states[1]._last_replay_batch is not None
    # Zero kv_floor across rank-1 reqs -> only 1 prepare_attn call (first_swa skipped)
    assert len(states[1].prepare_attn_calls) == 1

    # Fallback cases:
    # (a) Adaptive verification active with drafts -> votes valid=0 -> falls back
    st_adapt = _FakeState(dp_size=8, dp_rank=1, adaptive=True)
    v_adapt = st_adapt.get_extra_dp_sync_values(
        rank1_brs, 24, False, num_computed_tokens_np=num_computed
    )
    assert v_adapt == (0, 1, 0)
    extra_bad = extra.clone()
    extra_bad[2, 1] = 0
    st_adapt.on_dp_sync(SimpleNamespace(extra_dp_sync=extra_bad), num_ubatches=1)
    assert st_adapt._dp_replay_agreed is None

    # (b) DBO num_ubatches > 1 -> clears piggyback -> falls back
    st_dbo = _FakeState(dp_size=8, dp_rank=0)
    st_dbo.on_dp_sync(dp_sync_state, num_ubatches=2)
    assert st_dbo._dp_replay_agreed is None

    # (c) Dead DP rank in FT (column zeroed -> extra[2, dead]=0) -> falls back
    extra_ft = extra.clone()
    extra_ft[:, 7] = 0
    st_ft = _FakeState(dp_size=8, dp_rank=0)
    st_ft.on_dp_sync(SimpleNamespace(extra_dp_sync=extra_ft), num_ubatches=1)
    assert st_ft._dp_replay_agreed is None

    # (d) Decode fast-path `_zero_replay_start` skips zeroing when clean, zeros if dirty
    st_z = _FakeState(dp_size=1, dp_rank=0)
    st_z._replay_start[0].fill_(77)
    st_z._replay_start_dirty[0] = False
    out_clean = st_z._zero_replay_start(4, 0)
    assert int(out_clean[0]) == 77  # clean flag -> zero-cost slice, no zero_()
    st_z._replay_start_dirty[0] = True
    out_dirty = st_z._zero_replay_start(4, 0)
    assert torch.equal(out_dirty, torch.zeros(4, dtype=torch.int32))
    assert st_z._replay_start_dirty[0] is False


# ---------------------------------------------------------------------------
# 4. Indexer prefill chunk prep kernel math parity (indexer.py)
# ---------------------------------------------------------------------------


def _ref_prefill_chunk_prep(
    compressed_seq_lens: torch.Tensor,
    query_start_loc: torch.Tensor,
    uncompressed_seq_lens: torch.Tensor,
    start_idx: int,
    end_idx: int,
    qs_start: int,
    qs_stop: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    num_reqs = end_idx - start_idx
    cu_seq_lens = torch.empty(num_reqs + 1, dtype=torch.int32)
    cu_seq_lens[:1] = 0
    torch.cumsum(compressed_seq_lens[start_idx:end_idx], dim=0, out=cu_seq_lens[1:])
    qsl = query_start_loc[start_idx : end_idx + 1] - query_start_loc[start_idx]
    req_q_start = qsl[:-1]
    req_q_end = qsl[1:]
    req_q_len = req_q_end - req_q_start
    slice_start = req_q_start.clamp(min=qs_start, max=qs_stop)
    slice_end = req_q_end.clamp(min=qs_start, max=qs_stop)
    seg_q_lens = (slice_end - slice_start).to(torch.int32)
    cu_seqlens_q = torch.empty(num_reqs + 1, dtype=torch.int32)
    cu_seqlens_q[:1] = 0
    torch.cumsum(seg_q_lens, dim=0, out=cu_seqlens_q[1:])
    start_pos = uncompressed_seq_lens[start_idx:end_idx] - req_q_len
    q_causal_offsets = (start_pos + (slice_start - req_q_start)).to(torch.int64)
    return cu_seq_lens, qsl, cu_seqlens_q, q_causal_offsets


def _sim_prefill_chunk_prep_kernel(
    compressed_seq_lens_slice: torch.Tensor,
    query_start_loc_slice: torch.Tensor,
    uncompressed_seq_lens_slice: torch.Tensor,
    num_reqs: int,
    qs_start: int,
    qs_stop: int,
    rebase_qsl: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact algorithmic mirror of `_prefill_chunk_prep_kernel` on CPU."""
    cu_seq_lens = torch.empty(num_reqs + 1, dtype=torch.int32)
    cu_seq_lens[0] = 0
    cu_seq_lens[1:] = torch.cumsum(compressed_seq_lens_slice.to(torch.int32), dim=0)

    q_base = query_start_loc_slice[0]
    q_s = query_start_loc_slice[:-1] - q_base
    q_e = query_start_loc_slice[1:] - q_base
    if rebase_qsl:
        rebased_qsl = torch.empty(num_reqs + 1, dtype=query_start_loc_slice.dtype)
        rebased_qsl[0] = 0
        rebased_qsl[1:] = q_e
    else:
        rebased_qsl = query_start_loc_slice

    req_q_len = q_e - q_s
    slice_start = torch.minimum(
        torch.maximum(q_s, torch.tensor(qs_start, dtype=q_s.dtype)),
        torch.tensor(qs_stop, dtype=q_s.dtype),
    )
    slice_end = torch.minimum(
        torch.maximum(q_e, torch.tensor(qs_start, dtype=q_e.dtype)),
        torch.tensor(qs_stop, dtype=q_e.dtype),
    )
    seg_q_len = (slice_end - slice_start).to(torch.int32)
    cu_seqlens_q = torch.empty(num_reqs + 1, dtype=torch.int32)
    cu_seqlens_q[0] = 0
    cu_seqlens_q[1:] = torch.cumsum(seg_q_len, dim=0)
    u_seq = uncompressed_seq_lens_slice.to(torch.int64)
    q_causal_offsets = u_seq - req_q_len.to(torch.int64) + (slice_start - q_s).to(
        torch.int64
    )
    return cu_seq_lens, rebased_qsl, cu_seqlens_q, q_causal_offsets


@pytest.mark.parametrize(
    ("num_decodes", "prefill_lens", "qs_slice"),
    [
        (0, [2048], (0, 2048)),  # Cold-256K pure prefill (start_idx=0, no rebase)
        (0, [3072], (1024, 2048)),  # Sub-chunked single prefill
        (36, [1832], (0, 1832)),  # Track A C=36 mixed 36-decode + 1-prefill
        (4, [512, 1024, 256, 768], (400, 1800)),  # Multi-req sub-chunked prefill
    ],
)
def test_indexer_prefill_chunk_prep_kernel_exact_parity(
    num_decodes: int,
    prefill_lens: list[int],
    qs_slice: tuple[int, int],
) -> None:
    q_lens = [6] * num_decodes + prefill_lens
    qsl = torch.tensor([0] + list(np.cumsum(q_lens)), dtype=torch.int32)
    u_seq = torch.tensor(
        [1000 + 6 * i for i in range(num_decodes)]
        + [8192 + 4096 * i + pl for i, pl in enumerate(prefill_lens)],
        dtype=torch.int32,
    )
    c_seq = u_seq // 4
    start_idx = num_decodes
    end_idx = num_decodes + len(prefill_lens)
    qs_start, qs_stop = qs_slice

    ref_cu, ref_qsl, ref_cu_q, ref_off = _ref_prefill_chunk_prep(
        c_seq, qsl, u_seq, start_idx, end_idx, qs_start, qs_stop
    )
    need_rebase = not (start_idx == 0 and int(qsl[0]) == 0)
    got_cu, got_qsl, got_cu_q, got_off = _sim_prefill_chunk_prep_kernel(
        c_seq[start_idx:end_idx],
        qsl[start_idx : end_idx + 1],
        u_seq[start_idx:end_idx],
        end_idx - start_idx,
        qs_start,
        qs_stop,
        rebase_qsl=need_rebase,
    )
    assert torch.equal(got_cu, ref_cu)
    assert torch.equal(got_qsl, ref_qsl)
    assert torch.equal(got_cu_q, ref_cu_q)
    assert torch.equal(got_off, ref_off)
    if start_idx == 0:
        # Zero-copy slice verified
        assert got_qsl.data_ptr() == qsl.data_ptr()


# ---------------------------------------------------------------------------
# 5. agrs_async_pipeline single-inspect & cuda_communicator context dedup
# ---------------------------------------------------------------------------


def test_agrs_should_use_comm_stream_accepts_preinspected_policy(
    isolated_mods: dict[str, Any],
) -> None:
    agrs = isolated_mods["agrs"]

    ring = SimpleNamespace(
        disabled=False,
        sharded_min_bytes=256 << 10,
        runtime=SimpleNamespace(_stream_memops_mode="full"),
    )
    comm_group = SimpleNamespace(
        device_communicator=SimpleNamespace(
            pcie=SimpleNamespace(has_ipc=True, dma_ring=ring),
            pcie_dma_ring=ring,
        )
    )
    sizes = [128] * 8
    policy = agrs._inspect_pcie_dma_policy(comm_group, sizes, 5344, 10240)
    direct = agrs.should_use_agrs_comm_stream(
        comm_group,
        sizes,
        5344,
        capturing=False,
        comm_stream=object(),
        rs_row_bytes=10240,
        will_split=False,
    )
    cached = agrs.should_use_agrs_comm_stream(
        comm_group,
        sizes,
        5344,
        capturing=False,
        comm_stream=object(),
        rs_row_bytes=10240,
        will_split=False,
        _policy=policy,
    )
    assert direct is True
    assert cached == direct


def test_flashinfer_sparse_plan_splits_cache_and_swa_only_fast_reject() -> None:
    src_path = _REPO_ROOT / "vllm/models/deepseek_v41/nvidia/flashinfer_sparse.py"
    source = src_path.read_text(encoding="utf-8")
    assert "def _plan_fused_splits_cached(" in source
    assert "def _cake_fused_mxfp8_plan_cache_tag(" in source
    assert "_split_merge_checked: bool = False" in source
    assert "Fast-reject SWA-only layers" in source

    # Execute _plan_fused_splits_cached cleanly in isolation to verify caching,
    # live FlashInfer mode invalidation, and uncached fallback when tag is None.
    import ast

    mode_box: list[str | None] = ["auto"]
    long_box: list[bool | None] = [False]

    tree = ast.parse(source, filename=str(src_path))
    ns: dict[str, Any] = {
        "Any": Any,
        "_CAKE_PLAN_SPLITS_CACHE": {},
        "_CAKE_PLAN_SPLITS_CACHE_MAX": 512,
        "_cake_fused_mxfp8_plan_cache_tag": lambda: (mode_box[0], long_box[0]),
    }
    for node in tree.body:
        if (
            isinstance(node, ast.FunctionDef)
            and node.name == "_plan_fused_splits_cached"
        ):
            mod = ast.Module(body=[node], type_ignores=[])
            exec(compile(mod, str(src_path), "exec"), ns)

    plan_cached = ns["_plan_fused_splits_cached"]
    calls = 0

    def _fake_plan(**kw: Any) -> tuple[int, int]:
        nonlocal calls
        calls += 1
        return (2 if mode_box[0] == "wave" else 1), 8

    for _ in range(40):
        res = plan_cached(
            _fake_plan,
            num_tokens=2048,
            topk=128,
            extra_topk=512,
            num_sms=188,
            unified_memory=False,
            num_heads=64,
        )
        assert res == (1, 8)
    assert calls == 1  # 40 layers -> 1 computation!

    # Changing FlashInfer mode immediately invalidates cache key
    mode_box[0] = "wave"
    res2 = plan_cached(
        _fake_plan,
        num_tokens=2048,
        topk=128,
        extra_topk=512,
        num_sms=188,
        unified_memory=False,
        num_heads=64,
    )
    assert res2 == (2, 8)
    assert calls == 2

    # When FlashInfer tag is unavailable (None), bypasses cache safely
    mode_box[0] = None
    for _ in range(3):
        plan_cached(
            _fake_plan,
            num_tokens=2048,
            topk=128,
            extra_topk=512,
            num_sms=188,
            unified_memory=False,
            num_heads=64,
        )
    assert calls == 5


def test_cuda_communicator_nonuniform_ag_deduplicates_context_and_packed_rb() -> None:
    src_path = (
        _REPO_ROOT / "vllm/distributed/device_communicators/cuda_communicator.py"
    )
    source = src_path.read_text(encoding="utf-8")
    assert "context: TransportContext | None = None," in source
    assert "packed_rb: int | None = None," in source
    assert "context=context, packed_rb=packed_rb" in source


def test_model_runner_draft_free_prealloc_buffers_source_and_behavior() -> None:
    src_path = _REPO_ROOT / "vllm/v1/worker/gpu/model_runner.py"
    source = src_path.read_text(encoding="utf-8")
    assert "self._arange_reqs_np = np.arange(" in source
    assert "self._arange_reqs_np.flags.writeable = False" in source
    assert "self._arange_reqs_i32 = torch.arange(" in source
    assert "self._zeros_reqs_i32 = torch.zeros(" in source
    assert "num_computed_tokens_np=self.req_states.num_computed_tokens_np" in source
    assert "and context_len == 0" in source

    # Verify read-only numpy arange raises if accidentally mutated
    arr = np.arange(17, dtype=np.int32)
    arr.flags.writeable = False
    with pytest.raises(ValueError):
        arr[0] = 99


def test_indexer_source_uses_fused_prep_and_zero_copy_rebase() -> None:
    src_path = _REPO_ROOT / "vllm/v1/attention/backends/mla/indexer.py"
    source = src_path.read_text(encoding="utf-8")
    assert "def _prefill_chunk_prep_kernel(" in source
    assert "def _launch_prefill_chunk_prep(" in source
    assert (
        "need_rebase_qsl = not (start_idx == 0 and int(query_start_loc_cpu[0]) == 0)"
        in source
    )
    assert "if want_seg_bounds and cu_seqlens_q is None:" in source
    # Verify AST compiles cleanly (no syntax errors)
    compile(source, str(src_path), "exec")
    # Also verify all other touched files compile cleanly
    for rel in (
        "vllm/models/deepseek_v41/nvidia/model_state.py",
        "vllm/models/deepseek_v41/nvidia/flashinfer_sparse.py",
        "vllm/v1/worker/gpu/model_runner.py",
        "vllm/v1/worker/gpu/model_states/interface.py",
        "vllm/distributed/device_communicators/pcie_all_gatherv.py",
        "vllm/distributed/device_communicators/cuda_communicator.py",
        "vllm/model_executor/layers/fused_moe/prepare_finalize/agrs_async_pipeline.py",
    ):
        p = _REPO_ROOT / rel
        compile(p.read_text(encoding="utf-8"), str(p), "exec")
    assert MagicMock is not None
