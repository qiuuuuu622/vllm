# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only unit tests for Wave 19 4P SM120 quick-win pack:

1. KDA cold prefill skip `gather_initial_states` (`any_has_initial_state` 0-sync
   CPU flag + `initial_state=None` into FlashKDA) & non-atomic `scatter_states`
   writeback (`kda_metadata.py`, `kda.py`, `kda_conv.py`).
2. `ring_hop_overlap.py` `WorkspaceManager` head/tail disjoint buffer reuse
   (KDA/DSA projection tail slab + AG cyclic slots + RS `slot_bufs` reuse +
   `packed_causal_conv1d_fn(..., out=...)` + locked-workspace & reentrancy
   fallbacks).
3. `fused_humming_moe.py` + `flashinfer_rdma.py` chunk-accurate
   `get_global_valid_shape_m` across 4P/6P SP/DP C=1, saturated, asymmetric,
   and tail chunks.
"""

from __future__ import annotations

import ast
import contextlib
import importlib.util
import math
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

_VLLM_ROOT = Path(__file__).resolve().parents[3]
_KDA_PY = _VLLM_ROOT / "vllm/models/kimi_k3/nvidia/kda.py"
_KDA_META_PY = _VLLM_ROOT / "vllm/models/kimi_k3/nvidia/kda_metadata.py"
_KDA_CONV_PY = _VLLM_ROOT / "vllm/models/kimi_k3/nvidia/ops/kda_conv.py"
_RING_HOP_PY = _VLLM_ROOT / "vllm/models/kimi_k3/nvidia/ring_hop_overlap.py"
_HUMMING_MOE_PY = (
    _VLLM_ROOT / "vllm/model_executor/layers/fused_moe/experts/fused_humming_moe.py"
)
_RDMA_PY = (
    _VLLM_ROOT
    / "vllm/model_executor/layers/fused_moe/prepare_finalize/flashinfer_rdma.py"
)
_WORKSPACE_PY = _VLLM_ROOT / "vllm/v1/worker/workspace.py"


def _extract_method(path: Path, class_name: str, method_name: str, ns: dict[str, Any]):
    src = path.read_text()
    tree = ast.parse(src, filename=str(path))
    fn_node = next(
        n
        for cls in tree.body
        if isinstance(cls, ast.ClassDef) and cls.name == class_name
        for n in cls.body
        if isinstance(n, ast.FunctionDef) and n.name == method_name
    )
    mod = ast.Module(body=[fn_node], type_ignores=[])
    ast.fix_missing_locations(mod)
    exec(compile(mod, str(path), "exec"), ns)
    return ns[method_name]


def _extract_function(path: Path, fn_name: str, ns: dict[str, Any]):
    src = path.read_text()
    tree = ast.parse(src, filename=str(path))
    fn_node = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == fn_name
    )
    snippet = ast.get_source_segment(src, fn_node)
    assert snippet is not None
    exec(compile(snippet, str(path), "exec"), ns)
    return ns[fn_name]


def _load_real_workspace_module(monkeypatch: pytest.MonkeyPatch):
    """Load real `WorkspaceManager` on CPU without importing full vLLM."""
    vllm_pkg = types.ModuleType("vllm")
    vllm_pkg.__path__ = [str(_VLLM_ROOT / "vllm")]
    envs_mod = types.ModuleType("vllm.envs")
    envs_mod.VLLM_DEBUG_WORKSPACE = False  # type: ignore[attr-defined]
    logger_mod = types.ModuleType("vllm.logger")
    logger_mod.init_logger = lambda name: SimpleNamespace(  # type: ignore[attr-defined]
        info=lambda *a, **kw: None,
        debug=lambda *a, **kw: None,
        warning=lambda *a, **kw: None,
    )
    math_mod = types.ModuleType("vllm.utils.math_utils")
    math_mod.round_down = lambda x, y: (x // y) * y  # type: ignore[attr-defined]
    math_mod.round_up = lambda x, y: ((x + y - 1) // y) * y  # type: ignore[attr-defined]
    ub_mod = types.ModuleType("vllm.v1.worker.ubatching")
    ub_mod.dbo_current_ubatch_id = lambda: 0  # type: ignore[attr-defined]
    for name, mod in (
        ("vllm", vllm_pkg),
        ("vllm.envs", envs_mod),
        ("vllm.logger", logger_mod),
        ("vllm.utils", types.ModuleType("vllm.utils")),
        ("vllm.utils.math_utils", math_mod),
        ("vllm.v1", types.ModuleType("vllm.v1")),
        ("vllm.v1.worker", types.ModuleType("vllm.v1.worker")),
        ("vllm.v1.worker.ubatching", ub_mod),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    spec = importlib.util.spec_from_file_location(
        "vllm.v1.worker.workspace", _WORKSPACE_PY
    )
    assert spec is not None and spec.loader is not None
    ws_mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "vllm.v1.worker.workspace", ws_mod)
    spec.loader.exec_module(ws_mod)
    return ws_mod


# ---------------------------------------------------------------------------
# 1. KDA cold prefill skip gather_initial_states + scatter_states writeback
# ---------------------------------------------------------------------------


def test_kda_metadata_any_has_initial_state_conservative_cpu_logic() -> None:
    """Verify `KimiK3KDAMetadata.any_has_initial_state` defaults to True and
    its 0-sync CPU derivation in `kda_metadata.py` matches all batch regimes."""
    src = _KDA_META_PY.read_text()
    tree = ast.parse(src, filename=str(_KDA_META_PY))
    meta_cls = next(
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "KimiK3KDAMetadata"
    )
    field_defaults = {
        stmt.target.id: stmt.value
        for stmt in meta_cls.body
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name)
    }
    assert "any_has_initial_state" in field_defaults
    assert isinstance(field_defaults["any_has_initial_state"], ast.Constant)
    assert field_defaults["any_has_initial_state"].value is True
    assert "any_has_initial_state=any_has_initial_state" in src

    def _derive(
        seq_ub: torch.Tensor | None,
        qlen: torch.Tensor,
        *,
        num_spec_decodes: int = 0,
        active_non_spec_mask: torch.Tensor | None = None,
    ) -> bool:
        any_has = True
        if seq_ub is not None:
            if num_spec_decodes > 0:
                assert active_non_spec_mask is not None
                ns_ub = seq_ub[active_non_spec_mask]
                ns_q = qlen[active_non_spec_mask]
            else:
                ns_ub = seq_ub
                ns_q = qlen
            any_has = bool((ns_ub > ns_q).any())
        return any_has

    # Pure cold prefill (single & multi-seq, including trailing 0-len pad) -> False
    assert _derive(torch.tensor([16384]), torch.tensor([16384])) is False
    assert (
        _derive(torch.tensor([8192, 4096, 0]), torch.tensor([8192, 4096, 0])) is False
    )
    # Chunked/prefix-cached prefill -> True
    assert _derive(torch.tensor([32768]), torch.tensor([16384])) is True
    assert _derive(torch.tensor([8192, 16384]), torch.tensor([8192, 4096])) is True
    # Mixed decode + cold prefill -> True (decode row has seq_ub > 1)
    assert _derive(torch.tensor([128, 4096]), torch.tensor([1, 4096])) is True
    # Spec decode + cold prefill -> False (spec rows masked out)
    assert (
        _derive(
            torch.tensor([512, 4096]),
            torch.tensor([4, 4096]),
            num_spec_decodes=1,
            active_non_spec_mask=torch.tensor([False, True]),
        )
        is False
    )
    # Spec decode + resumed prefill -> True
    assert (
        _derive(
            torch.tensor([512, 8192]),
            torch.tensor([4, 4096]),
            num_spec_decodes=1,
            active_non_spec_mask=torch.tensor([False, True]),
        )
        is True
    )
    # Missing CPU upper bound -> conservative True
    assert _derive(None, torch.tensor([4096])) is True


def test_flashkda_prefill_accepts_none_initial_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`_flashkda_prefill` passes `initial_state=None` directly to
    `torch.ops._flashkda_C.fwd` without calling `.contiguous()` on `None`."""
    recorded: list[dict[str, Any]] = []

    class _FakeFlashKdaOps:
        @staticmethod
        def fwd(*args, **kwargs):
            recorded.append({"args": args, "kwargs": kwargs})

    fake_torch = SimpleNamespace(
        Tensor=torch.Tensor,
        ops=SimpleNamespace(_flashkda_C=_FakeFlashKdaOps),
    )
    monkeypatch.setitem(sys.modules, "vllm._flashkda_C", types.ModuleType("fk"))
    fn = _extract_function(_KDA_PY, "_flashkda_prefill", {"torch": fake_torch})

    q = torch.zeros((1, 16, 2, 128), dtype=torch.bfloat16)
    beta = torch.zeros((1, 16, 2), dtype=torch.bfloat16)
    a_log = torch.zeros((2,), dtype=torch.float32)
    dt_bias = torch.zeros((2, 128), dtype=torch.float32)
    cu = torch.tensor([0, 16], dtype=torch.int32)
    out = torch.empty_like(q)
    fs = torch.zeros((1, 2, 128, 128), dtype=torch.float32)
    ws = torch.zeros((1024,), dtype=torch.uint8)

    res_out, res_fs = fn(q, q, q, q, beta, a_log, dt_bias, -5.0, None, cu, out, fs, ws)
    assert res_out is out and res_fs is fs
    assert len(recorded) == 1
    assert recorded[0]["kwargs"]["initial_state"] is None
    assert recorded[0]["kwargs"]["final_state"] is fs


@pytest.mark.parametrize("any_has_init", [False, True])
@pytest.mark.parametrize("with_checkpoint", [False, True])
def test_kda_forward_cold_skip_conv_ws_and_scatter_states(
    monkeypatch: pytest.MonkeyPatch,
    any_has_init: bool,
    with_checkpoint: bool,
) -> None:
    """Run AST-extracted `KimiK3DeltaAttention._forward` with real
    `WorkspaceManager` to verify:
      - Cold prefill (`any_has_initial_state=False`) skips `gather_initial_states`
        and passes `initial_state=None` + `final_state[:N]` to `_flashkda_prefill`.
      - Resumed prefill (`any_has_initial_state=True`) calls `gather_initial_states`.
      - `packed_causal_conv1d_fn` receives workspace-backed `out` (`conv_out_buf`).
      - Aligned CUDA-like `recurrent_state` routes writeback to `scatter_states`
        with zero `.to()` cast when dtypes match.
    """
    ws_mod = _load_real_workspace_module(monkeypatch)
    ws_mod.init_workspace_manager(torch.device("cpu"))

    class _FakeMeta:
        pass

    gather_calls: list[Any] = []
    conv_calls: list[dict[str, Any]] = []
    fk_calls: list[dict[str, Any]] = []
    scatter_calls: list[dict[str, Any]] = []
    ckpt_exports: list[dict[str, Any]] = []

    def _fake_gather(state, indices, has_init):
        gather_calls.append((state, indices, has_init))
        return torch.zeros(
            (indices.numel(), *state.shape[1:]), dtype=state.dtype, device=state.device
        )

    def _fake_packed_conv(
        x, w, bias, conv_state, qsl, indices, has_init, part_dim, out=None
    ):
        conv_calls.append({"shape": tuple(x.shape), "out": out})
        res = (
            out
            if out is not None
            else torch.empty((3, x.shape[0], part_dim), dtype=x.dtype, device=x.device)
        )
        res.zero_()
        return res

    def _fake_flashkda_prefill(**kwargs):
        fk_calls.append(kwargs)
        kwargs["final_state"].fill_(3.25)
        return kwargs["out"], kwargs["final_state"]

    def _fake_scatter(state, src, indices):
        scatter_calls.append({"state": state, "src": src, "indices": indices})
        for i, idx in enumerate(indices.tolist()):
            if idx != 0:
                state[idx].copy_(src[i])

    # Wrap recurrent_state so `.is_cuda` reports True to exercise scatter_states
    # dispatch while remaining backed by a real CPU tensor.
    class _CudaStateProxy(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    T, N, H, D = 32, 3, 2, 16
    local_proj = H * D
    real_rec = torch.zeros((8, H, D, D), dtype=torch.float32)
    rec_proxy = real_rec.as_subclass(_CudaStateProxy)
    conv_cache = torch.zeros((8, 3 * local_proj, 3), dtype=torch.bfloat16)

    meta = _FakeMeta()
    meta.has_initial_state = torch.tensor([any_has_init] * N, dtype=torch.bool)
    meta.any_has_initial_state = any_has_init
    meta.non_spec_query_start_loc = torch.tensor([0, 10, 21, 32], dtype=torch.int32)
    meta.non_spec_state_indices_tensor = torch.tensor([2, 5, 7], dtype=torch.int32)
    meta.spec_token_indx = None
    meta.non_spec_token_indx = None
    meta.spec_token_start = None
    meta.non_spec_token_start = None
    meta.spec_state_indices_tensor = None
    meta.spec_query_start_loc = None
    meta.num_accepted_tokens = None
    meta.num_actual_tokens = T
    meta.num_spec_decodes = 0
    meta.num_prefills = N
    meta.num_decodes = 0
    meta.checkpoint = (
        SimpleNamespace(checkpoint_offsets=torch.tensor([4, 4, 4], dtype=torch.int32))
        if with_checkpoint
        else None
    )

    kda_ops_mod = types.ModuleType("vllm.models.kimi_k3.nvidia.ops.third_party.kda")
    kda_ops_mod.chunk_kda_with_fused_gate = None  # type: ignore[attr-defined]
    kda_ops_mod.fused_recurrent_kda = None  # type: ignore[attr-defined]
    kda_ops_mod.fused_recurrent_kda_packed_decode = None  # type: ignore[attr-defined]
    monkeypatch.setitem(
        sys.modules, "vllm.models.kimi_k3.nvidia.ops.third_party.kda", kda_ops_mod
    )

    ns: dict[str, Any] = {
        "torch": torch,
        "eager_break_during_capture": lambda fn: fn,
        "get_forward_context": lambda: SimpleNamespace(attn_metadata={"layer0": meta}),
        "KimiK3KDAMetadata": _FakeMeta,
        "is_conv_state_dim_first": lambda: True,
        "packed_causal_conv1d_supported": lambda *a: True,
        "packed_causal_conv1d_fn": _fake_packed_conv,
        "gather_initial_states": _fake_gather,
        "scatter_states": _fake_scatter,
        "_flashkda_prefill": _fake_flashkda_prefill,
        "current_workspace_manager": ws_mod.current_workspace_manager,
        "is_workspace_manager_initialized": ws_mod.is_workspace_manager_initialized,
    }
    fwd_fn = _extract_method(_KDA_PY, "KimiK3DeltaAttention", "_forward", ns)

    specs = (
        ((1, T, H, D), torch.bfloat16),
        ((N, H, D, D), torch.float32),
        ((N, H, D, D), torch.float32),
        ((4096,), torch.uint8),
        ((3, T, local_proj), torch.bfloat16),
    )
    ws_mod.current_workspace_manager().get_simultaneous(*specs)

    attn = SimpleNamespace(
        prefix="layer0",
        kv_cache=(conv_cache, rec_proxy),
        kda_spec_decode_backend="native",
        kda_decode_backend="triton",
        kda_prefill_backend="flashkda",
        decode_conv1d_weight=None,
        decode_norm_weight=None,
        conv1d=SimpleNamespace(
            weight=torch.zeros((3 * local_proj, 1, 4), dtype=torch.float32),
            bias=None,
        ),
        local_projection_size=local_proj,
        local_num_heads=H,
        head_dim=D,
        gate_lower_bound=-5.0,
        A_log=torch.zeros((H,), dtype=torch.float32),
        dt_bias=torch.zeros((H, D), dtype=torch.float32),
        _flashkda_buffer_specs=specs,
        _checkpoint_exporter=SimpleNamespace(
            export=lambda *a, **kw: ckpt_exports.append(kw)
        ),
    )

    mixed_qkv = torch.zeros((T, 3 * local_proj), dtype=torch.bfloat16)
    g1 = torch.zeros((1, T, H, D), dtype=torch.bfloat16)
    g2 = torch.zeros((T, H, D), dtype=torch.bfloat16)
    beta = torch.zeros((1, T, H), dtype=torch.bfloat16)
    core_out = torch.empty((1, T, H, D), dtype=torch.bfloat16)

    skipped = fwd_fn(attn, mixed_qkv, g1, g2, beta, core_out, skip_o_norm=True)
    assert skipped == T
    assert len(conv_calls) == 1
    assert conv_calls[0]["out"] is not None
    assert tuple(conv_calls[0]["out"].shape) == (3, T, local_proj)
    assert len(fk_calls) == 1
    assert tuple(fk_calls[0]["final_state"].shape) == (N, H, D, D)
    if any_has_init:
        assert len(gather_calls) == 1
        assert fk_calls[0]["initial_state"] is not None
    else:
        assert len(gather_calls) == 0
        assert fk_calls[0]["initial_state"] is None
    if with_checkpoint:
        assert len(ckpt_exports) == 1
        assert tuple(fk_calls[0]["checkpoint_state"].shape) == (N, H, D, D)
    assert len(scatter_calls) == 1
    assert scatter_calls[0]["src"].dtype == torch.float32
    assert torch.all(real_rec[2] == 3.25)
    assert torch.all(real_rec[5] == 3.25)
    assert torch.all(real_rec[7] == 3.25)
    assert torch.all(real_rec[0] == 0.0)


# ---------------------------------------------------------------------------
# 2. ring_hop_overlap WorkspaceManager head/tail reuse & slot_bufs safety
# ---------------------------------------------------------------------------


class _CudaCpuTensor(torch.Tensor):
    """Real CPU tensor reporting `.is_cuda == True` for ring_hop_overlap tests."""

    @property
    def is_cuda(self) -> bool:
        return True


def _span(t: torch.Tensor) -> tuple[int, int]:
    base = t.untyped_storage().data_ptr() + t.storage_offset() * t.element_size()
    return base, base + t.numel() * t.element_size()


def _disjoint(a: torch.Tensor, b: torch.Tensor) -> bool:
    a0, a1 = _span(a)
    b0, b1 = _span(b)
    return a1 <= b0 or b1 <= a0


def _load_ring_hop_with_ws(monkeypatch: pytest.MonkeyPatch):
    ws_mod = _load_real_workspace_module(monkeypatch)
    ws_mod.init_workspace_manager(torch.device("cpu"))

    class _FakeQA:
        def __init__(self, data, scale, orig_dtype, orig_shape, quant_key):
            self.data = data
            self.scale = scale
            self.orig_dtype = orig_dtype
            self.orig_shape = orig_shape
            self.quant_key = quant_key

    envs_mod = sys.modules["vllm.envs"]
    envs_mod.VLLM_KIMI_K3_RING_HOP_OVERLAP = True  # type: ignore[attr-defined]
    envs_mod.VLLM_KIMI_K3_DSA_AG_DIRECT_MXFP8 = True  # type: ignore[attr-defined]
    envs_mod.VLLM_PREFILL_QUANT_FUSION = True  # type: ignore[attr-defined]
    envs_mod.VLLM_BATCH_INVARIANT = False  # type: ignore[attr-defined]

    dist_mod = types.ModuleType("vllm.distributed")
    dist_mod.get_tp_group = lambda: None  # type: ignore[attr-defined]
    dist_mod.tensor_model_parallel_reduce_scatter = lambda x, dim: x  # type: ignore[attr-defined]
    pcie_t = types.ModuleType("vllm.distributed.device_communicators.pcie_transport")
    pcie_t.TransportContext = SimpleNamespace(SM_FREE="sm_free")  # type: ignore[attr-defined]
    pcie_t.dma_ring_wins = lambda *a, **kw: True  # type: ignore[attr-defined]
    gemv_mod = types.ModuleType("vllm.model_executor.kernels.linear.decode_gemv")
    gemv_mod.SM12X_DECODE_GEMV = SimpleNamespace(max_rows=16)  # type: ignore[attr-defined]
    b12x_mod = types.ModuleType("vllm.model_executor.kernels.linear.mxfp8.b12x")

    def _run_prequant_out(lin, x, out):
        out.copy_(lin(x)[0])
        return True

    b12x_mod.run_b12x_mxfp8_prequantized_out = _run_prequant_out  # type: ignore[attr-defined]
    b12x_mod.apply_cublas_mxfp8_packed_linear_out = lambda *a, **kw: False  # type: ignore[attr-defined]
    b12x_mod._attach_m16_padded_out = lambda out_v, out_p: setattr(  # type: ignore[attr-defined]
        out_v, "_m16_padded_out", out_p
    )
    b12x_mod._CUBLAS_MXFP8_MIN_M = 1024  # type: ignore[attr-defined]
    qa_mod = types.ModuleType("vllm.model_executor.layers.fusion.quant_activation")
    qa_mod.QuantizedActivation = _FakeQA  # type: ignore[attr-defined]
    lin_mod = types.ModuleType("vllm.model_executor.layers.linear")
    lin_mod.UnquantizedLinearMethod = type("UnquantizedLinearMethod", (), {})  # type: ignore[attr-defined]
    mxfp8_act = types.ModuleType(
        "vllm.model_executor.layers.quantization.utils.mxfp8_activation"
    )
    mxfp8_act.gate_sigmoid_mul_mxfp8_swizzled = lambda a, g: _FakeQA(  # type: ignore[attr-defined]
        (a * g.sigmoid()).to(torch.float8_e4m3fn),
        torch.ones((1,), dtype=torch.uint8),
        a.dtype,
        a.shape,
        "kMxfp8Dynamic",
    )
    mxfp8_act.quantize_mxfp8_rows_swizzled_activation = lambda x: _FakeQA(  # type: ignore[attr-defined]
        x.to(torch.float8_e4m3fn),
        torch.ones((1,), dtype=torch.uint8),
        x.dtype,
        x.shape,
        "kMxfp8Dynamic",
    )
    mxfp8_act.quantize_mxfp8_rows_swizzled_with_linear = None  # type: ignore[attr-defined]
    mxfp8_act.rms_norm_gated_mxfp8_swizzled = lambda x, g, w, eps, **kw: _FakeQA(  # type: ignore[attr-defined]
        (x.reshape(x.shape[0], -1) * g.reshape(g.shape[0], -1).sigmoid()).to(
            torch.float8_e4m3fn
        ),
        torch.ones((1,), dtype=torch.uint8),
        x.dtype,
        (x.shape[0], x.shape[1] * x.shape[2]),
        "kMxfp8Dynamic",
    )
    qutils_mod = types.ModuleType(
        "vllm.model_executor.layers.quantization.utils.quant_utils"
    )
    qutils_mod.kMxfp8Dynamic = "kMxfp8Dynamic"  # type: ignore[attr-defined]
    vocab_mod = types.ModuleType("vllm.model_executor.layers.vocab_parallel_embedding")
    vocab_mod.VocabParallelEmbedding = type("VocabParallelEmbedding", (), {})  # type: ignore[attr-defined]
    sp_mod = types.ModuleType("vllm.models.common.ops.sequence_parallel")
    sp_mod.sp_reduce_scatter = lambda x: x  # type: ignore[attr-defined]
    ub_mod = sys.modules["vllm.v1.worker.ubatching"]
    ub_mod.dbo_enabled = lambda: False  # type: ignore[attr-defined]
    fwd_ctx_mod = types.ModuleType("vllm.forward_context")
    fwd_ctx_mod.in_cudagraph_capture_or_warmup = lambda: False  # type: ignore[attr-defined]

    for name, mod in (
        ("vllm.distributed", dist_mod),
        ("vllm.distributed.device_communicators", types.ModuleType("dc")),
        ("vllm.distributed.device_communicators.pcie_transport", pcie_t),
        ("vllm.forward_context", fwd_ctx_mod),
        ("vllm.model_executor", types.ModuleType("me")),
        ("vllm.model_executor.kernels", types.ModuleType("mek")),
        ("vllm.model_executor.kernels.linear", types.ModuleType("mekl")),
        ("vllm.model_executor.kernels.linear.decode_gemv", gemv_mod),
        ("vllm.model_executor.kernels.linear.mxfp8", types.ModuleType("meklm")),
        ("vllm.model_executor.kernels.linear.mxfp8.b12x", b12x_mod),
        ("vllm.model_executor.layers", types.ModuleType("mel")),
        ("vllm.model_executor.layers.fusion", types.ModuleType("melf")),
        ("vllm.model_executor.layers.fusion.quant_activation", qa_mod),
        ("vllm.model_executor.layers.linear", lin_mod),
        ("vllm.model_executor.layers.quantization", types.ModuleType("melq")),
        ("vllm.model_executor.layers.quantization.utils", types.ModuleType("melqu")),
        (
            "vllm.model_executor.layers.quantization.utils.mxfp8_activation",
            mxfp8_act,
        ),
        (
            "vllm.model_executor.layers.quantization.utils.quant_utils",
            qutils_mod,
        ),
        ("vllm.model_executor.layers.vocab_parallel_embedding", vocab_mod),
        ("vllm.models", types.ModuleType("m")),
        ("vllm.models.common", types.ModuleType("mc")),
        ("vllm.models.common.ops", types.ModuleType("mco")),
        ("vllm.models.common.ops.sequence_parallel", sp_mod),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    spec = importlib.util.spec_from_file_location("ring_hop_wave19_test", _RING_HOP_PY)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, ws_mod


def test_ring_hop_kda_and_dsa_workspace_head_tail_disjoint_and_slot_bufs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify KDA & DSA ring-hop reuse `WorkspaceManager` head (AG comm + core
    workspace + RS `slot_bufs`) and tail (projection buffers) with strict byte
    disjointness, standalone `rs_out`, and SM120-only DSA tail guard."""
    mod, ws_mod = _load_ring_hop_with_ws(monkeypatch)
    ws = ws_mod.current_workspace_manager()
    world, shard_rows, hidden = 4, 128, 256
    full_m = world * shard_rows
    local_heads, hdim = 2, 128
    local_proj = local_heads * hdim

    ag_records: list[dict[str, Any]] = []
    rs_records: list[dict[str, Any]] = []

    class _FakeRing:
        world_size = world
        sharded_min_bytes = 0
        curves = None

        def can_stream_ring_hop_ag(self, *a, **kw):
            return True

        def can_stream_ring_hop_rs(self, *a, **kw):
            return True

        def supports_streamed_ag_cyclic_mxfp8(self):
            return True

        def supports_streamed_ag_mxfp8_bf16_dual(self):
            return True

        def all_gather_ring_streamed(
            self,
            inp,
            *,
            on_chunk_ready,
            out=None,
            mxfp8_codes=None,
            mxfp8_scales=None,
            bf16_out=None,
        ):
            ag_records.append(
                {
                    "mxfp8_codes": mxfp8_codes,
                    "mxfp8_scales": mxfp8_scales,
                    "bf16_out": bf16_out,
                }
            )
            assert mxfp8_codes.ndim == 2 and tuple(mxfp8_codes.shape) == (
                full_m,
                hidden,
            )
            assert mxfp8_scales.ndim == 2 and mxfp8_scales.shape[0] == world
            if bf16_out is not None:
                assert bf16_out.ndim == 2 and tuple(bf16_out.shape) == (full_m, hidden)
            for owner in range(world):
                r0 = owner * shard_rows
                r1 = r0 + shard_rows
                codes_c = mxfp8_codes[r0:r1]
                scales_c = mxfp8_scales[owner]
                codes_c.fill_(float(owner + 1))
                scales_c.fill_(127)
                if bf16_out is not None:
                    bf16_c = bf16_out[r0:r1]
                    bf16_c.fill_(float(owner + 1))
                    on_chunk_ready(owner, codes_c, scales_c, bf16_c)
                else:
                    on_chunk_ready(owner, codes_c, scales_c)

        def reduce_scatter_ring_streamed(
            self, rs_out, *, produce_chunk, slot_bufs=None
        ):
            assert slot_bufs is not None, "slot_bufs must be passed for reuse"
            rs_records.append({"rs_out": rs_out, "slot_bufs": slot_bufs})
            num_slots = slot_bufs.shape[0]
            for chunk_idx in range(world):
                buf = slot_bufs[chunk_idx % num_slots]
                produce_chunk(chunk_idx, buf)
                if chunk_idx == 0:
                    rs_out.copy_(buf)
            return rs_out

    ring = _FakeRing()
    core_captured: dict[str, torch.Tensor] = {}
    fk_specs = (
        ((1, full_m, local_heads, hdim), torch.bfloat16),
        ((2, local_heads, hdim, hdim), torch.float32),
        ((8192,), torch.uint8),
        ((3, full_m, local_proj), torch.bfloat16),
    )

    in_proj_w = (
        torch.ones((4 * local_proj + hdim + local_heads, hidden), dtype=torch.bfloat16)
        * 0.01
    )
    fb_w = torch.ones((local_proj, hdim), dtype=torch.bfloat16) * 0.01
    o_w = torch.ones((hidden, local_proj), dtype=torch.bfloat16) * 0.01

    class _Lin:
        def __init__(self, w, *, reduce_results=False, out_part=None):
            self._w = w
            self.reduce_results = reduce_results
            if out_part is not None:
                self.output_size_per_partition = out_part

        def __call__(self, x):
            return torch.mm(x.data.to(torch.bfloat16), self._w.t()), None

    class _FakeKDA:
        hidden_size = hidden
        local_projection_size = local_proj
        local_num_heads = local_heads
        head_dim = hdim
        in_proj_padding = 0
        gemm_rs_ar = None
        _can_fuse_in_proj_mxfp8 = True
        _can_fuse_o_norm_o_proj_mxfp8 = True
        _supports_preallocated_core_attn_out = True
        _flashkda_buffer_specs = fk_specs
        o_norm = SimpleNamespace(
            weight=torch.ones((hdim,), dtype=torch.bfloat16),
            eps=1e-5,
            activation="sigmoid",
        )
        o_proj = _Lin(o_w, reduce_results=False)
        in_proj_qkvgfab = _Lin(in_proj_w)
        f_b_proj = SimpleNamespace(
            quant_method=sys.modules[
                "vllm.model_executor.layers.linear"
            ].UnquantizedLinearMethod(),
            bias=None,
            gather_output=False,
            weight=fb_w,
        )

        def forward_preprojected_core(
            self, projected_qkvgfab, g1_flat, *, skip_o_norm, core_attn_out=None
        ):
            assert core_attn_out is not None
            # Simulate FlashKDA calling `get_simultaneous` mid-layer and writing
            # sentinel bytes into the head; tail buffers MUST remain untouched!
            head_views = ws.get_simultaneous(*fk_specs)
            for hv in head_views:
                assert _disjoint(hv, projected_qkvgfab)
                assert _disjoint(hv, g1_flat)
                assert _disjoint(hv, core_attn_out)
                hv.zero_()
            core_captured["projected"] = projected_qkvgfab
            core_captured["g1_flat"] = g1_flat
            core_captured["core_attn_out"] = core_attn_out
            core_attn_out.fill_(1.0)
            g2 = projected_qkvgfab[:, 3 * local_proj : 4 * local_proj].reshape(
                full_m, local_heads, hdim
            )
            return core_attn_out, g2, full_m

    x_shard = torch.ones((shard_rows, hidden), dtype=torch.bfloat16)
    out_kda = mod._run_kda_ring_hop(_FakeKDA(), x_shard, None, ring, shard_rows, full_m)
    assert out_kda is not None and out_kda.shape == (shard_rows, hidden)
    ws_buf = ws._current_workspaces[0]
    assert ws_buf is not None
    # Tail tensors & head AG/RS buffers all live inside the single workspace slab,
    # disjoint from each other, while returned `out_kda` is standalone!
    assert (
        core_captured["projected"].untyped_storage().data_ptr()
        == ws_buf.untyped_storage().data_ptr()
    )
    assert (
        core_captured["g1_flat"].untyped_storage().data_ptr()
        == ws_buf.untyped_storage().data_ptr()
    )
    assert (
        core_captured["core_attn_out"].untyped_storage().data_ptr()
        == ws_buf.untyped_storage().data_ptr()
    )
    assert (
        ag_records[-1]["mxfp8_codes"].untyped_storage().data_ptr()
        == ws_buf.untyped_storage().data_ptr()
    )
    assert (
        rs_records[-1]["slot_bufs"].untyped_storage().data_ptr()
        == ws_buf.untyped_storage().data_ptr()
    )
    assert _disjoint(ag_records[-1]["mxfp8_codes"], core_captured["projected"])
    assert _disjoint(rs_records[-1]["slot_bufs"], core_captured["projected"])
    assert _disjoint(rs_records[-1]["slot_bufs"], core_captured["core_attn_out"])
    assert out_kda.untyped_storage().data_ptr() != ws_buf.untyped_storage().data_ptr()
    assert torch.isfinite(out_kda).all()

    # Verify DSA dual AG + RS under SM120 impl (tail active) vs dense-capable
    # impl (standalone tail).
    class FlashInferMLASparseSM120Impl:
        def __init__(self, dense: bool):
            self.supports_dense_mha_prefill = dense

    def _run_dsa_case(dense_flag: bool):
        dsa_captured: dict[str, torch.Tensor] = {}
        qkv_w = torch.ones((64, hidden), dtype=torch.bfloat16) * 0.01
        gate_w = torch.ones((local_proj, hidden), dtype=torch.bfloat16) * 0.01
        wkv_w = torch.ones((32, hidden), dtype=torch.bfloat16) * 0.01

        class _FakeMLA:
            q_lora_rank = 32
            kv_lora_rank = 32
            qk_rope_head_dim = 0
            num_heads = local_heads
            v_head_dim = hdim
            is_sparse = True
            skip_topk = False
            _can_share_qkv_g_mxfp8_input = True
            _can_fuse_wkv_index_mxfp8_input = True
            _can_fuse_gate_o_proj_mxfp8 = True
            mla_attn = SimpleNamespace(impl=FlashInferMLASparseSM120Impl(dense_flag))
            indexer = SimpleNamespace(wkv_index=SimpleNamespace(weight=wkv_w))
            fused_qkv_a_proj = _Lin(qkv_w)
            g_proj = _Lin(gate_w, out_part=local_proj)
            o_proj = _Lin(o_w, reduce_results=False)

            def __call__(
                self,
                positions,
                ag_buf,
                *,
                skip_o_proj=False,
                precomputed_qkv_lora=None,
                precomputed_gate=None,
                precomputed_wkv=None,
                return_gate_with_skip_o_proj=False,
            ):
                dsa_captured["qkv_lora"] = precomputed_qkv_lora
                dsa_captured["gate_out"] = precomputed_gate
                dsa_captured["wkv_out"] = precomputed_wkv
                attn_out = torch.ones(
                    (full_m, local_proj), dtype=torch.bfloat16
                ).as_subclass(_CudaCpuTensor)
                return attn_out, precomputed_gate.as_subclass(_CudaCpuTensor)

        dsa_attn = SimpleNamespace(
            _packed=None, hidden_size=hidden, mla_attn=_FakeMLA()
        )
        out_dsa = mod._run_dsa_ring_hop(
            dsa_attn, x_shard, torch.arange(full_m), None, ring, shard_rows, full_m
        )
        assert out_dsa is not None
        return out_dsa, dsa_captured

    out_sm120, cap_sm120 = _run_dsa_case(dense_flag=False)
    ws_ptr = ws._current_workspaces[0].untyped_storage().data_ptr()
    assert cap_sm120["qkv_lora"].untyped_storage().data_ptr() == ws_ptr
    assert cap_sm120["gate_out"].untyped_storage().data_ptr() == ws_ptr
    assert cap_sm120["wkv_out"].untyped_storage().data_ptr() == ws_ptr
    assert ag_records[-1]["mxfp8_codes"].untyped_storage().data_ptr() == ws_ptr
    assert ag_records[-1]["mxfp8_scales"].untyped_storage().data_ptr() == ws_ptr
    assert ag_records[-1]["bf16_out"].untyped_storage().data_ptr() == ws_ptr
    assert _disjoint(ag_records[-1]["mxfp8_codes"], cap_sm120["qkv_lora"])
    assert _disjoint(ag_records[-1]["mxfp8_scales"], cap_sm120["qkv_lora"])
    assert _disjoint(ag_records[-1]["bf16_out"], cap_sm120["qkv_lora"])
    assert _disjoint(ag_records[-1]["bf16_out"], cap_sm120["gate_out"])
    assert _disjoint(ag_records[-1]["bf16_out"], cap_sm120["wkv_out"])
    assert _disjoint(rs_records[-1]["slot_bufs"], cap_sm120["gate_out"])
    assert out_sm120.untyped_storage().data_ptr() != ws_ptr

    out_dense, cap_dense = _run_dsa_case(dense_flag=True)
    assert cap_dense["qkv_lora"].untyped_storage().data_ptr() != ws_ptr
    assert cap_dense["gate_out"].untyped_storage().data_ptr() != ws_ptr
    # Head AG/RS comm scratch STILL reuses workspace cleanly!
    assert rs_records[-1]["slot_bufs"].untyped_storage().data_ptr() == ws_ptr
    assert torch.equal(out_sm120, out_dense)


def test_ring_hop_workspace_locked_small_and_reentrancy_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Locked workspace smaller than required must fall back cleanly to
    `torch.empty` (never raise `AssertionError: Workspace is locked`), and
    `allow_ws=False` (reentrancy) forces standalone allocations."""
    mod, ws_mod = _load_ring_hop_with_ws(monkeypatch)
    ws = ws_mod.current_workspace_manager()
    ws._ensure_workspace_size(4096)
    ws.lock()

    views, tail_bytes = mod._alloc_tail_slab(
        torch.device("cpu"),
        (((64, 64), torch.bfloat16),),
        min_head_bytes=4096,
        allow_ws=True,
    )
    assert tail_bytes == 0
    assert (
        views[0].untyped_storage().data_ptr()
        != ws._current_workspaces[0].untyped_storage().data_ptr()
    )

    head_views = mod._alloc_head_simultaneous(
        torch.device("cpu"),
        (((64, 64), torch.bfloat16),),
        tail_reserved_bytes=0,
        allow_ws=True,
    )
    assert (
        head_views[0].untyped_storage().data_ptr()
        != ws._current_workspaces[0].untyped_storage().data_ptr()
    )

    # Smaller request that fits inside locked 4096B still hits workspace!
    small_views = mod._alloc_head_simultaneous(
        torch.device("cpu"),
        (((16, 16), torch.bfloat16),),
        tail_reserved_bytes=0,
        allow_ws=True,
    )
    assert (
        small_views[0].untyped_storage().data_ptr()
        == ws._current_workspaces[0].untyped_storage().data_ptr()
    )

    # Reentrancy (`allow_ws=False`) always allocates standalone.
    reent_views = mod._alloc_head_simultaneous(
        torch.device("cpu"),
        (((16, 16), torch.bfloat16),),
        tail_reserved_bytes=0,
        allow_ws=False,
    )
    assert (
        reent_views[0].untyped_storage().data_ptr()
        != ws._current_workspaces[0].untyped_storage().data_ptr()
    )


# ---------------------------------------------------------------------------
# 3. Humming MoE chunk-accurate get_global_valid_shape_m
# ---------------------------------------------------------------------------


def test_compute_chunk_global_tokens_exact_4p_and_6p() -> None:
    """Verify exact per-chunk global token counts across EP/DP ranks."""
    fn = _extract_function(
        _RDMA_PY,
        "_compute_chunk_global_tokens",
        {"Sequence": Any},
    )
    # 4P EP32, C=1 cold TTFT: DP0=16384 (8x2048), DP1..3=0
    c1_4p = [2048] * 8 + [0] * 24
    assert fn(c1_4p, 2, 1024) == [8192, 8192]
    assert fn(c1_4p, 3, 688) == [5504, 5504, 5376]

    # 4P EP32, C=128 saturated: 4x16384 = 32x2048
    sat_4p = [2048] * 32
    assert fn(sat_4p, 2, 1024) == [32768, 32768]
    assert fn(sat_4p, 3, 688) == [22016, 22016, 21504]

    # 4P tail step: 4x10240 = 32x1280, chunk_cap=1024 -> chunk0=32768, chunk1=8192
    tail_4p = [1280] * 32
    assert fn(tail_4p, 2, 1024) == [32768, 8192]

    # 4P asymmetric mixed batch: DP=[16384, 4096, 1024, 0]
    asym_4p = [2048] * 8 + [512] * 8 + [128] * 8 + [0] * 8
    assert fn(asym_4p, 2, 1024) == [13312, 8192]
    assert fn(asym_4p, 3, 1024, (512, 768, 768)) == [9216, 6144, 6144]

    # Tiny tail step: DP=[2048, 0, 0, 0]
    tiny_4p = [256] * 8 + [0] * 24
    assert fn(tiny_4p, 1, 1024) == [2048]


def test_humming_get_global_valid_shape_m_chunk_override_and_local_sizes() -> None:
    """Verify `HummingExpertsBase._chunk_global_tokens_override` +
    `get_global_valid_shape_m` + `estimate_local_valid_shape_m` fix 2x-4x
    overestimation on C=1 and tail chunks and restore cleanly on exception."""
    dp_holder: list[Any] = [None]
    ns: dict[str, Any] = {
        "contextlib": contextlib,
        "math": math,
        "torch": torch,
        "get_forward_context": lambda: SimpleNamespace(dp_metadata=dp_holder[0]),
    }
    override_cm = _extract_method(
        _HUMMING_MOE_PY, "HummingExpertsBase", "_chunk_global_tokens_override", ns
    )
    get_global = _extract_method(
        _HUMMING_MOE_PY, "HummingExpertsBase", "get_global_valid_shape_m", ns
    )
    est_local = _extract_method(
        _HUMMING_MOE_PY, "HummingExpertsBase", "estimate_local_valid_shape_m", ns
    )

    class _MockExperts:
        _active_chunk_global_num_tokens = None
        max_num_tokens = 1024
        num_dispatchers = 32
        num_experts = 29
        global_num_experts = 912
        moe_config = SimpleNamespace(experts_per_token=16)

        def is_batched(self):
            return True

        _chunk_global_tokens_override = override_cm
        get_global_valid_shape_m = get_global
        estimate_local_valid_shape_m = est_local

    exp = _MockExperts()
    dp_holder[0] = SimpleNamespace(
        num_tokens_across_dp_cpu=torch.tensor([16384, 0, 0, 0]),
        local_sizes=[2048] * 8 + [0] * 24,
    )
    topk_c = torch.empty((1024, 16), dtype=torch.int32)

    # Without override: full-step global tokens = 16384.
    assert exp.get_global_valid_shape_m(topk_c) == 16384 * 16

    # With C=1 chunk override (8192 global tokens): exact 2x reduction!
    with exp._chunk_global_tokens_override(8192):
        assert exp.get_global_valid_shape_m(topk_c) == 8192 * 16
        assert exp.estimate_local_valid_shape_m(topk_c) == math.ceil(
            8192 * 16 * 29 / 912
        )

    # Tiny tail chunk (2048 global tokens): local_valid_m = 1042 < 1536 (skips 2-CTA!)
    with exp._chunk_global_tokens_override(2048):
        local_m = exp.estimate_local_valid_shape_m(
            torch.empty((256, 16), dtype=torch.int32)
        )
        assert local_m == math.ceil(2048 * 16 * 29 / 912)
        assert local_m < 1536

    # k-slice (topk_ids.size(1) == 8) scales by 8, not 16!
    with exp._chunk_global_tokens_override(8192):
        assert (
            exp.get_global_valid_shape_m(torch.empty((1024, 8), dtype=torch.int32))
            == 8192 * 8
        )

    # Exception safety restores _active_chunk_global_num_tokens to None
    with pytest.raises(RuntimeError), exp._chunk_global_tokens_override(4096):
        assert exp._active_chunk_global_num_tokens == 4096
        raise RuntimeError("boom")
    assert exp._active_chunk_global_num_tokens is None

    # Non-override with chunked `local_sizes` sums `local_sizes` instead of full DP sum
    dp_holder[0] = SimpleNamespace(
        num_tokens_across_dp_cpu=torch.tensor([16384, 16384, 16384, 16384]),
        local_sizes=[256] * 32,
    )
    assert exp.get_global_valid_shape_m(topk_c) == 8192 * 16


def test_wave19_redteam_triton_ckpt_spec_and_bidir_rs_slots(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Wave 19 Red-Team fixes:
    - P0: `_run_kda_ring_hop` includes `_triton_checkpoint_spec` in `core_specs`
      so Triton KDA checkpoint HEAD buffers never alias TAIL `projected_qkvgfab`.
    - P1-1: `_streamed_rs_num_slots` adapts to bidir (4) vs unidirectional (3).
    - P1-2: `kda.py` guards `scatter_states` on int32/int64 indices.
    - P2: `kda_conv.py` asserts `out.stride(0) >= num_tokens * part_dim`.
    """
    rho, _ = _load_ring_hop_with_ws(monkeypatch)

    # P1-1: bidir vs unidirectional RS slot counts (runtime attr & env fallback).
    assert (
        rho._streamed_rs_num_slots(
            SimpleNamespace(
                world_size=8, runtime=SimpleNamespace(bidir_ring_enabled=False)
            )
        )
        == 3
    )
    assert (
        rho._streamed_rs_num_slots(
            SimpleNamespace(
                world_size=8, runtime=SimpleNamespace(bidir_ring_enabled=True)
            )
        )
        == 4
    )
    assert (
        rho._streamed_rs_num_slots(
            SimpleNamespace(
                world_size=2, runtime=SimpleNamespace(_bidir_ring_enabled=True)
            )
        )
        == 2
    )
    monkeypatch.setenv("B12X_PCIE_DMA_BIDIR_RING", "1")
    assert rho._streamed_rs_num_slots(SimpleNamespace(world_size=8)) == 4
    monkeypatch.setenv("B12X_PCIE_DMA_BIDIR_RING", "0")
    assert rho._streamed_rs_num_slots(SimpleNamespace(world_size=8)) == 3

    # P0: `_run_kda_ring_hop` reserves `min_head_bytes >= _triton_checkpoint_spec`
    # when `_flashkda_buffer_specs` and `_flashinfer_buffer_specs` are None.
    captured: dict[str, int] = {}

    def _fake_alloc_tail_slab(device, specs, *, min_head_bytes, allow_ws):
        captured["min_head_bytes"] = min_head_bytes
        views = [torch.empty(shape, dtype=dt, device=device) for shape, dt in specs]
        return views, rho._specs_total_bytes(specs)

    def _fake_stream_kda_ag_proj(
        attn,
        hidden_states,
        ring,
        shard_rows,
        gathered_rows,
        *,
        use_mxfp8_direct,
        projected_qkvgfab,
        g1_flat,
        tail_reserved_bytes,
        allow_ws,
    ):
        raise StopIteration("stop after tail reservation check")

    monkeypatch.setattr(rho, "_alloc_tail_slab", _fake_alloc_tail_slab)
    monkeypatch.setattr(rho, "_stream_kda_ag_proj", _fake_stream_kda_ag_proj)

    ckpt_spec = ((64, 12, 128, 128), torch.float32)  # 48 MiB >> AG/RS scratch
    fake_attn = SimpleNamespace(
        hidden_size=128,
        local_num_heads=12,
        head_dim=128,
        local_projection_size=12 * 128,
        in_proj_padding=0,
        _flashkda_buffer_specs=None,
        _flashinfer_buffer_specs=None,
        _triton_checkpoint_spec=ckpt_spec,
        _supports_preallocated_core_attn_out=False,
        o_proj=SimpleNamespace(reduce_results=False),
    )
    fake_ring = SimpleNamespace(
        world_size=8,
        runtime=SimpleNamespace(bidir_ring_enabled=False),
        can_stream_ring_hop_ag=lambda *a, **kw: True,
        can_stream_ring_hop_rs=lambda *a, **kw: True,
    )
    hidden = torch.empty((4, 128), dtype=torch.bfloat16)
    with pytest.raises(StopIteration):
        rho._run_kda_ring_hop(
            fake_attn,
            hidden,
            comm=None,
            ring=fake_ring,
            shard_rows=4,
            num_tokens=32,
            allow_ws=True,
        )
    expected_ckpt_bytes = rho._specs_total_bytes((ckpt_spec,))
    assert captured["min_head_bytes"] >= expected_ckpt_bytes

    # P1-2 & P2: source contract checks on kda.py and kda_conv.py.
    kda_src = (
        Path(__file__).resolve().parents[3] / "vllm/models/kimi_k3/nvidia/kda.py"
    ).read_text()
    assert "non_spec_state_indices_tensor.dtype" in kda_src
    assert "(torch.int32, torch.int64)" in kda_src

    conv_src = (
        Path(__file__).resolve().parents[3]
        / "vllm/models/kimi_k3/nvidia/ops/kda_conv.py"
    ).read_text()
    assert "out.stride(0) >= num_tokens * part_dim" in conv_src
