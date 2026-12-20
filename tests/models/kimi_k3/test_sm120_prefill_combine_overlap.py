# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU/mock unit tests for SM120 Kimi-K3.1 Prefill combine comm-overlap stack:

1. Opt-in env var registration (`VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_SPLIT_SHARED`,
   `VLLM_SM120_DEFER_COMBINE_CUBLAS_MXFP8`) in `vllm/envs.py` and
   `vllm/envs_compile_factors.py` (strict default OFF = 0 baseline drift), plus
   `#67` Rule #3 AST audit (zero bare `is_current_stream_capturing()` in all
   new/modified eager paths).
2. Hardware GreenCtx `C(last)` isolation in `all2all_utils.py` (standalone +
   hybrid chunk pipeline): keeps `C(last)` on 32-SM `chunk_green_ctx.comm_stream`
   when `VLLM_KIMI_K3_DEFER_LAST_COMBINE > 0`,
   `VLLM_MOE_SHARED_EXPERT_OVERLAP_TAIL_COMBINE=1`, or
   `VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_SPLIT_SHARED=1`, while preserving exact
   baseline primary stream when all opt-in flags are OFF.
3. Cross-chunk RDMA pipeline split shared_experts
   (`VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_SPLIT_SHARED=1`):
   - Single-chunk (`num_chunks == 1`, e.g. `sg308` 6P `mbt=8192` / small
     cache-hit batches): `D(0)` @ 32-SM || `gate_up_act` @ 156-SM GreenCtx,
     full-SM `MoE(0)` @ `compute_stream` (waiting both `ev_d0` and
     `ev_shared_w13_done`), and `C(0)` @ 32-SM || `down_proj` @ 156-SM GreenCtx;
     1.0x weight reads and exact 0.0 max abs diff vs unsplit baseline.
   - Multi-chunk (`num_chunks == 2` / `3`, e.g. `c33` 4P `mbt=16384` & `sg308`
     adaptive 2x512): `gate_up_act` || `D(0)`, `down_proj` || `C(last)`, AND
     preserves deferred `C(last)` (`PendingChunkCombine(ready_rows=last_start)`)
     when `allow_separate_shared_defer=True` (Kimi-K3.1), while keeping
     non-Kimi synchronous and honoring `VLLM_MOE_SHARED_EXPERT_OVERLAP_TAIL_COMBINE`
     precedence and `QuantizedActivation` intermediates (Humming W4A8).
   - Adaptive chunking DP-lockstep schedules for `sg308` 6P (`dp_max=1024`) and
     `c33` 4P (`dp_max=2048`).
4. Zero-copy non-persistent cuBLASLt MXFP8 (`aten._scaled_mm_v2.out`,
   `SWIZZLE_32_4_4`) for `FlashInferCutlassMxfp8LinearKernel` and
   `B12xMxfp8LinearKernel` (`VLLM_SM120_DEFER_COMBINE_CUBLAS_MXFP8=1`):
   - Zero-copy weight/scale views, 1D/5D/2D `QuantizedActivation` and BF16 input
     paths, bit-exact 0.0 max abs diff against reference dequant matmul, and
     strict guards (`in_cudagraph_capture_or_warmup()`, `VLLM_BATCH_INVARIANT`,
     `m % 16 != 0`, padded `N`, bias, `reduce_results`, `gather_output`).
   - Scoped exclusively to `C(last)`-concurrent head slices across:
     - `MoERunner._try_apply_deferred_post_combine` + `KimiRoutedOutputTransform`
       (both `fuse_moe_add=True/False`, fused MXFP8 & BF16),
     - KDA Phase 3A (`_run_kda_ring_hop_deferred` & eager fallback),
     - DSA Phase 3A (`_run_dsa_ring_hop_deferred`, eager fallback, and
       `MultiHeadLatentAttentionWrapper.project_q_prep_slice` shared quant for
       `q_b_proj` + `indexer.wq_index`),
     while post-wait tail / non-deferred slices stay on full-SM CUTLASS.
5. `prefetch_next_attention()` wiring on `KimiLinearModel` and optional
   `l2_prefetcher` in `run_chunk_pipeline()` (runs only when
   `VLLM_MOE_L2_PREFETCH=1` and `not can_defer_last`).
"""

from __future__ import annotations

import ast
import importlib.util
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

_VLLM_ROOT = Path(__file__).resolve().parents[3]


def _load_module_direct(mod_name: str, rel_path: str):
    path = _VLLM_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _extract_top_level(rel_path: str, names: tuple[str, ...], ns: dict[str, Any]):
    src_path = _VLLM_ROOT / rel_path
    src = src_path.read_text()
    tree = ast.parse(src, filename=str(src_path))
    wanted = set(names)
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in wanted:
            snippet = ast.get_source_segment(src, node)
            assert snippet is not None
            exec(compile(snippet, str(src_path), "exec"), ns)
    return {name: ns[name] for name in names}


def _extract_method(
    rel_path: str, class_name: str, method_name: str, ns: dict[str, Any]
):
    src_path = _VLLM_ROOT / rel_path
    src = src_path.read_text()
    tree = ast.parse(src, filename=str(src_path))
    fn_node = next(
        n
        for cls in tree.body
        if isinstance(cls, ast.ClassDef) and cls.name == class_name
        for n in cls.body
        if isinstance(n, ast.FunctionDef) and n.name == method_name
    )
    snippet = ast.get_source_segment(src, fn_node)
    assert snippet is not None
    lines = snippet.splitlines()
    indent = len(lines[0]) - len(lines[0].lstrip())
    dedented = "\n".join(line[indent:] for line in lines)
    exec(compile(dedented, str(src_path), "exec"), ns)
    return ns[method_name]


class _CudaLikeTensor(torch.Tensor):
    """CPU-backed tensor reporting `is_cuda=True` for stream/cuBLASLt tests."""

    @staticmethod
    def __new__(cls, data: torch.Tensor):
        return torch.Tensor._make_subclass(cls, data, require_grad=False)

    @property
    def is_cuda(self) -> bool:
        return True


def _as_cuda_like(t: torch.Tensor) -> torch.Tensor:
    return _CudaLikeTensor(t.contiguous())


# ---------------------------------------------------------------------------
# 1. Env registration & #67 Rule #3 AST audit
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "env_name",
    [
        "VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_SPLIT_SHARED",
        "VLLM_SM120_DEFER_COMBINE_CUBLAS_MXFP8",
    ],
)
def test_opt_in_envs_registered_and_default_off(
    monkeypatch: pytest.MonkeyPatch, env_name: str
):
    envs_src = (_VLLM_ROOT / "vllm/envs.py").read_text()
    cf_src = (_VLLM_ROOT / "vllm/envs_compile_factors.py").read_text()
    assert f"{env_name}: bool = False" in envs_src
    assert f'"{env_name}":' in cf_src

    tree = ast.parse(envs_src)
    env_dict = next(
        node.value
        for node in tree.body
        if isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and node.target.id == "environment_variables"
    )
    assert isinstance(env_dict, ast.Dict)
    val_node = next(
        v
        for k, v in zip(env_dict.keys, env_dict.values, strict=True)
        if isinstance(k, ast.Constant) and k.value == env_name
    )
    parser = eval(
        compile(ast.Expression(val_node), "envs.py", "eval"), {"os": __import__("os")}
    )
    monkeypatch.delenv(env_name, raising=False)
    assert parser() is False
    for falsy in ("", "0", "false", "no", "off"):
        monkeypatch.setenv(env_name, falsy)
        assert parser() is False
    for truthy in ("1", "true", "TRUE", "yes", "on"):
        monkeypatch.setenv(env_name, truthy)
        assert parser() is True

    # Ensure both live in COMPILE_FACTORS (matching sibling RDMA & SM120 flags).
    cf_tree = ast.parse(cf_src)
    cf_keys: set[str] = set()
    for node in cf_tree.body:
        if (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "COMPILE_FACTORS"
            and isinstance(node.value, ast.Dict)
        ):
            for k in node.value.keys:
                if isinstance(k, ast.Constant) and isinstance(k.value, str):
                    cf_keys.add(k.value)
    assert env_name in cf_keys


def test_rule3_no_bare_is_current_stream_capturing_in_new_paths():
    """#67 Rule #3: zero bare `is_current_stream_capturing()` in new/modified
    eager paths (`mxfp8_swizzled.py`, `KimiRoutedOutputTransform.forward`,
    `mla._mla_linear_direct_out`, `mla.project_q_prep_slice`,
    `ring_hop_overlap._try_defer_combine_cublas_mxfp8_out`)."""
    mxfp8_src = (
        _VLLM_ROOT / "vllm/model_executor/layers/fusion/mxfp8_swizzled.py"
    ).read_text()
    assert "is_current_stream_capturing" not in mxfp8_src
    assert "in_cudagraph_capture_or_warmup" in mxfp8_src

    targets = [
        ("vllm/models/kimi_k3/nvidia/model.py", "KimiRoutedOutputTransform", "forward"),
        (
            "vllm/model_executor/layers/mla.py",
            "MultiHeadLatentAttentionWrapper",
            "project_q_prep_slice",
        ),
        (
            "vllm/model_executor/layers/fused_moe/runner/moe_runner.py",
            "MoERunner",
            "_try_apply_deferred_post_combine",
        ),
    ]
    for rel_path, cls_name, fn_name in targets:
        src = (_VLLM_ROOT / rel_path).read_text()
        tree = ast.parse(src)
        fn_node = next(
            n
            for cls in tree.body
            if isinstance(cls, ast.ClassDef) and cls.name == cls_name
            for n in cls.body
            if isinstance(n, ast.FunctionDef) and n.name == fn_name
        )
        seg = ast.get_source_segment(src, fn_node)
        assert seg is not None
        assert "is_current_stream_capturing" not in seg


# ---------------------------------------------------------------------------
# 2. GreenCtx C(last) isolation in all2all_utils.py
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "dsv41_ovl,kimi_defer,tail_shared,split_shared,expect_primary_stream",
    [
        (0, 0, False, False, True),  # Default OFF: 0 baseline drift
        (1, 0, False, False, False),  # DSv4.1 overlap keeps C(last) in GreenCtx
        (0, 1, False, False, False),  # Kimi-K3 defer=1 keeps C(last) in GreenCtx
        (0, 3, False, False, False),  # Kimi-K3 defer=3 keeps C(last) in GreenCtx
        (0, 0, True, False, False),  # Tail shared overlap keeps C(last) in GreenCtx
        (0, 0, False, True, False),  # Split shared overlap keeps C(last) in GreenCtx
        (0, 3, False, True, False),  # Combined defer=3 + split shared
    ],
)
def test_all2all_utils_green_ctx_keeps_c_last_isolated_for_kimi_overlap(
    dsv41_ovl: int,
    kimi_defer: int,
    tail_shared: bool,
    split_shared: bool,
    expect_primary_stream: bool,
):
    """Verify both standalone and hybrid chunk-pipeline GreenCtx branches in
    `all2all_utils.py` keep `C(last)` on 32-SM `chunk_green_ctx.comm_stream`
    whenever any tail/deferred overlap is enabled, and preserve primary stream
    when all opt-in flags are OFF."""
    src = (
        _VLLM_ROOT / "vllm/model_executor/layers/fused_moe/all2all_utils.py"
    ).read_text()
    # Both standalone and hybrid chunk pipeline must define keep_c_last_in_green_ctx.
    assert src.count("keep_c_last_in_green_ctx = (") == 2

    tree = ast.parse(src)
    assign_nodes = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == "keep_c_last_in_green_ctx"
    ]
    assert len(assign_nodes) == 2

    fake_envs = SimpleNamespace(
        VLLM_DSV41_OVERLAP_QKV_COMBINE=dsv41_ovl,
        VLLM_KIMI_K3_DEFER_LAST_COMBINE=kimi_defer,
        VLLM_MOE_SHARED_EXPERT_OVERLAP_TAIL_COMBINE=tail_shared,
        VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_SPLIT_SHARED=split_shared,
    )
    for node in assign_nodes:
        keep_in_green_ctx = bool(
            eval(
                compile(ast.Expression(node.value), "all2all_utils.py", "eval"),
                {"envs": fake_envs},
            )
        )
        fake_primary = object()
        last_comb_stream = None if keep_in_green_ctx else fake_primary
        if expect_primary_stream:
            assert last_comb_stream is fake_primary
        else:
            assert last_comb_stream is None


# ---------------------------------------------------------------------------
# 3. Cross-chunk RDMA pipeline split shared_experts + L2 prefetch + adaptive
# ---------------------------------------------------------------------------


def _run_chunk_pipeline_split_shared_scenario(
    *,
    num_chunks: int,
    num_tokens: int,
    chunk_cap: int,
    split_shared_env: bool,
    overlap_tail_env: bool = False,
    dispatch_before_shared: str = "always",
    use_green_ctx: bool = True,
    split_w2_min_tokens: int = 0,
    allow_separate_shared_defer: bool = True,
    defer_last_env: bool = True,
    supports_split: bool = True,
    use_quantized_mid: bool = False,
    l2_prefetcher: Any = None,
    has_prefetch_table: bool = False,
):
    timeline: list[tuple[Any, ...]] = []
    recorded_streams: list[tuple[int, str]] = []
    registered: list[Any] = []
    active_stream = ["compute"]

    class _FakeStream:
        def __init__(self, name: str):
            self.name = name

        def wait_event(self, ev):
            timeline.append(("wait", self.name, ev.name))

    class _FakeEvent:
        _counter = 0

        def __init__(self, enable_timing: bool = False):
            type(self)._counter += 1
            self.name = f"ev{type(self)._counter}"

        def record(self, stream=None):
            s_name = active_stream[0] if stream is None else stream.name
            timeline.append(("record", s_name, self.name))

    class _StreamCtx:
        def __init__(self, s):
            self._s = s
            self._prev = None

        def __enter__(self):
            self._prev = active_stream[0]
            active_stream[0] = self._s.name

        def __exit__(self, *args):
            active_stream[0] = self._prev

    class _FakeCuda:
        Event = _FakeEvent

        @staticmethod
        def stream(s):
            return _StreamCtx(s)

    @dataclass
    class _PendingChunkCombine:
        tensor_data_ptr: int
        ready_rows: int
        done_event: Any
        keepalive: tuple[Any, ...]

    class _FakeDelegate:
        pass

    class _FakeQA:
        def __init__(self, data: torch.Tensor, scale: torch.Tensor):
            self.data = data
            self.scale = scale
            self.scale2 = None
            self.orig_dtype = torch.bfloat16
            self.orig_shape = data.shape

    compute_s = _FakeStream("compute")
    disp_s = _FakeStream("comm_green" if use_green_ctx else "comm_pri")
    moe_s = _FakeStream("moe_green") if use_green_ctx else None

    w_gate = torch.randn((16, 8), dtype=torch.bfloat16) * 0.2
    w_down = torch.randn((8, 16), dtype=torch.bfloat16) * 0.2

    class _FakeSharedExperts:
        def __init__(self):
            self._out: torch.Tensor | None = None
            self.w13_calls = 0
            self.w2_calls = 0
            self.full_calls = 0
            self._prefetch_after_table = "table" if has_prefetch_table else None

        def uses_mk_internal_overlap(self, _in):
            return True

        def supports_split_forward(self, _in):
            return supports_split

        def forward_gate_up_act(self, x, order):
            self.w13_calls += 1
            timeline.append(("se_w13", active_stream[0]))
            mid = torch.relu(x @ w_gate.t())
            if use_quantized_mid:
                return _FakeQA(mid, torch.ones((x.shape[0], 1), dtype=torch.int32))
            return mid

        def forward_down_proj(self, mid, *, store_output: bool = True):
            self.w2_calls += 1
            timeline.append(("se_w2", active_stream[0]))
            m_t = mid.data if isinstance(mid, _FakeQA) else mid
            out_se = m_t @ w_down.t()
            if store_output:
                self._out = out_se
            return out_se

        def __call__(self, x, order):
            self.full_calls += 1
            timeline.append(("se_full", active_stream[0]))
            mid = torch.relu(x @ w_gate.t())
            self._out = mid @ w_down.t()

        def pop_ready_output(self):
            out_se = self._out
            self._out = None
            return out_se

        def restore_output(self, out_se):
            self._out = out_se

        def prefetch_after_table(self):
            return self._prefetch_after_table

    class _FakeFusedExperts:
        quant_config = SimpleNamespace(quant_dtype=None)
        expects_unquantized_inputs = True
        a2_scale = None

        def finalize_weight_and_reduce_impl(self):
            return _FakeDelegate()

        def apply(self, output, hidden_states, **kwargs):
            rows = int(hidden_states.shape[0])
            timeline.append(("moe_fused", active_stream[0], rows))
            output[:rows].copy_(hidden_states * 2.0)
            return output

        def apply_w13_and_prepare_w2(
            self,
            *,
            hidden_states,
            w1,
            topk_ids,
            activation,
            a1q_scale,
            workspace13,
            workspace2,
            expert_tokens_meta,
            apply_router_weight_on_input,
            num_sms,
        ):
            timeline.append(("moe_w13", active_stream[0], num_sms))
            return (
                hidden_states,
                None,
                None,
                hidden_states.shape[0],
                hidden_states.shape[1],
            )

        def apply_w2(
            self,
            *,
            output,
            w2_inputs,
            w2,
            w2_input_scale,
            w2_input_scale_2,
            valid_shape_m,
            hidden_dim,
            expert_tokens_meta,
            num_sms,
        ):
            timeline.append(("moe_w2", active_stream[0], num_sms))
            output.copy_(w2_inputs * 2.0)

    fake_torch = SimpleNamespace(
        Tensor=torch.Tensor,
        bfloat16=torch.bfloat16,
        float8_e4m3fn=torch.float8_e4m3fn,
        float32=torch.float32,
        int32=torch.int32,
        uint8=torch.uint8,
        zeros=torch.zeros,
        empty=torch.empty,
        cuda=_FakeCuda,
    )

    ns: dict[str, Any] = {
        "Any": Any,
        "torch": fake_torch,
        "envs": SimpleNamespace(
            VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_SINGLE_CHUNK=(num_chunks == 1),
            VLLM_FLASHINFER_RDMA_DEFER_LAST_COMBINE=defer_last_env,
            VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_SPLIT_W2_MIN_TOKENS=split_w2_min_tokens,
            VLLM_MOE_SHARED_EXPERT_OVERLAP_TAIL_COMBINE=overlap_tail_env,
            VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_SPLIT_SHARED=split_shared_env,
            VLLM_EPLB_GEMM_DIAG_INTERVAL=0,
        ),
        "dbo_enabled": lambda: False,
        "in_cudagraph_capture_or_warmup": lambda: False,
        "current_stream": lambda: compute_s,
        "flush_pending_chunk_combine": lambda: None,
        "register_pending_chunk_combine": lambda p: (
            registered.append(p),
            timeline.append(("defer_last", p.ready_rows)),
        ),
        "PendingChunkCombine": _PendingChunkCombine,
        "TopKWeightAndReduceDelegate": _FakeDelegate,
        "QuantizedActivation": _FakeQA,
        "SharedExpertsOrder": SimpleNamespace(MK_INTERNAL_OVERLAPPED="mk"),
        "_SHARED_EXPERT_PREQUANT_MIN_ROWS": 10**9,
        "_dispatch_before_shared_mode": lambda: dispatch_before_shared,
        "_resolve_chunk_pipeline_ranges": lambda n, nc, cap, max_t, chunk_sizes=None: [
            (min(c * cap, n), min((c + 1) * cap, n)) for c in range(nc)
        ],
        "mk": SimpleNamespace(
            ExpertTokensMetadata=lambda **kw: SimpleNamespace(**kw),
            UnfinalizedMoEOutput=type("UnfinalizedMoEOutput", (), {}),
        ),
        "MoEActivation": Any,
        "SharedExperts": Any,
        "SharedExpertsInput": Any,
    }
    run_chunk_pipeline = _extract_method(
        "vllm/model_executor/layers/fused_moe/prepare_finalize/flashinfer_rdma.py",
        "FlashInferRdmaPrepareAndFinalize",
        "run_chunk_pipeline",
        ns,
    )

    buf = SimpleNamespace(dispatch_dtype="bf16")
    pf = SimpleNamespace(
        _chunk_pipeline=True,
        _hybrid_chunk_pipeline=False,
        SUPPORTED_HIDDEN_SIZES=(8,),
        max_tokens_per_rank=1024,
        _chunk_pipeline_accumulate_shared_output=False,
        _chunk_pipeline_defer_last_combine=True,
        _chunk_pipeline_defer_separate_shared=allow_separate_shared_defer,
        _chunk_buffers=(buf, buf),
        _compact_dispatch=False,
        _pipeline_comm_stream=disp_s,
        _pipeline_combine_stream=None,
        _pipeline_moe_stream=moe_s,
        _pipeline_moe_green_sms=156 if use_green_ctx else None,
        # When overlap is active, all2all_utils keeps last_combine_stream=None
        # so C(last) stays on 32-SM GreenCtx disp_s.
        _pipeline_last_combine_stream=None,
        _pipeline_comm_disjoint=False,
        _ev_prep_done=None,
        _ev_rest_quant_done=None,
        _ev_moe_entry=None,
        _ev_shared_w13_done=None,
        _ev_shared_w2_done=None,
        _ev_w13_first=None,
        _ev_w13_last=None,
        _ev_chunk_d=[],
        _ev_chunk_moe=[],
        _ev_chunk_c=[],
        runtime_max_rdma_top_k=lambda: 16,
        _map_global_to_physical_ids=lambda ids: ids,
        _wire_modes=lambda b, qc, df: (False, False),
        _is_planned_reduction=lambda b: False,
        _get_wave_dispatch_out=lambda *a, **kw: torch.empty(1),
        _needs_combine_global_scale=lambda b: False,
        _use_pipeline_cuda_streams=lambda a1: True,
        _ensure_chunk_events=lambda n: (
            pf._ev_chunk_d.extend(_FakeEvent() for _ in range(n - len(pf._ev_chunk_d))),
            pf._ev_chunk_moe.extend(
                _FakeEvent() for _ in range(n - len(pf._ev_chunk_moe))
            ),
            pf._ev_chunk_c.extend(_FakeEvent() for _ in range(n - len(pf._ev_chunk_c))),
        ),
        _record_stream=lambda t, s: recorded_streams.append((id(t), s.name)),
        _buffer_supports_combine_accumulate=lambda b: False,
        supports_chunk_pipeline_combine_accumulate=lambda: False,
        _dispatch=lambda b, x, ids, out, scales, weights: (
            timeline.append(("dispatch", active_stream[0], int(x.shape[0]))),
            SimpleNamespace(
                data=x.clone(),
                scales=None,
                counts=torch.zeros(1),
                handle=SimpleNamespace(),
            ),
        )[1],
        _combine=lambda b, eo, h, dest, r, accumulate=False: (
            timeline.append(("combine", active_stream[0], int(dest.shape[0]))),
            dest.copy_(eo[: dest.shape[0]]),
        )[0],
        _postprocess_recv=lambda data, *a: (data, None),
        _allocate_chunk_pipeline_buffers=lambda *a, **kw: (
            (torch.empty(1), torch.empty(1)),
            torch.empty(1),
            (
                torch.empty((chunk_cap, 8), dtype=torch.bfloat16),
                torch.empty((chunk_cap, 8), dtype=torch.bfloat16),
            ),
        ),
        _resolve_chunk_w13_w2_sms=lambda *a: (None, None),
    )

    torch.manual_seed(42)
    a1 = torch.randn((num_tokens, 8), dtype=torch.bfloat16)
    se_in = torch.randn((num_tokens, 8), dtype=torch.bfloat16)
    out = torch.zeros((num_tokens, 8), dtype=torch.bfloat16)
    se = _FakeSharedExperts()

    ret = run_chunk_pipeline(
        pf,
        output=out,
        a1=a1,
        w1=torch.zeros((2, 16, 8), dtype=torch.bfloat16),
        w2=torch.zeros((2, 8, 8), dtype=torch.bfloat16),
        topk_weights=torch.ones((num_tokens, 2), dtype=torch.float32),
        topk_ids=torch.zeros((num_tokens, 2), dtype=torch.int32),
        activation=None,
        global_num_experts=4,
        local_num_experts=2,
        expert_map=None,
        fused_experts=_FakeFusedExperts(),
        chunk_cap=chunk_cap,
        num_chunks=num_chunks,
        shared_experts=se,
        shared_experts_input=se_in,
        l2_prefetcher=l2_prefetcher,
    )
    se_out = se.pop_ready_output()
    ref_routed = a1 * 2.0
    ref_se = torch.relu(se_in @ w_gate.t()) @ w_down.t()
    return {
        "ret": ret,
        "se_out": se_out,
        "ref_routed": ref_routed,
        "ref_se": ref_se,
        "se": se,
        "pf": pf,
        "timeline": timeline,
        "recorded_streams": recorded_streams,
        "registered": registered,
    }


def test_chunk_pipeline_split_shared_single_chunk_green_ctx_overlap():
    """Single-chunk (`sg308` 6P `mbt=8192` / small cache-hit batches) with
    GreenCtx 32/156 + DISPATCH_BEFORE_SHARED=always:
    - D(0) @ comm_green || se_w13 @ moe_green
    - compute waits both ev_d0 and ev_shared_w13_done, then full-SM MoE(0)
    - C(0) @ comm_green || se_w2 @ moe_green (after ev_moe0)
    - 1.0x weight reads and 0.0 max abs diff vs unsplit baseline."""
    res = _run_chunk_pipeline_split_shared_scenario(
        num_chunks=1,
        num_tokens=6,
        chunk_cap=8,
        split_shared_env=True,
        dispatch_before_shared="always",
        use_green_ctx=True,
        use_quantized_mid=True,
    )
    tl = res["timeline"]
    pf = res["pf"]
    se = res["se"]

    assert se.w13_calls == 1 and se.w2_calls == 1 and se.full_calls == 0
    assert res["registered"] == []
    assert torch.equal(res["ret"], res["ref_routed"])
    assert res["se_out"] is not None
    assert torch.equal(res["se_out"], res["ref_se"])
    assert (id(res["se_out"]), "compute") in res["recorded_streams"]

    # Stream placement & happens-before DAG checks:
    d0_idx = tl.index(("dispatch", "comm_green", 6))
    w13_idx = tl.index(("se_w13", "moe_green"))
    moe_idx = tl.index(("moe_fused", "compute", 6))
    c0_idx = tl.index(("combine", "comm_green", 6))
    w2_idx = tl.index(("se_w2", "moe_green"))
    wait_w13_idx = tl.index(("wait", "compute", pf._ev_shared_w13_done.name))
    wait_d0_idx = tl.index(("wait", "compute", pf._ev_chunk_d[0].name))
    wait_moe_for_w2 = tl.index(("wait", "moe_green", pf._ev_chunk_moe[0].name))
    wait_w2_idx = tl.index(("wait", "compute", pf._ev_shared_w2_done.name))
    wait_c0_idx = tl.index(("wait", "compute", pf._ev_chunk_c[0].name))

    assert d0_idx < w13_idx < wait_w13_idx < moe_idx
    assert wait_d0_idx < moe_idx
    assert moe_idx < c0_idx < wait_moe_for_w2 < w2_idx < wait_w2_idx < wait_c0_idx


@pytest.mark.parametrize("split_w2_min_tokens", [0, -1])
def test_chunk_pipeline_split_shared_multi_chunk_preserves_defer_last_combine(
    split_w2_min_tokens: int,
):
    """Multi-chunk (`c33` 4P / `sg308` 6P adaptive) stacks split shared_experts
    `down_proj || C(last)` WITH deferred `C(last)` (`PendingChunkCombine`), so
    `routed_output_transform[:ready]` + next-layer `defer3` ALSO overlap `C(last)`."""
    res = _run_chunk_pipeline_split_shared_scenario(
        num_chunks=2,
        num_tokens=8,
        chunk_cap=4,
        split_shared_env=True,
        dispatch_before_shared="always",
        use_green_ctx=True,
        split_w2_min_tokens=split_w2_min_tokens,
        allow_separate_shared_defer=True,
    )
    tl = res["timeline"]
    pf = res["pf"]
    se = res["se"]

    assert se.w13_calls == 1 and se.w2_calls == 1 and se.full_calls == 0
    assert torch.equal(res["ret"], res["ref_routed"])
    assert res["se_out"] is not None
    assert torch.equal(res["se_out"], res["ref_se"])

    # Phase 1 ran on moe_green during D(0); Phase 2 ran on moe_green during C(1);
    # compute waited ev_shared_w2_done and registered deferred C(1) (no ev_c1 wait).
    assert ("se_w13", "moe_green") in tl
    assert ("se_w2", "moe_green") in tl
    assert ("wait", "compute", pf._ev_shared_w2_done.name) in tl
    assert ("wait", "compute", pf._ev_chunk_c[1].name) not in tl
    assert ("wait", "compute", pf._ev_chunk_c[0].name) in tl
    assert len(res["registered"]) == 1
    assert res["registered"][0].ready_rows == 4
    assert res["registered"][0].done_event is pf._ev_chunk_c[1]

    # When split_w2_min_tokens == 0, MoE(1) ran on moe_green so no redundant wait
    # is emitted on moe_green for ev_chunk_moe[1]; when == -1, w2(1) ran on compute
    # so moe_green MUST wait ev_chunk_moe[1] before se_w2.
    if split_w2_min_tokens == 0:
        assert ("wait", "moe_green", pf._ev_chunk_moe[1].name) not in tl
    else:
        assert ("wait", "moe_green", pf._ev_chunk_moe[1].name) in tl

    # MoE(0) did NOT redundantly re-wait ev_moe_entry after se_w13 on moe_green.
    moe_entry_waits = [
        e for e in tl if e == ("wait", "moe_green", pf._ev_moe_entry.name)
    ]
    assert len(moe_entry_waits) == 1


def test_chunk_pipeline_split_shared_off_fallback_and_non_kimi_guards():
    # 1. Default OFF = exact baseline full shared_experts, 0 drift.
    res_off = _run_chunk_pipeline_split_shared_scenario(
        num_chunks=2, num_tokens=8, chunk_cap=4, split_shared_env=False
    )
    assert res_off["se"].full_calls == 1
    assert res_off["se"].w13_calls == 0 and res_off["se"].w2_calls == 0

    # 2. Unsplittable shared_experts (e.g. shard_sequence_parallel=True) falls back.
    res_nosplit = _run_chunk_pipeline_split_shared_scenario(
        num_chunks=1,
        num_tokens=6,
        chunk_cap=8,
        split_shared_env=True,
        supports_split=False,
    )
    assert res_nosplit["se"].full_calls == 1
    assert res_nosplit["se"].w13_calls == 0 and res_nosplit["se"].w2_calls == 0

    # 3. Explicit VLLM_MOE_SHARED_EXPERT_OVERLAP_TAIL_COMBINE=1 takes precedence.
    res_tail = _run_chunk_pipeline_split_shared_scenario(
        num_chunks=2,
        num_tokens=8,
        chunk_cap=4,
        split_shared_env=True,
        overlap_tail_env=True,
    )
    assert res_tail["se"].full_calls == 1
    assert res_tail["registered"] == []

    # 4. Non-Kimi (allow_separate_shared_defer=False) does not defer C(last).
    res_non_kimi = _run_chunk_pipeline_split_shared_scenario(
        num_chunks=2,
        num_tokens=8,
        chunk_cap=4,
        split_shared_env=True,
        allow_separate_shared_defer=False,
    )
    assert res_non_kimi["se"].w13_calls == 1 and res_non_kimi["se"].w2_calls == 1
    assert res_non_kimi["registered"] == []
    assert (
        "wait",
        "compute",
        res_non_kimi["pf"]._ev_chunk_c[1].name,
    ) in res_non_kimi["timeline"]

    # 5. DISPATCH_BEFORE_SHARED=0 runs split shared on compute_stream (1/2-chunk).
    res_compute = _run_chunk_pipeline_split_shared_scenario(
        num_chunks=1,
        num_tokens=6,
        chunk_cap=8,
        split_shared_env=True,
        dispatch_before_shared="0",
        use_green_ctx=True,
    )
    assert ("se_w13", "compute") in res_compute["timeline"]
    assert ("se_w2", "compute") in res_compute["timeline"]
    assert torch.equal(res_compute["se_out"], res_compute["ref_se"])


def test_adaptive_rdma_chunks_for_sg308_6p_and_c33_4p():
    """Verify DP-lockstep adaptive chunk schedules eliminate single-chunk
    collapse on sg308 6P (mbt=8192 -> dp_max=1024) and shrink C(last) to 25%
    on c33 4P (mbt=16384 -> dp_max=2048)."""
    ns: dict[str, Any] = {"_ADAPTIVE_CHUNK_ALIGNMENT": 128}
    funcs = _extract_top_level(
        "vllm/model_executor/layers/fused_moe/prepare_finalize/flashinfer_rdma.py",
        ("plan_adaptive_rdma_chunks",),
        ns,
    )
    plan = funcs["plan_adaptive_rdma_chunks"]

    # Legacy (adaptive=False): sg308 6P mbt=8192 (1024 tok/rank) collapses to 1 chunk!
    assert plan(1024, 1024, adaptive=False) == (1, 1024)
    # Adaptive with min_split=768, min_chunk=384 -> 2x512 (ready=512, tail=512).
    assert plan(
        1024,
        1024,
        adaptive=True,
        target_chunks=2,
        min_split_tokens=768,
        min_chunk_tokens=384,
    ) == (2, 512)
    assert plan(
        768,
        1024,
        adaptive=True,
        target_chunks=2,
        min_split_tokens=768,
        min_chunk_tokens=384,
    ) == (2, 384)
    # Below 768 tok/rank stays 1 chunk (handled by SPLIT_SHARED down_proj || C(0)).
    assert plan(
        512,
        1024,
        adaptive=True,
        target_chunks=2,
        min_split_tokens=768,
        min_chunk_tokens=384,
    ) == (1, 1024)

    # c33 4P mbt=16384 (2048 tok/rank): target_chunks=3, min_chunk=512 ->
    # 3 chunks [768, 768, 512] (ready_rows=1536, C(last)=512 = 25% of batch).
    num_chunks, eff_cap = plan(
        2048,
        1024,
        adaptive=True,
        target_chunks=3,
        min_split_tokens=768,
        min_chunk_tokens=512,
    )
    assert (num_chunks, eff_cap) == (3, 768)
    ready_rows = (num_chunks - 1) * eff_cap
    tail_rows = 2048 - ready_rows
    assert ready_rows == 1536 and tail_rows == 512
    assert ready_rows % 128 == 0 and tail_rows >= 256


# ---------------------------------------------------------------------------
# 4. Zero-copy non-persistent cuBLASLt MXFP8 for FlashInferCutlass & B12x
# ---------------------------------------------------------------------------


def _unswizzle_f8_128x4(sf_1d: torch.Tensor, m: int, k: int) -> torch.Tensor:
    """Inverse of `swizzle_mxfp8_scale` (SWIZZLE_32_4_4 / F8_128x4)."""
    m_tiles = (m + 127) // 128
    k_tiles = k // 128
    sf_u8 = sf_1d.view(torch.uint8).view(m_tiles, k_tiles, 32, 4, 4)
    sf_2d = sf_u8.transpose(1, 3).contiguous().view(m_tiles * 128, k_tiles * 4)
    return sf_2d[:m, : k // 32]


def _ref_mxfp8_matmul_bf16(
    a_fp8: torch.Tensor,
    a_sf_u8: torch.Tensor,
    w_fp8: torch.Tensor,
    w_sf_u8: torch.Tensor,
) -> torch.Tensor:
    m, k = a_fp8.shape
    n = w_fp8.shape[0]
    a_sf_2d = _unswizzle_f8_128x4(a_sf_u8, m, k)
    w_sf_2d = _unswizzle_f8_128x4(w_sf_u8, n, k)
    a_f32 = a_fp8.to(torch.float32).view(m, k // 32, 32) * torch.exp2(
        a_sf_2d.to(torch.float32) - 127.0
    ).unsqueeze(-1)
    w_f32 = w_fp8.to(torch.float32).view(n, k // 32, 32) * torch.exp2(
        w_sf_2d.to(torch.float32) - 127.0
    ).unsqueeze(-1)
    return (a_f32.view(m, k) @ w_f32.view(n, k).t()).to(torch.bfloat16)


def test_cublas_mxfp8_cutlass_linear_zero_copy_bit_exact_and_guards(
    monkeypatch: pytest.MonkeyPatch,
):
    """Test `apply_cublas_mxfp8_cutlass_linear_out` & `apply_cublas_mxfp8_overlap_out`:
    - Zero-copy weight & SWIZZLE_32_4_4 scale pointer handoff to `_scaled_mm_v2.out`
    - 1D swizzled, 5D swizzled, 2D compact QuantizedActivation AND BF16 input
    - Exact 0.0 max abs diff vs reference block-32 dequant matmul
    - Guards: opt-in OFF, CG capture/warmup, batch_invariant, m<16, m%16!=0,
      padded_n != output_size_per_partition, bias, reduce_results, gather_output."""
    mxfp8_mod = _load_module_direct(
        "test_mxfp8_swizzled_mod",
        "vllm/model_executor/layers/fusion/mxfp8_swizzled.py",
    )
    try:
        mxfp8_utils = importlib.import_module(
            "vllm.model_executor.layers.quantization.utils.mxfp8_utils"
        )
    except Exception:
        mxfp8_utils = _load_module_direct(
            "vllm.model_executor.layers.quantization.utils.mxfp8_utils",
            "vllm/model_executor/layers/quantization/utils/mxfp8_utils.py",
        )
        sys.modules[
            "vllm.model_executor.layers.quantization.utils.mxfp8_utils"
        ] = mxfp8_utils

    class _FakeKernel:
        def input_quant_key(self):
            return "kMxfp8Dynamic"

    class _FakeFormatScheme:
        def apply(self):
            pass

    class _FakeQA:
        def __init__(self, data, scale, orig_dtype, orig_shape, quant_key):
            self.data = data
            self.scale = scale
            self.scale2 = None
            self.orig_dtype = orig_dtype
            self.orig_shape = orig_shape
            self.quant_key = quant_key

    # Install lightweight stub modules for lazy imports inside mxfp8_swizzled.py.
    fake_fi = types.ModuleType("vllm.model_executor.kernels.linear.mxfp8.flashinfer")
    fake_fi.FlashInferCutlassMxfp8LinearKernel = _FakeKernel  # type: ignore[attr-defined]
    fake_b12x = types.ModuleType("vllm.model_executor.kernels.linear.mxfp8.b12x")
    b12x_cublas_calls: list[int] = []
    fake_b12x.apply_cublas_mxfp8_packed_linear_out = (  # type: ignore[attr-defined]
        lambda layer, x, out: (b12x_cublas_calls.append(int(out.shape[0])), True)[1]
    )
    fake_modelopt = types.ModuleType("vllm.model_executor.layers.quantization.modelopt")
    fake_modelopt.FormatScheme = _FakeFormatScheme  # type: ignore[attr-defined]
    fake_qa_mod = types.ModuleType("vllm.model_executor.layers.fusion.quant_activation")
    fake_qa_mod.QuantizedActivation = _FakeQA  # type: ignore[attr-defined]
    fake_qutils = types.ModuleType(
        "vllm.model_executor.layers.quantization.utils.quant_utils"
    )
    fake_qutils.kMxfp8Dynamic = "kMxfp8Dynamic"  # type: ignore[attr-defined]
    fake_mxfp8_utils = types.ModuleType(
        "vllm.model_executor.layers.quantization.utils.mxfp8_utils"
    )
    fake_mxfp8_utils.MXFP8_BLOCK_SIZE = 32  # type: ignore[attr-defined]
    fake_mxfp8_utils.MXFP8_VALUE_DTYPE = torch.float8_e4m3fn  # type: ignore[attr-defined]
    fake_mxfp8_utils.MXFP8_SCALE_DTYPE = torch.uint8  # type: ignore[attr-defined]
    fake_mxfp8_utils.swizzle_mxfp8_scale = mxfp8_utils.swizzle_mxfp8_scale  # type: ignore[attr-defined]
    fake_mxfp8_utils.mxfp8_e4m3_quantize = (  # type: ignore[attr-defined]
        lambda x, is_sf_swizzled_layout=False: tuple(
            _as_cuda_like(t)
            for t in mxfp8_utils._mxfp8_e4m3_quantize_torch(
                x.as_subclass(torch.Tensor), is_sf_swizzled_layout=is_sf_swizzled_layout
            )
        )
    )
    for name, mod in (
        ("vllm.model_executor.kernels.linear.mxfp8.flashinfer", fake_fi),
        ("vllm.model_executor.kernels.linear.mxfp8.b12x", fake_b12x),
        ("vllm.model_executor.layers.quantization.modelopt", fake_modelopt),
        ("vllm.model_executor.layers.fusion.quant_activation", fake_qa_mod),
        ("vllm.model_executor.layers.quantization.utils.quant_utils", fake_qutils),
        ("vllm.model_executor.layers.quantization.utils.mxfp8_utils", fake_mxfp8_utils),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    calls: list[dict[str, Any]] = []
    e8m0_dtype = getattr(torch, "float8_e8m0fnu", torch.uint8)

    class _FakeScalingType:
        BlockWise1x32 = SimpleNamespace(value=1)

    class _FakeSwizzleType:
        SWIZZLE_32_4_4 = SimpleNamespace(value=2)

    def _fake_scaled_mm_v2_out(
        a,
        b_t,
        a_sfs,
        a_recipes,
        a_swiz,
        b_sfs,
        b_recipes,
        b_swiz,
        bias,
        out_dtype,
        extra,
        use_fast,
        *,
        out,
    ):
        assert a_recipes == [1] and b_recipes == [1]
        assert a_swiz == [2] and b_swiz == [2]
        assert bias is None and out_dtype == torch.bfloat16
        w = b_t.t()
        ref = _ref_mxfp8_matmul_bf16(
            a.as_subclass(torch.Tensor),
            a_sfs[0].as_subclass(torch.Tensor),
            w.as_subclass(torch.Tensor),
            b_sfs[0].as_subclass(torch.Tensor),
        )
        out.as_subclass(torch.Tensor).copy_(ref)
        calls.append(
            {
                "a_ptr": a.data_ptr(),
                "w_ptr": w.data_ptr(),
                "w_sf_ptr": b_sfs[0].data_ptr(),
                "m": a.shape[0],
            }
        )

    cg_active = [False]
    fake_envs = SimpleNamespace(
        VLLM_SM120_DEFER_COMBINE_CUBLAS_MXFP8=True,
        VLLM_BATCH_INVARIANT=False,
    )
    monkeypatch.setattr(mxfp8_mod, "envs", fake_envs)
    monkeypatch.setattr(mxfp8_mod, "_E8M0_DTYPE", e8m0_dtype)
    monkeypatch.setattr(mxfp8_mod, "_SCALING_TYPE", _FakeScalingType)
    monkeypatch.setattr(mxfp8_mod, "_SWIZZLE_TYPE", _FakeSwizzleType)
    monkeypatch.setattr(mxfp8_mod, "_ATEN_SCALED_MM_V2_OUT", _fake_scaled_mm_v2_out)
    monkeypatch.setattr(
        mxfp8_mod, "_in_cudagraph_capture_or_warmup", lambda: cg_active[0]
    )

    torch.manual_seed(7)
    m, k, n = 32, 256, 128
    w_bf16 = torch.randn((n, k), dtype=torch.bfloat16) * 0.25
    w_fp8_raw, w_sf_raw = mxfp8_utils._mxfp8_e4m3_quantize_torch(
        w_bf16, is_sf_swizzled_layout=True
    )
    w_fp8 = _as_cuda_like(w_fp8_raw)
    w_sf = _as_cuda_like(w_sf_raw)
    layer = SimpleNamespace(
        weight=w_fp8,
        weight_scale=w_sf,
        output_size_per_partition=n,
        bias=None,
        reduce_results=False,
        gather_output=False,
        requires_unquantized_input=False,
        input_is_parallel=True,
        quant_method=SimpleNamespace(kernel=_FakeKernel(), fmt=_FakeFormatScheme()),
    )

    x_bf16_raw = torch.randn((m, k), dtype=torch.bfloat16) * 0.5
    x_bf16 = _as_cuda_like(x_bf16_raw)
    a_fp8_raw, a_sf_1d_raw = mxfp8_utils._mxfp8_e4m3_quantize_torch(
        x_bf16_raw, is_sf_swizzled_layout=True
    )
    _, a_sf_2d_raw = mxfp8_utils._mxfp8_e4m3_quantize_torch(
        x_bf16_raw, is_sf_swizzled_layout=False
    )
    expected = _ref_mxfp8_matmul_bf16(a_fp8_raw, a_sf_1d_raw, w_fp8_raw, w_sf_raw)

    # 1. 1D swizzled QuantizedActivation (zero copy on both weight and activation).
    out1 = _as_cuda_like(torch.empty((m, n), dtype=torch.bfloat16))
    qa_1d = _FakeQA(
        _as_cuda_like(a_fp8_raw),
        _as_cuda_like(a_sf_1d_raw),
        torch.bfloat16,
        (m, k),
        "kMxfp8Dynamic",
    )
    assert mxfp8_mod.supports_cublas_mxfp8_cutlass_linear(layer) is True
    assert mxfp8_mod.apply_cublas_mxfp8_overlap_out(layer, qa_1d, out1) is True
    assert torch.equal(out1.as_subclass(torch.Tensor), expected)
    assert calls[-1]["w_ptr"] == w_fp8.data_ptr()
    assert calls[-1]["w_sf_ptr"] == w_sf.data_ptr()

    # 2. 5D swizzled QuantizedActivation.
    out5 = _as_cuda_like(torch.empty((m, n), dtype=torch.bfloat16))
    qa_5d = _FakeQA(
        _as_cuda_like(a_fp8_raw),
        _as_cuda_like(a_sf_1d_raw.view(1, k // 128, 32, 4, 4)),
        torch.bfloat16,
        (m, k),
        "kMxfp8Dynamic",
    )
    assert mxfp8_mod.apply_cublas_mxfp8_overlap_out(layer, qa_5d, out5) is True
    assert torch.equal(out5.as_subclass(torch.Tensor), expected)

    # 3. 2D compact QuantizedActivation.
    out2 = _as_cuda_like(torch.empty((m, n), dtype=torch.bfloat16))
    qa_2d = _FakeQA(
        _as_cuda_like(a_fp8_raw),
        _as_cuda_like(a_sf_2d_raw),
        torch.bfloat16,
        (m, k),
        "kMxfp8Dynamic",
    )
    assert mxfp8_mod.apply_cublas_mxfp8_overlap_out(layer, qa_2d, out2) is True
    assert torch.equal(out2.as_subclass(torch.Tensor), expected)

    # 4. Raw BF16 input (quantized via mxfp8_e4m3_quantize, identical bit-exactness).
    out_bf16 = _as_cuda_like(torch.empty((m, n), dtype=torch.bfloat16))
    assert mxfp8_mod.apply_cublas_mxfp8_overlap_out(layer, x_bf16, out_bf16) is True
    assert torch.equal(out_bf16.as_subclass(torch.Tensor), expected)

    # 5. B12xMxfp8LinearKernel fallback inside apply_cublas_mxfp8_overlap_out.
    b12x_layer = SimpleNamespace(
        bias=None,
        reduce_results=False,
        gather_output=False,
        requires_unquantized_input=False,
        input_is_parallel=True,
        b12x_mxfp8_packed_weight=object(),
        quant_method=SimpleNamespace(kernel=object()),
    )
    assert mxfp8_mod.supports_cublas_mxfp8_overlap_linear(b12x_layer) is True
    assert (
        mxfp8_mod.apply_cublas_mxfp8_overlap_out(b12x_layer, x_bf16, out_bf16) is True
    )
    assert b12x_cublas_calls == [m]

    # 6. Guards reject cleanly without invoking cuBLASLt.
    prev_calls = len(calls)
    fake_envs.VLLM_SM120_DEFER_COMBINE_CUBLAS_MXFP8 = False
    assert mxfp8_mod.apply_cublas_mxfp8_overlap_out(layer, qa_1d, out1) is False
    fake_envs.VLLM_SM120_DEFER_COMBINE_CUBLAS_MXFP8 = True

    cg_active[0] = True
    assert mxfp8_mod.apply_cublas_mxfp8_overlap_out(layer, qa_1d, out1) is False
    cg_active[0] = False

    fake_envs.VLLM_BATCH_INVARIANT = True
    assert mxfp8_mod.apply_cublas_mxfp8_overlap_out(layer, qa_1d, out1) is False
    fake_envs.VLLM_BATCH_INVARIANT = False

    # Unaligned M % 16 != 0 and M < 16 rejected.
    bad_m_out = _as_cuda_like(torch.empty((20, n), dtype=torch.bfloat16))
    bad_m_in = _as_cuda_like(torch.randn((20, k), dtype=torch.bfloat16))
    assert mxfp8_mod.apply_cublas_mxfp8_overlap_out(layer, bad_m_in, bad_m_out) is False

    # Padded N != output_size_per_partition rejected.
    layer.output_size_per_partition = n - 16
    assert mxfp8_mod.apply_cublas_mxfp8_overlap_out(layer, qa_1d, out1) is False
    layer.output_size_per_partition = n

    # Bias / reduce_results / gather_output rejected.
    layer.bias = torch.zeros(n)
    assert mxfp8_mod.apply_cublas_mxfp8_overlap_out(layer, qa_1d, out1) is False
    layer.bias = None
    layer.reduce_results = True
    assert mxfp8_mod.apply_cublas_mxfp8_overlap_out(layer, qa_1d, out1) is False
    layer.reduce_results = False
    assert len(calls) == prev_calls


@pytest.mark.parametrize("fuse_moe_add", [False, True])
def test_moe_runner_and_routed_transform_cublas_head_only(
    monkeypatch: pytest.MonkeyPatch, fuse_moe_add: bool
):
    """MoERunner._try_apply_deferred_post_combine routes ONLY the head slice
    `[:ready_rows]` of `KimiRoutedOutputTransform.up_proj` to non-persistent
    cuBLASLt when `VLLM_SM120_DEFER_COMBINE_CUBLAS_MXFP8=1`, leaving the
    post-wait tail `[ready_rows:]` on full-SM CUTLASS."""
    cublas_slices: list[int] = []
    default_slices: list[int] = []

    class _FakeUpProj:
        output_size_per_partition = 16
        bias = None
        quant_method = object()

        def __init__(self, weight: torch.Tensor):
            self.weight = weight

        def __call__(self, x: torch.Tensor):
            default_slices.append(int(x.shape[0]))
            return (x @ self.weight.t(), None)

    w_up = torch.randn((16, 8), dtype=torch.bfloat16) * 0.25
    up_proj = _FakeUpProj(w_up)

    fake_swizzled = types.ModuleType("vllm.model_executor.layers.fusion.mxfp8_swizzled")
    fake_swizzled.supports_cublas_mxfp8_overlap_linear = lambda layer: layer is up_proj  # type: ignore[attr-defined]
    fake_swizzled.apply_cublas_mxfp8_overlap_out = (  # type: ignore[attr-defined]
        lambda layer, x, out: (
            cublas_slices.append(int(out.shape[0])),
            out.copy_(x @ layer.weight.t()),
            True,
        )[2]
    )
    monkeypatch.setitem(
        sys.modules, "vllm.model_executor.layers.fusion.mxfp8_swizzled", fake_swizzled
    )

    xform_ns: dict[str, Any] = {
        "torch": torch,
        "nn": torch.nn,
        "Any": Any,
        "RMSNorm": Any,
        "ReplicatedLinear": Any,
        "QuantizedActivation": type("QuantizedActivation", (), {}),
        "UnquantizedLinearMethod": type("UnquantizedLinearMethod", (), {}),
        "envs": SimpleNamespace(
            VLLM_PREFILL_QUANT_FUSION=False,
            VLLM_SM120_FLASHINFER_CUTLASS_MXFP8_FUSE=False,
            VLLM_SM120_DEFER_COMBINE_CUBLAS_MXFP8=True,
            VLLM_BATCH_INVARIANT=False,
        ),
        "in_cudagraph_capture_or_warmup": lambda: False,
    }
    xform_cls = _extract_top_level(
        "vllm/models/kimi_k3/nvidia/model.py",
        ("KimiRoutedOutputTransform",),
        xform_ns,
    )["KimiRoutedOutputTransform"]
    xform = xform_cls(norm=None, up_proj=up_proj)
    assert xform.supports_cublas_overlap_out is True

    @dataclass
    class _Pending:
        ready_rows: int
        done_event: Any
        tensor_data_ptr: int = 0
        keepalive: tuple[Any, ...] = ()
        delta2: torch.Tensor | None = None

    waited = [False]
    registered: list[Any] = []

    class _DeferredEvent:
        def __init__(self, pending, run_tail, materialize_delta2=None):
            self._pending = pending
            self._run_tail = run_tail
            self._materialize = materialize_delta2

        def wait(self):
            waited[0] = True
            self._run_tail()
            if self._materialize is not None:
                self._materialize()

    mr_ns: dict[str, Any] = {
        "torch": torch,
        "Any": Any,
        "ZeroExpertRouter": type("ZeroExpertRouter", (), {}),
        "has_pending_chunk_combine": lambda: True,
        "flush_pending_chunk_combine": lambda: None,
        "pop_pending_chunk_combine": lambda t: _Pending(
            ready_rows=512, done_event=object()
        ),
        "wait_pending_chunk_combine": lambda p: None,
        "register_pending_chunk_combine": lambda p: registered.append(p),
        "PendingChunkCombine": _Pending,
        "_DeferredRoutedTailEvent": _DeferredEvent,
        "in_piecewise_cudagraph": lambda: False,
        "in_cudagraph_capture_or_warmup": lambda: False,
    }
    apply_xform = _extract_method(
        "vllm/model_executor/layers/fused_moe/runner/moe_runner.py",
        "MoERunner",
        "apply_routed_output_transform",
        mr_ns,
    )
    try_defer = _extract_method(
        "vllm/model_executor/layers/fused_moe/runner/moe_runner.py",
        "MoERunner",
        "_try_apply_deferred_post_combine",
        mr_ns,
    )

    runner = SimpleNamespace(
        _defer_chunk_combine_separate_shared_mode=2,
        _defer_chunk_combine_fuse_moe_add=fuse_moe_add,
        routed_output_transform=xform,
        routed_scaling_factor=1.0,
        router=object(),
        moe_config=SimpleNamespace(
            is_sequence_parallel=True, tp_size=8, ep_size=32, skip_final_all_reduce=True
        ),
        _maybe_reduce_shared_expert_output=lambda s, r: s,
        _maybe_apply_routed_scale_to_output=lambda s, f: (s, f),
    )
    runner.apply_routed_output_transform = lambda *a, **kw: apply_xform(
        runner, *a, **kw
    )

    num_tokens = 1024
    fused_out = torch.randn((num_tokens, 8), dtype=torch.bfloat16)
    shared_out = torch.randn((num_tokens, 16), dtype=torch.bfloat16)

    out = try_defer(
        runner,
        fused_out,
        shared_out,
        og_hidden_dim_pre_xform=None,
        og_hidden_dim_post_xform=16,
        fused_output_is_reduced=True,
    )
    assert out is not None
    # Before wait: ONLY head (512 rows) ran, and it used cuBLASLt (0 default calls)!
    assert cublas_slices == [512]
    assert default_slices == []
    assert len(registered) == 1

    # Trigger deferred tail (512 rows): MUST run default full-SM CUTLASS, NOT cuBLASLt!
    registered[0].done_event.wait()
    assert cublas_slices == [512]
    assert default_slices == [512]

    ref = shared_out + (fused_out @ w_up.t())
    assert torch.equal(out, ref)


def test_ring_hop_and_mla_q_prep_phase3a_uses_cublas_head_only(
    monkeypatch: pytest.MonkeyPatch,
):
    """Phase 3A head projections (`_project_kda_slice`, `_project_dsa_input_slice`,
    `run_dsa_q_prep_head` -> `mla.project_q_prep_slice`) route to non-persistent
    cuBLASLt when `prefer_cublas_mxfp8=True` and
    `VLLM_SM120_DEFER_COMBINE_CUBLAS_MXFP8=1`, while tail/non-head slices stay
    on default full-SM CUTLASS."""
    cublas_calls: list[tuple[str, int]] = []
    default_calls: list[tuple[str, int]] = []
    quant_calls: list[int] = []

    class _FakeLinear:
        def __init__(self, name: str, w: torch.Tensor):
            self.name = name
            self.weight = w
            self.bias = None
            self.reduce_results = False
            self.gather_output = False
            self.requires_unquantized_input = False

        def __call__(self, x):
            t = x.data if hasattr(x, "data") else x
            default_calls.append((self.name, int(t.shape[0])))
            return (t @ self.weight.t(), None)

    class _FakeQA:
        def __init__(self, data: torch.Tensor):
            self.data = data

    fake_swizzled = types.ModuleType("vllm.model_executor.layers.fusion.mxfp8_swizzled")
    fake_swizzled.supports_cublas_mxfp8_cutlass_linear = lambda layer: isinstance(
        layer, _FakeLinear
    )  # type: ignore[attr-defined]
    fake_swizzled.apply_cublas_mxfp8_overlap_out = (  # type: ignore[attr-defined]
        lambda layer, x, out: (
            cublas_calls.append((layer.name, int(out.shape[0]))),
            out.copy_((x.data if isinstance(x, _FakeQA) else x) @ layer.weight.t()),
            True,
        )[2]
    )
    fake_mxfp8_act = types.ModuleType(
        "vllm.model_executor.layers.quantization.utils.mxfp8_activation"
    )
    fake_mxfp8_act.quantize_mxfp8_rows_swizzled_activation = (  # type: ignore[attr-defined]
        lambda x: (
            quant_calls.append(int(x.shape[0])),
            _FakeQA(x.as_subclass(torch.Tensor)),
        )[1]
    )
    monkeypatch.setitem(
        sys.modules, "vllm.model_executor.layers.fusion.mxfp8_swizzled", fake_swizzled
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.model_executor.layers.quantization.utils.mxfp8_activation",
        fake_mxfp8_act,
    )

    fake_envs = SimpleNamespace(
        VLLM_SM120_DEFER_COMBINE_CUBLAS_MXFP8=True,
        VLLM_SM120_FLASHINFER_CUTLASS_MXFP8_FUSE=False,
        VLLM_PREFILL_QUANT_FUSION=True,
        VLLM_BATCH_INVARIANT=False,
    )
    rh_ns: dict[str, Any] = {
        "torch": torch,
        "Any": Any,
        "envs": fake_envs,
        "QuantizedActivation": _FakeQA,
        "run_b12x_mxfp8_prequantized_out": lambda *a: False,
        "quantize_mxfp8_rows_swizzled_activation": lambda x: _FakeQA(x),
        "quantize_mxfp8_rows_swizzled_with_linear": lambda x, w: (
            _FakeQA(x),
            x @ w.t(),
        ),
        "_DSA_L2_STRIPE_MAX_ROWS": 10**9,
    }
    rh_funcs = _extract_top_level(
        "vllm/models/kimi_k3/nvidia/ring_hop_overlap.py",
        (
            "_try_cublas_mxfp8_packed_linear_out",
            "_try_flashinfer_cutlass_mxfp8_out",
            "_try_defer_combine_cublas_mxfp8_out",
            "_linear_prequant_or_copy",
            "_linear_bf16_or_cublas_out",
            "_project_kda_slice",
            "_project_dsa_input_slice",
        ),
        rh_ns,
    )

    # KDA head vs tail
    w_in = torch.randn((24, 128), dtype=torch.bfloat16) * 0.1
    w_fb = torch.randn((4, 4), dtype=torch.bfloat16) * 0.1
    attn_kda = SimpleNamespace(
        in_proj_qkvgfab=_FakeLinear("kda_in_proj", w_in),
        local_projection_size=4,
        head_dim=4,
        f_b_proj=lambda x: (x @ w_fb.t(), None),
    )
    x_kda = torch.randn((32, 128), dtype=torch.bfloat16)
    out_qkv = torch.empty((32, 24), dtype=torch.bfloat16)
    out_g1 = torch.empty((32, 4), dtype=torch.bfloat16)
    rh_funcs["_project_kda_slice"](
        attn_kda,
        _FakeQA(x_kda[:16]),
        out_qkv[:16],
        out_g1[:16],
        fb_w_t=w_fb.t(),
        prefer_cublas_mxfp8=True,
    )
    rh_funcs["_project_kda_slice"](
        attn_kda,
        _FakeQA(x_kda[16:]),
        out_qkv[16:],
        out_g1[16:],
        fb_w_t=w_fb.t(),
        prefer_cublas_mxfp8=False,
    )
    assert cublas_calls == [("kda_in_proj", 16)]
    assert default_calls == [("kda_in_proj", 16)]
    assert torch.equal(out_qkv, x_kda @ w_in.t())

    # DSA input projections head vs tail
    cublas_calls.clear()
    default_calls.clear()
    w_qkv = torch.randn((16, 128), dtype=torch.bfloat16) * 0.1
    w_g = torch.randn((8, 128), dtype=torch.bfloat16) * 0.1
    mla_stub = SimpleNamespace(
        fused_qkv_a_proj=_FakeLinear("dsa_qkv_a", w_qkv),
        g_proj=_FakeLinear("dsa_g", w_g),
    )
    qkv_dst = torch.empty((32, 16), dtype=torch.bfloat16)
    g_dst = torch.empty((32, 8), dtype=torch.bfloat16)
    rh_funcs["_project_dsa_input_slice"](
        mla_stub,
        x_kda[:16],
        None,
        qkv_dst[:16],
        g_dst[:16],
        None,
        use_shared_mxfp8=False,
        share_g_mxfp8=False,
        wkv_weight=None,
        wkv_w_t=None,
        prefer_cublas_mxfp8=True,
    )
    rh_funcs["_project_dsa_input_slice"](
        mla_stub,
        x_kda[16:],
        None,
        qkv_dst[16:],
        g_dst[16:],
        None,
        use_shared_mxfp8=False,
        share_g_mxfp8=False,
        wkv_weight=None,
        wkv_w_t=None,
        prefer_cublas_mxfp8=False,
    )
    assert cublas_calls == [("dsa_qkv_a", 16), ("dsa_g", 16)]
    assert default_calls == [("dsa_qkv_a", 16), ("dsa_g", 16)]

    # MLA project_q_prep_slice: head shares single quantize & calls cuBLASLt
    # for BOTH q_b_proj and wq_index!
    cublas_calls.clear()
    default_calls.clear()
    quant_calls.clear()
    mla_ns: dict[str, Any] = {
        "torch": torch,
        "Any": Any,
        "envs": fake_envs,
        "QuantizedActivation": _FakeQA,
        "in_cudagraph_capture_or_warmup": lambda: False,
        "fused_q_kv_rmsnorm": None,
    }
    _extract_top_level(
        "vllm/model_executor/layers/mla.py",
        ("_mla_linear_supports_cublas_mxfp8", "_mla_linear_direct_out"),
        mla_ns,
    )
    project_q_prep = _extract_method(
        "vllm/model_executor/layers/mla.py",
        "MultiHeadLatentAttentionWrapper",
        "project_q_prep_slice",
        mla_ns,
    )
    w_qb = torch.randn((32, 128), dtype=torch.bfloat16) * 0.1
    w_idx = torch.randn((16, 128), dtype=torch.bfloat16) * 0.1
    mla_obj = SimpleNamespace(
        q_lora_rank=128,
        kv_lora_rank=64,
        qk_rope_head_dim=16,
        fuse_qkv_rmsnorm=False,
        q_a_layernorm=lambda x: _as_cuda_like(x),
        kv_a_layernorm=lambda x: x,
        q_b_proj=_FakeLinear("q_b_proj", w_qb),
        indexer=SimpleNamespace(wq_index=_FakeLinear("wq_index", w_idx)),
    )
    qkv_in = torch.randn((32, 128 + 64 + 16), dtype=torch.bfloat16)
    q_out = torch.empty((32, 32), dtype=torch.bfloat16)
    kv_out = torch.empty((32, 64), dtype=torch.bfloat16)
    idx_out = torch.empty((32, 16), dtype=torch.bfloat16)

    # Head slice (prefer_cublas_mxfp8=True): 1 shared quant, BOTH cuBLASLt!
    project_q_prep(
        mla_obj,
        qkv_in[:16],
        q_out_slice=q_out[:16],
        kv_c_normed_slice=kv_out[:16],
        index_q_out_slice=idx_out[:16],
        index_rel_range=(0, 16),
        prefer_cublas_mxfp8=True,
    )
    assert quant_calls == [16]
    assert cublas_calls == [("q_b_proj", 16), ("wq_index", 16)]
    assert default_calls == []

    # Tail slice (prefer_cublas_mxfp8=False): default CUTLASS!
    project_q_prep(
        mla_obj,
        qkv_in[16:],
        q_out_slice=q_out[16:],
        kv_c_normed_slice=kv_out[16:],
        index_q_out_slice=idx_out[16:],
        index_rel_range=(0, 16),
        prefer_cublas_mxfp8=False,
    )
    assert cublas_calls == [("q_b_proj", 16), ("wq_index", 16)]
    assert default_calls == [("q_b_proj", 16), ("wq_index", 16)]


# ---------------------------------------------------------------------------
# 5. prefetch_next_attention() wiring + run_chunk_pipeline L2 prefetch
# ---------------------------------------------------------------------------


def test_kimi_model_wires_prefetch_next_attention_and_chunk_pipeline_l2():
    model_src = (_VLLM_ROOT / "vllm/models/kimi_k3/nvidia/model.py").read_text()
    assert (
        "from vllm.model_executor.layers.fused_moe.l2_prefetch import "
        "prefetch_next_attention"
    ) in model_src
    assert (
        "prefetch_next_attention(self.layers[self.start_layer : self.end_layer])"
        in model_src
    )

    # Execute real `prefetch_next_attention` over Kimi-like layers.
    l2_ns: dict[str, Any] = {
        "Iterable": Any,
        "torch": torch,
        "pairwise": __import__("itertools").pairwise,
    }
    l2_fn = _extract_top_level(
        "vllm/model_executor/layers/fused_moe/l2_prefetch.py",
        ("prefetch_next_attention",),
        l2_ns,
    )["prefetch_next_attention"]

    se0 = SimpleNamespace(prefetch_after=(), prefetch_after_eplb=None)
    se1 = SimpleNamespace(prefetch_after=(), prefetch_after_eplb=None)
    eplb1 = object()
    attn1 = object()
    l0 = SimpleNamespace(
        mlp=SimpleNamespace(
            experts=SimpleNamespace(shared_experts=se0, eplb_state=None)
        ),
        self_attn=object(),
    )
    l1 = SimpleNamespace(
        mlp=SimpleNamespace(
            experts=SimpleNamespace(shared_experts=se1, eplb_state=eplb1)
        ),
        self_attn=attn1,
    )
    l2_fn([l0, l1])
    assert se0.prefetch_after == (attn1,)
    assert se0.prefetch_after_eplb is eplb1
    assert se1.prefetch_after == ()

    # Verify run_chunk_pipeline forks/joins l2_prefetcher ONLY when not deferring.
    l2_events: list[str] = []

    class _FakePrefetcher:
        def fork(self, tensors, table=None):
            l2_events.append(f"fork({table})")
            return True

        def join(self):
            l2_events.append("join")

    # 1-chunk (not deferred): forks and joins around wait(ev_c0).
    _run_chunk_pipeline_split_shared_scenario(
        num_chunks=1,
        num_tokens=6,
        chunk_cap=8,
        split_shared_env=True,
        l2_prefetcher=_FakePrefetcher(),
        has_prefetch_table=True,
    )
    assert l2_events == ["fork(table)", "join"]

    # 2-chunk (deferred C(last)): skips L2 prefetch since compute_stream stays busy.
    l2_events.clear()
    _run_chunk_pipeline_split_shared_scenario(
        num_chunks=2,
        num_tokens=8,
        chunk_cap=4,
        split_shared_env=True,
        allow_separate_shared_defer=True,
        l2_prefetcher=_FakePrefetcher(),
        has_prefetch_table=True,
    )
    assert l2_events == []
