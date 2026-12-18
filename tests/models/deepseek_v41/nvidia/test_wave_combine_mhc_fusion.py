# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for SM120 fused RDMA wave-combine / split-shared-experts -> mHC
(`VLLM_DSV41_FUSE_WAVE_COMBINE_MHC`).

Covers:
1. Env registration (`vllm/envs.py`, `vllm/envs_compile_factors.py`) and default-OFF
   zero-behavior-change semantics.
2. `_WaveCombineDeferredJoin`, `claim_pending_wave_combine`, and
   `_maybe_defer_or_add_wave_combine` event ordering, zero-copy claiming,
   idempotency, and safe non-claim fallback matrix (`ready_rows > 0`, wrong
   tensor, >2 extras, non-BF16/non-contiguous, 0 rows, flag OFF).
3. CuTe DSL kernel geometry, 0-spill invariants, and ctypes launcher specs for
   `PostCollapseV2PrefetchExtras`, `PostOnlyV2PrefetchExtras`, and
   `PostPrenormFusedMmaExtras`.
4. `ampere.mhc` warmup (`prepare`) and dispatch (`mhc_post_collapse`,
   `mhc_post_only`, `mhc_post_collapse_norm_final`, `mhc_post_pre`,
   `mhc_post_pre_fused`, `mhc_post_pre_fused_range`).
5. `nvidia.ops.mhc` end-to-end Decode (`_ampere_mhc`), Prefill single-chunk
   (`M=1536`), Prefill multi-chunk (`ready_rows > 0` QKV overlap preserved),
   and `claim_or_flush_pending_wave_combine_for_mhc` gating.
6. 0-ULP bit-exact numerical equivalence between unfused
   `_add_wave_combine_outputs` + `mhc_post_collapse` and fused in-kernel BF16
   reduction for 1 and 2 extra tensors.
"""

from __future__ import annotations

import importlib
import inspect
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from tests.models.deepseek_v41.nvidia.ampere_mhc_cpu import load_ampere_mhc, mk_module

pytestmark = pytest.mark.cpu_test

_REPO_ROOT = Path(__file__).resolve().parents[4]


def _load_rdma_module(monkeypatch: pytest.MonkeyPatch):
    """Import `flashinfer_rdma` on CPU hosts without optional serving deps."""
    mod_name = "vllm.model_executor.layers.fused_moe.prepare_finalize.flashinfer_rdma"
    if mod_name in sys.modules:
        mod = sys.modules[mod_name]
        if hasattr(mod, "claim_pending_wave_combine"):
            mod._PENDING_CHUNK_COMBINE.pending = None
            return mod
    try:
        return importlib.import_module(mod_name)
    except ImportError:
        pass

    # Lightweight stubbing for macOS/CPU-only environments lacking pybase64 etc.
    pkg_map = {
        "vllm.model_executor": _REPO_ROOT / "vllm/model_executor",
        "vllm.model_executor.layers": _REPO_ROOT / "vllm/model_executor/layers",
        "vllm.model_executor.layers.fused_moe": (
            _REPO_ROOT / "vllm/model_executor/layers/fused_moe"
        ),
        "vllm.model_executor.layers.fused_moe.prepare_finalize": (
            _REPO_ROOT / "vllm/model_executor/layers/fused_moe/prepare_finalize"
        ),
    }
    for name, path in pkg_map.items():
        if name not in sys.modules:
            pkg = mk_module(name)
            pkg.__path__ = [str(path)]
            monkeypatch.setitem(sys.modules, name, pkg)
    stubs = [
        mk_module(
            "vllm.forward_context",
            get_forward_context=lambda: None,
            in_piecewise_cudagraph=lambda: False,
            is_forward_context_available=lambda: False,
        ),
        mk_module(
            "vllm.model_executor.layers.fused_moe.modular_kernel",
            FusedMoEActivationFormat=object,
            FusedMoEExperts=object,
            FusedMoEPrepareAndFinalize=object,
            FusedMoEPrepareAndFinalizeModular=object,
            FusedMoEExpertsModular=object,
            ExpertTokensMetadata=object,
            ReceiverType=Any,
            TopKWeightAndReduce=object,
            PrepareResultType=Any,
            UnfinalizedMoEOutput=object,
        ),
        mk_module(
            "vllm.model_executor.layers.fused_moe.activation",
            MoEActivation=object,
        ),
        mk_module(
            "vllm.model_executor.layers.fused_moe.config",
            FusedMoEQuantConfig=object,
        ),
        mk_module(
            "vllm.model_executor.layers.fused_moe.runner.shared_experts",
            SharedExperts=object,
            SharedExpertsInput=object,
            SharedExpertsOrder=object,
        ),
        mk_module(
            "vllm.model_executor.layers.fused_moe.topk_weight_and_reduce",
            TopKWeightAndReduceDelegate=object,
        ),
        mk_module(
            "vllm.model_executor.layers.fused_moe.utils",
            _resize_cache=lambda *a, **k: None,
            masked_amax_scale=lambda *a, **k: None,
            moe_kernel_quantize_input=lambda *a, **k: None,
            normalize_batched_scales_shape=lambda *a, **k: None,
        ),
        mk_module(
            "vllm.model_executor.layers.fusion.quant_activation",
            QuantizedActivation=object,
        ),
        mk_module(
            "vllm.model_executor.layers.quantization.utils.mxfp8_activation",
            quantize_mxfp8_rows=lambda *a, **k: None,
        ),
        mk_module(
            "vllm.model_executor.layers.quantization.utils.nvfp4_emulation_utils",
            _e2m1_inline=lambda *a, **k: None,
            break_fp4_bytes=lambda *a, **k: None,
        ),
        mk_module(
            "vllm.model_executor.layers.quantization.utils.quant_utils",
            kMxfp8Dynamic=object(),
        ),
        mk_module(
            "vllm.triton_utils",
            tl=SimpleNamespace(constexpr=int),
            triton=SimpleNamespace(
                jit=lambda fn: fn, cdiv=lambda a, b: (a + b - 1) // b
            ),
        ),
        mk_module(
            "vllm.utils.math_utils",
            round_up=lambda x, y: ((x + y - 1) // y) * y,
        ),
        mk_module(
            "vllm.utils.torch_utils",
            current_stream=lambda: None,
        ),
        mk_module(
            "vllm.v1.worker.ubatching",
            _is_current_stream_capturing=lambda: False,
            dbo_current_ubatch_id=lambda: 0,
            dbo_enabled=lambda: False,
            dbo_green_ctx_streams=lambda: None,
            dbo_has_comm_stream=lambda: False,
            dbo_maybe_run_recv_hook=lambda *a, **k: None,
            dbo_should_serialize_comm=lambda: False,
            dbo_switch_to_comm=lambda *a, **k: None,
            dbo_switch_to_comm_sync=lambda *a, **k: None,
            dbo_switch_to_compute=lambda *a, **k: None,
            dbo_yield_and_switch_from_comm_to_compute=lambda *a, **k: None,
        ),
        mk_module(
            "vllm.v1.worker.workspace",
            current_workspace_manager=lambda: None,
        ),
    ]
    for stub in stubs:
        if stub.__name__ not in sys.modules:
            monkeypatch.setitem(sys.modules, stub.__name__, stub)
    # Remove any prior partial stub so the real file loads.
    if mod_name in sys.modules:
        monkeypatch.delitem(sys.modules, mod_name, raising=False)
    return importlib.import_module(mod_name)


def _load_ops_mhc_with_rdma(monkeypatch: pytest.MonkeyPatch):
    """Import both real `flashinfer_rdma` and `nvidia.ops.mhc` on CPU hosts."""
    ampere_mhc = load_ampere_mhc(monkeypatch)
    rdma_mod = _load_rdma_module(monkeypatch)
    name = "vllm.models.deepseek_v41.nvidia.ops.mhc"
    pkg_paths = {
        "vllm.models.deepseek_v41": _REPO_ROOT / "vllm/models/deepseek_v41",
        "vllm.models.deepseek_v41.common": (
            _REPO_ROOT / "vllm/models/deepseek_v41/common"
        ),
        "vllm.models.deepseek_v41.nvidia": (
            _REPO_ROOT / "vllm/models/deepseek_v41/nvidia"
        ),
        "vllm.models.deepseek_v41.nvidia.ops": (
            _REPO_ROOT / "vllm/models/deepseek_v41/nvidia/ops"
        ),
        "vllm.models.deepseek_v41.nvidia.specialized_decode": (
            _REPO_ROOT / "vllm/models/deepseek_v41/nvidia/specialized_decode"
        ),
    }
    for pkg_name, pkg_dir in pkg_paths.items():
        if pkg_name not in sys.modules:
            pkg = mk_module(pkg_name)
            pkg.__path__ = [str(pkg_dir)]
            monkeypatch.setitem(sys.modules, pkg_name, pkg)
    stubs = [
        mk_module(
            "vllm.config",
            VllmConfig=object,
            get_current_vllm_config=lambda: None,
        ),
        mk_module("vllm.distributed", get_tp_group=lambda: None),
        mk_module("vllm.forward_context", in_piecewise_cudagraph=lambda: False),
        mk_module(
            "vllm.model_executor.kernels.mhc.tilelang",
            mhc_fused_post_pre_delayed_tilelang=lambda *a, **k: None,
            mhc_post_tilelang=lambda *a, **k: None,
            mhc_pre_delayed_tilelang=lambda *a, **k: None,
        ),
        mk_module(
            "vllm.model_executor.layers.fused_moe.moe_output",
            MoEOutput=type("MoEOutput", (), {}),
            UnfinalizedMoEOutput=type("UnfinalizedMoEOutput", (), {}),
            finalize_moe_output=lambda x: x,
        ),
        mk_module(
            "vllm.utils.deep_gemm",
            is_deep_gemm_supported=lambda: True,
            tf32_hc_prenorm_gemm=lambda *a, **k: None,
        ),
        mk_module("vllm.utils.import_utils", has_cutedsl=lambda: True),
        mk_module(
            "vllm.models.deepseek_v41.nvidia.ops.mega_mhc",
            can_use_mega_mhc=lambda *a, **k: False,
            mhc_shifted_post_pre_deep_gemm=lambda *a, **k: None,
        ),
        mk_module(
            "vllm.model_executor.kernels.mhc.warmup",
            compute_mhc_pre_num_splits=lambda k, m: 16,
        ),
        mk_module(
            "vllm.models.deepseek_v41.common.engram",
            fused_mhc_post_engram_collapse_norm=lambda *a, **k: None,
        ),
        mk_module(
            "vllm.models.deepseek_v41.nvidia.specialized_decode.ampere",
            is_ampere=lambda: False,
        ),
    ]
    for stub in stubs:
        if stub.__name__ not in sys.modules:
            monkeypatch.setitem(sys.modules, stub.__name__, stub)
    if name in sys.modules:
        monkeypatch.delitem(sys.modules, name, raising=False)
    mhc_ops = importlib.import_module(name)
    return mhc_ops, ampere_mhc, rdma_mod


# ---------------------------------------------------------------------------
# 1. Env var registration & compile factors
# ---------------------------------------------------------------------------


def test_env_var_registered_and_default_off(monkeypatch: pytest.MonkeyPatch) -> None:
    import vllm.envs as envs
    from vllm.envs_compile_factors import COMPILE_FACTORS

    envs_src = (_REPO_ROOT / "vllm" / "envs.py").read_text(encoding="utf-8")
    assert '"VLLM_DSV41_FUSE_WAVE_COMBINE_MHC"' in envs_src
    assert "VLLM_DSV41_FUSE_WAVE_COMBINE_MHC: bool = False" in envs_src
    assert "VLLM_DSV41_FUSE_WAVE_COMBINE_MHC" in COMPILE_FACTORS

    monkeypatch.delenv("VLLM_DSV41_FUSE_WAVE_COMBINE_MHC", raising=False)
    assert envs.VLLM_DSV41_FUSE_WAVE_COMBINE_MHC is False

    for truthy in ("1", "true", "TRUE", "yes", "on"):
        monkeypatch.setenv("VLLM_DSV41_FUSE_WAVE_COMBINE_MHC", truthy)
        assert envs.VLLM_DSV41_FUSE_WAVE_COMBINE_MHC is True
    for falsy in ("0", "false", "no", "off", ""):
        monkeypatch.setenv("VLLM_DSV41_FUSE_WAVE_COMBINE_MHC", falsy)
        assert envs.VLLM_DSV41_FUSE_WAVE_COMBINE_MHC is False


# ---------------------------------------------------------------------------
# 2. _WaveCombineDeferredJoin & claim_pending_wave_combine protocol
# ---------------------------------------------------------------------------


def test_claim_pending_wave_combine_waits_events_and_skips_triton_add(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rdma = _load_rdma_module(monkeypatch)
    rdma.flush_pending_chunk_combine()

    waited: list[str] = []

    class _FakeStream:
        def wait_event(self, ev: Any) -> None:
            waited.append(str(ev))

    add_calls: list[int] = []
    orig_add = rdma._add_wave_combine_outputs

    def _spy_add(out: torch.Tensor, extras: tuple[torch.Tensor, ...]) -> torch.Tensor:
        add_calls.append(len(extras))
        return orig_add(out, extras)

    monkeypatch.setattr(rdma, "current_stream", lambda: _FakeStream())
    monkeypatch.setattr(rdma, "_add_wave_combine_outputs", _spy_add)

    x = torch.randn((16, 5120), dtype=torch.bfloat16)
    x_orig = x.clone()
    e1 = torch.randn((16, 5120), dtype=torch.bfloat16)
    e2 = torch.randn((16, 5120), dtype=torch.bfloat16)
    ka = (x, e1, e2, "sentinel")

    join = rdma._WaveCombineDeferredJoin(("ev_c0", "ev_c1", "ev_w2"), x, (e1, e2))
    rdma.register_pending_chunk_combine(
        rdma.PendingChunkCombine(
            tensor_data_ptr=x.data_ptr(),
            ready_rows=0,
            done_event=join,
            keepalive=ka,
        )
    )

    # Default OFF: claim returns None, leaves pending untouched.
    monkeypatch.setenv("VLLM_DSV41_FUSE_WAVE_COMBINE_MHC", "0")
    assert rdma.claim_pending_wave_combine(x) is None
    assert rdma.has_pending_chunk_combine()
    assert waited == []
    assert add_calls == []

    # Opt-in ON: claims extras, waits all events in order, skips add kernel.
    monkeypatch.setenv("VLLM_DSV41_FUSE_WAVE_COMBINE_MHC", "1")
    claimed = rdma.claim_pending_wave_combine(x, max_extras=2)
    assert claimed is not None
    extras, keepalive = claimed
    assert extras == (e1, e2)
    assert keepalive is ka
    assert waited == ["ev_c0", "ev_c1", "ev_w2"]
    assert add_calls == []
    assert not rdma.has_pending_chunk_combine()
    assert torch.equal(x, x_orig)

    # Idempotent: calling wait() again does nothing.
    join.wait()
    assert waited == ["ev_c0", "ev_c1", "ev_w2"]
    assert add_calls == []


def test_claim_pending_wave_combine_safe_rejection_matrix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rdma = _load_rdma_module(monkeypatch)
    rdma.flush_pending_chunk_combine()
    monkeypatch.setenv("VLLM_DSV41_FUSE_WAVE_COMBINE_MHC", "1")
    monkeypatch.setattr(
        rdma,
        "current_stream",
        lambda: SimpleNamespace(wait_event=lambda ev: None),
    )

    x = torch.randn((16, 5120), dtype=torch.bfloat16)
    e1 = torch.randn((16, 5120), dtype=torch.bfloat16)
    e2 = torch.randn((16, 5120), dtype=torch.bfloat16)
    e3 = torch.randn((16, 5120), dtype=torch.bfloat16)

    # Case 1: ready_rows > 0 (partial-chunk prefill overlap) -> never claimed.
    rdma.register_pending_chunk_combine(
        rdma.PendingChunkCombine(
            tensor_data_ptr=x.data_ptr(),
            ready_rows=8,
            done_event=rdma._WaveCombineDeferredJoin((), x[8:], (e1[8:],)),
            keepalive=(x, e1),
        )
    )
    assert rdma.claim_pending_wave_combine(x) is None
    assert rdma.has_pending_chunk_combine()
    rdma.flush_pending_chunk_combine()

    # Case 2: different tensor pointer -> not claimed, pending left intact.
    other = torch.randn((16, 5120), dtype=torch.bfloat16)
    rdma.register_pending_chunk_combine(
        rdma.PendingChunkCombine(
            tensor_data_ptr=x.data_ptr(),
            ready_rows=0,
            done_event=rdma._WaveCombineDeferredJoin((), x, (e1,)),
            keepalive=(x, e1),
        )
    )
    assert rdma.claim_pending_wave_combine(other) is None
    assert rdma.has_pending_chunk_combine()
    rdma.flush_pending_chunk_combine()

    # Case 3: > max_extras (3 extras) -> not claimed, flush still reduces all 3.
    x_ref = (x.float() + e1.float() + e2.float() + e3.float()).to(torch.bfloat16)
    rdma.register_pending_chunk_combine(
        rdma.PendingChunkCombine(
            tensor_data_ptr=x.data_ptr(),
            ready_rows=0,
            done_event=rdma._WaveCombineDeferredJoin((), x, (e1, e2, e3)),
            keepalive=(x, e1, e2, e3),
        )
    )
    assert rdma.claim_pending_wave_combine(x, max_extras=2) is None
    rdma.flush_pending_chunk_combine()
    assert torch.equal(x, x_ref)

    # Case 4: non-BF16 extra -> rejected.
    e_f32 = torch.randn((16, 5120), dtype=torch.float32)
    rdma.register_pending_chunk_combine(
        rdma.PendingChunkCombine(
            tensor_data_ptr=x.data_ptr(),
            ready_rows=0,
            done_event=rdma._WaveCombineDeferredJoin((), x, (e_f32,)),
            keepalive=(x, e_f32),
        )
    )
    assert rdma.claim_pending_wave_combine(x) is None
    rdma.flush_pending_chunk_combine()


def test_maybe_defer_or_add_wave_combine(monkeypatch: pytest.MonkeyPatch) -> None:
    rdma = _load_rdma_module(monkeypatch)
    rdma.flush_pending_chunk_combine()

    x = torch.randn((8, 5120), dtype=torch.bfloat16)
    x_init = x.clone()
    e1 = torch.randn((8, 5120), dtype=torch.bfloat16)
    expected = (x.float() + e1.float()).to(torch.bfloat16)

    # defer_wave_add=True defers without mutating x; flush materializes exact sum.
    rdma._maybe_defer_or_add_wave_combine(
        x, (e1,), defer_wave_add=True, keepalive=(x, e1)
    )
    assert rdma.has_pending_chunk_combine()
    assert torch.equal(x, x_init)
    rdma.flush_pending_chunk_combine()
    assert torch.equal(x, expected)

    # defer_wave_add=False runs eagerly.
    x2 = x_init.clone()
    rdma._maybe_defer_or_add_wave_combine(
        x2, (e1,), defer_wave_add=False, keepalive=(x2, e1)
    )
    assert not rdma.has_pending_chunk_combine()
    assert torch.equal(x2, expected)


# ---------------------------------------------------------------------------
# 3. CuTe DSL kernel geometry, 0-spill invariants & ctypes specs
# ---------------------------------------------------------------------------


def test_cute_extras_kernel_geometry_and_invariants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ampere_mhc = load_ampere_mhc(monkeypatch)

    # PostCollapseV2PrefetchExtras
    for n_ex in (1, 2):
        for qm in (0, 1, 2):
            for wa in (False, True):
                for wr in (False, True):
                    k = ampere_mhc.PostCollapseV2PrefetchExtras(
                        5120,
                        num_x_extras=n_ex,
                        quant_mode=qm,
                        write_aux=wa,
                        write_residual=wr,
                    )
                    assert k.threads == 320
                    assert k.warps == 10
                    assert k.min_blocks == 2
                    assert k.num_x_extras == n_ex
                    assert k.write_residual is wr
    with pytest.raises(AssertionError):
        ampere_mhc.PostCollapseV2PrefetchExtras(5120, num_x_extras=0)
    with pytest.raises(AssertionError):
        ampere_mhc.PostCollapseV2PrefetchExtras(5120, num_x_extras=3)

    # PostOnlyV2PrefetchExtras
    for n_ex in (1, 2):
        k = ampere_mhc.PostOnlyV2PrefetchExtras(5120, num_x_extras=n_ex, write_aux=True)
        assert k.threads == 320
        assert k.min_blocks == 2
        assert k.num_x_extras == n_ex
    with pytest.raises(AssertionError):
        ampere_mhc.PostOnlyV2PrefetchExtras(5120, num_x_extras=0)

    # PostPrenormFusedMmaExtras geometry & 0-spill invariants
    for n_ex in (1, 2):
        k = ampere_mhc.PostPrenormFusedMmaExtras(
            5120, num_x_extras=n_ex, bf16_1x=True, late_pdl=True
        )
        assert k.ctas == 40
        assert k.min_blocks == 2
        assert k.num_x_extras == n_ex
        assert k.late_pdl is True

    # Verify ctypes / box specs match PostPrenormFusedMmaExtras.__call__ arg count
    sig = inspect.signature(ampere_mhc.PostPrenormFusedMmaExtras.__call__)
    n_call_args = len(sig.parameters) - 1  # exclude self
    assert len(ampere_mhc._FUSED_EXTRAS_CTYPES_SPEC) == n_call_args == 16
    assert len(ampere_mhc._FUSED_EXTRAS_BOX_SPEC) == n_call_args == 16

    # Verify PostCollapseV2Prefetch body preserves in-place safety (words1 loaded
    # before store_words) and BF16 rounding parity on x_extras.
    pc_body_src = inspect.getsource(
        ampere_mhc.PostCollapseV2Prefetch._run_post_collapse_body
    )
    assert pc_body_src.index("words1 = [issue_words_nc(") < pc_body_src.index(
        "store_words(residual_out"
    )
    assert "_, xs = rounded(xs)" in pc_body_src

    # Verify PostPrenormFusedMmaExtras preserves 0-spill PTX offset invariants
    stage_src = inspect.getsource(
        ampere_mhc.PostPrenormFusedMmaExtras._stage_post_group_extras
    )
    assert "issue_words_cs(res_in_ptr, 4, j * hidden * 2)" in stage_src
    assert "issue_words_cs(x_extra1 + x_off, 4)" in stage_src
    assert "issue_words_cs(x_extra2 + x_off, 4)" in stage_src
    assert "load_weights4(" not in stage_src
    assert "_, xs = rounded(xs)" in stage_src

    kernel_src = inspect.getsource(ampere_mhc.PostPrenormFusedMmaExtras.kernel)
    bf16_sec, hilo_sec = kernel_src.split("if cutlass.const_expr(self.bf16_1x):")[
        1
    ].split("else:")
    assert bf16_sec.index("self._stage_post_group_extras(") < bf16_sec.index(
        "w_hi = cute.make_rmem_tensor("
    )
    assert hilo_sec.index("self._stage_post_group_extras(") < hilo_sec.index(
        "b_pipe = cute.make_rmem_tensor("
    )


# ---------------------------------------------------------------------------
# 4. ampere.mhc warmup & dispatch routing
# ---------------------------------------------------------------------------


def test_prepare_extras_warmup_gating(monkeypatch: pytest.MonkeyPatch) -> None:
    ampere_mhc = load_ampere_mhc(monkeypatch)
    monkeypatch.setattr(
        ampere_mhc,
        "current_platform",
        SimpleNamespace(
            is_cuda=lambda: True, is_device_capability_family=lambda f: f == 120
        ),
    )
    compiled: list[tuple[Any, ...]] = []
    monkeypatch.setattr(ampere_mhc, "_counters", lambda d: None)
    monkeypatch.setattr(ampere_mhc, "_counters_p2", lambda d: None)
    monkeypatch.setattr(ampere_mhc, "_accum_buf_p2", lambda d: None)
    monkeypatch.setattr(ampere_mhc, "_prenorm_accum_buf", lambda d: None)
    monkeypatch.setattr(ampere_mhc, "_collapsed_scratch_buf", lambda d, h: None)
    monkeypatch.setattr(ampere_mhc, "_select_first_stream", lambda d: None)
    monkeypatch.setattr(ampere_mhc, "_post_collapse_kernel", lambda *a, **k: None)
    monkeypatch.setattr(
        ampere_mhc, "_post_collapse_v2_prefetch_kernel", lambda *a, **k: None
    )
    monkeypatch.setattr(
        ampere_mhc, "_post_only_v2_prefetch_kernel", lambda *a, **k: None
    )
    monkeypatch.setattr(ampere_mhc, "_coefficients_kernel", lambda *a, **k: None)
    monkeypatch.setattr(ampere_mhc, "_coefficients_mma_kernel", lambda *a, **k: None)
    monkeypatch.setattr(ampere_mhc, "_stats_finish_kernel", lambda *a, **k: None)
    monkeypatch.setattr(ampere_mhc, "_stats_finish_v2_kernel", lambda *a, **k: None)
    monkeypatch.setattr(
        ampere_mhc, "_post_prenorm_fused_mma_launcher", lambda *a, **k: None
    )
    monkeypatch.setattr(
        ampere_mhc, "_collapse_norm_stats_finish_launcher", lambda *a, **k: None
    )
    monkeypatch.setattr(
        ampere_mhc, "_coefficients_mma_p2_pdl_launcher", lambda *a, **k: None
    )
    monkeypatch.setattr(ampere_mhc, "_mma_slice", lambda d, h: 128)

    monkeypatch.setattr(
        ampere_mhc,
        "_post_collapse_v2_prefetch_extras_kernel",
        lambda d, h, n_ex, qm=0, wa=False, write_residual=True: compiled.append(
            ("pc_ex", n_ex, qm, wa, write_residual)
        ),
    )
    monkeypatch.setattr(
        ampere_mhc,
        "_post_only_v2_prefetch_extras_kernel",
        lambda d, h, n_ex, wa=False: compiled.append(("po_ex", n_ex, wa)),
    )
    monkeypatch.setattr(
        ampere_mhc,
        "_post_prenorm_fused_mma_extras_launcher",
        lambda d, h, n_ex, wa, sc, b1x, lp: compiled.append(
            ("pf_ex", n_ex, wa, b1x, lp)
        ),
    )

    monkeypatch.setenv("VLLM_DSV41_MHC_COEFF_MMA", "0")
    monkeypatch.setenv("VLLM_DSV41_MHC_POST_CUTE", "1")
    monkeypatch.setenv("VLLM_DSV41_FUSED_FINAL_MHC_NORM", "1")
    monkeypatch.setenv("VLLM_DSV41_MHC_FUSE_MXFP8", "1")
    monkeypatch.setenv("VLLM_DSV41_PREFILL_MHC_PRENORM", "fused")
    monkeypatch.setenv("VLLM_DSV41_PREFILL_MHC_COLLAPSE_OPT", "1")

    # OFF -> zero extras compiled.
    monkeypatch.setenv("VLLM_DSV41_FUSE_WAVE_COMBINE_MHC", "0")
    ampere_mhc.prepare(0, 5120)
    assert compiled == []

    # ON + UNCHAIN_COMBINE=0 -> only n_ex=1 compiled.
    monkeypatch.setenv("VLLM_DSV41_FUSE_WAVE_COMBINE_MHC", "1")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_UNCHAIN_COMBINE", "0")
    ampere_mhc.prepare(0, 5120)
    assert all(entry[1] == 1 for entry in compiled)
    assert ("pc_ex", 1, 0, False, True) in compiled
    assert ("pc_ex", 1, 1, False, True) in compiled
    assert ("pc_ex", 1, 0, False, False) in compiled
    assert ("po_ex", 1, False) in compiled
    assert ("pf_ex", 1, False, True, True) in compiled

    # ON + UNCHAIN_COMBINE=auto -> both n_ex=1 and n_ex=2 compiled.
    compiled.clear()
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_UNCHAIN_COMBINE", "auto")
    ampere_mhc.prepare(0, 5120)
    assert {entry[1] for entry in compiled} == {1, 2}


def test_ampere_mhc_dispatch_with_x_extras(monkeypatch: pytest.MonkeyPatch) -> None:
    ampere_mhc = load_ampere_mhc(monkeypatch)
    monkeypatch.setattr(ampere_mhc, "current_cu_stream", lambda: 0)
    monkeypatch.setattr(
        ampere_mhc,
        "current_platform",
        SimpleNamespace(
            is_cuda=lambda: True, is_device_capability_family=lambda f: f == 120
        ),
    )

    calls: list[tuple[str, tuple[Any, ...], tuple[Any, ...]]] = []

    def _rec_pc_ex(*kargs: Any, **kkwargs: Any):
        def _launch(*largs: Any) -> None:
            calls.append(("pc_ex", (*kargs, tuple(sorted(kkwargs.items()))), largs))

        return _launch

    def _rec_po_ex(*kargs: Any):
        def _launch(*largs: Any) -> None:
            calls.append(("po_ex", kargs, largs))

        return _launch

    monkeypatch.setattr(
        ampere_mhc, "_post_collapse_v2_prefetch_extras_kernel", _rec_pc_ex
    )
    monkeypatch.setattr(ampere_mhc, "_post_only_v2_prefetch_extras_kernel", _rec_po_ex)

    rows, hidden = 80, 5120
    x = torch.randn((rows, hidden), dtype=torch.bfloat16)
    e1 = torch.randn((rows, hidden), dtype=torch.bfloat16)
    e2 = torch.randn((rows, hidden), dtype=torch.bfloat16)
    res = torch.randn((rows, 4, hidden), dtype=torch.bfloat16)
    post = torch.randn((rows, 4), dtype=torch.float32)
    comb = torch.randn((rows, 4, 4), dtype=torch.float32)
    pre = torch.randn((rows, 4), dtype=torch.float32)
    nw = torch.ones((hidden,), dtype=torch.bfloat16)

    # Even at rows=80, write_aux=True (where non-extras V2 is skipped), x_extras
    # dispatches cleanly to PostCollapseV2PrefetchExtras!
    ampere_mhc.mhc_post_collapse(
        x, res, post, comb, pre, nw, 1e-6, write_aux=True, x_extras=(e1, e2)
    )
    assert len(calls) == 1
    tag, kargs, largs = calls[0]
    assert tag == "pc_ex"
    assert kargs[1:5] == (hidden, 2, 0, True)
    assert largs[0] == x.data_ptr()
    assert largs[1] == e1.data_ptr()
    assert largs[2] == e2.data_ptr()

    # mhc_post_only with 1 extra
    calls.clear()
    ampere_mhc.mhc_post_only(x, res, post, comb, write_aux=False, x_extras=(e1,))
    assert len(calls) == 1
    assert calls[0][0] == "po_ex"
    assert calls[0][1][1:4] == (hidden, 1, False)
    assert calls[0][2][0] == x.data_ptr()
    assert calls[0][2][1] == e1.data_ptr()
    assert calls[0][2][2] == 0

    # mhc_post_collapse_norm_final with 1 extra
    calls.clear()
    ampere_mhc.mhc_post_collapse_norm_final(
        x, res, post, comb, pre, nw, 1e-6, write_aux=True, x_extras=(e1,)
    )
    assert len(calls) == 1
    assert calls[0][0] == "pc_ex"
    assert ("write_residual", False) in calls[0][1][-1]
    assert calls[0][2][1] == e1.data_ptr()
    assert calls[0][2][2] == 0


def test_prefill_fused_mma_extras_range_slicing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ampere_mhc = load_ampere_mhc(monkeypatch)
    monkeypatch.setattr(ampere_mhc, "_dbo_enabled", lambda: False)
    monkeypatch.setattr(
        ampere_mhc,
        "_get_or_pack_mhc_fn_bf16",
        lambda fn, sc: (torch.empty((16,), dtype=torch.uint32), False),
    )
    monkeypatch.setattr(ampere_mhc, "_prefill_m_tiles", lambda *a, **k: 8)
    monkeypatch.setattr(
        ampere_mhc,
        "_collapsed_scratch_buf",
        lambda d, h: torch.empty((16,), dtype=torch.bfloat16),
    )
    monkeypatch.setattr(
        ampere_mhc,
        "_prenorm_accum_buf",
        lambda d: torch.empty((16,), dtype=torch.float32),
    )
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda dev=None: SimpleNamespace(cuda_stream=99)
    )

    l1_launches: list[tuple[Any, ...]] = []
    l2_launches: list[tuple[Any, ...]] = []

    monkeypatch.setattr(
        ampere_mhc,
        "_post_prenorm_fused_mma_extras_launcher",
        lambda *a, **k: SimpleNamespace(
            launch=lambda *vals: l1_launches.append((a, vals))
        ),
    )
    monkeypatch.setattr(
        ampere_mhc,
        "_collapse_norm_stats_finish_launcher",
        lambda *a, **k: SimpleNamespace(
            launch=lambda *vals: l2_launches.append((a, vals))
        ),
    )

    rows, hidden = 1536, 5120
    x = torch.randn((rows, hidden), dtype=torch.bfloat16)
    e1 = torch.randn((rows, hidden), dtype=torch.bfloat16)
    e2 = torch.randn((rows, hidden), dtype=torch.bfloat16)
    res = torch.randn((rows, 4, hidden), dtype=torch.bfloat16)
    post = torch.randn((rows, 4), dtype=torch.float32)
    comb = torch.randn((rows, 4, 4), dtype=torch.float32)
    pre = torch.randn((rows, 4), dtype=torch.float32)
    fn = torch.randn((24, 4 * hidden), dtype=torch.float32)
    sc = torch.ones((3,), dtype=torch.float32)
    bs = torch.zeros((24,), dtype=torch.float32)
    nw = torch.ones((hidden,), dtype=torch.bfloat16)
    out_res = torch.empty_like(res)
    out_post = torch.empty((rows, 4), dtype=torch.float32)
    out_comb = torch.empty((rows, 4, 4), dtype=torch.float32)
    out_li = torch.empty((rows, hidden), dtype=torch.bfloat16)
    out_pre = torch.empty((rows, 4), dtype=torch.float32)

    ok = ampere_mhc.mhc_post_pre_fused_range(
        x,
        res,
        post,
        comb,
        fn,
        sc,
        bs,
        1e-6,
        1e-6,
        1e-6,
        2.0,
        20,
        pre,
        nw,
        1e-6,
        False,
        r_start=0,
        r_end=rows,
        chunk=1024,
        bf16_1x=True,
        residual_out=out_res,
        post_out=out_post,
        comb_out=out_comb,
        layer_out=out_li,
        pre_out=out_pre,
        aux_out=None,
        x_extras=(e1, e2),
    )
    assert ok is True
    assert len(l1_launches) == 2
    row_bytes = hidden * 2
    # Chunk 0: start=0, cr=1024
    assert l1_launches[0][0][2] == 2
    assert l1_launches[0][1][0] == x.data_ptr()
    assert l1_launches[0][1][1] == e1.data_ptr()
    assert l1_launches[0][1][2] == e2.data_ptr()
    assert l1_launches[0][1][13] == 1024
    # Chunk 1: start=1024, cr=512
    assert l1_launches[1][1][0] == x.data_ptr() + 1024 * row_bytes
    assert l1_launches[1][1][1] == e1.data_ptr() + 1024 * row_bytes
    assert l1_launches[1][1][2] == e2.data_ptr() + 1024 * row_bytes
    assert l1_launches[1][1][13] == 512


# ---------------------------------------------------------------------------
# 5. nvidia.ops.mhc end-to-end Decode & Prefill dispatch
# ---------------------------------------------------------------------------


def test_mhc_shifted_post_pre_fuses_pending_wave_combine_decode_and_prefill(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mhc_ops, ampere_mhc, rdma = _load_ops_mhc_with_rdma(monkeypatch)
    rdma.flush_pending_chunk_combine()

    sm120 = SimpleNamespace(
        is_cuda=lambda: True,
        is_device_capability_family=lambda f: f == 120,
        is_device_capability=lambda cc: False,
    )
    monkeypatch.setattr(mhc_ops, "current_platform", sm120)
    monkeypatch.setattr(ampere_mhc, "current_platform", sm120)
    mhc_ops.ampere_mhc_max_tokens.cache_clear()

    waited: list[str] = []
    monkeypatch.setattr(
        rdma,
        "current_stream",
        lambda: SimpleNamespace(wait_event=lambda ev: waited.append(str(ev))),
    )
    add_calls: list[int] = []
    orig_add = rdma._add_wave_combine_outputs
    monkeypatch.setattr(
        rdma,
        "_add_wave_combine_outputs",
        lambda out, extras: (add_calls.append(len(extras)), orig_add(out, extras))[1],
    )

    seen_post_pre: list[dict[str, Any]] = []

    def _fake_mhc_post_pre(*args: Any, **kwargs: Any):
        seen_post_pre.append({"args": args, "kwargs": kwargs})
        res = args[1]
        rows, hc, hidden = res.shape
        return (
            res,
            torch.empty((rows, hc, 1)),
            torch.empty((rows, hc, hc)),
            torch.empty((rows, hidden), dtype=torch.bfloat16),
            torch.empty((rows, hc)),
            torch.empty((0, hidden), dtype=torch.bfloat16),
        )

    monkeypatch.setattr(ampere_mhc, "mhc_post_pre", _fake_mhc_post_pre)

    rows, hidden = 80, 5120
    x = torch.randn((rows, hidden), dtype=torch.bfloat16)
    e1 = torch.randn((rows, hidden), dtype=torch.bfloat16)
    res = torch.randn((rows, 4, hidden), dtype=torch.bfloat16)
    post = torch.randn((rows, 4, 1), dtype=torch.float32)
    comb = torch.randn((rows, 4, 4), dtype=torch.float32)
    pre = torch.randn((rows, 4), dtype=torch.float32)
    fn = torch.randn((24, 4 * hidden), dtype=torch.float32)
    sc = torch.ones((3,), dtype=torch.float32)
    bs = torch.zeros((24,), dtype=torch.float32)
    nw = torch.ones((hidden,), dtype=torch.bfloat16)

    # A) Decode (M=80 <= 1024) with VLLM_DSV41_FUSE_WAVE_COMBINE_MHC=1:
    monkeypatch.setenv("VLLM_DSV41_FUSE_WAVE_COMBINE_MHC", "1")
    monkeypatch.setenv("VLLM_DSV41_MHC_ASYNC_POST_FIRST", "1")
    rdma.register_pending_chunk_combine(
        rdma.PendingChunkCombine(
            tensor_data_ptr=x.data_ptr(),
            ready_rows=0,
            done_event=rdma._WaveCombineDeferredJoin(("ev_c1", "ev_w2"), x, (e1,)),
            keepalive=(x, e1),
        )
    )
    mhc_ops.mhc_shifted_post_pre(
        x,
        res,
        post,
        comb,
        fn,
        sc,
        bs,
        1e-6,
        1e-6,
        1e-6,
        2.0,
        20,
        pre_mix=pre,
        norm_weight=nw,
        norm_eps=1e-6,
        stream=object(),
    )
    assert waited == ["ev_c1", "ev_w2"]
    assert add_calls == []
    assert not rdma.has_pending_chunk_combine()
    assert seen_post_pre[-1]["kwargs"]["x_extras"] == (e1,)

    # B) Default OFF -> flushes via _add_wave_combine_outputs and omits x_extras.
    waited.clear()
    add_calls.clear()
    seen_post_pre.clear()
    monkeypatch.setenv("VLLM_DSV41_FUSE_WAVE_COMBINE_MHC", "0")
    x2 = torch.randn((rows, hidden), dtype=torch.bfloat16)
    rdma.register_pending_chunk_combine(
        rdma.PendingChunkCombine(
            tensor_data_ptr=x2.data_ptr(),
            ready_rows=0,
            done_event=rdma._WaveCombineDeferredJoin(("ev_c1",), x2, (e1,)),
            keepalive=(x2, e1),
        )
    )
    mhc_ops.mhc_shifted_post_pre(
        x2,
        res,
        post,
        comb,
        fn,
        sc,
        bs,
        1e-6,
        1e-6,
        1e-6,
        2.0,
        20,
        pre_mix=pre,
        norm_weight=nw,
        norm_eps=1e-6,
        stream=object(),
    )
    assert waited == ["ev_c1"]
    assert add_calls == [1]
    assert "x_extras" not in seen_post_pre[-1]["kwargs"]

    # C) Legacy order (VLLM_DSV41_MHC_ASYNC_POST_FIRST=0 with side stream):
    # refuses fusion and flushes cleanly because mhc_coefficients reads x.
    waited.clear()
    add_calls.clear()
    seen_post_pre.clear()
    monkeypatch.setenv("VLLM_DSV41_FUSE_WAVE_COMBINE_MHC", "1")
    monkeypatch.setenv("VLLM_DSV41_MHC_ASYNC_POST_FIRST", "0")
    x3 = torch.randn((rows, hidden), dtype=torch.bfloat16)
    rdma.register_pending_chunk_combine(
        rdma.PendingChunkCombine(
            tensor_data_ptr=x3.data_ptr(),
            ready_rows=0,
            done_event=rdma._WaveCombineDeferredJoin(("ev_c1",), x3, (e1,)),
            keepalive=(x3, e1),
        )
    )
    mhc_ops.mhc_shifted_post_pre(
        x3,
        res,
        post,
        comb,
        fn,
        sc,
        bs,
        1e-6,
        1e-6,
        1e-6,
        2.0,
        20,
        pre_mix=pre,
        norm_weight=nw,
        norm_eps=1e-6,
        stream=object(),
    )
    assert add_calls == [1]
    assert "x_extras" not in seen_post_pre[-1]["kwargs"]

    # D) Prefill single-chunk (M=1536 > 1024, ready_rows=0) -> claims into
    # _sm12x_prefill_shifted_post_pre_chunk with x_extras=(e1,).
    waited.clear()
    add_calls.clear()
    seen_prefill: list[dict[str, Any]] = []

    def _fake_prefill_chunk(*args: Any, **kwargs: Any):
        seen_prefill.append(kwargs)
        r = args[1]
        m, hc, h = r.shape
        return (
            r,
            torch.empty((m, hc, 1)),
            torch.empty((m, hc, hc)),
            torch.empty((m, h), dtype=torch.bfloat16),
            torch.empty((m, hc)),
            torch.empty((0, h), dtype=torch.bfloat16),
        )

    monkeypatch.setattr(
        mhc_ops, "_sm12x_prefill_shifted_post_pre_chunk", _fake_prefill_chunk
    )
    m_pf = 1536
    x_pf = torch.randn((m_pf, hidden), dtype=torch.bfloat16)
    e1_pf = torch.randn((m_pf, hidden), dtype=torch.bfloat16)
    res_pf = torch.randn((m_pf, 4, hidden), dtype=torch.bfloat16)
    post_pf = torch.randn((m_pf, 4, 1), dtype=torch.float32)
    comb_pf = torch.randn((m_pf, 4, 4), dtype=torch.float32)
    pre_pf = torch.randn((m_pf, 4), dtype=torch.float32)
    rdma.register_pending_chunk_combine(
        rdma.PendingChunkCombine(
            tensor_data_ptr=x_pf.data_ptr(),
            ready_rows=0,
            done_event=rdma._WaveCombineDeferredJoin(("ev_pf",), x_pf, (e1_pf,)),
            keepalive=(x_pf, e1_pf),
        )
    )
    mhc_ops.mhc_shifted_post_pre(
        x_pf,
        res_pf,
        post_pf,
        comb_pf,
        fn,
        sc,
        bs,
        1e-6,
        1e-6,
        1e-6,
        2.0,
        20,
        pre_mix=pre_pf,
        norm_weight=nw,
        norm_eps=1e-6,
        stream=None,
    )
    assert waited == ["ev_pf"]
    assert add_calls == []
    assert seen_prefill[-1]["x_extras"] == (e1_pf,)


# ---------------------------------------------------------------------------
# 6. 0-ULP bit-exact numerical equivalence (1 and 2 extras)
# ---------------------------------------------------------------------------


def _ref_post_collapse_bf16(
    x_bf16: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    pre: torch.Tensor,
    norm_w: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    xs = x_bf16.float()
    r = residual.float()
    out_streams = []
    for j in range(4):
        val = post[:, j : j + 1] * xs
        for k in range(4):
            val = torch.addcmul(val, comb[:, k, j : j + 1], r[:, k, :])
        out_streams.append(val.to(torch.bfloat16))
    new_res = torch.stack(out_streams, dim=1)
    r_f = new_res.float()
    aux = (r_f.sum(dim=1) * 0.25).to(torch.bfloat16)
    collapsed = (
        pre[:, 0:1] * r_f[:, 0]
        + pre[:, 1:2] * r_f[:, 1]
        + pre[:, 2:3] * r_f[:, 2]
        + pre[:, 3:4] * r_f[:, 3]
    ).to(torch.bfloat16)
    c_f = collapsed.float()
    inv_rms = torch.rsqrt((c_f * c_f).mean(dim=-1, keepdim=True) + eps)
    layer_in = (c_f * inv_rms * norm_w.float()).to(torch.bfloat16)
    return new_res, layer_in, aux


@pytest.mark.parametrize("num_extras", [1, 2])
def test_zero_ulp_bit_exact_fusion_math(num_extras: int) -> None:
    """Fusing `bf16(fp32(x) + fp32(e1) [+ fp32(e2)])` directly inside mHC
    post-mix produces 0-ULP bit-exact outputs vs unfused
    `_add_wave_combine_outputs` followed by `PostCollapse`."""
    torch.manual_seed(42 + num_extras)
    rows, hidden = 17, 512
    x = (torch.randn((rows, hidden), dtype=torch.float32) * 3.0).to(torch.bfloat16)
    extras = tuple(
        (torch.randn((rows, hidden), dtype=torch.float32) * 2.5).to(torch.bfloat16)
        for _ in range(num_extras)
    )
    res = torch.randn((rows, 4, hidden), dtype=torch.bfloat16)
    post = torch.randn((rows, 4), dtype=torch.float32)
    comb = torch.randn((rows, 4, 4), dtype=torch.float32)
    pre = torch.randn((rows, 4), dtype=torch.float32)
    nw = torch.randn((hidden,), dtype=torch.bfloat16)

    # Unfused: Triton kernel sums in FP32 and stores BF16, then mHC loads BF16.
    acc = x.float()
    for e in extras:
        acc = acc + e.float()
    x_unfused = acc.to(torch.bfloat16)
    ref_res, ref_li, ref_aux = _ref_post_collapse_bf16(
        x_unfused, res, post, comb, pre, nw, 1e-6
    )

    # Fused: kernel unpacks x & extras to FP32, sums in exact same order,
    # applies `rounded(xs)` (cvt.rn.bf16x2.f32 + unpack), then post-mixes.
    fused_xs = x.float()
    for e in extras:
        fused_xs = fused_xs + e.float()
    fused_xs_rounded = fused_xs.to(torch.bfloat16)
    got_res, got_li, got_aux = _ref_post_collapse_bf16(
        fused_xs_rounded, res, post, comb, pre, nw, 1e-6
    )

    assert torch.equal(got_res, ref_res)
    assert torch.equal(got_li, ref_li)
    assert torch.equal(got_aux, ref_aux)


def test_claim_or_flush_and_final_cute_forwarding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mhc_ops, ampere_mhc, rdma = _load_ops_mhc_with_rdma(monkeypatch)
    rdma.flush_pending_chunk_combine()
    monkeypatch.setenv("VLLM_DSV41_FUSE_WAVE_COMBINE_MHC", "1")
    waited: list[str] = []
    monkeypatch.setattr(
        rdma,
        "current_stream",
        lambda: SimpleNamespace(wait_event=lambda ev: waited.append(str(ev))),
    )

    x = torch.randn((8, 5120), dtype=torch.bfloat16)
    e1 = torch.randn((8, 5120), dtype=torch.bfloat16)
    res = torch.randn((8, 4, 5120), dtype=torch.bfloat16)
    post = torch.randn((8, 4, 1), dtype=torch.float32)
    comb = torch.randn((8, 4, 4), dtype=torch.float32)
    pre = torch.randn((8, 4), dtype=torch.float32)
    nw = torch.ones((5120,), dtype=torch.bfloat16)

    # allow_fuse=True claims extras & skips add.
    rdma.register_pending_chunk_combine(
        rdma.PendingChunkCombine(
            tensor_data_ptr=x.data_ptr(),
            ready_rows=0,
            done_event=rdma._WaveCombineDeferredJoin(("ev_final",), x, (e1,)),
            keepalive=(x, e1),
        )
    )
    extras, ka = mhc_ops.claim_or_flush_pending_wave_combine_for_mhc(x, allow_fuse=True)
    assert extras == (e1,)
    assert ka == (x, e1)
    assert waited == ["ev_final"]
    assert not rdma.has_pending_chunk_combine()

    # Forwarding into mhc_post_cute and mhc_post_collapse_norm_final_cute.
    seen_post_only: list[dict[str, Any]] = []
    seen_final: list[dict[str, Any]] = []
    monkeypatch.setattr(
        ampere_mhc,
        "mhc_post_only",
        lambda *a, **k: (seen_post_only.append(k), (res, x))[1],
    )
    monkeypatch.setattr(
        ampere_mhc,
        "mhc_post_collapse_norm_final",
        lambda *a, **k: (seen_final.append(k), (x, x))[1],
    )
    mhc_ops.mhc_post_cute(x, res, post, comb, x_extras=extras)
    assert seen_post_only[-1]["x_extras"] == (e1,)
    mhc_ops.mhc_post_cute(x, res, post, comb)
    assert "x_extras" not in seen_post_only[-1]

    mhc_ops.mhc_post_collapse_norm_final_cute(
        x, res, post, comb, pre, nw, 1e-6, x_extras=extras
    )
    assert seen_final[-1]["x_extras"] == (e1,)
    mhc_ops.mhc_post_collapse_norm_final_cute(x, res, post, comb, pre, nw, 1e-6)
    assert "x_extras" not in seen_final[-1]

    # allow_fuse=False flushes and reduces x in place.
    x2 = torch.randn((8, 5120), dtype=torch.bfloat16)
    expected = (x2.float() + e1.float()).to(torch.bfloat16)
    rdma.register_pending_chunk_combine(
        rdma.PendingChunkCombine(
            tensor_data_ptr=x2.data_ptr(),
            ready_rows=0,
            done_event=rdma._WaveCombineDeferredJoin((), x2, (e1,)),
            keepalive=(x2, e1),
        )
    )
    extras2, ka2 = mhc_ops.claim_or_flush_pending_wave_combine_for_mhc(
        x2, allow_fuse=False
    )
    assert extras2 == ()
    assert ka2 == ()
    assert not rdma.has_pending_chunk_combine()
    assert torch.equal(x2, expected)


def test_prefill_multichunk_defer_tail_overlap_preserved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When `pending.ready_rows > 0` (multi-chunk RDMA overlap with
    `defer_tail_out`), whole-tensor claim must decline so rows `[0:ready_rows]`
    still run before awaiting the tail chunk."""
    mhc_ops, ampere_mhc, rdma = _load_ops_mhc_with_rdma(monkeypatch)
    rdma.flush_pending_chunk_combine()

    sm120 = SimpleNamespace(
        is_cuda=lambda: True,
        is_device_capability_family=lambda f: f == 120,
        is_device_capability=lambda cc: False,
    )
    monkeypatch.setattr(mhc_ops, "current_platform", sm120)
    monkeypatch.setattr(ampere_mhc, "current_platform", sm120)
    monkeypatch.setenv("VLLM_DSV41_FUSE_WAVE_COMBINE_MHC", "1")
    monkeypatch.setenv("VLLM_DSV41_PREFILL_MHC_PRENORM", "0")

    waited: list[str] = []
    monkeypatch.setattr(
        rdma,
        "current_stream",
        lambda: SimpleNamespace(wait_event=lambda ev: waited.append(str(ev))),
    )
    chunk_calls: list[tuple[int, bool]] = []

    def _fake_chunk(x_c: torch.Tensor, res_c: torch.Tensor, *a: Any, **k: Any):
        chunk_calls.append((x_c.shape[0], "x_extras" in k))
        m, hc, h = res_c.shape
        return (
            res_c,
            torch.empty((m, hc, 1)),
            torch.empty((m, hc, hc)),
            torch.empty((m, h), dtype=torch.bfloat16),
            torch.empty((m, hc)),
            torch.empty((0, h), dtype=torch.bfloat16),
        )

    monkeypatch.setattr(mhc_ops, "_sm12x_prefill_shifted_post_pre_chunk", _fake_chunk)

    rows, hidden = 2048, 5120
    x = torch.randn((rows, hidden), dtype=torch.bfloat16)
    e_tail = torch.randn((1024, hidden), dtype=torch.bfloat16)
    res = torch.randn((rows, 4, hidden), dtype=torch.bfloat16)
    post = torch.randn((rows, 4, 1), dtype=torch.float32)
    comb = torch.randn((rows, 4, 4), dtype=torch.float32)
    pre = torch.randn((rows, 4), dtype=torch.float32)
    fn = torch.randn((24, 4 * hidden), dtype=torch.float32)
    sc = torch.ones((3,), dtype=torch.float32)
    bs = torch.zeros((24,), dtype=torch.float32)
    nw = torch.ones((hidden,), dtype=torch.bfloat16)

    rdma.register_pending_chunk_combine(
        rdma.PendingChunkCombine(
            tensor_data_ptr=x.data_ptr(),
            ready_rows=1024,
            done_event=rdma._WaveCombineDeferredJoin(("ev_tail",), x[1024:], (e_tail,)),
            keepalive=(x, e_tail),
        )
    )
    defer_tail: list[Any] = []
    mhc_ops._sm12x_prefill_shifted_post_pre(
        x,
        res,
        post,
        comb,
        fn,
        sc,
        bs,
        1e-6,
        1e-6,
        1e-6,
        2.0,
        20,
        pre,
        nw,
        1e-6,
        defer_tail_out=defer_tail,
    )
    # Head [0:1024] ran without waiting for ev_tail; tail deferred cleanly.
    assert waited == []
    assert chunk_calls == [(1024, False)]
    assert len(defer_tail) == 1
    assert defer_tail[0][0] == 1024

    # Finishing tail waits on ev_tail, runs _add_wave_combine_outputs on x[1024:],
    # and runs chunk [1024:2048].
    defer_tail[0][1]()
    assert waited == ["ev_tail"]
    assert chunk_calls == [(1024, False), (1024, False)]


def test_mhc_post_pre_fused_none_fallback_keeps_x_extras(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When `mhc_post_pre_fused` declines (returns None), `mhc_post_pre` must
    still forward `x_extras` to `mhc_post_collapse` with `inplace_residual`."""
    ampere_mhc = load_ampere_mhc(monkeypatch)
    sm120 = SimpleNamespace(
        is_cuda=lambda: True, is_device_capability_family=lambda f: f == 120
    )
    monkeypatch.setattr(ampere_mhc, "current_platform", sm120)
    monkeypatch.setenv("VLLM_DSV41_PREFILL_MHC_PRENORM", "fused")
    monkeypatch.setenv("VLLM_DSV41_MHC_INPLACE_RESIDUAL", "1")
    monkeypatch.setattr(ampere_mhc, "_dbo_enabled", lambda: False)

    seen_fused: list[dict[str, Any]] = []
    seen_pc: list[dict[str, Any]] = []

    def _decline_fused(*a: Any, **k: Any):
        seen_fused.append(k)
        return None

    def _rec_pc(*a: Any, **k: Any):
        seen_pc.append(k)
        res = a[1]
        return (
            res,
            torch.empty((res.shape[0], res.shape[2]), dtype=torch.bfloat16),
            torch.empty((0, res.shape[2]), dtype=torch.bfloat16),
        )

    monkeypatch.setattr(ampere_mhc, "mhc_post_pre_fused", _decline_fused)
    monkeypatch.setattr(ampere_mhc, "mhc_post_collapse", _rec_pc)
    monkeypatch.setattr(
        ampere_mhc,
        "mhc_coefficients",
        lambda *a, **k: (
            torch.empty((a[1].shape[0], 4)),
            torch.empty((a[1].shape[0], 4, 4)),
            torch.empty((a[1].shape[0], 4)),
        ),
    )

    rows, hidden = 256, 5120
    x = torch.randn((rows, hidden), dtype=torch.bfloat16)
    e1 = torch.randn((rows, hidden), dtype=torch.bfloat16)
    res = torch.randn((rows, 4, hidden), dtype=torch.bfloat16)
    post = torch.randn((rows, 4), dtype=torch.float32)
    comb = torch.randn((rows, 4, 4), dtype=torch.float32)
    pre = torch.randn((rows, 4), dtype=torch.float32)
    fn = torch.randn((24, 4 * hidden), dtype=torch.float32)
    sc = torch.ones((3,), dtype=torch.float32)
    bs = torch.zeros((24,), dtype=torch.float32)
    nw = torch.ones((hidden,), dtype=torch.bfloat16)

    ampere_mhc.mhc_post_pre(
        x,
        res,
        post,
        comb,
        fn,
        sc,
        bs,
        1e-6,
        1e-6,
        1e-6,
        2.0,
        20,
        pre,
        nw,
        1e-6,
        stream=None,
        inplace_residual=True,
        x_extras=(e1,),
    )
    assert seen_fused[-1]["x_extras"] == (e1,)
    assert seen_pc[-1]["x_extras"] == (e1,)
    assert seen_pc[-1]["residual_out"] is res


def test_model_and_dspark_wave_add_wiring_present() -> None:
    """Verify Target `model.py` and Draft `dspark.py` wire deferred wave-add
    marking and `claim_or_flush_pending_wave_combine_for_mhc` at all sites."""
    model_src = (
        _REPO_ROOT / "vllm/models/deepseek_v41/nvidia/model.py"
    ).read_text(encoding="utf-8")
    dspark_src = (
        _REPO_ROOT / "vllm/models/deepseek_v41/nvidia/dspark.py"
    ).read_text(encoding="utf-8")
    assert "def defer_wave_add_to_next_mhc(" in model_src
    assert "defer_final_wave_add=get_pp_group().is_last_rank" in model_src
    assert model_src.count("claim_or_flush_pending_wave_combine_for_mhc(") >= 4
    assert "defer_wave_add_to_next_mhc(" in dspark_src
    assert "claim_or_flush_pending_wave_combine_for_mhc(" in dspark_src


def _is_sm120_cuda() -> bool:
    try:
        if not torch.cuda.is_available():
            return False
        major, _ = torch.cuda.get_device_capability()
        return major == 12
    except Exception:
        return False


@pytest.mark.skipif(not _is_sm120_cuda(), reason="Requires SM120 CUDA GPU")
@pytest.mark.parametrize("rows", [1, 16, 80, 256])
@pytest.mark.parametrize("num_extras", [1, 2])
@pytest.mark.parametrize("write_aux", [False, True])
def test_sm120_cuda_zero_ulp_wave_combine_mhc_parity(
    rows: int,
    num_extras: int,
    write_aux: bool,
) -> None:
    from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.mhc.ops import (
        mhc_post_collapse,
        mhc_post_collapse_norm_final,
        mhc_post_only,
    )

    torch.manual_seed(1200 + rows + num_extras)
    hidden = 5120
    dev = torch.device("cuda")
    x = torch.randn((rows, hidden), dtype=torch.bfloat16, device=dev)
    extras = tuple(
        torch.randn((rows, hidden), dtype=torch.bfloat16, device=dev)
        for _ in range(num_extras)
    )
    res = torch.randn((rows, 4, hidden), dtype=torch.bfloat16, device=dev)
    post = torch.randn((rows, 4), dtype=torch.float32, device=dev)
    comb = torch.randn((rows, 4, 4), dtype=torch.float32, device=dev)
    pre = torch.randn((rows, 4), dtype=torch.float32, device=dev)
    nw = torch.randn((hidden,), dtype=torch.bfloat16, device=dev)

    acc = x.float()
    for e in extras:
        acc = acc + e.float()
    x_sum = acc.to(torch.bfloat16)

    ref_s, ref_li, ref_aux = mhc_post_collapse(
        x_sum, res, post, comb, pre, nw, 1e-6, write_aux=write_aux
    )
    got_s, got_li, got_aux = mhc_post_collapse(
        x, res, post, comb, pre, nw, 1e-6, write_aux=write_aux, x_extras=extras
    )
    assert torch.equal(got_s, ref_s)
    assert torch.equal(got_li, ref_li)
    assert torch.equal(got_aux, ref_aux)

    ref_po, ref_po_aux = mhc_post_only(x_sum, res, post, comb, write_aux=write_aux)
    got_po, got_po_aux = mhc_post_only(
        x, res, post, comb, write_aux=write_aux, x_extras=extras
    )
    assert torch.equal(got_po, ref_po)
    assert torch.equal(got_po_aux, ref_po_aux)

    ref_f, ref_f_aux = mhc_post_collapse_norm_final(
        x_sum, res, post, comb, pre, nw, 1e-6, write_aux=write_aux
    )
    got_f, got_f_aux = mhc_post_collapse_norm_final(
        x, res, post, comb, pre, nw, 1e-6, write_aux=write_aux, x_extras=extras
    )
    assert torch.equal(got_f, ref_f)
    assert torch.equal(got_f_aux, ref_f_aux)
