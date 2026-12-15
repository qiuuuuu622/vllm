# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for asymmetric chunk-0 RDMA prefill splitting (engine/vllm#30).

Covers:
- Env var & compile-factor registration (default OFF)
- Pure-Python planner `plan_rdma_chunk_sizes` and `_resolve_chunk_pipeline_ranges`
  (runs even in torch-less CPU environments)
- DP lockstep across skewed ranks, 128-row mHC `ready_rows` alignment,
  RDMA buffer capacity overflow guards, and compact-dispatch VRAM bounds
- End-to-end PyTorch CPU `run_chunk_pipeline` & `FusedMoEKernelModularImpl`
  wiring (when PyTorch is installed)
"""

from __future__ import annotations

import ast
import math
from pathlib import Path
from unittest import mock

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[3]
_RDMA_SRC = (
    _REPO_ROOT
    / "vllm/model_executor/layers/fused_moe/prepare_finalize/flashinfer_rdma.py"
)

_NEW_ENV_NAMES = (
    "VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_FIRST_CHUNK_RATIO",
    "VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_FIRST_CHUNK_MAX_TOKENS",
)


def _extract_pure_helpers():
    """Load pure chunk-planning helpers even in torch-less CPU environments."""
    tree = ast.parse(_RDMA_SRC.read_text(encoding="utf-8"))
    ns: dict = {"math": math, "_ADAPTIVE_CHUNK_ALIGNMENT": 128}
    wanted = {
        "plan_adaptive_rdma_chunks",
        "plan_rdma_chunk_sizes",
        "_resolve_chunk_pipeline_ranges",
    }
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in wanted:
            mod = ast.Module(body=[node], type_ignores=[])
            exec(compile(mod, str(_RDMA_SRC), "exec"), ns)
    missing = wanted - ns.keys()
    assert not missing, f"Missing helpers in flashinfer_rdma.py: {missing}"
    return (
        ns["plan_adaptive_rdma_chunks"],
        ns["plan_rdma_chunk_sizes"],
        ns["_resolve_chunk_pipeline_ranges"],
    )


_PLAN_ADAPTIVE, _PLAN_SIZES, _RESOLVE_RANGES = _extract_pure_helpers()


def _has_torch() -> bool:
    try:
        import torch  # noqa: F401

        return True
    except ImportError:
        return False


def test_asymmetric_chunk0_envs_registered_and_default_off():
    envs_src = (_REPO_ROOT / "vllm/envs.py").read_text(encoding="utf-8")
    factors_src = (_REPO_ROOT / "vllm/envs_compile_factors.py").read_text(
        encoding="utf-8"
    )
    for name in _NEW_ENV_NAMES:
        assert f'"{name}"' in envs_src, f"{name} missing from vllm/envs.py"
        assert f'"{name}"' in factors_src, (
            f"{name} missing from vllm/envs_compile_factors.py"
        )
    assert (
        "VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_FIRST_CHUNK_RATIO: float = 0.0" in envs_src
    )
    assert (
        "VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_FIRST_CHUNK_MAX_TOKENS: int = 0"
        in envs_src
    )


def test_plan_rdma_chunk_sizes_default_off_matches_adaptive_exact():
    for adaptive in (False, True):
        for cap in (512, 1500, 2048, 2816, 3840, 4608):
            for m in (0, 1, 128, 1535, 1536, 2048, 4096, 8192, 11151):
                num_chunks, eff_cap = _PLAN_ADAPTIVE(m, cap, adaptive=adaptive)
                sizes = _PLAN_SIZES(m, cap, adaptive=adaptive)
                if m == 0:
                    assert sizes == (cap,)
                    continue
                expected = tuple(
                    min((c + 1) * eff_cap, m) - min(c * eff_cap, m)
                    for c in range(num_chunks)
                )
                assert sizes == expected


@pytest.mark.parametrize(
    "max_tokens,chunk_cap,adaptive,ratio,max_c0,expected",
    [
        # Track 1A / 1M (b=11151) with raised RDMA capacity=4608:
        (11151, 4608, True, 0.0, 2048, (2048, 4608, 4495)),
        (11151, 4608, True, 0.55, 0, (2048, 4608, 4495)),
        (11151, 4608, True, 0.0, 2304, (2304, 4480, 4367)),
        (11151, 4608, True, 0.60, 0, (2304, 4480, 4367)),
        # Non-128 max_c0 floors to 128-row boundary:
        (11151, 4608, True, 0.0, 2100, (2048, 4608, 4495)),
        # Both ratio and max_c0 set: takes the stricter bound:
        (11151, 4608, True, 0.70, 2048, (2048, 4608, 4495)),
        (11151, 4608, True, 0.55, 2560, (2048, 4608, 4495)),
        # Larger capacity=4864 allows shrinking chunk 0 down to 1536:
        (11151, 4864, True, 0.0, 1536, (1536, 4864, 4751)),
        # Safety guard: if capacity stays 3840 on b=11151, chunk 0 auto-clamps
        # to ceil128(11151 - 2*3840) = 3584 so chunk 1/2 NEVER overflow 3840!
        (11151, 3840, True, 0.0, 2048, (3584, 3840, 3727)),
        (11151, 3840, True, 0.50, 0, (3584, 3840, 3727)),
        # c33 trace regime (b=8192) with existing capacity=3840 (no VRAM increase):
        (8192, 3840, True, 0.0, 2048, (2048, 3072, 3072)),
        (8192, 3840, True, 0.65, 0, (1792, 3200, 3200)),
        (8192, 3840, True, 0.0, 1536, (1536, 3328, 3328)),
        # Legacy adaptive=False still supports asymmetric chunk-0 when multi-chunk:
        (11151, 4608, False, 0.0, 2048, (2048, 4608, 4495)),
        # Single-chunk batches remain untouched:
        (1024, 3840, True, 0.55, 2048, (1024,)),
        (3840, 3840, False, 0.55, 2048, (3840,)),
        # Tiny split respects min_chunk_tokens=512 floor:
        (2048, 3840, True, 0.30, 0, (512, 768, 768)),
        (1536, 3840, True, 0.50, 0, (512, 512, 512)),
    ],
)
def test_plan_rdma_chunk_sizes_prefill_scenarios(
    max_tokens, chunk_cap, adaptive, ratio, max_c0, expected
):
    got = _PLAN_SIZES(
        max_tokens,
        chunk_cap,
        adaptive=adaptive,
        target_chunks=3,
        min_split_tokens=1536,
        min_chunk_tokens=512,
        first_chunk_ratio=ratio,
        first_chunk_max_tokens=max_c0,
    )
    assert got == expected
    assert sum(got) == max_tokens
    assert all(1 <= s <= chunk_cap for s in got)
    if len(got) > 1:
        ready_rows = sum(got[:-1])
        assert ready_rows % 128 == 0


def test_plan_rdma_chunk_sizes_universal_invariants():
    for adaptive in (False, True):
        for cap in (256, 512, 1500, 2048, 2816, 3840, 4608):
            for target in (2, 3, 4):
                for ratio in (0.0, 0.25, 0.5, 0.55, 0.75, 0.99):
                    for max_c0 in (0, 512, 1536, 2048, 2304):
                        for m in (
                            0,
                            1,
                            127,
                            128,
                            1024,
                            1536,
                            1769,
                            2048,
                            3840,
                            4096,
                            5364,
                            8192,
                            11151,
                            16384,
                        ):
                            base_chunks, base_cap = _PLAN_ADAPTIVE(
                                m,
                                cap,
                                adaptive=adaptive,
                                target_chunks=target,
                                min_split_tokens=1536,
                                min_chunk_tokens=512,
                            )
                            sizes = _PLAN_SIZES(
                                m,
                                cap,
                                adaptive=adaptive,
                                target_chunks=target,
                                min_split_tokens=1536,
                                min_chunk_tokens=512,
                                first_chunk_ratio=ratio,
                                first_chunk_max_tokens=max_c0,
                            )
                            assert len(sizes) >= 1
                            assert all(1 <= s <= cap for s in sizes)
                            if m == 0:
                                assert sizes == (cap,)
                                continue
                            assert sum(sizes) == m
                            assert len(sizes) <= base_chunks
                            if len(sizes) > 1:
                                assert sizes[0] <= base_cap
                                if cap % 128 == 0:
                                    prefix = 0
                                    for s in sizes[:-1]:
                                        prefix += s
                                        assert s % 128 == 0
                                        assert prefix % 128 == 0


def test_plan_rdma_chunk_sizes_invalid_inputs():
    with pytest.raises(ValueError, match="chunk_cap"):
        _PLAN_SIZES(1024, 0, adaptive=True, first_chunk_ratio=0.5)
    for bad_ratio in (-0.1, 1.0, 1.5, float("nan")):
        with pytest.raises(ValueError, match="first_chunk_ratio"):
            _PLAN_SIZES(8192, 3840, adaptive=True, first_chunk_ratio=bad_ratio)
    with pytest.raises(ValueError, match="first_chunk_max_tokens"):
        _PLAN_SIZES(8192, 3840, adaptive=True, first_chunk_max_tokens=-128)


def test_resolve_chunk_pipeline_ranges_dp_lockstep_and_overflow_guards():
    # DP4 skewed ranks sharing identical dp_max=11151 plan (2048, 4608, 4495)
    plan = _PLAN_SIZES(
        11151, 4608, adaptive=True, target_chunks=3, first_chunk_max_tokens=2048
    )
    assert plan == (2048, 4608, 4495)
    rank_tokens = (11151, 5000, 1769, 1)
    expected_slices = (
        [(0, 2048), (2048, 6656), (6656, 11151)],
        [(0, 2048), (2048, 5000), (5000, 5000)],
        [(0, 1769), (1769, 1769), (1769, 1769)],
        [(0, 1), (1, 1), (1, 1)],
    )
    for local_m, exp in zip(rank_tokens, expected_slices, strict=True):
        got = _RESOLVE_RANGES(
            local_m,
            len(plan),
            max(plan),
            max_tokens_per_rank=4608,
            chunk_sizes=plan,
        )
        assert got == exp
        assert len(got) == 3  # strict DP lockstep
        assert sum(e - s for s, e in got) == local_m
        assert all(0 <= e - s <= 4608 for s, e in got)

    # Hard RDMA capacity overflow guard: chunk_sizes exceeding allocated buffer
    with pytest.raises(ValueError, match="RDMA capacity"):
        _RESOLVE_RANGES(
            11151, 3, 4608, max_tokens_per_rank=3840, chunk_sizes=(2048, 4608, 4495)
        )
    # Per-entry overflow even when chunk_cap arg is smaller
    with pytest.raises(ValueError, match="chunk_sizes\\[1\\]"):
        _RESOLVE_RANGES(
            6000, 3, 3840, max_tokens_per_rank=3840, chunk_sizes=(1536, 4096, 1536)
        )
    # Length mismatch
    with pytest.raises(ValueError, match="chunk_sizes length"):
        _RESOLVE_RANGES(
            8192, 3, 3840, max_tokens_per_rank=3840, chunk_sizes=(2048, 3072)
        )
    # Local tokens > sum(chunk_sizes)
    with pytest.raises(ValueError, match="sum\\(chunk_sizes\\)"):
        _RESOLVE_RANGES(
            9000, 3, 3840, max_tokens_per_rank=3840, chunk_sizes=(2048, 3072, 3072)
        )


def test_compact_vram_delta_for_4608_asymmetric_chunk0():
    # DSv4.1-Flash EP4: E=400, W=4, H=5120, I=2304, top_k=6, 2-slot FD=0
    world_size, hidden, inter, top_k = 4, 5120, 2304, 6
    disp_row_bytes = hidden + (hidden // 32) + 4
    humming_eo_row_bytes = hidden * 2
    humming_ws2_row_bytes = inter + (inter // 32)

    def _total_gib(cap: int) -> float:
        compact_rows = world_size * cap * top_k
        disp_2slot = 2 * compact_rows * disp_row_bytes
        ws = compact_rows * (2 * humming_eo_row_bytes + humming_ws2_row_bytes)
        return (disp_2slot + ws) / (1024**3)

    gib_3840 = _total_gib(3840)
    gib_4608 = _total_gib(4608)
    assert gib_3840 == pytest.approx(2.870, abs=0.01)
    assert gib_4608 == pytest.approx(3.443, abs=0.01)
    assert gib_4608 - gib_3840 < 0.60


@pytest.mark.skipif(not _has_torch(), reason="Requires PyTorch runtime")
def test_envs_runtime_defaults():
    import vllm.envs as envs

    assert envs.VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_FIRST_CHUNK_RATIO == 0.0
    assert envs.VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_FIRST_CHUNK_MAX_TOKENS == 0


@pytest.mark.skipif(not _has_torch(), reason="Requires PyTorch runtime")
def test_run_chunk_pipeline_asymmetric_chunk0_cpu_parity_and_dp_skew():
    import torch

    from tests.kernels.moe.test_flashinfer_rdma_chunk_pipeline import (
        _SimRdmaMoeAlltoAll,
        _TrackingBatchedExperts,
    )
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FUSED_MOE_UNQUANTIZED_CONFIG,
        FusedMoEConfig,
        FusedMoEParallelConfig,
        RoutingMethodType,
    )
    from vllm.model_executor.layers.fused_moe.prepare_finalize.flashinfer_rdma import (
        FlashInferRdmaPrepareAndFinalize,
        plan_rdma_chunk_sizes,
    )

    torch.manual_seed(30)
    hidden, inter, num_experts, top_k = 4096, 16, 4, 2
    capacity = 256
    chunk_sizes = plan_rdma_chunk_sizes(
        608,
        capacity,
        adaptive=True,
        target_chunks=3,
        min_split_tokens=256,
        min_chunk_tokens=128,
        first_chunk_max_tokens=128,
        alignment=128,
    )
    assert chunk_sizes == (128, 256, 224)

    moe_cfg = FusedMoEConfig(
        num_experts=num_experts,
        experts_per_token=top_k,
        hidden_dim=hidden,
        intermediate_size_per_partition=inter,
        intermediate_size=inter,
        num_local_experts=num_experts,
        num_logical_experts=num_experts,
        activation=MoEActivation.SILU,
        device="cpu",
        routing_method=RoutingMethodType.DeepSeekV3,
        moe_parallel_config=FusedMoEParallelConfig(
            tp_size=1,
            tp_rank=0,
            pcp_size=1,
            pcp_rank=0,
            dp_size=1,
            dp_rank=0,
            ep_size=1,
            ep_rank=0,
            sp_size=1,
            use_ep=True,
            all2all_backend="flashinfer_rdma",
            enable_eplb=False,
        ),
        in_dtype=torch.bfloat16,
        max_num_tokens=capacity,
    )

    w1 = torch.randn(num_experts, inter, hidden, dtype=torch.bfloat16) * 0.1
    w2 = torch.randn(num_experts, hidden, inter, dtype=torch.bfloat16) * 0.1

    class _PhaseCorrectBatchedExperts(_TrackingBatchedExperts):
        """Run GEMM1+ACT across all experts into ws13/ws2 before GEMM2 writes
        expert_out, honoring the real intra-chunk ws13/expert_out aliasing
        contract."""

        def apply(
            self,
            output,
            hidden_states,
            w1,
            w2,
            topk_weights,
            topk_ids,
            activation,
            global_num_experts,
            expert_map,
            a1q_scale,
            a2_scale,
            workspace13,
            workspace2,
            expert_tokens_meta,
            apply_router_weight_on_input,
        ) -> None:
            assert expert_tokens_meta is not None
            assert expert_tokens_meta.expert_num_tokens is not None
            if self.poison_workspaces:
                workspace13.fill_(999.0)
                workspace2.fill_(-777.0)
            counts = expert_tokens_meta.expert_num_tokens
            num_e = w1.shape[0]
            # Phase 1: GEMM1 -> ws13 -> ACT -> ws2 for all experts.
            for e in range(num_e):
                n = int(counts[e].item())
                if n == 0:
                    continue
                x_e = hidden_states[e, :n].to(torch.float32)
                gemm1 = x_e @ w1[e].to(torch.float32).T
                workspace13[e, :n] = gemm1.to(torch.bfloat16)
                act = torch.nn.functional.silu(workspace13[e, :n].to(torch.float32))
                workspace2[e, :n] = act.to(torch.bfloat16)
            # Phase 2: ws13 is now dead; GEMM2 reads ws2 and writes output.
            for e in range(num_e):
                n = int(counts[e].item())
                if n == 0:
                    continue
                mid = workspace2[e, :n].to(torch.float32)
                output[e, :n] = (mid @ w2[e].to(torch.float32).T).to(torch.bfloat16)

    for local_tokens, expected_dispatches in (
        (608, [128, 256, 224]),
        (180, [128, 52, 0]),
    ):
        bufs = tuple(
            _SimRdmaMoeAlltoAll(
                capacity=capacity,
                hidden=hidden,
                num_experts=num_experts,
                num_ranks=1,
                dispatch_dtype="bf16",
                defer_combine=True,
                slot_name=f"buf{s}",
            )
            for s in range(2)
        )
        pf = FlashInferRdmaPrepareAndFinalize(
            buffers=bufs,
            max_tokens_per_rank=capacity,
            num_dispatchers=1,
            chunk_pipeline=True,
        )
        experts = _PhaseCorrectBatchedExperts(
            moe_cfg,
            FUSED_MOE_UNQUANTIZED_CONFIG,
            max_num_tokens=capacity,
            num_dispatchers=1,
            poison_workspaces=True,
        )
        a1 = torch.randn(local_tokens, hidden, dtype=torch.bfloat16)
        topk_ids = torch.stack(
            [
                torch.arange(local_tokens, dtype=torch.int32) % num_experts,
                (torch.arange(local_tokens, dtype=torch.int32) + 1) % num_experts,
            ],
            dim=1,
        )
        topk_weights = torch.full((local_tokens, top_k), 0.5, dtype=torch.float32)

        out_asym = torch.empty_like(a1)
        pf.run_chunk_pipeline(
            output=out_asym,
            a1=a1,
            w1=w1,
            w2=w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=MoEActivation.SILU,
            global_num_experts=num_experts,
            local_num_experts=num_experts,
            expert_map=None,
            fused_experts=experts,
            chunk_cap=max(chunk_sizes),
            num_chunks=len(chunk_sizes),
            chunk_sizes=chunk_sizes,
        )
        for b in bufs:
            b.flush_pending_combine()

        # Verify exact asymmetric chunk dispatch sizes across slot 0 and slot 1
        dispatched_by_step = [
            bufs[c % 2].dispatch_calls[c // 2]["num_tokens"] for c in range(3)
        ]
        assert dispatched_by_step == expected_dispatches

        # Exact parity against uniform chunking
        ref_bufs = tuple(
            _SimRdmaMoeAlltoAll(
                capacity=capacity,
                hidden=hidden,
                num_experts=num_experts,
                num_ranks=1,
                dispatch_dtype="bf16",
                defer_combine=False,
            )
            for _ in range(2)
        )
        ref_pf = FlashInferRdmaPrepareAndFinalize(
            buffers=ref_bufs,
            max_tokens_per_rank=capacity,
            num_dispatchers=1,
            chunk_pipeline=True,
        )
        out_ref = torch.empty_like(a1)
        ref_pf.run_chunk_pipeline(
            output=out_ref,
            a1=a1,
            w1=w1,
            w2=w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=MoEActivation.SILU,
            global_num_experts=num_experts,
            local_num_experts=num_experts,
            expert_map=None,
            fused_experts=experts,
            chunk_cap=capacity,
            num_chunks=max(2, math.ceil(max(1, local_tokens) / capacity)),
        )
        torch.testing.assert_close(out_asym, out_ref, atol=0.0, rtol=0.0)


@pytest.mark.skipif(not _has_torch(), reason="Requires PyTorch runtime")
def test_modular_kernel_wires_asymmetric_chunk0_env_dp_lockstep(monkeypatch):
    import torch

    import vllm.model_executor.layers.fused_moe.modular_kernel as mk
    from vllm.forward_context import (
        DPMetadata,
        ForwardContext,
        override_forward_context,
    )
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FUSED_MOE_UNQUANTIZED_CONFIG,
        FusedMoEConfig,
        FusedMoEParallelConfig,
        RoutingMethodType,
    )
    from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
        TopKWeightAndReduceNoOP,
    )

    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_ADAPTIVE_CHUNKS", "1")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_TARGET_CHUNKS", "3")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_MIN_SPLIT_TOKENS", "1536")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_MIN_CHUNK_TOKENS", "512")
    monkeypatch.setenv(
        "VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_FIRST_CHUNK_MAX_TOKENS", "2048"
    )

    recorded: list[tuple[int, int, int, tuple[int, ...] | None]] = []

    class _StubPF(mk.FusedMoEPrepareAndFinalizeModular):
        def activation_format(self):
            return mk.FusedMoEActivationFormat.Standard

        def max_num_tokens_per_rank(self):
            return 4608

        def topk_indices_dtype(self):
            return torch.int32

        def num_dispatchers(self):
            return 4

        def output_is_reduced(self):
            return True

        def supports_chunk_pipeline(self):
            return True

        def supports_token_chunking(self):
            return True

        def prepare(self, *args, **kwargs):
            raise AssertionError("Expected run_chunk_pipeline")

        def finalize(self, *args, **kwargs):
            raise AssertionError("Expected run_chunk_pipeline")

        def run_chunk_pipeline(
            self, *, output, a1, chunk_cap, num_chunks, chunk_sizes=None, **kwargs
        ):
            recorded.append((a1.size(0), num_chunks, chunk_cap, chunk_sizes))
            output.copy_(a1)
            return output

    class _StubExperts(mk.FusedMoEExpertsModular):
        def __init__(self):
            moe_cfg = FusedMoEConfig(
                num_experts=16,
                experts_per_token=2,
                hidden_dim=16,
                intermediate_size_per_partition=8,
                intermediate_size=8,
                num_local_experts=4,
                num_logical_experts=16,
                activation=MoEActivation.SILU,
                device="cpu",
                routing_method=RoutingMethodType.DeepSeekV3,
                moe_parallel_config=FusedMoEParallelConfig(
                    tp_size=1,
                    tp_rank=0,
                    pcp_size=1,
                    pcp_rank=0,
                    dp_size=4,
                    dp_rank=0,
                    ep_size=4,
                    ep_rank=0,
                    sp_size=1,
                    use_ep=True,
                    all2all_backend="flashinfer_rdma",
                    enable_eplb=False,
                ),
                in_dtype=torch.bfloat16,
                max_num_tokens=4608,
            )
            super().__init__(moe_cfg, FUSED_MOE_UNQUANTIZED_CONFIG)

        @property
        def activation_formats(self):
            return (mk.FusedMoEActivationFormat.Standard,)

        def activation_format(self):
            return mk.FusedMoEActivationFormat.Standard

        @staticmethod
        def _supports_current_device() -> bool:
            return True

        @staticmethod
        def _supports_no_act_and_mul() -> bool:
            return True

        @staticmethod
        def _supports_quant_scheme(*args, **kwargs) -> bool:
            return True

        @staticmethod
        def _supports_activation(*args, **kwargs) -> bool:
            return True

        @staticmethod
        def _supports_parallel_config(*args, **kwargs) -> bool:
            return True

        def supports_chunking(self):
            return True

        def supports_expert_map(self):
            return False

        def finalize_weight_and_reduce_impl(self):
            return TopKWeightAndReduceNoOP()

        def workspace_shapes(self, *args, **kwargs):
            return ((1, 1), (1, 1), (1, 1))

        def apply(self, *args, **kwargs):
            raise AssertionError("Expected run_chunk_pipeline")

    kernel = mk.FusedMoEKernelModularImpl(_StubPF(), _StubExperts())
    dp_meta = mock.MagicMock(spec=DPMetadata)
    dp_meta.num_tokens_across_dp_cpu = torch.tensor(
        [11151, 5000, 1769, 1], dtype=torch.int32
    )
    fc = ForwardContext(
        no_compile_layers={},
        attn_metadata=None,
        slot_mapping=None,
        dp_metadata=dp_meta,
    )
    a1 = torch.randn(1769, 16, dtype=torch.bfloat16)
    w1 = torch.empty(4, 16, 16, dtype=torch.bfloat16)
    w2 = torch.empty(4, 16, 8, dtype=torch.bfloat16)
    topk_w = torch.full((1769, 2), 0.5, dtype=torch.float32)
    topk_i = torch.zeros((1769, 2), dtype=torch.int32)
    out = torch.empty_like(a1)
    with override_forward_context(fc):
        kernel.apply(
            hidden_states=a1,
            w1=w1,
            w2=w2,
            topk_weights=topk_w,
            topk_ids=topk_i,
            activation=MoEActivation.SILU,
            global_num_experts=16,
            expert_map=None,
            apply_router_weight_on_input=False,
            output=out,
        )

    assert recorded == [(1769, 3, 4608, (2048, 4608, 4495))]
