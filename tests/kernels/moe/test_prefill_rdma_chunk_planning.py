# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for D26-C Prefill EP4 RDMA chunk pipeline optimizations (#18):
- Adaptive 128-aligned balanced chunk planning (VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_ADAPTIVE_CHUNKS)
- split_w2 chunk-size threshold gating (VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_SPLIT_W2_MIN_TOKENS)
- 3-way hardware disjoint GreenCtx for full-duplex chunk pipeline
  (VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_DISJOINT_GREEN_CTX)
- Env var & compile-factor registration completeness
"""

from __future__ import annotations

import ast
import math
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[3]

_CHUNK_PIPELINE_ENV_NAMES = (
    "VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_ADAPTIVE_CHUNKS",
    "VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_TARGET_CHUNKS",
    "VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_MIN_SPLIT_TOKENS",
    "VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_MIN_CHUNK_TOKENS",
    "VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_SPLIT_W2_MIN_TOKENS",
    "VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_DISJOINT_GREEN_CTX",
)


def _extract_plan_adaptive_rdma_chunks():
    """Load pure plan_adaptive_rdma_chunks even in torch-less CPU environments."""
    src_path = (
        _REPO_ROOT
        / "vllm/model_executor/layers/fused_moe/prepare_finalize/flashinfer_rdma.py"
    )
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    ns: dict = {"_ADAPTIVE_CHUNK_ALIGNMENT": 128}
    for node in tree.body:
        if (
            isinstance(node, ast.FunctionDef)
            and node.name == "plan_adaptive_rdma_chunks"
        ):
            mod = ast.Module(body=[node], type_ignores=[])
            exec(compile(mod, str(src_path), "exec"), ns)
            return ns["plan_adaptive_rdma_chunks"]
    raise AssertionError("plan_adaptive_rdma_chunks not found")


_PLAN_CHUNKS = _extract_plan_adaptive_rdma_chunks()


def test_env_vars_registered_in_envs_and_compile_factors():
    envs_src = (_REPO_ROOT / "vllm/envs.py").read_text(encoding="utf-8")
    factors_src = (_REPO_ROOT / "vllm/envs_compile_factors.py").read_text(
        encoding="utf-8"
    )
    for name in _CHUNK_PIPELINE_ENV_NAMES:
        assert f'"{name}"' in envs_src, f"{name} missing from vllm/envs.py"
        assert f'"{name}"' in factors_src, (
            f"{name} missing from vllm/envs_compile_factors.py"
        )


def test_plan_adaptive_rdma_chunks_legacy_off_is_exact():
    for cap in (512, 1024, 2048, 2816):
        for m in (0, 1, 128, 1536, 2048, 2049, 4096, 4608, 8192):
            chunks, eff_cap = _PLAN_CHUNKS(m, cap, adaptive=False)
            expected_chunks = 1 if m <= cap else math.ceil(m / cap)
            assert (chunks, eff_cap) == (expected_chunks, cap)


@pytest.mark.parametrize(
    "max_tokens,chunk_cap,target_chunks,expected",
    [
        # Below min_split_tokens (1536): untouched single chunk
        (512, 2048, 3, (1, 2048)),
        (1535, 2048, 3, (1, 2048)),
        # 1-chunk batches >= 1536 split into 3 balanced 128-aligned chunks
        (1536, 2048, 3, (3, 512)),
        (2048, 2048, 3, (3, 768)),
        # 2-chunk batches (Track C 4P e2d02d7f regime!) split into 3-4 balanced chunks
        (3072, 2048, 3, (3, 1024)),
        (4096, 2048, 3, (3, 1408)),
        (4096, 2048, 4, (4, 1024)),
        # Skewed multi-chunk tails rebalance cleanly
        (4608, 2048, 3, (3, 1536)),
        (6656, 2048, 3, (4, 1664)),
        (8192, 2048, 3, (4, 2048)),
        # Floor min_chunk_tokens=512 caps target=4 on M=1536 -> 3x512
        (1536, 2048, 4, (3, 512)),
    ],
)
def test_plan_adaptive_rdma_chunks_trackc_scenarios(
    max_tokens, chunk_cap, target_chunks, expected
):
    got = _PLAN_CHUNKS(
        max_tokens,
        chunk_cap,
        adaptive=True,
        target_chunks=target_chunks,
        min_split_tokens=1536,
        min_chunk_tokens=512,
    )
    assert got == expected
    eff_chunks, eff_cap = got
    assert 1 <= eff_cap <= chunk_cap
    assert eff_chunks * eff_cap >= max_tokens
    if eff_chunks > 1:
        ready_rows = (eff_chunks - 1) * eff_cap
        # mhc.py L624 requires rel_start % 128 == 0
        assert ready_rows % 128 == 0


def test_plan_adaptive_rdma_chunks_universal_invariants():
    for cap in (256, 512, 1500, 2048, 2816):
        for target in (2, 3, 4, 6):
            for m in (0, 1, 127, 128, 1024, 1536, 1600, 2048, 3333, 4096, 5000, 10000):
                eff_chunks, eff_cap = _PLAN_CHUNKS(
                    m,
                    cap,
                    adaptive=True,
                    target_chunks=target,
                    min_split_tokens=1536,
                    min_chunk_tokens=512,
                )
                assert 1 <= eff_cap <= cap
                assert eff_chunks >= 1
                if m > 0:
                    assert eff_chunks == math.ceil(m / eff_cap)
                    assert eff_chunks * eff_cap >= m
                    assert (eff_chunks - 1) * eff_cap < m
                if eff_cap < cap:
                    assert eff_cap % 128 == 0

    with pytest.raises(ValueError):
        _PLAN_CHUNKS(1024, 0, adaptive=True)


def _has_torch() -> bool:
    try:
        import torch  # noqa: F401

        return True
    except ImportError:
        return False


@pytest.mark.skipif(not _has_torch(), reason="Requires PyTorch runtime")
def test_envs_defaults_runtime():
    import vllm.envs as envs

    assert envs.VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_ADAPTIVE_CHUNKS is False
    assert envs.VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_TARGET_CHUNKS == 3
    assert envs.VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_MIN_SPLIT_TOKENS == 1536
    assert envs.VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_MIN_CHUNK_TOKENS == 512
    assert envs.VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_SPLIT_W2_MIN_TOKENS == -1
    assert envs.VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_DISJOINT_GREEN_CTX is False


@pytest.mark.skipif(not _has_torch(), reason="Requires PyTorch runtime")
def test_split_w2_threshold_and_disjoint_full_duplex_moe_stream(monkeypatch):
    import torch

    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import FUSED_MOE_UNQUANTIZED_CONFIG
    from vllm.model_executor.layers.fused_moe.prepare_finalize.flashinfer_rdma import (
        FlashInferRdmaPrepareAndFinalize,
    )
    from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
        TopKWeightAndReduceDelegate,
    )

    class _FakeStream:
        def __init__(self, name: str):
            self.name = name
            self.waits: list[Any] = []

        def wait_event(self, ev):
            self.waits.append(ev)

    class _FakeEvent:
        def __init__(self, enable_timing=False):
            self.records: list[str] = []

        def record(self, stream=None):
            self.records.append(getattr(stream, "name", "default"))

    class _FakeBuf:
        def __init__(self, cap: int, hidden: int, num_experts: int):
            self.num_max_dispatch_tokens_per_rank = cap
            self.hidden = hidden
            self.num_experts = num_experts
            self.num_ranks = 1
            self.dispatch_dtype = "bf16"
            self.communication_dtype = "bf16"
            self.combine_reduction = "fp32"
            self.dispatch_layout = None

        def dispatch(self, x, topk_idx, **kwargs):
            m = x.shape[0]
            data = torch.zeros(
                (self.num_experts, self.num_max_dispatch_tokens_per_rank, self.hidden),
                dtype=x.dtype,
            )
            if m > 0:
                data[0, :m] = x
            counts = torch.zeros((self.num_experts,), dtype=torch.int32)
            counts[0] = m
            return SimpleNamespace(
                data=data,
                scales=torch.empty(
                    (self.num_experts, self.num_max_dispatch_tokens_per_rank, 0),
                    dtype=torch.uint8,
                ),
                counts=counts,
                handle=("h", m),
                recv_hook=None,
            )

        def combine(self, x, handle, *, out=None, **kwargs):
            _, m = handle
            res = x[0, :m]
            if out is not None:
                out.copy_(res)
                return SimpleNamespace(data=out, recv_hook=None)
            return SimpleNamespace(data=res, recv_hook=None)

    class _TrackingExperts:
        quant_config = FUSED_MOE_UNQUANTIZED_CONFIG
        expects_unquantized_inputs = False
        a2_scale = None

        def __init__(self):
            self.split_calls = 0
            self.apply_calls = 0
            self.streams_seen: list[str] = []
            self.cur_stream = "compute"

        def moe_problem_size(self, a1, w1, w2, topk_ids):
            return (
                w1.shape[0],
                a1.shape[1],
                w1.shape[1],
                w1.shape[2],
                topk_ids.shape[1],
            )

        def workspace_shapes(
            self,
            M,
            N,
            K,
            topk,
            global_num_experts,
            local_num_experts,
            expert_tokens_meta,
            activation,
        ):
            return (
                (local_num_experts, M, N),
                (local_num_experts, M, N // 2),
                (local_num_experts, M, K),
            )

        def workspace_dtype(self, in_dtype):
            return in_dtype

        def finalize_weight_and_reduce_impl(self):
            return TopKWeightAndReduceDelegate()

        def apply_with_num_sms(self, *, output, hidden_states, **kwargs):
            self.apply_calls += 1
            self.streams_seen.append(self.cur_stream)
            output.copy_(hidden_states)
            return output

        def apply_w13_and_prepare_w2(self, *, hidden_states, **kwargs):
            self.split_calls += 1
            self.streams_seen.append(self.cur_stream)
            return (
                hidden_states,
                None,
                None,
                hidden_states.shape[0],
                hidden_states.shape[-1],
            )

        def apply_w2(self, *, output, w2_inputs, **kwargs):
            output.copy_(w2_inputs)
            return output

    from typing import Any
    import contextlib

    def _run_case(*, full_duplex: bool, disjoint: bool, split_min: int, chunk_cap: int):
        monkeypatch.setenv(
            "VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_SPLIT_W2_MIN_TOKENS", str(split_min)
        )
        monkeypatch.setenv("VLLM_FLASHINFER_RDMA_DEFER_LAST_COMBINE", "0")
        hidden = 4096
        bufs = tuple(_FakeBuf(2048, hidden, 4) for _ in range(3 if full_duplex else 2))
        s_compute = _FakeStream("compute")
        s_disp = _FakeStream("disp")
        s_comb = _FakeStream("comb") if full_duplex else None
        s_moe = _FakeStream("moe_green")
        experts = _TrackingExperts()

        @contextlib.contextmanager
        def _fake_stream_ctx(s):
            prev = experts.cur_stream
            experts.cur_stream = s.name
            try:
                yield
            finally:
                experts.cur_stream = prev

        pf = FlashInferRdmaPrepareAndFinalize(
            buffers=bufs,
            max_tokens_per_rank=2048,
            num_dispatchers=1,
            chunk_pipeline=True,
            pipeline_comm_stream=s_disp,
            pipeline_combine_stream=s_comb,
            pipeline_moe_stream=s_moe,
            pipeline_moe_green_sms=156,
            pipeline_comm_green_sms=32,
            pipeline_comm_disjoint=disjoint,
        )
        # Keep M small (chunk_cap=2048 still passed to run_chunk_pipeline as capacity/cap)
        # by testing with 3 small logical chunks inside the same chunk_cap parameter.
        m = chunk_cap * 3
        a1 = torch.zeros((m, hidden), dtype=torch.bfloat16)
        out = torch.empty_like(a1)
        topk_ids = torch.zeros((m, 2), dtype=torch.int32)
        topk_weights = torch.ones((m, 2), dtype=torch.float32) * 0.5
        w1 = torch.empty((4, 64, hidden), dtype=torch.bfloat16)
        w2 = torch.empty((4, hidden, 32), dtype=torch.bfloat16)

        with (
            mock.patch.object(pf, "_use_pipeline_cuda_streams", return_value=True),
            mock.patch.object(pf, "_record_stream"),
            mock.patch(
                "vllm.model_executor.layers.fused_moe.prepare_finalize.flashinfer_rdma.current_stream",
                return_value=s_compute,
            ),
            mock.patch("torch.cuda.stream", side_effect=_fake_stream_ctx),
            mock.patch("torch.cuda.Event", _FakeEvent),
        ):
            pf.run_chunk_pipeline(
                output=out,
                a1=a1,
                w1=w1,
                w2=w2,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                activation=MoEActivation.SILU,
                global_num_experts=4,
                local_num_experts=4,
                expert_map=None,
                fused_experts=experts,
                chunk_cap=chunk_cap,
                num_chunks=3,
                shared_experts=None,
                shared_experts_input=None,
                defer_last_combine=False,
            )
        return experts

    # 1. Legacy (-1): splits c=0 and c=2 on 2-slot GreenCtx
    ex_legacy = _run_case(
        full_duplex=False, disjoint=False, split_min=-1, chunk_cap=128
    )
    assert ex_legacy.split_calls == 2 and ex_legacy.apply_calls == 1
    assert all(s == "moe_green" for s in ex_legacy.streams_seen)

    # 2. split_min=0 disables split_w2 completely
    ex_off = _run_case(full_duplex=False, disjoint=False, split_min=0, chunk_cap=256)
    assert ex_off.split_calls == 0 and ex_off.apply_calls == 3

    # 3. split_min=256 gates by chunk_cap
    ex_small = _run_case(
        full_duplex=False, disjoint=False, split_min=256, chunk_cap=128
    )
    assert ex_small.split_calls == 0 and ex_small.apply_calls == 3
    ex_big = _run_case(full_duplex=False, disjoint=False, split_min=256, chunk_cap=256)
    assert ex_big.split_calls == 2 and ex_big.apply_calls == 1

    # 4. 3-way disjoint GreenCtx full_duplex runs MoE on moe_green with 0 split_w2!
    ex_disjoint = _run_case(
        full_duplex=True, disjoint=True, split_min=-1, chunk_cap=128
    )
    assert ex_disjoint.split_calls == 0 and ex_disjoint.apply_calls == 3
    assert ex_disjoint.streams_seen == ["moe_green", "moe_green", "moe_green"]


@pytest.mark.skipif(not _has_torch(), reason="Requires PyTorch runtime")
def test_disjoint_green_ctx_wiring_in_all2all_utils(monkeypatch):
    import torch

    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.all2all_utils import (
        maybe_make_prepare_finalize,
    )
    from vllm.model_executor.layers.fused_moe.config import (
        FUSED_MOE_UNQUANTIZED_CONFIG,
        FusedMoEConfig,
        FusedMoEParallelConfig,
        RoutingMethodType,
    )

    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE", "1")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_FULL_DUPLEX", "1")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_GREEN_CTX", "32")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_DISJOINT_GREEN_CTX", "1")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_COMM_SMS", "32")
    monkeypatch.delenv("VLLM_FLASHINFER_RDMA_DISPATCH_NUM_SMS", raising=False)
    monkeypatch.delenv("VLLM_FLASHINFER_RDMA_COMBINE_NUM_SMS", raising=False)

    disp_s = SimpleNamespace(name="disp_gctx")
    comb_s = SimpleNamespace(name="comb_gctx")
    moe_s = SimpleNamespace(name="moe_gctx")
    fake_gctx = SimpleNamespace(
        comm_stream=disp_s,
        compute_stream=moe_s,
        comm_sms=32,
        compute_sms=156,
        total_sms=188,
        lost_sms=0,
        backend="cuda_driver",
        disjoint_comm_streams=(disp_s, comb_s),
        disjoint_comm_sms=(16, 16),
        has_disjoint_comm_ctxs=True,
    )
    seen_handles: list[dict] = []

    class _FakeManager:
        world_size = 4
        rank = 0

        def get_handle(self, args):
            seen_handles.append(dict(args))
            return SimpleNamespace(
                config=SimpleNamespace(
                    dispatch_num_sms=args["dispatch_num_sms"],
                    combine_num_sms=args["combine_num_sms"],
                )
            )

        def get_pipeline_comm_stream(self, **kwargs):
            return SimpleNamespace(name=f"fallback_{kwargs}")

    fake_ep_group = SimpleNamespace(
        world_size=4,
        rank_in_group=0,
        device_communicator=SimpleNamespace(all2all_manager=_FakeManager()),
    )
    moe_cfg = FusedMoEConfig(
        num_experts=400,
        experts_per_token=6,
        hidden_dim=5120,
        intermediate_size_per_partition=2304,
        intermediate_size=2304,
        num_local_experts=100,
        num_logical_experts=400,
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
        max_num_tokens=2048,
    )

    with (
        mock.patch(
            "vllm.model_executor.layers.fused_moe.all2all_utils.get_current_vllm_config",
            return_value=SimpleNamespace(
                parallel_config=SimpleNamespace(use_ubatching=False)
            ),
        ),
        mock.patch(
            "vllm.model_executor.layers.fused_moe.all2all_utils.get_ep_group",
            return_value=fake_ep_group,
        ),
        mock.patch(
            "vllm.model_executor.layers.fused_moe.all2all_utils.cuda_green_ctx.resolve_disjoint_comm_group_sms",
            return_value=(16, 16),
        ),
        mock.patch(
            "vllm.model_executor.layers.fused_moe.all2all_utils.cuda_green_ctx.maybe_create_comm_compute_green_ctx",
            return_value=fake_gctx,
        ),
        mock.patch(
            "vllm.model_executor.layers.fused_moe.all2all_utils.get_or_create_comm_green_streams",
            return_value=(disp_s, comb_s),
        ),
    ):
        pf = maybe_make_prepare_finalize(
            moe=moe_cfg,
            quant_config=FUSED_MOE_UNQUANTIZED_CONFIG,
            allow_new_interface=True,
        )

    assert len(seen_handles) == 3
    assert all(
        h["dispatch_num_sms"] == 16 and h["combine_num_sms"] == 16 for h in seen_handles
    )
    assert pf._pipeline_comm_disjoint is True
    assert pf._pipeline_comm_stream is disp_s
    assert pf._pipeline_combine_stream is comb_s
    assert pf._pipeline_moe_stream is moe_s
    assert pf._pipeline_moe_green_sms == 156
    assert pf._pipeline_comm_green_sms == 32


@pytest.mark.skipif(not _has_torch(), reason="Requires PyTorch runtime")
def test_modular_kernel_adaptive_chunks_dp_lockstep(monkeypatch):
    import torch

    import vllm.model_executor.layers.fused_moe.modular_kernel as mk
    from vllm.forward_context import ForwardContext, override_forward_context
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import FUSED_MOE_UNQUANTIZED_CONFIG

    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_ADAPTIVE_CHUNKS", "1")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_TARGET_CHUNKS", "3")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_MIN_SPLIT_TOKENS", "1536")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_MIN_CHUNK_TOKENS", "512")

    calls: list[tuple[int, int, int]] = []

    class _StubPF(mk.FusedMoEPrepareAndFinalizeModular):
        def __init__(self):
            super().__init__()

        @property
        def activation_format(self):
            return mk.FusedMoEActivationFormat.Standard

        def max_num_tokens_per_rank(self):
            return 2048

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

        def run_chunk_pipeline(self, *, output, a1, chunk_cap, num_chunks, **kwargs):
            calls.append((a1.size(0), num_chunks, chunk_cap))
            output.copy_(a1)
            return output

    class _StubExperts(mk.FusedMoEExpertsModular):
        def __init__(self):
            from vllm.model_executor.layers.fused_moe.config import (
                FusedMoEConfig,
                FusedMoEParallelConfig,
                RoutingMethodType,
            )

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
                max_num_tokens=2048,
            )
            super().__init__(moe_cfg, FUSED_MOE_UNQUANTIZED_CONFIG)

        @property
        def activation_formats(self):
            return (mk.FusedMoEActivationFormat.Standard,)

        @staticmethod
        def activation_format():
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
            from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
                TopKWeightAndReduceNoOP,
            )

            return TopKWeightAndReduceNoOP()

        def workspace_shapes(self, *args, **kwargs):
            return ((1, 1), (1, 1), (1, 1))

        def apply(self, *args, **kwargs):
            raise AssertionError("Expected run_chunk_pipeline")

    kernel = mk.FusedMoEKernelModularImpl(_StubPF(), _StubExperts())
    dp_meta = SimpleNamespace(
        num_tokens_across_dp_cpu=torch.tensor(
            [4096, 1024, 2048, 512], dtype=torch.int32
        ),
    )
    fwd_ctx = ForwardContext(
        no_compile_layers={},
        attn_metadata=None,
        slot_mapping=None,
        dp_metadata=dp_meta,
    )
    w1 = torch.empty((4, 16, 16), dtype=torch.bfloat16)
    w2 = torch.empty((4, 16, 8), dtype=torch.bfloat16)

    # Both rank 0 (4096 tokens) and rank 1 (1024 tokens) MUST choose identical (3, 1408)!
    with override_forward_context(fwd_ctx):
        for local_m in (4096, 1024):
            a1 = torch.zeros((local_m, 16), dtype=torch.bfloat16)
            out = torch.empty_like(a1)
            kernel.apply(
                hidden_states=a1,
                w1=w1,
                w2=w2,
                topk_weights=torch.ones((local_m, 2), dtype=torch.float32),
                topk_ids=torch.zeros((local_m, 2), dtype=torch.int32),
                activation=MoEActivation.SILU,
                global_num_experts=16,
                expert_map=None,
                apply_router_weight_on_input=False,
                output=out,
            )
    assert calls == [(4096, 3, 1408), (1024, 3, 1408)]
