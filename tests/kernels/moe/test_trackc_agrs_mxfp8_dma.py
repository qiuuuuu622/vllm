# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for Track C 0-RoCE allgather_reducescatter optimizations:
1. Lossless MXFP8 pre-AllGather in MoEPrepareAndFinalizeNaiveDPEPModular
   (Path A prequantized passthrough, Path B deferred Humming MXFP8 prequant,
   modular_kernel a1_scale forwarding & a1_scale2 guard).
2. Single-node TP=1 dp_group PcieDmaRing opt-in sizing (including
   token_multiplier=world_size -> 256 MiB for b2048/b3072 at H=5120) and
   warmup calibration.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

import vllm.distributed.parallel_state as parallel_state
import vllm.envs as envs
from vllm.distributed.device_communicators import cuda_communicator, pcie_dma_ring
from vllm.distributed.device_communicators.pcie_transport import dma_shard_capacities
from vllm.model_executor.layers.fused_moe import modular_kernel as mk
from vllm.model_executor.layers.fused_moe.config import FUSED_MOE_UNQUANTIZED_CONFIG
from vllm.model_executor.layers.fused_moe.prepare_finalize import naive_dp_ep
from vllm.model_executor.layers.fused_moe.prepare_finalize.naive_dp_ep import (
    MoEPrepareAndFinalizeNaiveDPEPModular,
    _takes_humming_mxfp8_input,
)
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.quantization.utils.mxfp8_activation import (
    quantize_mxfp8_rows,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic


def _make_humming_mxfp8_quant_config(
    *,
    hadamard: int = 1,
    input_scale: torch.Tensor | None = None,
    input_scale_2: torch.Tensor | None = None,
    a_dtype: str = "float8e4m3",
    as_dtype: str = "float8e8m0",
    group_size: int = 32,
    should_quantize: bool = True,
    has_group_scale: bool = True,
    has_secondary_scale: bool = False,
) -> SimpleNamespace:
    mode = SimpleNamespace(
        should_quantize=should_quantize,
        has_group_scale=has_group_scale,
        has_secondary_scale=has_secondary_scale,
    )
    w1_cfg = SimpleNamespace(
        input_quant_mode=mode,
        a_dtype=a_dtype,
        as_dtype=as_dtype,
        input_scale_group_size=group_size,
    )
    return SimpleNamespace(
        w1_humming_config=w1_cfg,
        w1_hadamard_block_size=hadamard,
        w1_input_scale=input_scale,
        w1_input_scale_2=input_scale_2,
        is_scale_swizzled=True,
        quant_dtype=torch.float8_e4m3fn,
        per_act_token_quant=False,
        block_shape=None,
        a1_scale=None,
        a1_gscale=None,
        w1_scale=None,
        use_nvfp4_w4a4=False,
        mx_alignment=None,
    )


def _fake_two_rank_ep_group():
    dispatched: list[dict] = []

    def _dispatch(
        hidden,
        weights,
        ids,
        *,
        is_sequence_parallel=False,
        extra_tensors=None,
    ):
        dispatched.append(
            {
                "hidden": hidden,
                "weights": weights,
                "ids": ids,
                "extra_tensors": (
                    list(extra_tensors) if extra_tensors is not None else None
                ),
            }
        )
        g_h = torch.cat([hidden, hidden], dim=0)
        g_w = torch.cat([weights, weights], dim=0)
        g_i = torch.cat([ids, ids], dim=0)
        if extra_tensors is None:
            return g_h, g_w, g_i
        return g_h, g_w, g_i, [torch.cat([t, t], dim=0) for t in extra_tensors]

    ep_group = MagicMock()
    ep_group.dispatch.side_effect = _dispatch
    return ep_group, dispatched


# ---------------------------------------------------------------------------
# Part 1: Lossless MXFP8 pre-AllGather in NaiveDPEP + modular_kernel checks
# ---------------------------------------------------------------------------


def test_takes_humming_mxfp8_input_guards():
    assert _takes_humming_mxfp8_input(_make_humming_mxfp8_quant_config())
    assert not _takes_humming_mxfp8_input(None)
    assert not _takes_humming_mxfp8_input(FUSED_MOE_UNQUANTIZED_CONFIG)
    assert not _takes_humming_mxfp8_input(_make_humming_mxfp8_quant_config(hadamard=32))
    assert not _takes_humming_mxfp8_input(
        _make_humming_mxfp8_quant_config(input_scale=torch.ones(1))
    )
    assert not _takes_humming_mxfp8_input(
        _make_humming_mxfp8_quant_config(input_scale_2=torch.ones(1))
    )
    assert not _takes_humming_mxfp8_input(
        _make_humming_mxfp8_quant_config(group_size=16)
    )
    assert not _takes_humming_mxfp8_input(
        _make_humming_mxfp8_quant_config(has_secondary_scale=True)
    )
    assert not _takes_humming_mxfp8_input(
        _make_humming_mxfp8_quant_config(a_dtype="float4e2m1")
    )


def test_naive_dp_ep_supports_dbo_stays_rocm_only(
    monkeypatch: pytest.MonkeyPatch,
):
    pf = MoEPrepareAndFinalizeNaiveDPEPModular(num_dispatchers=8)
    monkeypatch.setattr(naive_dp_ep.current_platform, "is_rocm", lambda: False)
    assert pf.supports_dbo() is False
    monkeypatch.setattr(naive_dp_ep.current_platform, "is_rocm", lambda: True)
    assert pf.supports_dbo() is True


def test_naive_dp_ep_path_a_prequantized_mxfp8_skips_unwrap():
    pf = MoEPrepareAndFinalizeNaiveDPEPModular(num_dispatchers=2)
    assert pf.supports_prequantized_input() is True

    ep_group, dispatched = _fake_two_rank_ep_group()
    qcfg = _make_humming_mxfp8_quant_config()

    x_bf16 = torch.randn(4, 256, dtype=torch.bfloat16)
    codes, scales_u8 = quantize_mxfp8_rows(x_bf16)
    weights = torch.rand(4, 2, dtype=torch.float32)
    ids = torch.randint(0, 8, (4, 2), dtype=torch.int32)

    with (
        patch.object(naive_dp_ep, "get_ep_group", return_value=ep_group),
        patch.object(
            naive_dp_ep,
            "_quantize_and_setup_dispatch",
            side_effect=AssertionError(
                "Path A must bypass _quantize_and_setup_dispatch"
            ),
        ),
        patch.object(
            naive_dp_ep,
            "_unwrap_scale_and_prepare_for_moe",
            side_effect=AssertionError(
                "Path A must skip _unwrap_scale_and_prepare_for_moe"
            ),
        ),
    ):
        a1q, a1q_scale, meta, out_ids, out_weights = pf.prepare(
            codes,
            weights,
            ids,
            num_experts=8,
            expert_map=None,
            apply_router_weight_on_input=False,
            quant_config=qcfg,  # type: ignore[arg-type]
            defer_input_quant=True,
            a1_scale=scales_u8,
        )

    assert meta is None
    assert a1q.dtype == torch.float8_e4m3fn
    assert a1q.shape == (8, 256)
    # Compact UE8M0 uint8 [4, 8] packed zero-copy to int32 [4, 2] before dispatch
    # so Path A and Path B emit identical wire dtype/shape across DP ranks.
    assert len(dispatched) == 1
    assert dispatched[0]["hidden"].dtype == torch.float8_e4m3fn
    assert dispatched[0]["extra_tensors"] is not None
    assert len(dispatched[0]["extra_tensors"]) == 1
    assert dispatched[0]["extra_tensors"][0].dtype == torch.int32
    assert dispatched[0]["extra_tensors"][0].shape == (4, 2)
    assert a1q_scale is not None
    assert a1q_scale.dtype == torch.int32
    assert a1q_scale.shape == (8, 2)
    expected_scales = torch.cat([scales_u8, scales_u8], dim=0).view(torch.int32)
    assert torch.equal(a1q_scale, expected_scales)
    assert torch.equal(out_ids, torch.cat([ids, ids], dim=0))
    assert torch.equal(out_weights, torch.cat([weights, weights], dim=0))

    # apply_router_weight_on_input=True must fail with pre-quantized input.
    with pytest.raises(AssertionError, match="pre-quantized"):
        pf.prepare(
            codes,
            weights,
            ids,
            num_experts=8,
            expert_map=None,
            apply_router_weight_on_input=True,
            quant_config=qcfg,  # type: ignore[arg-type]
            defer_input_quant=True,
            a1_scale=scales_u8,
        )


def test_naive_dp_ep_path_b_deferred_humming_mxfp8_prequant_and_parity():
    pf = MoEPrepareAndFinalizeNaiveDPEPModular(num_dispatchers=2)
    ep_group, dispatched = _fake_two_rank_ep_group()
    qcfg = _make_humming_mxfp8_quant_config()

    x_bf16 = torch.randn(6, 256, dtype=torch.bfloat16)
    weights = torch.rand(6, 2, dtype=torch.float32)
    ids = torch.randint(0, 8, (6, 2), dtype=torch.int32)

    # On CPU tensor (is_cuda=False), Path B must NOT fire — stays BF16 deferred.
    with patch.object(naive_dp_ep, "get_ep_group", return_value=ep_group):
        a1q_cpu, a1q_scale_cpu, *_ = pf.prepare(
            x_bf16,
            weights,
            ids,
            num_experts=8,
            expert_map=None,
            apply_router_weight_on_input=False,
            quant_config=qcfg,  # type: ignore[arg-type]
            defer_input_quant=True,
        )
    assert a1q_cpu.dtype == torch.bfloat16
    assert a1q_scale_cpu is None

    # Simulate CUDA gate passing while running the reference quantizer on CPU.
    dispatched.clear()
    with (
        patch.object(naive_dp_ep, "get_ep_group", return_value=ep_group),
        patch.object(
            naive_dp_ep,
            "_can_prequant_humming_mxfp8",
            side_effect=lambda a1, qc: (
                a1.dtype == torch.bfloat16
                and a1.ndim == 2
                and a1.shape[-1] % 128 == 0
                and _takes_humming_mxfp8_input(qc)
            ),
        ),
        patch.object(
            naive_dp_ep,
            "_unwrap_scale_and_prepare_for_moe",
            side_effect=AssertionError(
                "Path B must skip _unwrap_scale_and_prepare_for_moe"
            ),
        ),
    ):
        a1q, a1q_scale, meta, _, _ = pf.prepare(
            x_bf16,
            weights,
            ids,
            num_experts=8,
            expert_map=None,
            apply_router_weight_on_input=False,
            quant_config=qcfg,  # type: ignore[arg-type]
            defer_input_quant=True,
        )

    assert meta is None
    assert a1q.dtype == torch.float8_e4m3fn
    assert a1q.shape == (12, 256)
    assert a1q_scale is not None
    assert a1q_scale.dtype == torch.int32
    assert a1q_scale.shape == (12, 2)

    # Bit-exact parity with quantize_mxfp8_rows + int32 view (Path A wire format).
    ref_codes, ref_scales_u8 = quantize_mxfp8_rows(x_bf16)
    assert torch.equal(
        a1q.view(torch.uint8),
        torch.cat([ref_codes, ref_codes], dim=0).view(torch.uint8),
    )
    assert torch.equal(
        a1q_scale,
        torch.cat([ref_scales_u8, ref_scales_u8], dim=0).view(torch.int32),
    )
    # Wire payload dtype/shape matches Path A exactly.
    assert dispatched[0]["hidden"].dtype == torch.float8_e4m3fn
    assert dispatched[0]["extra_tensors"][0].dtype == torch.int32
    assert dispatched[0]["extra_tensors"][0].shape == (6, 2)


def test_modular_kernel_passes_a1_scale_to_naive_dp_ep_and_rejects_scale2():
    """Verify FusedMoEKernelModularImpl forwards a1_scale to NaiveDPEP.prepare()
    and rejects a1_scale2 when prepare_finalize dispatches across ranks."""
    pf = MoEPrepareAndFinalizeNaiveDPEPModular(num_dispatchers=8)
    ep_group, _ = _fake_two_rank_ep_group()
    qcfg = _make_humming_mxfp8_quant_config()

    seen_experts_calls: list[dict] = []

    class _FakeExperts:
        quant_config = qcfg
        expects_unquantized_inputs = True
        _lora_context = None

        def input_quant_key(self):
            return kMxfp8Dynamic

        def output_hidden_dim(self, in_hidden_dim: int) -> int:
            return in_hidden_dim

        def router_weight_application(self):
            return mk.RouterWeightApplication.PREPARE

        def finalize_weight_and_reduce_impl(self):
            return naive_dp_ep.TopKWeightAndReduceNoOP()

        def supports_accumulate_into_output(self):
            return False

        def moe_problem_size(self, a1, w1, w2, topk_ids):
            return 8, a1.shape[0], 128, a1.shape[1], topk_ids.shape[1]

        def workspace_shapes(
            self, M, N, K, topk, global_num_experts, local_num_experts, in_dtype
        ):
            return ((1,), (1,), (M, K))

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
            **kwargs,
        ):
            seen_experts_calls.append(
                {
                    "hidden_states": hidden_states,
                    "a1q_scale": a1q_scale,
                    "kwargs": kwargs,
                }
            )
            output.zero_()

    impl = mk.FusedMoEKernelModularImpl.__new__(mk.FusedMoEKernelModularImpl)
    impl.prepare_finalize = pf
    impl.fused_experts = _FakeExperts()  # type: ignore[assignment]
    impl.l2_prefetcher = None
    impl.router_weight_application = mk.RouterWeightApplication.PREPARE
    impl.shared_experts = None

    assert impl.input_quant_key() == kMxfp8Dynamic

    x_bf16 = torch.randn(4, 256, dtype=torch.bfloat16)
    codes, scales_u8 = quantize_mxfp8_rows(x_bf16)
    qa = QuantizedActivation(codes, scales_u8, torch.bfloat16, codes.shape, kMxfp8Dynamic)
    w1 = torch.empty(8, 128, 256)
    w2 = torch.empty(8, 256, 128)
    topk_ids = torch.zeros(4, 2, dtype=torch.int32)
    topk_weights = torch.ones(4, 2, dtype=torch.float32)

    ep_group.allocate_combine_input.return_value = None
    ep_group.combine_into_output.side_effect = (
        lambda src, dst, is_sequence_parallel=False: dst.copy_(src[: dst.shape[0]])
    )

    fake_ws = MagicMock()
    fake_ws.get_simultaneous.return_value = (torch.empty(1), torch.empty(1))

    with (
        patch.object(naive_dp_ep, "get_ep_group", return_value=ep_group),
        patch.object(mk, "current_workspace_manager", return_value=fake_ws),
        patch.object(
            mk.FusedMoEKernelModularImpl,
            "_fused_experts",
            side_effect=lambda **kw: (
                seen_experts_calls.append(kw)
                or torch.zeros((kw["a1q"].shape[0], 256), dtype=kw["in_dtype"])
            ),
        ),
    ):
        out = impl.apply(
            hidden_states=qa,
            w1=w1,
            w2=w2,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            global_num_experts=8,
        )

    assert out.shape == (4, 256)
    assert out.dtype == torch.bfloat16
    assert len(seen_experts_calls) == 1
    assert seen_experts_calls[0]["a1q"].dtype == torch.float8_e4m3fn
    assert seen_experts_calls[0]["a1q_scale"].dtype == torch.int32
    assert seen_experts_calls[0]["a1q_scale"].shape == (8, 2)
    assert seen_experts_calls[0]["a1q_scale2"] is None

    # Passing scale2 with a dispatching NaiveDPEP must assert cleanly.
    qa_with_s2 = QuantizedActivation(
        codes,
        scales_u8,
        torch.bfloat16,
        codes.shape,
        kMxfp8Dynamic,
        scale2=torch.ones(4, 1),
    )
    with (
        patch.object(naive_dp_ep, "get_ep_group", return_value=ep_group),
        pytest.raises(AssertionError, match="a1_scale2"),
    ):
        impl.apply(
            hidden_states=qa_with_s2,
            w1=w1,
            w2=w2,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            global_num_experts=8,
        )


# ---------------------------------------------------------------------------
# Part 2: Single-node TP=1 dp_group PcieDmaRing sizing & warmup calibration
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "hidden,tokens,world_size,expected_tp_mb,expected_dp_mb",
    [
        # H=4096, b2048: TP=16 MiB, DP8=128 MiB
        (4096, 2048, 8, 16, 128),
        # DSv4.1 H=5120, b2048: TP=20 MiB->32 MiB; DP8=160 MiB->256 MiB
        (5120, 2048, 8, 32, 256),
        # DSv4.1 H=5120, b3072: TP=30 MiB->32 MiB; DP8=240 MiB->256 MiB
        (5120, 3072, 8, 32, 256),
    ],
)
def test_resolve_pcie_dma_max_bytes_dp_token_multiplier(
    hidden: int,
    tokens: int,
    world_size: int,
    expected_tp_mb: int,
    expected_dp_mb: int,
):
    cfg = SimpleNamespace(
        model_config=SimpleNamespace(get_hidden_size=lambda: hidden),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=tokens),
    )
    assert pcie_dma_ring.resolve_pcie_dma_max_bytes(cfg) == expected_tp_mb << 20
    assert (
        pcie_dma_ring.resolve_pcie_dma_max_bytes(cfg, token_multiplier=world_size)
        == expected_dp_mb << 20
    )
    # Explicit override still wins over token_multiplier.
    assert (
        pcie_dma_ring.resolve_pcie_dma_max_bytes(
            cfg, max_mb_override=64, token_multiplier=world_size
        )
        == 64 << 20
    )
    with pytest.raises(ValueError, match="token_multiplier"):
        pcie_dma_ring.resolve_pcie_dma_max_bytes(cfg, token_multiplier=0)

    # Shard capacities with scaled tokens cover per-rank rows up to max_num_batched_tokens.
    caps = dma_shard_capacities(
        hidden=hidden,
        tokens=tokens * world_size,
        world_size=world_size,
        min_bytes=2 << 20,
        max_bytes=expected_dp_mb << 20,
    )
    assert max(caps) == hidden * tokens


def test_cuda_communicator_intranode_dp_only_enables_pcie_dma_ring(
    monkeypatch: pytest.MonkeyPatch,
):
    dma_init_calls: list[dict] = []

    class _FakeRing:
        def __init__(self, **kwargs):
            dma_init_calls.append(kwargs)
            self.disabled = False
            self.all_reduce_min_bytes = kwargs["all_reduce_min_bytes"]
            self.sharded_min_bytes = kwargs["sharded_min_bytes"]
            self.max_numel = kwargs["max_bytes"] // 2

    def _run_init(
        *,
        unique_name: str,
        tp_size: int,
        world_size: int,
        same_node: list[bool],
        hidden: int = 5120,
        max_num_batched_tokens: int = 2048,
        min_mb: int = 2,
        batch_invariant: bool = False,
    ):
        dma_init_calls.clear()
        cfg = SimpleNamespace(
            comm_config=SimpleNamespace(
                pcie_dma_all_reduce=False,
                lossy_all_reduce=False,
                all_reduce_backend="auto",
                all_reduce_threshold_table=None,
            ),
            parallel_config=SimpleNamespace(tensor_parallel_size=tp_size),
            model_config=SimpleNamespace(get_hidden_size=lambda: hidden),
            scheduler_config=SimpleNamespace(
                max_num_batched_tokens=max_num_batched_tokens
            ),
            use_cumem_cudagraph_pool=False,
        )
        monkeypatch.setattr(
            cuda_communicator, "get_current_vllm_config_or_none", lambda: cfg
        )
        monkeypatch.setattr(
            cuda_communicator.current_platform, "is_cuda", lambda: True
        )
        monkeypatch.setattr(
            cuda_communicator.current_platform, "is_rocm", lambda: False
        )
        monkeypatch.setattr(envs, "VLLM_AG_RS_PCIE_DMA_MIN_MB", min_mb)
        monkeypatch.setattr(envs, "VLLM_AG_PCIE_DMA_DBO_MIN_KB", 0)
        monkeypatch.setattr(envs, "VLLM_PCIE_DMA_MAX_MB", 0)
        monkeypatch.setattr(envs, "VLLM_RS_PCIE_DMA_CODEC", "")
        monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", batch_invariant)
        monkeypatch.setattr(envs, "is_set", lambda name: False)
        monkeypatch.setattr(
            parallel_state,
            "in_the_same_node_as",
            lambda pg, source_rank=0: same_node,
        )
        monkeypatch.setattr(pcie_dma_ring, "PcieDmaRing", _FakeRing)
        monkeypatch.setattr(
            cuda_communicator,
            "build_all_reduce_selector",
            lambda comm, cc: cuda_communicator.CudaCommunicator._NOOP_COLLECTIVES,
        )
        monkeypatch.setattr(
            cuda_communicator.DeviceCommunicatorBase,
            "__init__",
            lambda self, cpu_group, device, device_group, unique_name, global_ranks, global_world_size, use_all2all=False: (
                setattr(self, "cpu_group", cpu_group),
                setattr(self, "device", device),
                setattr(self, "device_group", device_group),
                setattr(self, "unique_name", unique_name),
                setattr(self, "world_size", world_size),
                setattr(self, "rank_in_group", 0),
                setattr(self, "ranks", list(range(world_size))),
                setattr(self, "use_all2all", False),
                setattr(self, "all2all_manager", None),
            )
            and None,
        )
        monkeypatch.setattr(
            "vllm.distributed.device_communicators.pynccl.PyNcclCommunicator",
            lambda group, device: SimpleNamespace(
                disabled=False, world_size=world_size, nccl_version=22902
            ),
        )
        return cuda_communicator.CudaCommunicator(
            cpu_group=object(),  # type: ignore[arg-type]
            device=torch.device("cpu"),
            device_group=object(),  # type: ignore[arg-type]
            unique_name=unique_name,
        )

    # 1. Single-node DP8 + TP1 with H=5120, b2048 (160 MiB) & b3072 (240 MiB):
    #    both auto-size max_bytes=256 MiB via token_multiplier=world_size=8.
    for batched_tokens in (2048, 3072):
        comm = _run_init(
            unique_name="dp:0",
            tp_size=1,
            world_size=8,
            same_node=[True] * 8,
            hidden=5120,
            max_num_batched_tokens=batched_tokens,
            min_mb=2,
        )
        assert comm._owns_pcie_dma_ring is True
        assert comm.pcie_dma_ring is not None
        assert comm.pcie.dbo_ag_subfloor_bytes == 0
        assert len(dma_init_calls) == 1
        assert dma_init_calls[0]["max_bytes"] == 256 << 20
        assert dma_init_calls[0]["sharded_min_bytes"] == 2 << 20
        assert "sharded_subfloor_bytes" not in dma_init_calls[0]
        assert dma_init_calls[0]["all_reduce_min_bytes"] == 0
        assert dma_init_calls[0]["replay_numels"] == ()
        assert max(dma_init_calls[0]["shard_numels"]) == 5120 * batched_tokens

    # 2. Cross-node DP8 -> disabled.
    comm_xnode = _run_init(
        unique_name="dp:0",
        tp_size=1,
        world_size=8,
        same_node=[True] * 4 + [False] * 4,
        min_mb=2,
    )
    assert comm_xnode.pcie_dma_ring is None

    # 3. TP > 1 DP group -> disabled.
    comm_tp2 = _run_init(
        unique_name="dp:0",
        tp_size=2,
        world_size=4,
        same_node=[True] * 4,
        min_mb=2,
    )
    assert comm_tp2.pcie_dma_ring is None

    # 4. VLLM_BATCH_INVARIANT=1 -> disabled.
    comm_bi = _run_init(
        unique_name="dp:0",
        tp_size=1,
        world_size=8,
        same_node=[True] * 8,
        min_mb=2,
        batch_invariant=True,
    )
    assert comm_bi.pcie_dma_ring is None


def test_warmup_pcie_dma_ring_calibrates_dp_group(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    calibrated: list[dict] = []

    class _FakeRing:
        disabled = False

        def calibrate(
            self,
            pynccl_comm,
            tune_group,
            rank,
            cache_file,
            row_numel,
            max_rows,
        ):
            calibrated.append(
                {
                    "cache_file": cache_file,
                    "row_numel": row_numel,
                    "max_rows": max_rows,
                    "rank": rank,
                }
            )

    tp_group = SimpleNamespace(
        ranks=[0],
        world_size=1,
        rank_in_group=0,
        cpu_group=object(),
        device_communicator=SimpleNamespace(
            pcie_dma_ring=None, _owns_pcie_dma_ring=False, pynccl_comm=None
        ),
    )
    dp_group = SimpleNamespace(
        ranks=list(range(8)),
        world_size=8,
        rank_in_group=0,
        cpu_group=object(),
        device_communicator=SimpleNamespace(
            pcie_dma_ring=_FakeRing(),
            _owns_pcie_dma_ring=True,
            pynccl_comm=SimpleNamespace(disabled=False),
        ),
    )
    worker = SimpleNamespace(
        vllm_config=SimpleNamespace(
            model_config=SimpleNamespace(get_hidden_size=lambda: 5120),
            scheduler_config=SimpleNamespace(max_num_batched_tokens=3072),
        )
    )

    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: tp_group)
    monkeypatch.setattr(parallel_state, "get_dp_group", lambda: dp_group)
    monkeypatch.setattr(
        "vllm.model_executor.warmup.flashinfer_autotune_cache.flashinfer_autotune_root",
        lambda: tmp_path,
    )

    pcie_dma_ring.warmup_pcie_dma_ring(worker)  # type: ignore[arg-type]

    assert len(calibrated) == 1
    assert calibrated[0]["cache_file"] == (
        tmp_path / "pcie_ipc" / "pcie_dma_ring_dp_0-1-2-3-4-5-6-7.json"
    )
    assert calibrated[0]["row_numel"] == 5120
    assert calibrated[0]["max_rows"] == 3072 * 8
