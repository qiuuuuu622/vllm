# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for Track C (#61):
1. `VLLM_HUMMING_MASKED_LOW_M_OPT` enabled for `HummingGemmType.GROUPED_CONTIGUOUS`
   (Track C `HummingGroupedExperts`), validated against SM120 SMEM/reg limits and
   capped at `VLLM_HUMMING_MASKED_LOW_M_MAX_M=48`.
2. `VLLM_AG_RS_PCIE_DMA_MIN_KB` KiB floor override (e.g. 256 KiB) + low-end
   `dma_shard_capacities` + `CudaCommunicator` DP8 TP1 plumbing.
3. `VLLM_DP_AG_RS_USE_FLASHINFER_PCIE_IPC=1` opt-in DP8 PCIe IPC AG+RS
   initialization, `warmup_flashinfer_pcie_ipc` (TP=1 + DP=8), `dp_all_gather_widths`
   for MXFP8/BF16 packed dispatches, and uniform/non-uniform `all_gatherv` +
   `_reduce_scatterv` routing (IPC -> DMA -> PyNccl).
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import pytest
import torch
import torch.nn as nn

import vllm.envs as envs
from tests.quantization.test_humming_masked_low_m_gemv_draft1w import (
    _lookup,
    _patch_humming_sm120,
    _run_refine,
)
from tests.quantization.test_humming_moe_tuning import _FakeGemmType
from vllm.distributed import parallel_state
from vllm.distributed.device_communicators import (
    cuda_communicator,
    pcie_dma_ring,
)
from vllm.distributed.device_communicators import (
    flashinfer_pcie_ipc_all_reduce as pcie_ipc,
)
from vllm.distributed.device_communicators.pcie_all_gatherv import UniformAllGather
from vllm.distributed.device_communicators.pcie_transport import (
    PcieCollectiveRouter,
    TransportContext,
    dma_shard_capacities,
)
from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
    _adapt_tuning_config_for_fused_silu_mxfp8,
    _disable_pdl_in_tuning_config,
)

pytestmark = pytest.mark.cpu_test


@pytest.mark.parametrize("num_experts", [48, 50, 64])
def test_grouped_contiguous_low_m_opt_w13_w2_and_c80_untouched(
    monkeypatch: pytest.MonkeyPatch, num_experts: int
) -> None:
    _patch_humming_sm120(monkeypatch)
    monkeypatch.setenv("VLLM_HUMMING_MASKED_LOW_M_OPT", "1")
    monkeypatch.delenv("VLLM_HUMMING_MASKED_LOW_M_MAX_M", raising=False)

    w13 = _run_refine(
        num_experts=num_experts,
        shape_n=4608,
        shape_k=5120,
        gemm_type=_FakeGemmType.GROUPED_CONTIGUOUS,
    )
    for vm in (5, 32, 36, 48):
        cfg = _lookup(w13, vm)
        assert cfg["block_shape"] == (16, 64, 128)
        assert cfg["warp_shape"] == (16, 16, 128)
        assert cfg["num_ctas_per_sm"] == 2
        assert cfg["num_stages"] == 6
        assert cfg["use_tma_c"] is False
    for vm in (49, 96, 144, 256):
        assert _lookup(w13, vm)["block_shape"] == (16, 256, 64)

    fused_w13 = _adapt_tuning_config_for_fused_silu_mxfp8(w13)
    assert _lookup(fused_w13, 36)["block_shape"] == (16, 64, 128)
    assert _lookup(fused_w13, 36)["use_pdl"] is False

    w2 = _run_refine(
        num_experts=num_experts,
        shape_n=5120,
        shape_k=2304,
        gemm_type=_FakeGemmType.GROUPED_CONTIGUOUS,
    )
    w2_pdl = _disable_pdl_in_tuning_config(w2, only_tma_c=True)
    for vm in (5, 36, 48):
        cfg = _lookup(w2_pdl, vm)
        assert cfg["block_shape"] == (16, 128, 128)
        assert cfg["warp_shape"] == (16, 32, 128)
        assert cfg["num_ctas_per_sm"] == 2
        assert cfg["num_stages"] == 4
        assert cfg["use_tma_c"] is False
        assert cfg["use_pdl"] is True
    assert _lookup(w2_pdl, 49)["block_shape"] == (16, 256, 64)


def test_ag_rs_pcie_dma_min_kb_resolution_and_shard_capacities(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "0")
    monkeypatch.setenv("VLLM_AG_RS_PCIE_DMA_MIN_MB", "1")
    monkeypatch.setenv("VLLM_AG_RS_PCIE_DMA_MIN_KB", "0")
    assert cuda_communicator._resolve_ag_rs_pcie_dma_min_bytes() == 1 << 20

    monkeypatch.setenv("VLLM_AG_RS_PCIE_DMA_MIN_KB", "256")
    assert cuda_communicator._resolve_ag_rs_pcie_dma_min_bytes() == 256 << 10

    monkeypatch.setenv("VLLM_AG_RS_PCIE_DMA_MIN_MB", "0")
    assert cuda_communicator._resolve_ag_rs_pcie_dma_min_bytes() == 256 << 10

    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    assert cuda_communicator._resolve_ag_rs_pcie_dma_min_bytes() == 0

    # Low-end 16 Ki step activates only when floor < 64 Ki (min_bytes < 1 MiB).
    caps_256k = dma_shard_capacities(5120, 1536 * 8, 8, 256 << 10, 256 << 20)
    assert 16 << 10 in caps_256k
    assert 32 << 10 in caps_256k
    caps_1m = dma_shard_capacities(5120, 1536 * 8, 8, 1 << 20, 256 << 20)
    assert (16 << 10) not in caps_1m


def test_dp_cuda_communicator_init_min_kb_and_dp_ipc_opt_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ring_calls: list[dict[str, Any]] = []
    ar_calls: list[dict[str, Any]] = []
    ag_calls: list[dict[str, Any]] = []

    class _FakeRing:
        def __init__(self, **kw: Any) -> None:
            ring_calls.append(kw)
            self.disabled = False
            self.sharded_min_bytes = kw["sharded_min_bytes"]
            self.all_reduce_min_bytes = kw["all_reduce_min_bytes"]
            self.max_numel = kw["max_bytes"] // 2
            self.device = kw["device"]
            self.curves: dict[str, Any] = {}

    class _FakeIpcAr:
        def __init__(self, **kw: Any) -> None:
            ar_calls.append(kw)
            self.disabled = False
            self.ag_rs_only = kw.get("ag_rs_only", False)
            self.rs_codec = kw.get("rs_codec", "bf16")

    class _FakeIpcAg:
        def __init__(self, **kw: Any) -> None:
            ag_calls.append(kw)
            self.disabled = False

    def _run(
        *,
        min_mb: int = 0,
        min_kb: int = 0,
        dp_ipc: bool = False,
        tp_size: int = 1,
        rs_codec: str = "int8",
    ):
        ring_calls.clear()
        ar_calls.clear()
        ag_calls.clear()
        cfg = SimpleNamespace(
            comm_config=SimpleNamespace(
                pcie_dma_all_reduce=False,
                lossy_all_reduce=False,
                all_reduce_backend="auto",
                all_reduce_threshold_table=None,
            ),
            parallel_config=SimpleNamespace(tensor_parallel_size=tp_size),
            model_config=SimpleNamespace(get_hidden_size=lambda: 5120),
            scheduler_config=SimpleNamespace(max_num_batched_tokens=1536),
            kernel_config=SimpleNamespace(pcie_ipc_rs_codec=rs_codec),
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
        monkeypatch.setattr(envs, "VLLM_AG_RS_PCIE_DMA_MIN_KB", min_kb)
        monkeypatch.setattr(envs, "VLLM_DP_AG_RS_USE_FLASHINFER_PCIE_IPC", dp_ipc)
        monkeypatch.setattr(envs, "VLLM_AG_PCIE_DMA_DBO_MIN_KB", 0)
        monkeypatch.setattr(envs, "VLLM_PCIE_DMA_MAX_MB", 0)
        monkeypatch.setattr(envs, "VLLM_RS_PCIE_DMA_CODEC", "i8_ring")
        monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", False)
        monkeypatch.setattr(envs, "is_set", lambda _name: False)
        monkeypatch.setattr(
            parallel_state,
            "in_the_same_node_as",
            lambda _pg, source_rank=0: [True] * 8,
        )
        monkeypatch.setattr(pcie_dma_ring, "PcieDmaRing", _FakeRing)
        monkeypatch.setattr(pcie_ipc, "FlashInferPcieIpcAllReduce", _FakeIpcAr)
        monkeypatch.setattr(pcie_ipc, "FlashInferPcieIpcAllGather", _FakeIpcAg)
        monkeypatch.setattr(
            cuda_communicator,
            "build_all_reduce_selector",
            lambda _comm, _cc: cuda_communicator.CudaCommunicator._NOOP_COLLECTIVES,
        )
        def _fake_base_init(
            self,
            cpu_group,
            device,
            device_group,
            unique_name,
            global_ranks,
            global_world_size,
            use_all2all=False,
        ):
            self.cpu_group = cpu_group
            self.device = device
            self.device_group = device_group
            self.unique_name = unique_name
            self.world_size = 8
            self.rank_in_group = 0
            self.ranks = list(range(8))
            self.use_all2all = False
            self.all2all_manager = None

        monkeypatch.setattr(
            cuda_communicator.DeviceCommunicatorBase, "__init__", _fake_base_init
        )
        monkeypatch.setattr(
            "vllm.distributed.device_communicators.pynccl.PyNcclCommunicator",
            lambda group, device: SimpleNamespace(
                disabled=False, world_size=8, nccl_version=22902
            ),
        )
        return cuda_communicator.CudaCommunicator(
            cpu_group=object(),  # type: ignore[arg-type]
            device=torch.device("cpu"),
            device_group=object(),  # type: ignore[arg-type]
            unique_name="dp:0",
        )

    # 1. VLLM_AG_RS_PCIE_DMA_MIN_KB=256 overrides MIN_MB=1 and keeps dp_ipc OFF.
    comm = _run(min_mb=1, min_kb=256, dp_ipc=False)
    assert len(ring_calls) == 1
    assert ring_calls[0]["sharded_min_bytes"] == 256 << 10
    assert ring_calls[0]["rs_codec"] == "i8_ring"
    assert comm.fi_pcie_ipc_ar_comm is None
    assert comm.fi_pcie_ipc_ag_comm is None

    # 2. VLLM_DP_AG_RS_USE_FLASHINFER_PCIE_IPC=1 initializes DP AG+RS IPC even
    #    with DMA floors at 0, and uses ag_rs_only=True (no unused AR slab).
    comm_ipc = _run(min_mb=0, min_kb=0, dp_ipc=True, rs_codec="int8")
    assert len(ring_calls) == 0
    assert len(ar_calls) == 1 and len(ag_calls) == 1
    assert ar_calls[0]["ag_rs_only"] is True
    assert ar_calls[0]["rs_codec"] == "int8"
    assert ar_calls[0]["env_var"] == "VLLM_DP_AG_RS_USE_FLASHINFER_PCIE_IPC"
    assert ag_calls[0]["env_var"] == "VLLM_DP_AG_RS_USE_FLASHINFER_PCIE_IPC"
    assert comm_ipc._owns_fi_pcie_ipc_comms is True
    assert comm_ipc.pcie.has_ipc is True

    # 3. TP > 1 does NOT create DP IPC workspaces (TP=1 intranode DP only).
    comm_tp2 = _run(min_mb=0, min_kb=0, dp_ipc=True, tp_size=2)
    assert comm_tp2.fi_pcie_ipc_ar_comm is None
    assert comm_tp2.fi_pcie_ipc_ag_comm is None


def test_dp_all_gather_widths_and_warmup_tp1_dp8(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    class _MoEStub(nn.Module):
        def __init__(self, top_k: int) -> None:
            super().__init__()
            self.router = SimpleNamespace(top_k=top_k)

    class _ModelStub(nn.Module):
        def __init__(self, top_k: int) -> None:
            super().__init__()
            self.moe = _MoEStub(top_k)

    widths = pcie_ipc.dp_all_gather_widths(
        [_ModelStub(6), _ModelStub(3)], torch.bfloat16, 5120
    )
    # Target (k=6): MXFP8 full=2672, aux=112; BF16 full=5152, aux=32.
    # Draft  (k=3): MXFP8 full=2656, aux=96;  BF16 full=5136, aux=16.
    assert widths == {2672, 2656, 112, 96, 5152, 5136, 32, 16}
    # Unpacked a1q widths must be absent so UniformAllGather packs into 1 AG.
    assert 2560 not in widths
    assert 5120 not in widths

    # Verify warmup_flashinfer_pcie_ipc initializes DP comms even when TP=1.
    rs_setup_calls: list[dict[str, Any]] = []
    ag_setup_calls: list[dict[str, Any]] = []

    fake_ar = SimpleNamespace(
        disabled=False,
        setup_reduce_scatter_only=lambda **kw: rs_setup_calls.append(kw),
    )
    fake_ag = SimpleNamespace(
        disabled=False,
        world_size=8,
        setup=lambda **kw: ag_setup_calls.append(kw),
    )
    dp_comm = object.__new__(cuda_communicator.CudaCommunicator)
    dp_comm.fi_pcie_ipc_ar_comm = fake_ar  # type: ignore[assignment]
    dp_comm.fi_pcie_ipc_ag_comm = fake_ag  # type: ignore[assignment]
    dp_comm._owns_fi_pcie_ipc_comms = True
    dp_comm.pynccl_comm = SimpleNamespace(disabled=False)
    dp_comm.pcie_dma_ring = SimpleNamespace(disabled=False, sharded_min_bytes=256 << 10)

    tp_group = SimpleNamespace(world_size=1, ranks=[0], device_communicator=None)
    dp_group = SimpleNamespace(
        world_size=8, ranks=list(range(8)), device_communicator=dp_comm
    )
    worker = SimpleNamespace(
        model_runner=SimpleNamespace(
            model=_ModelStub(6),
            speculator=SimpleNamespace(model=_ModelStub(3)),
            model_state=None,
        ),
        vllm_config=SimpleNamespace(
            compilation_config=SimpleNamespace(
                cudagraph_capture_sizes=[1, 4, 8, 16, 32, 64],
                cudagraph_mode=None,
            )
        ),
        model_config=SimpleNamespace(
            dtype=torch.bfloat16, get_hidden_size=lambda: 5120
        ),
    )

    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: tp_group)
    monkeypatch.setattr(parallel_state, "_DP", dp_group)
    monkeypatch.setitem(
        sys.modules,
        "vllm.distributed.device_communicators.pcie_ipc_vocab_all_to_all",
        SimpleNamespace(warmup_pcie_ipc_vocab_all_to_all=lambda _g: None),
    )
    monkeypatch.setattr(
        "vllm.model_executor.warmup.flashinfer_autotune_cache.flashinfer_autotune_root",
        lambda: tmp_path,
    )

    pcie_ipc.warmup_flashinfer_pcie_ipc(worker)  # type: ignore[arg-type]
    assert len(rs_setup_calls) == 1
    assert rs_setup_calls[0]["hidden_dim"] == 5120
    assert rs_setup_calls[0]["rs_widths"] == (5120,)
    assert rs_setup_calls[0]["dma_ring"] is dp_comm.pcie_dma_ring
    assert len(ag_setup_calls) == 1
    assert ag_setup_calls[0]["widths"] == {2672, 2656, 112, 96, 5152, 5136, 32, 16}
    assert ag_setup_calls[0]["dma_ring"] is dp_comm.pcie_dma_ring


def test_dp_ipc_routing_mxfp8_ag_and_bf16_rs_uniform_and_padded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify:
    - Low-C uniform MXFP8 AG `[fp8, fp32, int32, int32]` packs into 1 single
      IPC all-gather (`width=2672` BF16 elems) with 0 DMA / 0 PyNccl calls.
    - High-C uniform MXFP8 AG above IPC envelope routes `a1q` over DMA ring
      and packs `[fp32, int32, int32]` (`width=112` BF16 elems) over IPC!
    - Low-C uniform & padded non-uniform BF16 `_reduce_scatterv` route through
      IPC reduce-scatter (`0` PyNccl calls) with exact numerical output.
    """
    monkeypatch.setattr("vllm.platforms.current_platform.is_rocm", lambda: False)
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "0")
    monkeypatch.setenv("VLLM_PCIE_DMA_PAD_NONUNIFORM_AG_RS", "1")
    monkeypatch.setenv("VLLM_PCIE_DMA_PAD_NONUNIFORM_MAX_RATIO", "8.0")

    world_size = 8
    ipc_ag_calls: list[tuple[int, int]] = []
    ipc_rs_calls: list[tuple[int, int, bool]] = []
    dma_ag_calls: list[int] = []
    dma_rs_calls: list[int] = []

    class _StubIpcAg:
        disabled = False
        workspace = object()
        dtype = torch.bfloat16
        device = torch.device("cpu")
        widths = frozenset({2672, 112})
        max_rows = {2672: 16, 112: 256}

        def allows_gather_row_bytes(self, row_bytes: int, rows: int) -> bool:
            if row_bytes % 2 != 0:
                return False
            w = row_bytes // 2
            return rows <= self.max_rows.get(w, 0)

        def should_use(self, inp: torch.Tensor, out=None, *, context=None) -> bool:
            if inp.dim() != 2 or not inp.is_contiguous():
                return False
            rb = inp.shape[1] * inp.element_size()
            return self.allows_gather_row_bytes(rb, inp.shape[0])

        def all_gather(self, inp: torch.Tensor, out=None) -> torch.Tensor:
            w_bf16 = (inp.shape[1] * inp.element_size()) // 2
            ipc_ag_calls.append((inp.shape[0], w_bf16))
            gathered = inp.repeat(world_size, 1)
            return out.copy_(gathered) if out is not None else gathered

    class _StubIpcRs:
        disabled = False
        rs_workspace = object()
        dtype = torch.bfloat16
        device = torch.device("cpu")
        rs_codec = "int8"

        def should_use_all_gather(self, *_args, **_kw) -> bool:
            return False

        def allows_reduce_scatter_shape(self, local_rows: int, width: int) -> bool:
            return width == 5120 and 0 < local_rows <= 16

        def should_use_reduce_scatter(
            self, inp: torch.Tensor, *, context=None
        ) -> bool:
            return (
                inp.dim() == 2
                and inp.dtype == torch.bfloat16
                and inp.shape[0] % world_size == 0
                and self.allows_reduce_scatter_shape(
                    inp.shape[0] // world_size, inp.shape[1]
                )
            )

        def reduce_scatter(
            self, inp: torch.Tensor, out: torch.Tensor | None = None
        ) -> torch.Tensor:
            local_rows = inp.shape[0] // world_size
            ipc_rs_calls.append((local_rows, inp.shape[1], out is not None))
            # Simulate rank-0 sum of identical shards: 8 * shard[0]
            res = (inp[:local_rows].float() * world_size).to(inp.dtype)
            return out.copy_(res) if out is not None else res

    class _StubDmaRing:
        disabled = False
        device = torch.device("cpu")
        sharded_min_bytes = 256 << 10
        all_reduce_min_bytes = 0
        max_numel = 128 << 20
        rs_codec = "i8_ring"
        curves: dict[str, Any] = {}

        def supports_sharded(
            self, inp: torch.Tensor, full_numel: int, *, min_bytes: int
        ) -> bool:
            return (
                inp.dtype == torch.bfloat16
                and full_numel * 2 >= min_bytes
                and full_numel % (world_size * 8) == 0
            )

        def all_gather(self, inp: torch.Tensor, *, out: torch.Tensor) -> None:
            dma_ag_calls.append(out.nbytes)
            out.copy_(inp.repeat(world_size))

        def reduce_scatter(
            self, inp: torch.Tensor, *, out: torch.Tensor | None = None
        ) -> torch.Tensor:
            dma_rs_calls.append(inp.nbytes)
            local_rows = inp.shape[0] // world_size
            res = (inp[:local_rows].float() * world_size).to(inp.dtype)
            return out.copy_(res) if out is not None else res

    router = PcieCollectiveRouter(
        world_size,
        dma_ring=_StubDmaRing(),  # type: ignore[arg-type]
        ipc_all_reduce=_StubIpcRs(),  # type: ignore[arg-type]
        ipc_all_gather=_StubIpcAg(),  # type: ignore[arg-type]
    )

    def _forbidden_fallback(_inp):
        raise AssertionError("PyNccl fallback must not be called")

    gatherer = UniformAllGather(router, _forbidden_fallback, world_size=world_size)

    # 1) Low-C M=6 MXFP8 AG -> 1 packed IPC AG (width=2672), 0 DMA, 0 PyNccl!
    m_low = 6
    a1q_low = torch.randn((m_low, 5120)).to(torch.float8_e4m3fn)
    tw_low = torch.randn((m_low, 6), dtype=torch.float32)
    ti_low = torch.randint(0, 384, (m_low, 6), dtype=torch.int32)
    sc_low = torch.randint(0, 127, (m_low, 40), dtype=torch.int32)
    outs = gatherer.gather([a1q_low, tw_low, ti_low, sc_low], TransportContext.SM_FREE)
    assert ipc_ag_calls == [(6, 2672)]
    assert dma_ag_calls == []
    assert outs[0].shape == (48, 5120) and outs[0].dtype == torch.float8_e4m3fn
    assert outs[1].shape == (48, 6) and torch.equal(outs[1][:6], tw_low)
    assert outs[2].shape == (48, 6) and torch.equal(outs[2][:6], ti_low)
    assert outs[3].shape == (48, 40) and torch.equal(outs[3][:6], sc_low)

    # 2) High-C M=32 MXFP8 AG (above IPC 2672 cap=16): a1q -> DMA (1.25 MiB),
    #    [tw, ti, sc] -> 1 packed aux IPC AG (width=112), 0 PyNccl!
    ipc_ag_calls.clear()
    m_hi = 32
    a1q_hi = torch.randn((m_hi, 5120)).to(torch.float8_e4m3fn)
    tw_hi = torch.randn((m_hi, 6), dtype=torch.float32)
    ti_hi = torch.randint(0, 384, (m_hi, 6), dtype=torch.int32)
    sc_hi = torch.randint(0, 127, (m_hi, 40), dtype=torch.int32)
    outs_hi = gatherer.gather([a1q_hi, tw_hi, ti_hi, sc_hi], TransportContext.SM_FREE)
    assert dma_ag_calls == [m_hi * 5120 * world_size]
    assert ipc_ag_calls == [(32, 112)]
    assert outs_hi[0].shape == (256, 5120) and outs_hi[3].shape == (256, 40)

    # 3) Low-C uniform & non-uniform padded BF16 _reduce_scatterv -> IPC RS!
    comm = object.__new__(cuda_communicator.CudaCommunicator)
    comm.world_size = world_size
    comm.rank_in_group = 0
    comm.pcie = router
    comm._uniform_all_gather = gatherer
    comm.pynccl_comm = SimpleNamespace(
        disabled=False,
        reduce_scatter=mock.Mock(side_effect=AssertionError("PyNccl RS forbidden")),
        reduce_scatterv=mock.Mock(side_effect=AssertionError("PyNccl RSV forbidden")),
        all_gather=mock.Mock(side_effect=AssertionError("PyNccl AG forbidden")),
        all_gatherv=mock.Mock(side_effect=AssertionError("PyNccl AGV forbidden")),
    )
    comm.aiter_ar_comm = None
    comm.use_aiter_ag_rs = False

    with mock.patch.object(
        TransportContext, "current", return_value=TransportContext.SM_FREE
    ):
        # Uniform M=6 RS into preallocated output -> IPC RS direct out!
        rs_in = torch.ones((world_size * 6, 5120), dtype=torch.bfloat16)
        rs_out = torch.empty((6, 5120), dtype=torch.bfloat16)
        got = comm.reduce_scatterv_into_output(rs_in, rs_out, dim=0, sizes=[6] * 8)
        assert got is rs_out
        assert ipc_rs_calls == [(6, 5120, True)]
        assert dma_rs_calls == []
        assert torch.all(rs_out == 8.0)

        # Non-uniform sizes=[6, 1, 1, 1, 1, 1, 1, 1] padded RS -> IPC RS!
        sizes_nu = [6, 1, 1, 1, 1, 1, 1, 1]
        rs_nu_in = torch.ones((sum(sizes_nu), 5120), dtype=torch.bfloat16)
        rs_nu_out = torch.empty((6, 5120), dtype=torch.bfloat16)
        got_nu = comm.reduce_scatterv_into_output(
            rs_nu_in, rs_nu_out, dim=0, sizes=sizes_nu
        )
        assert got_nu is rs_nu_out
        assert ipc_rs_calls[-1] == (6, 5120, False)
        assert torch.all(rs_nu_out == 8.0)

        # Non-uniform sizes=[6, 1, 1, 1, 1, 1, 1, 1] padded AG -> packed IPC AG!
        ipc_ag_calls.clear()
        ag_nu = comm.all_gatherv(
            [a1q_low, tw_low, ti_low, sc_low], dim=0, sizes=sizes_nu
        )
        assert ipc_ag_calls == [(6, 2672)]
        assert ag_nu[0].shape == (sum(sizes_nu), 5120)
        assert ag_nu[3].shape == (sum(sizes_nu), 40)
