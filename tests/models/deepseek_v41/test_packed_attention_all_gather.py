# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU/mock unit tests for Item 3 (attention AllGather & DBO small-AG hook)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

import vllm.envs as envs
from vllm.distributed.device_communicators import cuda_communicator, pcie_dma_ring
from vllm.distributed.device_communicators.pcie_dma_ring import PcieDmaRing
from vllm.distributed.device_communicators.pcie_transport import (
    PcieCollectiveRouter,
    TransportContext,
    dma_ring_wins,
)
from vllm.models.deepseek_v41 import attention as attn_mod
from vllm.models.deepseek_v41.common.ops.packed_all_gather import (
    all_gather_coalesced_rows,
)
from vllm.platforms import current_platform


class _FakeGroup:
    """Simulates a world-size W all-gather where rank r contributes `x ^ r` bytes."""

    def __init__(self, world_size: int):
        self.world_size = world_size
        self.calls: list[torch.Tensor] = []

    def all_gather(self, x: torch.Tensor, dim: int = -1) -> torch.Tensor:
        assert dim == 0 and x.is_contiguous()
        self.calls.append(x)
        src = x.reshape(-1).view(torch.uint8)
        per_rank = torch.stack([src ^ r for r in range(self.world_size)], dim=0)
        out_shape = (x.shape[0] * self.world_size, *x.shape[1:])
        return per_rank.reshape(-1).view(x.dtype).reshape(out_shape)


def _reference_gather(group: _FakeGroup, tensor: torch.Tensor) -> torch.Tensor:
    src = tensor.contiguous().reshape(-1).view(torch.uint8)
    per_rank = torch.stack([src ^ r for r in range(group.world_size)], dim=0)
    out_shape = (tensor.shape[0] * group.world_size, *tensor.shape[1:])
    return per_rank.reshape(-1).view(tensor.dtype).reshape(out_shape)


def test_all_gather_coalesced_rows_same_and_mismatched_rows() -> None:
    """Coalescing equal or mismatched row counts runs one collective and matches
    individual `all_gather(..., dim=0)` bit-for-bit."""
    ws = 8
    group = _FakeGroup(ws)
    kv = torch.randn((128, 512), dtype=torch.bfloat16)
    latent = torch.randn((128, 512), dtype=torch.bfloat16)

    out_kv, out_lat = all_gather_coalesced_rows(group, (kv, latent))
    assert len(group.calls) == 1
    assert group.calls[0].shape == (256, 512)
    assert torch.equal(
        out_kv.view(torch.uint8), _reference_gather(group, kv).view(torch.uint8)
    )
    assert torch.equal(
        out_lat.view(torch.uint8), _reference_gather(group, latent).view(torch.uint8)
    )

    # Mismatched row counts (window_kv [48, 512] + latent [128, 512]).
    group.calls.clear()
    win = torch.randn((48, 512), dtype=torch.bfloat16)
    out_win, out_lat2 = all_gather_coalesced_rows(group, (win, latent))
    assert len(group.calls) == 1
    assert group.calls[0].shape == (176, 512)
    assert torch.equal(
        out_win.view(torch.uint8), _reference_gather(group, win).view(torch.uint8)
    )
    assert torch.equal(
        out_lat2.view(torch.uint8), _reference_gather(group, latent).view(torch.uint8)
    )

    # Zero-row + non-zero-row and non-contiguous inputs.
    group.calls.clear()
    empty = torch.empty((0, 64), dtype=torch.bfloat16)
    non_contig = torch.randn((64, 16), dtype=torch.bfloat16).t()
    assert not non_contig.is_contiguous()
    o_empty, o_nc = all_gather_coalesced_rows(group, (empty, non_contig))
    assert len(group.calls) == 1
    assert o_empty.shape == (0, 64)
    assert torch.equal(
        o_nc.view(torch.uint8), _reference_gather(group, non_contig).view(torch.uint8)
    )


def test_all_gather_coalesced_rows_heterogeneous_dtypes_and_world1() -> None:
    """Heterogeneous dtypes byte-pack into one BF16 gather; world=1 skips comm."""
    group = _FakeGroup(4)
    a = torch.randn((16, 64), dtype=torch.bfloat16)
    b = torch.randn((8, 32), dtype=torch.float32)
    c = torch.randint(0, 100, (12, 3), dtype=torch.int32)

    out_a, out_b, out_c = all_gather_coalesced_rows(group, (a, b, c))
    assert len(group.calls) == 1
    assert group.calls[0].dtype == torch.bfloat16
    for out, inp in ((out_a, a), (out_b, b), (out_c, c)):
        assert out.dtype == inp.dtype
        assert torch.equal(
            out.view(torch.uint8), _reference_gather(group, inp).view(torch.uint8)
        )

    g1 = _FakeGroup(1)
    r_a, r_b = all_gather_coalesced_rows(g1, (a, b))
    assert not g1.calls
    assert torch.equal(r_a, a) and torch.equal(r_b, b)
    assert all_gather_coalesced_rows(group, ()) == []


class _StubAttention(attn_mod.DeepseekV4Attention):
    def _o_proj(self, *args, **kwargs):
        raise NotImplementedError

    def forward_mqa(self, *args, **kwargs):
        raise NotImplementedError

    @classmethod
    def get_padded_num_q_heads(cls, num_heads: int) -> int:
        return num_heads


def test_forward_kv_coalesces_kv_and_latent_into_single_all_gather(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`DeepseekV4Attention.forward_kv` coalesces `kv` and `latent` into one
    group all-gather instead of two separate small gathers."""
    ws = 4
    group = _FakeGroup(ws)
    kv_local = torch.randn((16, 64), dtype=torch.bfloat16)
    latent_local = torch.randn((16, 64), dtype=torch.bfloat16)
    cache_positions = torch.arange(16 * ws, dtype=torch.int64)
    cache_slots = torch.arange(16 * ws, dtype=torch.int64)

    attn = object.__new__(_StubAttention)
    attn.use_pcp = False
    attn.cp_group = None
    attn.kv_mxfp8 = False
    attn._flashinfer_fp8_kv_scale = None
    attn.rotary_emb = SimpleNamespace(cos_sin_cache=torch.ones((128, 32)))
    attn.indexer_rotary_emb = attn.rotary_emb
    attn.swa_cache_layer = SimpleNamespace(
        prefix="swa",
        block_size=16,
        kv_cache=torch.empty((1, 16, 64), dtype=torch.bfloat16),
    )
    attn._run_parallel_input_projections = (  # type: ignore[method-assign]
        lambda h: (h, h, None)
    )
    attn._split_qkv_and_norm = (  # type: ignore[method-assign]
        lambda qr_kv: (None, None, kv_local)
    )

    comp_inserted: list[tuple[torch.Tensor, torch.Tensor]] = []
    indexer_k: list[tuple[torch.Tensor, torch.Tensor]] = []

    class _FakeCompressor:
        def __call__(self, kv_score, positions, group=None):
            return latent_local

        def insert_cache(self, latent, positions, rotary_emb):
            comp_inserted.append((latent, positions))

    attn.compressor = _FakeCompressor()
    attn.indexer = SimpleNamespace(
        owns_k=True,
        _produce_k=lambda latent, pos, rope: indexer_k.append((latent, pos)),
    )

    kv_inserted: list[torch.Tensor] = []
    monkeypatch.setattr(
        attn_mod,
        "get_forward_context",
        lambda: SimpleNamespace(
            attn_metadata={
                "swa": SimpleNamespace(
                    slot_mapping=torch.arange(16, dtype=torch.int64),
                    cache_slot_mapping=cache_slots,
                    cache_positions=cache_positions,
                )
            }
        ),
    )
    monkeypatch.setattr(
        torch.ops._C,
        "fused_deepseek_v4_kv_rope_insert",
        lambda cache_kv, *args: kv_inserted.append(cache_kv),
        raising=False,
    )

    attn.forward_kv(
        torch.arange(16, dtype=torch.int64),
        torch.zeros((16, 64), dtype=torch.bfloat16),
        group=group,
    )

    assert len(group.calls) == 1
    assert torch.equal(
        kv_inserted[0].view(torch.uint8),
        _reference_gather(group, kv_local).view(torch.uint8),
    )
    assert torch.equal(
        comp_inserted[0][0].view(torch.uint8),
        _reference_gather(group, latent_local).view(torch.uint8),
    )
    assert torch.equal(
        indexer_k[0][0].view(torch.uint8),
        _reference_gather(group, latent_local).view(torch.uint8),
    )


@pytest.mark.parametrize("with_window_rows", [True, False])
def test_prepare_and_attn_pcp_coalesces_kv_and_latent(
    monkeypatch: pytest.MonkeyPatch, with_window_rows: bool
) -> None:
    """`_prepare_and_attn` with `use_pcp=True` + `compressor` coalesces
    `(window_kv or kv, latent)` into a single all-gather."""
    ws = 4
    group = _FakeGroup(ws)
    kv_local = torch.randn((16, 64), dtype=torch.bfloat16)
    latent_local = torch.randn((16, 64), dtype=torch.bfloat16)
    export_rows = torch.tensor([0, 3, 7, 15], dtype=torch.int64)
    cache_positions = torch.arange(16 * ws, dtype=torch.int64)

    attn = object.__new__(_StubAttention)
    attn.use_pcp = True
    attn.cp_group = group
    attn.aux_stream_list = None
    attn.ln_events = [None] * 4
    attn.n_local_heads = 2
    attn.head_dim = 64
    attn.rotary_emb = SimpleNamespace(cos_sin_cache=torch.ones((128, 32)))
    attn.indexer_rotary_emb = attn.rotary_emb
    attn.swa_cache_layer = SimpleNamespace(prefix="swa")

    def _fake_wq_b_proj(qr: torch.Tensor, qr_scale: torch.Tensor | None):
        return torch.zeros((16, 128), dtype=torch.bfloat16)

    attn._wq_b_proj = _fake_wq_b_proj  # type: ignore[method-assign]

    insert_kwargs: list[dict] = []

    def _fake_insert(q, kv, positions, attn_metadata, window_kv=None, cache_kv=None):
        insert_kwargs.append({"window_kv": window_kv, "cache_kv": cache_kv})
        return q

    attn._fused_qnorm_rope_kv_insert = _fake_insert  # type: ignore[method-assign]
    attn._sparse_indexer_and_attn = lambda *args: None  # type: ignore[method-assign]

    comp_inserted: list[torch.Tensor] = []

    class _FakeCompressor:
        def __call__(self, kv_score, positions):
            return latent_local

        def insert_cache(self, latent, positions, rotary_emb):
            comp_inserted.append(latent)

    indexer_seen: list[tuple[torch.Tensor, torch.Tensor]] = []

    def _fake_indexer(
        qr, latent, weights, pos, rope, qr_scale, *, cache_latent, cache_positions
    ):
        indexer_seen.append((latent, cache_latent))
        return None, None, None

    attn.compressor = _FakeCompressor()
    attn.indexer = _fake_indexer

    swa_meta = SimpleNamespace(
        cache_positions=cache_positions,
        token_parallel_rows=(export_rows, None, None) if with_window_rows else None,
    )
    monkeypatch.setattr(
        attn_mod,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata={"swa": swa_meta}),
    )

    attn._prepare_and_attn(
        torch.zeros((16, 64), dtype=torch.bfloat16),
        torch.zeros((16, 64), dtype=torch.bfloat16),
        kv_local,
        None,
        torch.zeros((16, 64), dtype=torch.bfloat16),
        torch.zeros((16, 4), dtype=torch.bfloat16),
        torch.arange(16, dtype=torch.int64),
        torch.zeros((16, 2, 64), dtype=torch.bfloat16),
    )

    assert len(group.calls) == 1
    expected_kv = (
        kv_local.index_select(0, export_rows) if with_window_rows else kv_local
    )
    if with_window_rows:
        assert insert_kwargs[0]["cache_kv"] is None
        assert torch.equal(
            insert_kwargs[0]["window_kv"].view(torch.uint8),
            _reference_gather(group, expected_kv).view(torch.uint8),
        )
    else:
        assert insert_kwargs[0]["window_kv"] is None
        assert torch.equal(
            insert_kwargs[0]["cache_kv"].view(torch.uint8),
            _reference_gather(group, expected_kv).view(torch.uint8),
        )
    # Local latent goes to indexer's local path; gathered latent goes to caches.
    assert indexer_seen[0][0] is latent_local
    assert torch.equal(
        indexer_seen[0][1].view(torch.uint8),
        _reference_gather(group, latent_local).view(torch.uint8),
    )
    assert torch.equal(
        comp_inserted[0].view(torch.uint8),
        _reference_gather(group, latent_local).view(torch.uint8),
    )


def test_pcie_router_dbo_small_ag_hook_and_subfloor_threshold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`dbo_small_all_gather` (flashinfer#30 hook) and `dbo_ag_subfloor_bytes`
    activate only under `SM_CONTENDED_DBO` without affecting `SM_FREE` IPC."""
    monkeypatch.setattr(current_platform, "is_rocm", lambda: False)
    ws = 8

    ring = PcieDmaRing.__new__(PcieDmaRing)
    ring.disabled = False
    ring.world_size = ws
    ring.device = torch.device("cpu")
    ring.sharded_min_bytes = 2 << 20
    ring.all_reduce_min_bytes = 0
    ring.max_numel = 16 << 20
    ring.alignment = ws * 128
    ring.curves = {}
    dma_calls: list[int] = []

    def _dma_ag(inp: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
        assert out is not None
        dma_calls.append(inp.nbytes * ws)
        out.copy_(inp.repeat(ws))
        return out

    ring.all_gather = _dma_ag  # type: ignore[method-assign]

    hook_calls: list[int] = []

    class _FakeDboSmallAg:
        def should_use(self, shard, out=None, *, context=None):
            return (
                context is TransportContext.SM_CONTENDED_DBO
                and shard.nbytes * ws >= (64 << 10)
            )

        def all_gather(self, shard, out=None):
            hook_calls.append(shard.nbytes * ws)
            res = shard.repeat(ws, 1)
            if out is not None:
                out.copy_(res)
                return out
            return res

    # 1 MiB total (< 2 MiB DMA floor) and 2 MiB total (>= 2 MiB DMA floor).
    x_1mb = torch.zeros((128, 512), dtype=torch.bfloat16)  # 128 KiB/rank * 8 = 1 MiB
    x_2mb = torch.zeros((256, 512), dtype=torch.bfloat16)  # 256 KiB/rank * 8 = 2 MiB
    x_128kb = torch.zeros((16, 512), dtype=torch.bfloat16)  # 128 KiB total

    # Case 1: flashinfer#30 DBO small-AG hook attached.
    router_hook = PcieCollectiveRouter(ws, ring, dbo_small_all_gather=_FakeDboSmallAg())
    assert router_hook.all_gather(x_1mb, TransportContext.SM_FREE) is None
    assert not hook_calls and not dma_calls

    out_1mb = router_hook.all_gather(x_1mb, TransportContext.SM_CONTENDED_DBO)
    assert out_1mb is not None and out_1mb.shape == (128 * ws, 512)
    assert hook_calls == [1 << 20] and not dma_calls

    # >= 2 MiB bypasses small-AG hook and runs on DMA ring.
    out_2mb = router_hook.all_gather(x_2mb, TransportContext.SM_CONTENDED_DBO)
    assert out_2mb is not None and dma_calls == [2 << 20]
    assert len(hook_calls) == 1

    # Case 2: DBO DMA subfloor configured (`VLLM_AG_PCIE_DMA_DBO_MIN_KB=256`).
    dma_calls.clear()
    router_sub = PcieCollectiveRouter(ws, ring, dbo_ag_subfloor_bytes=256 << 10)
    assert router_sub.all_gather(x_1mb, TransportContext.SM_FREE) is None
    assert router_sub.all_gather(x_128kb, TransportContext.SM_CONTENDED_DBO) is None
    assert router_sub.all_gather(x_1mb, TransportContext.SM_CONTENDED_DBO) is not None
    assert dma_calls == [1 << 20]

    # Verify dma_ring_wins custom subfloor_bytes parameter directly.
    assert dma_ring_wins(
        512 << 10,
        2 << 20,
        None,
        TransportContext.SM_CONTENDED_DBO,
        allow_subfloor=True,
        subfloor_bytes=512 << 10,
    )
    assert not dma_ring_wins(
        256 << 10,
        2 << 20,
        None,
        TransportContext.SM_CONTENDED_DBO,
        allow_subfloor=True,
        subfloor_bytes=512 << 10,
    )


def test_cuda_communicator_wires_dbo_ag_subfloor_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`VLLM_AG_PCIE_DMA_DBO_MIN_KB` populates `pcie.dbo_ag_subfloor_bytes` and
    passes `sharded_subfloor_bytes` to `PcieDmaRing`."""
    from vllm.distributed import parallel_state

    monkeypatch.setattr(envs, "VLLM_ALLREDUCE_INT8_MIN_MB", 0)
    monkeypatch.setattr(envs, "VLLM_AG_RS_PCIE_DMA_MIN_MB", 2)
    monkeypatch.setattr(envs, "VLLM_AG_PCIE_DMA_DBO_MIN_KB", 256)
    monkeypatch.setattr(envs, "VLLM_RS_PCIE_DMA_CODEC", "")
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", False)
    monkeypatch.setattr(envs, "VLLM_ALLREDUCE_USE_SYMM_MEM", False)
    monkeypatch.setattr(envs, "VLLM_ALLREDUCE_USE_FLASHINFER", False)
    monkeypatch.setattr(envs, "VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC", False)
    monkeypatch.setattr(parallel_state, "_ENABLE_CUSTOM_ALL_REDUCE", False)
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(current_platform, "is_rocm", lambda: False)
    monkeypatch.setattr(
        cuda_communicator, "get_current_vllm_config_or_none", lambda: None
    )

    def _fake_base_init(
        self, cpu_group, device, device_group, unique_name, *args, **kwargs
    ):
        self.cpu_group = cpu_group
        self.device_group = device_group
        self.device = device
        self.unique_name = unique_name
        self.ranks = list(range(8))
        self.world_size = 8
        self.rank_in_group = 0
        self.use_all2all = False
        self.all2all_manager = None

    monkeypatch.setattr(
        cuda_communicator.DeviceCommunicatorBase, "__init__", _fake_base_init
    )
    monkeypatch.setattr(
        "vllm.distributed.device_communicators.pynccl.PyNcclCommunicator",
        Mock(return_value=Mock(disabled=False)),
    )
    ring_ctor = Mock(
        return_value=Mock(
            disabled=False, all_reduce_min_bytes=0, sharded_min_bytes=2 << 20
        )
    )
    monkeypatch.setattr(pcie_dma_ring, "PcieDmaRing", ring_ctor)

    comm = cuda_communicator.CudaCommunicator(
        cpu_group=object(),
        device=torch.device("cuda:0"),
        device_group=object(),
        unique_name="tp:0",
    )
    assert comm.pcie.dbo_ag_subfloor_bytes == 256 << 10
    assert ring_ctor.call_args.kwargs["sharded_subfloor_bytes"] == 256 << 10


def test_resolve_pcie_dma_dbo_ag_subfloor_bytes_defaults_and_overrides() -> None:
    """DBO AG subfloor defaults to 256 KiB when `sharded_min_bytes > 0`,
    returns 0 when sharded DMA is disabled (Decode) or explicitly set to 0,
    and clamps explicit KiB overrides to `sharded_min_bytes`."""
    resolve = pcie_dma_ring.resolve_pcie_dma_dbo_ag_subfloor_bytes
    assert resolve(0, 2 << 20, dbo_min_kb_is_set=False) == 256 << 10
    assert resolve(0, 2 << 20, dbo_min_kb_is_set=True) == 0
    assert resolve(512, 2 << 20, dbo_min_kb_is_set=True) == 512 << 10
    assert resolve(4096, 2 << 20, dbo_min_kb_is_set=True) == 2 << 20
    assert resolve(0, 0, dbo_min_kb_is_set=False) == 0
    assert resolve(256, 0, dbo_min_kb_is_set=True) == 0
    with pytest.raises(ValueError, match="VLLM_AG_PCIE_DMA_DBO_MIN_KB"):
        resolve(-1, 2 << 20, dbo_min_kb_is_set=True)


@pytest.mark.parametrize(
    ("env_val", "expected_subfloor"),
    [
        (None, 256 << 10),
        ("0", 0),
        ("512", 512 << 10),
    ],
)
def test_cuda_communicator_default_dbo_ag_subfloor_on_tp_and_tpc(
    monkeypatch: pytest.MonkeyPatch,
    env_val: str | None,
    expected_subfloor: int,
) -> None:
    """When `VLLM_AG_RS_PCIE_DMA_MIN_MB > 0`, both `tp` and `tpc` enable the
    default 256 KiB DBO AG subfloor automatically unless explicitly set to 0,
    routing 1 MiB token-parallel SWA window gathers to `PcieDmaRing` under DBO."""
    from vllm.distributed import parallel_state

    if env_val is None:
        monkeypatch.delenv("VLLM_AG_PCIE_DMA_DBO_MIN_KB", raising=False)
    else:
        monkeypatch.setenv("VLLM_AG_PCIE_DMA_DBO_MIN_KB", env_val)
    monkeypatch.setenv("VLLM_AG_RS_PCIE_DMA_MIN_MB", "2")
    monkeypatch.setenv("VLLM_ALLREDUCE_INT8_MIN_MB", "0")
    monkeypatch.setenv("VLLM_AR_PCIE_DMA_MIN_MB", "0")
    monkeypatch.setenv("VLLM_RS_PCIE_DMA_CODEC", "i8_ring")
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "0")
    monkeypatch.setattr(envs, "VLLM_ALLREDUCE_USE_SYMM_MEM", False)
    monkeypatch.setattr(envs, "VLLM_ALLREDUCE_USE_FLASHINFER", False)
    monkeypatch.setattr(envs, "VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC", False)
    monkeypatch.setattr(parallel_state, "_ENABLE_CUSTOM_ALL_REDUCE", False)
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(current_platform, "is_rocm", lambda: False)
    monkeypatch.setattr(
        cuda_communicator, "get_current_vllm_config_or_none", lambda: None
    )

    def _fake_base_init(
        self, cpu_group, device, device_group, unique_name, *args, **kwargs
    ):
        self.cpu_group = cpu_group
        self.device_group = device_group
        self.device = device
        self.unique_name = unique_name
        self.ranks = list(range(8))
        self.world_size = 8
        self.rank_in_group = 0
        self.use_all2all = False
        self.all2all_manager = None

    monkeypatch.setattr(
        cuda_communicator.DeviceCommunicatorBase, "__init__", _fake_base_init
    )
    monkeypatch.setattr(
        "vllm.distributed.device_communicators.pynccl.PyNcclCommunicator",
        Mock(return_value=Mock(disabled=False)),
    )
    ring_mock = Mock(disabled=False, all_reduce_min_bytes=0, sharded_min_bytes=2 << 20)
    ring_ctor = Mock(return_value=ring_mock)
    monkeypatch.setattr(pcie_dma_ring, "PcieDmaRing", ring_ctor)

    tp_comm = cuda_communicator.CudaCommunicator(
        cpu_group=object(),
        device=torch.device("cuda:0"),
        device_group=object(),
        unique_name="tp:0",
    )
    assert tp_comm.pcie.dbo_ag_subfloor_bytes == expected_subfloor
    if expected_subfloor > 0:
        assert ring_ctor.call_args.kwargs["sharded_subfloor_bytes"] == expected_subfloor
    else:
        assert "sharded_subfloor_bytes" not in ring_ctor.call_args.kwargs

    monkeypatch.setattr(
        parallel_state,
        "_TP",
        SimpleNamespace(device_communicator=tp_comm, ranks=tp_comm.ranks),
    )
    tpc_comm = cuda_communicator.CudaCommunicator(
        cpu_group=object(),
        device=torch.device("cuda:0"),
        device_group=object(),
        unique_name="tpc:0",
    )
    assert tpc_comm.pcie_dma_ring is ring_mock
    assert tpc_comm.pcie.dbo_ag_subfloor_bytes == expected_subfloor


def test_all_gather_coalesced_rows_aligned_fast_path_and_unaligned_offset() -> None:
    """16-byte aligned payloads use the int64 vectorized fast path while
    unaligned storage offsets fall back cleanly to byte packing."""
    group = _FakeGroup(8)
    # Exact boundary_cache shapes: local_res [16, 4, 64] bf16 + local_pm [16, 4] fp32
    res = torch.randn((16, 4, 64), dtype=torch.bfloat16)
    pm = torch.randn((16, 4), dtype=torch.float32)
    out_res, out_pm = all_gather_coalesced_rows(group, (res, pm))
    assert len(group.calls) == 1
    assert group.calls[0].dtype == torch.bfloat16
    assert torch.equal(
        out_res.view(torch.uint8), _reference_gather(group, res).view(torch.uint8)
    )
    assert torch.equal(
        out_pm.view(torch.uint8), _reference_gather(group, pm).view(torch.uint8)
    )

    # Contiguous slice with non-8-byte storage offset (2-byte offset in bf16).
    group.calls.clear()
    base = torch.randn(34, dtype=torch.bfloat16)
    shifted = base[1:33].view(4, 8)  # 64 bytes (16B-aligned), 2B storage offset
    assert shifted.is_contiguous() and (shifted.storage_offset() * 2) % 8 != 0
    out_s, out_pm2 = all_gather_coalesced_rows(group, (shifted, pm))
    assert len(group.calls) == 1
    assert torch.equal(
        out_s.view(torch.uint8), _reference_gather(group, shifted).view(torch.uint8)
    )
    assert torch.equal(
        out_pm2.view(torch.uint8), _reference_gather(group, pm).view(torch.uint8)
    )


@pytest.mark.parametrize("dbo_mode", [True, False])
def test_prepare_and_attn_coalesces_stateful_prev_rows_with_window_kv(
    monkeypatch: pytest.MonkeyPatch, dbo_mode: bool
) -> None:
    """On ratio-2 stateful compressor layers, `_prepare_and_attn` coalesces
    `local_prev_rows` with `window_kv` into one collective (eliminating the
    tiny sub-256 KiB `prev_rows` gather) and gathers `latent` directly."""
    from contextlib import contextmanager

    ws = 8
    group = _FakeGroup(ws)
    kv_local = torch.randn((64, 512), dtype=torch.bfloat16)
    kv_score_local = torch.randn((64, 1024), dtype=torch.float32)
    latent_local = torch.randn((64, 512), dtype=torch.bfloat16)
    export_rows = torch.arange(0, 32, dtype=torch.int64)
    gather_tokens = torch.tensor([15, 63], dtype=torch.int64)
    cache_positions = torch.arange(64 * ws, dtype=torch.int64)

    events: list[str] = []

    @contextmanager
    def _track_slot(enabled: bool = True, schedule: str = "all-reduce-overlap"):
        if enabled:
            events.append("enter_slot")
        try:
            yield
        finally:
            if enabled:
                events.append("exit_slot")

    class _Ratio2Compressor:
        state_cache = SimpleNamespace(prefix="comp_state")
        cp_group = group

        def __init__(self) -> None:
            self.seen_prev_rows: torch.Tensor | None = None
            self.inserted: list[torch.Tensor] = []

        def local_prev_rows(self, kv_score: torch.Tensor) -> torch.Tensor:
            return kv_score[gather_tokens]

        def gather_prev_rows(self, kv_score: torch.Tensor) -> torch.Tensor:
            raise AssertionError("should coalesce local_prev_rows instead")

        def __call__(self, kv_score, positions, prev_rows=None):
            events.append("compressor_local")
            self.seen_prev_rows = prev_rows
            return latent_local

        def insert_cache(self, latent, positions, rotary_emb):
            self.inserted.append(latent)

    comp = _Ratio2Compressor()
    attn = object.__new__(_StubAttention)
    attn.use_pcp = True
    attn.cp_group = group  # type: ignore[assignment]
    attn.aux_stream_list = None
    attn.ln_events = [None] * 4  # type: ignore[list-item]
    attn.n_local_heads = 2
    attn.head_dim = 512
    attn.rotary_emb = SimpleNamespace(cos_sin_cache=torch.ones((128, 32)))  # type: ignore[assignment]
    attn.indexer_rotary_emb = attn.rotary_emb
    attn.swa_cache_layer = SimpleNamespace(prefix="swa")  # type: ignore[assignment]
    attn.compressor = comp  # type: ignore[assignment]
    attn.indexer = None

    def _fake_wq_b(qr: object, qr_scale: torch.Tensor | None = None) -> torch.Tensor:
        return torch.zeros((64, 1024), dtype=torch.bfloat16)

    attn._wq_b_proj = _fake_wq_b  # type: ignore[method-assign]
    insert_kwargs: list[dict] = []

    def _fake_insert(q, kv, positions, attn_metadata, window_kv=None, cache_kv=None):
        insert_kwargs.append({"window_kv": window_kv, "cache_kv": cache_kv})
        return q

    attn._fused_qnorm_rope_kv_insert = _fake_insert  # type: ignore[method-assign]
    attn._sparse_indexer_and_attn = lambda *args: None  # type: ignore[method-assign]

    swa_meta = SimpleNamespace(
        cache_positions=cache_positions,
        token_parallel_rows=(export_rows, None, None),
    )
    monkeypatch.setattr(
        attn_mod,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata={"swa": swa_meta}),
    )
    monkeypatch.setattr(attn_mod, "dbo_should_serialize_comm", lambda: dbo_mode)
    monkeypatch.setattr(attn_mod, "dbo_in_handoff_slot", lambda: False)
    monkeypatch.setattr(attn_mod, "dbo_handoff_slot", _track_slot)

    attn._prepare_and_attn(
        torch.zeros((64, 512), dtype=torch.bfloat16),
        torch.zeros((64, 512), dtype=torch.bfloat16),
        kv_local,
        None,
        kv_score_local,
        torch.zeros((64, 4), dtype=torch.bfloat16),
        torch.arange(64, dtype=torch.int64),
        torch.zeros((64, 2, 512), dtype=torch.bfloat16),
    )

    # Exactly 2 gathers: (local_prev + window_kv) coalesced, then direct latent.
    assert len(group.calls) == 2
    expected_prev = kv_score_local[gather_tokens]
    expected_win = kv_local.index_select(0, export_rows)
    assert group.calls[0].nbytes == expected_prev.nbytes + expected_win.nbytes
    assert group.calls[1].shape == latent_local.shape
    assert comp.seen_prev_rows is not None
    assert torch.equal(
        comp.seen_prev_rows.view(torch.uint8),
        _reference_gather(group, expected_prev).view(torch.uint8),
    )
    assert torch.equal(
        insert_kwargs[0]["window_kv"].view(torch.uint8),
        _reference_gather(group, expected_win).view(torch.uint8),
    )
    assert torch.equal(
        comp.inserted[0].view(torch.uint8),
        _reference_gather(group, latent_local).view(torch.uint8),
    )
    if dbo_mode:
        assert events == [
            "enter_slot",
            "exit_slot",
            "compressor_local",
            "enter_slot",
            "exit_slot",
        ]


def test_uniform_all_gather_applies_dbo_subfloor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`UniformAllGather` (`pcie_all_gatherv.py`) honors `dbo_ag_subfloor_bytes`
    under `SM_CONTENDED_DBO` for single and packed multi-tensor gathers."""
    from vllm.distributed.device_communicators.pcie_all_gatherv import UniformAllGather

    monkeypatch.setattr(current_platform, "is_rocm", lambda: False)
    ws = 8
    ring = PcieDmaRing.__new__(PcieDmaRing)
    ring.disabled = False
    ring.world_size = ws
    ring.device = torch.device("cpu")
    ring.sharded_min_bytes = 2 << 20
    ring.all_reduce_min_bytes = 0
    ring.max_numel = 16 << 20
    ring.alignment = ws * 128
    ring.curves = {}
    dma_calls: list[int] = []

    def _dma_ag(inp: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
        assert out is not None
        dma_calls.append(inp.nbytes * ws)
        out.copy_(inp.repeat(ws))
        return out

    ring.all_gather = _dma_ag  # type: ignore[method-assign]
    fallback = Mock(side_effect=AssertionError("should not hit NCCL fallback"))
    router = PcieCollectiveRouter(ws, ring, dbo_ag_subfloor_bytes=256 << 10)
    gatherer = UniformAllGather(router, fallback, world_size=ws)

    # Two sub-2MiB tensors (256 KiB each gathered) -> packed 512 KiB >= 256 KiB.
    a = torch.randn((32, 512), dtype=torch.bfloat16)
    b = torch.randn((32, 512), dtype=torch.bfloat16)
    outs = gatherer.gather([a, b], TransportContext.SM_CONTENDED_DBO)
    assert len(outs) == 2
    assert dma_calls == [512 << 10]
    fallback.assert_not_called()


def test_cuda_communicator_tpc_init_shares_tp_pcie_ipc_and_dma(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`CudaCommunicator(..., unique_name='tpc:0')` shares both TP's FlashInfer
    PCIe IPC workspaces and TP's `PcieDmaRing` without taking ownership."""
    from vllm.distributed import parallel_state

    tp_ar = Mock(disabled=False)
    tp_ag = Mock(disabled=False)
    tp_ring = Mock(disabled=False, all_reduce_min_bytes=0, sharded_min_bytes=2 << 20)
    tp_comm = cuda_communicator.CudaCommunicator.__new__(
        cuda_communicator.CudaCommunicator
    )
    tp_comm.unique_name = "tp:0"
    tp_comm.ranks = list(range(8))
    tp_comm.rank_in_group = 0
    tp_comm.device = torch.device("cuda:0")
    tp_comm.fi_pcie_ipc_ar_comm = tp_ar
    tp_comm.fi_pcie_ipc_ag_comm = tp_ag
    tp_comm._owns_fi_pcie_ipc_comms = True
    tp_comm.pcie_dma_ring = tp_ring
    tp_comm._owns_pcie_dma_ring = True
    monkeypatch.setattr(
        parallel_state,
        "_TP",
        SimpleNamespace(device_communicator=tp_comm, ranks=tp_comm.ranks),
    )

    monkeypatch.delenv("VLLM_AG_PCIE_DMA_DBO_MIN_KB", raising=False)
    monkeypatch.setenv("VLLM_AG_RS_PCIE_DMA_MIN_MB", "2")
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "0")
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(current_platform, "is_rocm", lambda: False)
    monkeypatch.setattr(
        cuda_communicator, "get_current_vllm_config_or_none", lambda: None
    )

    def _fake_base_init(
        self, cpu_group, device, device_group, unique_name, *args, **kwargs
    ):
        self.cpu_group = cpu_group
        self.device_group = device_group
        self.device = device
        self.unique_name = unique_name
        self.ranks = list(range(8))
        self.world_size = 8
        self.rank_in_group = 0
        self.use_all2all = False
        self.all2all_manager = None

    monkeypatch.setattr(
        cuda_communicator.DeviceCommunicatorBase, "__init__", _fake_base_init
    )
    monkeypatch.setattr(
        "vllm.distributed.device_communicators.pynccl.PyNcclCommunicator",
        Mock(return_value=Mock(disabled=False)),
    )

    tpc = cuda_communicator.CudaCommunicator(
        cpu_group=object(),  # type: ignore[arg-type]
        device=torch.device("cuda:0"),
        device_group=object(),  # type: ignore[arg-type]
        unique_name="tpc:0",
    )
    assert tpc.fi_pcie_ipc_ar_comm is tp_ar
    assert tpc.fi_pcie_ipc_ag_comm is tp_ag
    assert tpc._owns_fi_pcie_ipc_comms is False
    assert tpc.pcie_dma_ring is tp_ring
    assert tpc._owns_pcie_dma_ring is False
    assert tpc.pcie.dbo_ag_subfloor_bytes == 256 << 10

    tpc.destroy()
    tp_ar.destroy.assert_not_called()
    tp_ag.destroy.assert_not_called()
    tp_ring.destroy.assert_not_called()
