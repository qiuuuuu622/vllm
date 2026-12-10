# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The weight-cache loader (`build_model_from_processed_weights`) builds the
model under a meta default device. Construction must not depend on it: the
collective workspaces live on their group's device, and every path a regular
build selects is selected too."""

import functools
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from torch import nn

import vllm.model_executor.layers.attention.mla_attention as mla_attention
import vllm.v1.attention.ops.cp_common as cp_common
import vllm.v1.attention.ops.dcp as dcp

# Stands in for the group's accelerator: the workspaces are allocated on it.
GROUP_DEVICE = torch.device("cpu")
WORLD_SIZE, LOCAL_HEADS, KV_LORA_RANK, ROPE_DIM = 8, 8, 512, 64
BUILDS = ("meta", "regular")


class _SymmMem:
    """`torch.distributed._symmetric_memory` on host memory. Like the CUDA
    backend, it rejects the meta device."""

    def __init__(self) -> None:
        self.devices: list[torch.device] = []

    def empty(self, shape, *, device, dtype):
        device = torch.device(device)
        self.devices.append(device)
        if device.type == "meta":
            raise RuntimeError("SymmetricMemory does not support device type meta")
        return torch.zeros(shape, dtype=dtype, device=device)

    def rendezvous(self, storage, group_name):
        return SimpleNamespace(
            barrier=lambda: None,
            get_buffer=lambda peer, shape, dtype, offset: storage,
        )


class _ProcessGroup:
    group_name = "dcp"

    def size(self) -> int:
        return WORLD_SIZE

    def rank(self) -> int:
        return 0


class _DCPGroup:
    """The DCP `GroupCoordinator`; hashable, as the workspace caches key on it."""

    world_size = WORLD_SIZE
    rank_in_group = 0
    cpu_group = None
    unique_name = "dcp:0"

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.device_group = _ProcessGroup()


def _build_manager(build: str) -> dcp.MLADCPManager:
    """A manager built as the MLA layers build it: on the DCP group's device."""
    config = MagicMock()
    config.parallel_config.num_ubatches = 1
    config.parallel_config.dcp_comm_backend = "a2a"
    config.scheduler_config.max_num_batched_tokens = 16
    config.scheduler_config.max_num_seqs = 4
    config.num_speculative_tokens = 0
    config.speculative_config = None
    config.compilation_config.max_cudagraph_capture_size = 0
    config.kernel_config.enable_jit_warmup = False
    with torch.device("meta" if build == "meta" else GROUP_DEVICE):
        return dcp.MLADCPManager(
            vllm_config=config,
            device=dcp.get_dcp_group().device,
            num_heads=LOCAL_HEADS,
            query_head_dim=KV_LORA_RANK + ROPE_DIM,
            output_head_dim=KV_LORA_RANK,
            query_dtype=torch.bfloat16,
            output_dtype=torch.bfloat16,
            padded_num_heads=None,
            is_lse_base_on_e=True,
            use_pcp=False,
        )


def _tensors(workspace: object) -> list[torch.Tensor]:
    return [v for v in vars(workspace).values() if isinstance(v, torch.Tensor)]


@pytest.fixture
def symm_mem(monkeypatch):
    fake = _SymmMem()
    monkeypatch.setattr(cp_common, "symm_mem", fake)
    monkeypatch.setattr(
        cp_common.DirectCPWorkspace,
        "_multicast_ptrs",
        lambda self, storage: [storage.data_ptr()] * self.num_ubatches,
    )
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda *args: None)
    monkeypatch.setattr(dcp, "direct_cp_enabled", lambda *args: True)
    monkeypatch.setattr(dcp, "direct_cp_multicast_enabled", lambda *args: True)
    # As on SM100: the CuTe DSL combine kernels with their counters.
    monkeypatch.setattr(dcp, "_use_cutedsl_direct_a2a", lambda *args: True)
    yield fake
    dcp.get_direct_dcp_a2a_workspace.cache_clear()
    dcp.get_direct_dcp_q_gather_workspace.cache_clear()


def test_mla_layer_hands_the_dcp_group_device_to_the_manager(monkeypatch):
    """A sparse MLA layer built on meta (the K3.1 DSA layers) gives the DCP
    manager the DCP group's device, not that of its `kv_b_proj` weight."""
    group = _DCPGroup(GROUP_DEVICE)
    monkeypatch.setattr(mla_attention, "get_dcp_group", lambda: group)
    vllm_config = MagicMock()
    vllm_config.parallel_config.prefill_context_parallel_size = 1
    vllm_config.compilation_config.static_forward_context = {}
    vllm_config.kernel_config.enable_jit_warmup = False
    monkeypatch.setattr(mla_attention, "get_current_vllm_config", lambda: vllm_config)
    monkeypatch.setattr(mla_attention, "_init_kv_cache_quant", lambda *args: None)
    for name in ("QuantFP8", "_DecodeConcatQuantFP8"):
        monkeypatch.setattr(mla_attention, name, MagicMock())
    manager_cls = MagicMock()
    monkeypatch.setattr(mla_attention, "MLADCPManager", manager_cls)
    impl = SimpleNamespace(
        dcp_world_size=WORLD_SIZE,
        is_sparse=True,
        supports_dense_mha_prefill=False,
        supports_quant_query_input=False,
        lse_base_on_e=True,
        q_pad_num_heads=None,
    )
    backend = SimpleNamespace(
        is_mla=lambda: True,
        get_name=lambda: "FLASHINFER_MLA_SPARSE",
        get_impl_cls=lambda: lambda **kwargs: impl,
    )

    with torch.device("meta"):
        mla_attention.MLAAttention(
            num_heads=LOCAL_HEADS,
            scale=1.0,
            qk_nope_head_dim=128,
            qk_rope_head_dim=ROPE_DIM,
            v_head_dim=128,
            q_lora_rank=32,
            kv_lora_rank=KV_LORA_RANK,
            kv_b_proj=nn.Linear(KV_LORA_RANK, LOCAL_HEADS * 256, bias=False),
            prefix="model.layers.3.self_attn.mla_attn",
            attn_backend=backend,
            use_sparse=True,
        )

    assert manager_cls.call_args.kwargs["device"] == group.device


def test_dcp_workspaces_live_on_the_group_device(monkeypatch, symm_mem):
    """The direct A2A combine and query gather put every buffer (symmetric
    storage, peer pointers, epochs, CuTe DSL counters) on the DCP group's
    device, and a meta build selects them as a regular build does."""
    monkeypatch.setattr(dcp, "get_dcp_group", lambda: _DCPGroup(GROUP_DEVICE))
    paths = {}
    for build in BUILDS:
        symm_mem.devices.clear()
        manager = _build_manager(build)
        a2a = manager.direct_a2a
        assert a2a is not None and a2a.cutedsl_counters is not None
        assert isinstance(manager.combine, functools.partial)
        assert manager.combine.func == manager._direct_workspace_combine
        assert isinstance(manager.query_gather, functools.partial)
        assert manager.query_gather.func == manager._direct_workspace_query_gather
        gather = manager.query_gather.args[0]
        assert isinstance(gather, dcp.DirectDCPQGatherWorkspace)

        assert symm_mem.devices == [GROUP_DEVICE] * 5
        for tensor in _tensors(a2a) + _tensors(gather):
            assert tensor.device == GROUP_DEVICE
        paths[build] = (
            a2a.max_num_tokens,
            manager.direct_query_gather_max_tokens,
            manager.v_up_proj_combine,
            manager.b12x_dcp_a2a,
        )
    assert paths["meta"] == paths["regular"]


def test_rocm_mailbox_gate_reads_the_group_device(monkeypatch):
    """Without a direct workspace the A2A combine pre-allocates the ROCm
    mailboxes when the DCP group's device is an accelerator; a meta build
    allocates them as a regular build does instead of skipping them."""
    group = _DCPGroup(torch.device("cuda", 0))
    monkeypatch.setattr(dcp, "get_dcp_group", lambda: group)
    for name in (
        "get_direct_dcp_a2a_workspace",
        "get_direct_dcp_q_gather_workspace",
        "get_b12x_pcie_dcp_a2a",
    ):
        monkeypatch.setattr(dcp, name, lambda *args, **kwargs: None)
    mailboxes: list[tuple[torch.device, int]] = []
    monkeypatch.setattr(
        dcp,
        "get_rocm_dcp_mailbox_workspace",
        lambda _group, device, **kwargs: mailboxes.append((device, kwargs["head_dim"])),
    )
    calls = {}
    for build in BUILDS:
        mailboxes.clear()
        _build_manager(build)
        calls[build] = list(mailboxes)
    assert calls["meta"] == calls["regular"] == [(group.device, KV_LORA_RANK)]


def test_kda_projection_overlap_is_selected_on_the_bound_weights(monkeypatch):
    """Built on meta, the KDA projections are not accelerator tensors and the
    constructor leaves the TP8 projection overlap off; the language model's
    post-load hook selects again once the weights are bound, as a regular
    build selects it in the constructor."""
    from vllm.models.kimi_k3.nvidia import low_latency_gemm as llg
    from vllm.models.kimi_k3.nvidia.kda import KimiK3DeltaAttention
    from vllm.models.kimi_k3.nvidia.model import KimiLinearForCausalLM

    # The overlap's warmups compile CuTe DSL kernels.
    kda_skinny_gemm = MagicMock()
    monkeypatch.setitem(
        sys.modules,
        "vllm.models.kimi_k3.nvidia.ops.cute_dsl.kda_skinny_gemm",
        SimpleNamespace(kda_skinny_gemm=kda_skinny_gemm),
    )
    monkeypatch.setattr(llg, "shape_dynamic_skinny_gemm", MagicMock())
    monkeypatch.setattr(llg, "_low_latency_table", lambda: {})

    def projection(*shape: int) -> SimpleNamespace:
        return SimpleNamespace(
            quant_method=llg.KimiK3LowLatencyLinearMethod({}, {}),
            weight=torch.empty(shape, dtype=torch.bfloat16),
        )

    with torch.device("meta"):
        attn = object.__new__(KimiK3DeltaAttention)
        nn.Module.__init__(attn)
        attn.tp_size = 8
        attn.in_proj_qkvgfab = projection(llg._KDA_PACKED_SIZE, 7168)
        attn.f_b_proj = projection(1536, 128)
    attn._projection_aux_stream = object()
    attn._projection_events = (object(), object())
    attn._projection_overlap_max_tokens = 0
    language_model = nn.Module()
    language_model.model = nn.Module()
    language_model.model.attn = attn
    language_model.model_config = SimpleNamespace(dtype=torch.bfloat16)
    language_model.specialized_decode_config = object()
    language_model.specialized_decode = None

    llg.enable_kimi_k3_low_latency_gemm(language_model, torch.bfloat16)
    assert attn._projection_overlap_max_tokens == 0

    # The loader binds the processed accelerator weights, then runs the hooks.
    for proj in (attn.in_proj_qkvgfab, attn.f_b_proj):
        proj.weight = SimpleNamespace(
            shape=proj.weight.shape,
            dtype=proj.weight.dtype,
            is_cuda=True,
            is_contiguous=lambda: True,
        )
    KimiLinearForCausalLM.process_weights_after_loading(language_model)

    assert attn._projection_overlap_max_tokens == max(llg.KDA_QKVG_CONFIGS)
    kda_skinny_gemm.request_warmup.assert_called_once()


def test_drafter_mailboxes_take_the_tp_group_device(monkeypatch):
    """The DSpark drafter's mailboxes take the TP group's device, not that of
    the drafter's first parameter."""
    pytest.importorskip("cutlass", reason="drafter/comm.py imports CuTe DSL")
    from vllm.models.kimi_k3.nvidia.specialized_decode.drafter import comm

    devices: list[torch.device] = []

    def drafter_comm(group, device, tp, rank, vocab_shard):
        devices.append(device)
        return "mailboxes"

    monkeypatch.setattr(comm, "DrafterComm", drafter_comm)
    with torch.device("meta"):
        drafter = nn.Linear(8, 8)
    drafter.config = SimpleNamespace(draft_vocab_size=None, vocab_size=163840)
    tp_group = SimpleNamespace(
        world_size=WORLD_SIZE,
        rank_in_group=0,
        device=GROUP_DEVICE,
        device_group=_ProcessGroup(),
    )

    assert comm.build(drafter, tp_group) == "mailboxes"
    assert devices == [GROUP_DEVICE]
