# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for heterogeneous-TP hybrid MLA + KDA NIXL KV transfer.

Covers GLM-5.3-Flash disaggregated topologies:
  - P(PP4xTP1) -> D(PP1xTP4) and P(PP4xTP1) -> D(PP1xTP2)
  - Both SD `(conv_rows, 3 * local_proj)` and DS `(3 * local_proj, conv_rows)`
    conv-state layouts
  - Exact `[Q_r, K_r, V_r]` conv-state sub-projection slicing and head-sharded
    recurrent SSM state slicing
  - Replicated MLA pages overlaid on KDA tensors with mismatched PP/D overlays
  - Heterogeneous `physical_blocks_per_logical` (HMA unified page sizing)
  - PP stages holding zero SSM layers (MLA-only stage)
  - Homogeneous TP (`tp_p == tp_d`) regression and Push mode (`WRITE`)
"""

import ctypes
from unittest.mock import MagicMock, patch

import msgspec
import numpy as np
import pytest
import torch

from vllm.config import set_current_vllm_config
from vllm.distributed.kv_transfer.kv_connector.v1.nixl import base_worker as bw
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    NixlAgentMetadata,
    NixlConnectorMetadata,
    compute_nixl_compatibility_hash,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.pull_worker import (
    NixlPullConnectorWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.push_worker import (
    NixlPushConnectorWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.ssm_conv_transfer_utils import (
    derive_mamba_conv_split,
)
from vllm.model_executor.layers.mamba.mamba_utils import get_conv_state_layout
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    MambaManager,
)
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheGroup,
    KVCacheTensor,
    MambaSpec,
    MLAAttentionSpec,
)

from .utils import create_vllm_config, expand_strided_descs, gdn_spec


@pytest.fixture(autouse=True)
def _reset_conv_state_layout_cache():
    get_conv_state_layout.cache_clear()
    yield
    get_conv_state_layout.cache_clear()


class _RecordingNixl:
    """In-memory NIXL wrapper stub recording descriptors and transfers."""

    def __init__(self, *args, **kwargs):
        self.dlists: dict[int, np.ndarray] = {}
        self.xfers: list[tuple[str, int, np.ndarray, int, np.ndarray]] = []
        self.sent_notifs: list[tuple[str, bytes | None]] = []
        self._next_handle = 1
        self._next_agent = 1

    def get_reg_descs(self, caches_data, mem_type):
        return caches_data

    def register_memory(self, descs, backends=None):
        pass

    def deregister_memory(self, descs):
        pass

    def get_agent_metadata(self):
        return b"agent-meta"

    def get_xfer_descs(self, blocks_data, mem_type):
        return blocks_data

    def prep_xfer_dlist(self, agent, descs, mem_type=None):
        handle = self._next_handle
        self._next_handle += 1
        arr = np.asarray(descs, dtype=np.uint64).reshape(-1, 5)
        self.dlists[handle] = (
            expand_strided_descs(arr) if len(arr) else np.empty((0, 3), dtype=np.uint64)
        )
        return handle

    def add_remote_agent(self, metadata):
        name = f"remote-agent-{self._next_agent}"
        self._next_agent += 1
        return name

    def make_prepped_xfer(
        self, op, local_handle, local_ids, remote_handle, remote_ids, notif_msg=None
    ):
        handle = self._next_handle
        self._next_handle += 1
        self.xfers.append(
            (
                op,
                local_handle,
                np.asarray(local_ids, dtype=np.int64),
                remote_handle,
                np.asarray(remote_ids, dtype=np.int64),
            )
        )
        return handle

    def transfer(self, handle):
        pass

    def check_xfer_state(self, handle):
        return "DONE"

    def get_xfer_telemetry(self, handle):
        return MagicMock(xferDuration=1.0, postDuration=1.0, totalBytes=1, descCount=1)

    def release_xfer_handle(self, handle):
        pass

    def release_dlist_handle(self, handle):
        pass

    def send_notif(self, agent, notif_msg=None):
        self.sent_notifs.append((agent, notif_msg))

    def get_new_notifs(self):
        return {}

    def remove_remote_agent(self, agent):
        pass


def _execute_recorded_xfers(nixl: _RecordingNixl) -> int:
    """Replay recorded READ/WRITE transfers directly in process memory."""
    total_bytes = 0
    for op, local_handle, local_ids, remote_handle, remote_ids in nixl.xfers:
        assert len(local_ids) == len(remote_ids)
        local_rows = nixl.dlists[local_handle]
        remote_rows = nixl.dlists[remote_handle]
        for lid, rid in zip(local_ids, remote_ids, strict=True):
            la, ll = int(local_rows[lid, 0]), int(local_rows[lid, 1])
            ra, rl = int(remote_rows[rid, 0]), int(remote_rows[rid, 1])
            assert ll == rl, f"descriptor length mismatch: local={ll}, remote={rl}"
            if op == "READ":
                ctypes.memmove(la, ra, ll)
            elif op == "WRITE":
                ctypes.memmove(ra, la, ll)
            else:
                raise AssertionError(f"Unexpected op {op!r}")
            total_bytes += ll
    return total_bytes


def _kda_spec(
    *,
    block_size: int,
    tp_size: int,
    conv_layout: str,
    global_heads: int = 8,
    head_dim: int = 4,
    conv_rows: int = 3,
    conv_dtype: torch.dtype = torch.bfloat16,
    ssm_dtype: torch.dtype = torch.float32,
    page_size_padded: int | None = None,
) -> MambaSpec:
    local_heads = global_heads // tp_size
    local_proj = local_heads * head_dim
    conv_dim = 3 * local_proj  # [Q_local | K_local | V_local]
    conv_shape = (conv_dim, conv_rows) if conv_layout == "DS" else (conv_rows, conv_dim)
    return gdn_spec(
        conv_dim=0 if conv_layout == "DS" else 1,
        block_size=block_size,
        shapes=(conv_shape, (local_heads, head_dim, head_dim)),
        dtypes=(conv_dtype, ssm_dtype),
        page_size_padded=page_size_padded,
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )


def _unpack_kda_views(
    raw_bytes: torch.Tensor,
    spec: MambaSpec,
    num_logical_blocks: int,
    logical_page_bytes: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Slice a raw flat byte tensor into `(conv_state, recurrent_state)` views."""
    pages = raw_bytes.view(num_logical_blocks, logical_page_bytes)
    conv_shape, ssm_shape = spec.shapes
    conv_dtype, ssm_dtype = spec.dtypes
    conv_bytes = (
        int(np.prod(conv_shape)) * torch.empty((), dtype=conv_dtype).element_size()
    )
    ssm_bytes = (
        int(np.prod(ssm_shape)) * torch.empty((), dtype=ssm_dtype).element_size()
    )
    conv = pages[:, :conv_bytes].contiguous().view(conv_dtype).view(-1, *conv_shape)
    ssm = (
        pages[:, conv_bytes : conv_bytes + ssm_bytes]
        .contiguous()
        .view(ssm_dtype)
        .view(-1, *ssm_shape)
    )
    return conv, ssm


def _build_hybrid_mla_kda_worker(
    *,
    engine_id: str,
    tp_rank: int,
    tp_size: int,
    pp_size: int,
    mla_layers: list[str],
    kda_layers: list[str],
    mla_spec: MLAAttentionSpec,
    kda_spec: MambaSpec,
    kernel_block_size: int,
    num_logical_blocks: int,
    conv_layout: str,
    worker_cls: type[bw.NixlBaseConnectorWorker] = NixlPullConnectorWorker,
    kv_role: str = "kv_consumer",
) -> tuple[bw.NixlBaseConnectorWorker, dict[str, torch.Tensor]]:
    """Build a NIXL worker with HMA overlaid `[MLA, KDA]` + KDA-only tensors."""
    local_block_size = mla_spec.block_size
    assert local_block_size % kernel_block_size == 0
    ppl = local_block_size // kernel_block_size
    unified_page = mla_spec.page_size_bytes
    assert kda_spec.page_size_bytes == unified_page
    kernel_page = unified_page // ppl

    groups = [
        KVCacheGroup(
            dict.fromkeys(mla_layers, mla_spec),
            FullAttentionManager.config(),
            local_block_size,
            unprojected_specs=(mla_spec,),
        ),
        KVCacheGroup(
            dict.fromkeys(kda_layers, kda_spec),
            MambaManager.config(num_speculative_blocks=0),
            local_block_size,
            unprojected_specs=(kda_spec,),
        ),
    ]

    # Overlay MLA layers onto the first len(mla_layers) KDA tensors (identical
    # to vLLM HMA tensor unification on GLM-5.3-Flash: 11 MLA overlaid onto
    # 11 of 34 KDA tensors, remaining 23 KDA layers in KDA-only tensors).
    num_tensors = max(len(mla_layers), len(kda_layers))
    tensors_2d = [
        torch.zeros(num_logical_blocks * ppl, kernel_page, dtype=torch.uint8)
        for _ in range(num_tensors)
    ]
    kv_tensors: list[KVCacheTensor] = []
    caches: dict[str, torch.Tensor] = {}
    layer_stride = num_logical_blocks * unified_page
    # MLA caches are [B, 1, N, C] kernel blocks; KDA caches are [B, 1, 1, C]
    # state blocks, one per logical block.
    state_bytes = kda_spec.state_content_size_bytes
    for idx in range(num_tensors):
        members: list[str] = []
        if idx < len(mla_layers):
            name = mla_layers[idx]
            members.append(name)
            caches[name] = tensors_2d[idx].view(
                num_logical_blocks * ppl, 1, kernel_block_size, -1
            )
        if idx < len(kda_layers):
            name = kda_layers[idx]
            members.append(name)
            caches[name] = (
                tensors_2d[idx]
                .view(-1)
                .as_strided(
                    (num_logical_blocks, 1, 1, state_bytes),
                    (unified_page, state_bytes, state_bytes, 1),
                )
            )
        kv_tensors.append(
            KVCacheTensor(
                size=layer_stride,
                layers=members,
                layer_stride=layer_stride,
                block_stride=unified_page,
            )
        )

    kv_cache_config = KVCacheConfig(
        num_blocks=num_logical_blocks,
        kv_cache_tensors=kv_tensors,
        kv_cache_groups=groups,
    )
    vllm_config = create_vllm_config(block_size=local_block_size, kv_role=kv_role)
    vllm_config.cache_config.enable_prefix_caching = False
    vllm_config.scheduler_config.disable_hybrid_kv_cache_manager = False
    assert vllm_config.kv_transfer_config is not None
    vllm_config.kv_transfer_config.kv_buffer_device = "cuda"
    vllm_config.parallel_config.tensor_parallel_size = tp_size
    vllm_config.parallel_config.pipeline_parallel_size = pp_size

    fake_backend = MagicMock()
    fake_backend.get_supported_kernel_block_sizes.return_value = [kernel_block_size]
    fake_backend.get_name.return_value = "FLASHMLA"
    fake_backend.get_kv_transfer_name.return_value = "FLASHMLA"
    fake_backend.full_cls_name.return_value = "fake.FLASHMLA"
    fake_platform = MagicMock(device_type="cuda")
    fake_platform.get_nixl_memory_type.return_value = "VRAM"

    with (
        patch.object(bw, "NixlWrapper", _RecordingNixl),
        patch.object(bw, "get_tensor_model_parallel_rank", return_value=tp_rank),
        patch.object(bw, "get_tensor_model_parallel_world_size", return_value=tp_size),
        patch.object(bw, "get_current_attn_backends", return_value=[fake_backend]),
        patch.object(bw, "current_platform", fake_platform),
        patch(
            "vllm.model_executor.layers.mamba.mamba_utils.get_conv_state_layout",
            return_value=conv_layout,
        ),
        patch("threading.Thread"),
        set_current_vllm_config(vllm_config),
    ):
        worker = worker_cls(vllm_config, engine_id, kv_cache_config)
        worker.use_mla = True
        worker.register_kv_caches(caches)

    raw_by_layer = {
        name: tensors_2d[idx].view(-1)
        for idx in range(num_tensors)
        for name in (
            ([mla_layers[idx]] if idx < len(mla_layers) else [])
            + ([kda_layers[idx]] if idx < len(kda_layers) else [])
        )
    }
    # Keep backing storages alive on the worker for the duration of the test.
    worker._test_tensors = tensors_2d  # type: ignore
    return worker, raw_by_layer


def _decode_agent_meta(worker: bw.NixlBaseConnectorWorker) -> NixlAgentMetadata:
    assert worker.xfer_handshake_metadata is not None
    return msgspec.msgpack.decode(
        worker.xfer_handshake_metadata.agent_metadata_bytes,
        type=NixlAgentMetadata,
    )


def _register_pp_prefill_stages(
    decode: NixlPullConnectorWorker,
    stages: list[bw.NixlBaseConnectorWorker],
    *,
    remote_tp_size: int = 1,
) -> None:
    pp_size = len(stages)
    for pp_rank, stage in enumerate(stages):
        meta = _decode_agent_meta(stage)
        agent = decode.add_remote_agent(
            meta,
            remote_tp_rank=0,
            remote_tp_size=remote_tp_size,
            remote_pp_rank=pp_rank,
            remote_pp_size=pp_size,
        )
        decode._remote_agents[meta.engine_id][(pp_rank, 0)] = agent


@pytest.mark.cpu_test
@pytest.mark.parametrize("conv_layout", ["DS", "SD"])
@pytest.mark.parametrize("decode_tp", [4, 2, 1])
def test_kda_conv_split_offsets_ds_and_sd(monkeypatch, conv_layout, decode_tp):
    """Verify exact GLM-5.3-Flash KDA conv sub-projection offsets in DS and SD."""
    monkeypatch.setenv("VLLM_SSM_CONV_STATE_LAYOUT", conv_layout)
    get_conv_state_layout.cache_clear()

    # GLM-5.3-Flash KDA geometry: 64 global heads, head_dim=128, conv_rows=3, bf16.
    global_heads = 64
    head_dim = 128
    conv_rows = 3
    dtype_bytes = 2
    local_proj = (global_heads // decode_tp) * head_dim  # 2048 at TP4, 4096 at TP2
    full_proj = global_heads * head_dim  # 8192 at TP1

    spec = _kda_spec(
        block_size=64,
        tp_size=decode_tp,
        conv_layout=conv_layout,
        global_heads=global_heads,
        head_dim=head_dim,
        conv_rows=conv_rows,
        conv_dtype=torch.bfloat16,
        ssm_dtype=torch.float32,
    )
    info = derive_mamba_conv_split(spec, require_dim_first=False)
    assert info.dim_first is (conv_layout == "DS")
    assert info.local_proj_dims == (local_proj, local_proj, local_proj)
    assert info.ssm_sizes == (
        3 * local_proj * conv_rows * dtype_bytes,
        (global_heads // decode_tp) * head_dim * head_dim * 4,
    )

    local_offs = info.local_conv_offsets
    if conv_layout == "DS":
        proj_bytes = local_proj * conv_rows * dtype_bytes
        assert local_offs == [
            (0, proj_bytes),
            (proj_bytes, proj_bytes),
            (2 * proj_bytes, proj_bytes),
        ]
        for rank in range(decode_tp):
            full_proj_bytes = full_proj * conv_rows * dtype_bytes
            assert info.remote_conv_offsets(rank, decode_tp) == [
                (p * full_proj_bytes + rank * proj_bytes, proj_bytes) for p in range(3)
            ]
    else:
        assert len(local_offs) == conv_rows * 3
        local_row_bytes = 3 * local_proj * dtype_bytes
        full_row_bytes = 3 * full_proj * dtype_bytes
        proj_row_bytes = local_proj * dtype_bytes
        full_proj_row_bytes = full_proj * dtype_bytes
        expected_local = [
            (row * local_row_bytes + p * proj_row_bytes, proj_row_bytes)
            for row in range(conv_rows)
            for p in range(3)
        ]
        assert local_offs == expected_local
        for rank in range(decode_tp):
            expected_remote = [
                (
                    row * full_row_bytes
                    + p * full_proj_row_bytes
                    + rank * proj_row_bytes,
                    proj_row_bytes,
                )
                for row in range(conv_rows)
                for p in range(3)
            ]
            assert info.remote_conv_offsets(rank, decode_tp) == expected_remote


@pytest.mark.cpu_test
def test_compat_hash_rejects_ds_sd_mismatch(monkeypatch):
    """P with DS and D with SD must produce different compatibility hashes."""
    config = create_vllm_config()
    ds_hash = compute_nixl_compatibility_hash(
        config, "FLASHMLA", ssm_conv_state_layout="DS"
    )
    sd_hash = compute_nixl_compatibility_hash(
        config, "FLASHMLA", ssm_conv_state_layout="SD"
    )
    assert ds_hash != sd_hash

    # End-to-end worker check: DS and SD hybrid workers advertise distinct
    # compat hashes so mismatched peers are rejected at handshake.
    mla_spec = MLAAttentionSpec(
        block_size=20, num_kv_heads=1, head_size=16, dtype=torch.bfloat16
    )
    hashes: dict[str, str] = {}
    for layout in ("DS", "SD"):
        monkeypatch.setenv("VLLM_SSM_CONV_STATE_LAYOUT", layout)
        get_conv_state_layout.cache_clear()
        kda_spec = _kda_spec(
            block_size=20,
            tp_size=1,
            conv_layout=layout,
            global_heads=4,
            head_dim=4,
            conv_rows=3,
            page_size_padded=mla_spec.page_size_bytes,
        )
        worker, _ = _build_hybrid_mla_kda_worker(
            engine_id=f"worker-{layout}",
            tp_rank=0,
            tp_size=1,
            pp_size=1,
            mla_layers=["model.layers.0.mla"],
            kda_layers=["model.layers.1.kda"],
            mla_spec=mla_spec,
            kda_spec=kda_spec,
            kernel_block_size=4,
            num_logical_blocks=2,
            conv_layout=layout,
            kv_role="kv_consumer",
        )
        hashes[layout] = worker.compat_hash
    assert hashes["DS"] != hashes["SD"]


@pytest.mark.cpu_test
@pytest.mark.parametrize("decode_tp", [4, 2])
@pytest.mark.parametrize("conv_layout", ["DS", "SD"])
@pytest.mark.parametrize("hetero_ppl", [False, True])
def test_nixl_pull_pp4_tp1_to_tp4_and_tp2_hybrid_mla_kda(
    monkeypatch, decode_tp: int, conv_layout: str, hetero_ppl: bool
):
    """End-to-end byte-exact pull verification for P(PP4xTP1) -> D(PP1xTP4/TP2).

    Mirrors GLM-5.3-Flash's 1:3 MLA:KDA ratio across 4 PP stages (4 MLA + 12
    KDA layers) with mismatched P/D overlay pairing, verifying:
      - Every MLA layer is replicated bit-identically to every D TP rank
      - Every KDA conv_state receives exact `[Q_r, K_r, V_r]` slices (not a
        contiguous `[Q|K|V]` slice) across all rows in both DS and SD layouts
      - Every KDA recurrent_state receives exact head shard `[r*H_d:(r+1)*H_d]`
      - Canary blocks outside the transferred slots stay untouched
    """
    monkeypatch.setenv("VLLM_SSM_CONV_STATE_LAYOUT", conv_layout)
    get_conv_state_layout.cache_clear()

    pp_size = 4
    global_heads = 8
    head_dim = 4
    conv_rows = 3
    kernel_block_size = 4
    # MLA page per kernel block: 4 tokens * 32 bytes/token = 128 bytes.
    # KDA TP1 state: conv = 3*(8*4)*3*2B = 576B, ssm = 8*4*4*4B = 512B -> 1088B.
    # Need 9 kernel blocks (1152B) for TP1.
    # KDA TP2 state: 544B -> 5 kernel blocks (640B).
    # KDA TP4 state: 272B -> 3 kernel blocks (384B).
    mla_head_size = 16  # 16 * 2B (bf16) = 32B/token -> 128B per 4-token kernel block
    p_ppl = 9
    d_ppl = (3 if decode_tp == 4 else 5) if hetero_ppl else p_ppl
    p_logical_bs = kernel_block_size * p_ppl
    d_logical_bs = kernel_block_size * d_ppl

    p_mla_spec = MLAAttentionSpec(
        block_size=p_logical_bs,
        num_kv_heads=1,
        head_size=mla_head_size,
        dtype=torch.bfloat16,
    )
    d_mla_spec = MLAAttentionSpec(
        block_size=d_logical_bs,
        num_kv_heads=1,
        head_size=mla_head_size,
        dtype=torch.bfloat16,
    )
    p_kda_spec = _kda_spec(
        block_size=p_logical_bs,
        tp_size=1,
        conv_layout=conv_layout,
        global_heads=global_heads,
        head_dim=head_dim,
        conv_rows=conv_rows,
        page_size_padded=p_mla_spec.page_size_bytes,
    )
    d_kda_spec = _kda_spec(
        block_size=d_logical_bs,
        tp_size=decode_tp,
        conv_layout=conv_layout,
        global_heads=global_heads,
        head_dim=head_dim,
        conv_rows=conv_rows,
        page_size_padded=d_mla_spec.page_size_bytes,
    )

    p_num_logical = 4
    d_num_logical = 12
    all_mla = [f"model.layers.{4 * s}.mla" for s in range(pp_size)]
    all_kda = [
        f"model.layers.{4 * s + k}.kda" for s in range(pp_size) for k in (1, 2, 3)
    ]

    # Build 4 PP prefill stages (TP=1). Each stage overlays its 1 MLA layer
    # onto its 1st KDA layer, while D overlays all 4 MLA layers onto the first
    # 4 KDA layers — forcing stages 1..3 to pair remote overlaid [MLA, KDA]
    # regions against separate local [MLA+KDA] and [KDA-only] regions.
    stages: list[bw.NixlBaseConnectorWorker] = []
    stage_raws: list[dict[str, torch.Tensor]] = []
    rng = torch.Generator().manual_seed(42)
    expected_mla: dict[str, torch.Tensor] = {}
    expected_conv: dict[str, torch.Tensor] = {}
    expected_ssm: dict[str, torch.Tensor] = {}

    p_mla_logical_blocks = [0, 1]
    p_kda_slot = 2
    num_tokens = kernel_block_size * 11  # 44 tokens -> 11 kernel blocks

    for s in range(pp_size):
        s_mla = [all_mla[s]]
        s_kda = all_kda[3 * s : 3 * (s + 1)]
        worker, raws = _build_hybrid_mla_kda_worker(
            engine_id="prefill",
            tp_rank=0,
            tp_size=1,
            pp_size=pp_size,
            mla_layers=s_mla,
            kda_layers=s_kda,
            mla_spec=p_mla_spec,
            kda_spec=p_kda_spec,
            kernel_block_size=kernel_block_size,
            num_logical_blocks=p_num_logical,
            conv_layout=conv_layout,
            kv_role="kv_producer",
        )
        # Fill MLA kernel blocks (logical blocks 0 and 1 -> kernel blocks 0..17).
        # Note: p_kda_slot=2 uses logical block 2, disjoint from MLA blocks 0..1.
        mla_name = s_mla[0]
        mla_pages = raws[mla_name].view(
            p_num_logical * p_ppl, p_mla_spec.page_size_bytes // p_ppl
        )
        mla_data = torch.randint(
            1,
            250,
            (p_num_logical * p_ppl, mla_pages.shape[1]),
            dtype=torch.uint8,
            generator=rng,
        )
        mla_pages.copy_(mla_data)
        expected_mla[mla_name] = mla_data[:11].clone()

        # Fill every KDA layer's conv_state and recurrent_state at p_kda_slot
        # with distinct deterministic values per projection (Q, K, V) and head.
        for kda_name in s_kda:
            pages = raws[kda_name].view(p_num_logical, p_mla_spec.page_size_bytes)
            conv_bytes = int(np.prod(p_kda_spec.shapes[0])) * 2
            ssm_bytes = int(np.prod(p_kda_spec.shapes[1])) * 4
            # Build canonical [3, global_heads, head_dim, conv_rows] pattern so
            # we can slice cleanly by head regardless of DS/SD layout.
            qkv_ds = torch.randint(
                -500,
                500,
                (3, global_heads, head_dim, conv_rows),
                dtype=torch.int16,
                generator=rng,
            ).to(torch.bfloat16)
            if conv_layout == "DS":
                conv_tensor = qkv_ds.reshape(3 * global_heads * head_dim, conv_rows)
            else:
                conv_tensor = (
                    qkv_ds.permute(3, 0, 1, 2)
                    .contiguous()
                    .reshape(conv_rows, 3 * global_heads * head_dim)
                )
            ssm_tensor = torch.randn(
                (global_heads, head_dim, head_dim), dtype=torch.float32, generator=rng
            )
            pages[p_kda_slot, :conv_bytes].copy_(
                conv_tensor.contiguous().view(torch.uint8).reshape(-1)
            )
            pages[p_kda_slot, conv_bytes : conv_bytes + ssm_bytes].copy_(
                ssm_tensor.contiguous().view(torch.uint8).reshape(-1)
            )
            expected_conv[kda_name] = qkv_ds
            expected_ssm[kda_name] = ssm_tensor

        stages.append(worker)
        stage_raws.append(raws)

    # Decode logical blocks covering 11 kernel blocks (44 tokens) + distinct KDA slot
    # + untouched canary slot.
    d_num_mla_logical = (11 + d_ppl - 1) // d_ppl
    d_mla_logical_blocks = list(range(1, 1 + d_num_mla_logical))
    d_kda_slot = 1 + d_num_mla_logical
    canary_slot = d_kda_slot + 1
    assert canary_slot < d_num_logical

    local_heads = global_heads // decode_tp
    for d_rank in range(decode_tp):
        decode, d_raws = _build_hybrid_mla_kda_worker(
            engine_id=f"decode-r{d_rank}",
            tp_rank=d_rank,
            tp_size=decode_tp,
            pp_size=1,
            mla_layers=all_mla,
            kda_layers=all_kda,
            mla_spec=d_mla_spec,
            kda_spec=d_kda_spec,
            kernel_block_size=kernel_block_size,
            num_logical_blocks=d_num_logical,
            conv_layout=conv_layout,
            kv_role="kv_consumer",
        )
        assert isinstance(decode, NixlPullConnectorWorker)
        # Stamp canary bytes in slot `canary_slot` across all D backing tensors.
        for t in decode._test_tensors:  # type: ignore
            t.view(d_num_logical, -1)[canary_slot].fill_(0xA5)

        _register_pp_prefill_stages(decode, stages, remote_tp_size=1)

        meta = NixlConnectorMetadata()
        meta.add_new_req_to_recv(
            request_id=f"req-tp{decode_tp}-r{d_rank}",
            local_block_ids=(d_mla_logical_blocks, [d_kda_slot]),
            kv_transfer_params={
                "remote_block_ids": (p_mla_logical_blocks, [p_kda_slot]),
                "remote_engine_id": "prefill",
                "remote_request_id": "prefill-req-1",
                "remote_host": "prefill-host",
                "remote_port": 1234,
                "tp_size": 1,
                "pp_size": pp_size,
                "remote_num_tokens": num_tokens,
            },
        )
        decode.start_load_kv(meta)
        nixl: _RecordingNixl = decode.nixl_wrapper  # type: ignore[assignment]
        assert len(nixl.xfers) == pp_size
        copied = _execute_recorded_xfers(nixl)
        assert copied > 0

        # 1. Verify every MLA layer's 11 kernel blocks match bit-for-bit.
        d_mla_start_kb = d_mla_logical_blocks[0] * d_ppl
        for mla_name in all_mla:
            actual_mla = d_raws[mla_name].view(
                d_num_logical * d_ppl, d_mla_spec.page_size_bytes // d_ppl
            )[d_mla_start_kb : d_mla_start_kb + 11]
            torch.testing.assert_close(actual_mla, expected_mla[mla_name])

        # 2. Verify every KDA layer's [Q_r, K_r, V_r] conv slice and head-sharded
        # recurrent state match bit-for-bit.
        h0, h1 = d_rank * local_heads, (d_rank + 1) * local_heads
        for kda_name in all_kda:
            actual_conv, actual_ssm = _unpack_kda_views(
                d_raws[kda_name], d_kda_spec, d_num_logical, d_mla_spec.page_size_bytes
            )
            qkv_slice = expected_conv[kda_name][:, h0:h1, :, :]  # [3, H_d, D, rows]
            if conv_layout == "DS":
                exp_conv = qkv_slice.reshape(3 * local_heads * head_dim, conv_rows)
            else:
                exp_conv = (
                    qkv_slice.permute(3, 0, 1, 2)
                    .contiguous()
                    .reshape(conv_rows, 3 * local_heads * head_dim)
                )
            torch.testing.assert_close(actual_conv[d_kda_slot], exp_conv)
            torch.testing.assert_close(
                actual_ssm[d_kda_slot], expected_ssm[kda_name][h0:h1]
            )

            # Confirm naive contiguous slice of [Q|K|V] would NOT match (sanity check
            # that this test truly distinguishes [Q_r, K_r, V_r] from [Q|K|V]_r).
            naive_flat = (
                expected_conv[kda_name].reshape(3 * global_heads * head_dim, conv_rows)
                if conv_layout == "DS"
                else expected_conv[kda_name]
                .permute(3, 0, 1, 2)
                .contiguous()
                .reshape(conv_rows, 3 * global_heads * head_dim)
            )
            naive_slice = (
                naive_flat[
                    d_rank * 3 * local_heads * head_dim : (d_rank + 1)
                    * 3
                    * local_heads
                    * head_dim,
                    :,
                ]
                if conv_layout == "DS"
                else naive_flat[
                    :,
                    d_rank * 3 * local_heads * head_dim : (d_rank + 1)
                    * 3
                    * local_heads
                    * head_dim,
                ]
            )
            assert not torch.equal(actual_conv[d_kda_slot], naive_slice)

        # 3. Verify untouched canary slots remain intact across every D tensor.
        for t in decode._test_tensors:  # type: ignore
            assert torch.all(t.view(d_num_logical, -1)[canary_slot] == 0xA5)


@pytest.mark.cpu_test
@pytest.mark.parametrize("conv_layout", ["DS", "SD"])
def test_nixl_pull_pp_stage_with_zero_ssm_layers(monkeypatch, conv_layout: str):
    """A PP stage holding only MLA layers (0 local KDA layers) registers and
    advertises no SSM state, while the stage holding the KDA layer serves it."""
    monkeypatch.setenv("VLLM_SSM_CONV_STATE_LAYOUT", conv_layout)
    get_conv_state_layout.cache_clear()

    block_size = 36
    kernel_block_size = 4
    mla_spec = MLAAttentionSpec(
        block_size=block_size, num_kv_heads=1, head_size=16, dtype=torch.bfloat16
    )
    p_kda = _kda_spec(
        block_size=block_size,
        tp_size=1,
        conv_layout=conv_layout,
        page_size_padded=mla_spec.page_size_bytes,
    )
    d_kda = _kda_spec(
        block_size=block_size,
        tp_size=2,
        conv_layout=conv_layout,
        page_size_padded=mla_spec.page_size_bytes,
    )

    stage0, s0_raws = _build_hybrid_mla_kda_worker(
        engine_id="prefill",
        tp_rank=0,
        tp_size=1,
        pp_size=2,
        mla_layers=["model.layers.0.mla"],
        kda_layers=[],  # MLA-only stage
        mla_spec=mla_spec,
        kda_spec=p_kda,
        kernel_block_size=kernel_block_size,
        num_logical_blocks=3,
        conv_layout=conv_layout,
        kv_role="kv_producer",
    )
    stage1, s1_raws = _build_hybrid_mla_kda_worker(
        engine_id="prefill",
        tp_rank=0,
        tp_size=1,
        pp_size=2,
        mla_layers=["model.layers.1.mla"],
        kda_layers=["model.layers.2.kda"],
        mla_spec=mla_spec,
        kda_spec=p_kda,
        kernel_block_size=kernel_block_size,
        num_logical_blocks=3,
        conv_layout=conv_layout,
        kv_role="kv_producer",
    )
    assert stage0._has_mamba is True
    assert stage0.region_group_ids == [0]
    assert list(_decode_agent_meta(stage0).layer_meta_tensors) == ["model.layers.0.mla"]

    s0_raws["model.layers.0.mla"].fill_(0x33)
    s1_raws["model.layers.1.mla"].fill_(0x44)
    s1_raws["model.layers.2.kda"].view(3, -1)[1].copy_(
        torch.arange(mla_spec.page_size_bytes, dtype=torch.int64)
        .remainder(251)
        .add(1)
        .to(torch.uint8)
    )

    decode, d_raws = _build_hybrid_mla_kda_worker(
        engine_id="decode-r1",
        tp_rank=1,
        tp_size=2,
        pp_size=1,
        mla_layers=["model.layers.0.mla", "model.layers.1.mla"],
        kda_layers=["model.layers.2.kda"],
        mla_spec=mla_spec,
        kda_spec=d_kda,
        kernel_block_size=kernel_block_size,
        num_logical_blocks=3,
        conv_layout=conv_layout,
        kv_role="kv_consumer",
    )
    assert isinstance(decode, NixlPullConnectorWorker)
    _register_pp_prefill_stages(decode, [stage0, stage1], remote_tp_size=1)
    meta = NixlConnectorMetadata()
    meta.add_new_req_to_recv(
        request_id="req-zero-ssm-stage",
        local_block_ids=([0], [1]),
        kv_transfer_params={
            "remote_block_ids": ([0], [1]),
            "remote_engine_id": "prefill",
            "remote_request_id": "prefill-req-zero",
            "remote_host": "prefill-host",
            "remote_port": 1234,
            "tp_size": 1,
            "pp_size": 2,
        },
    )
    decode.start_load_kv(meta)
    _execute_recorded_xfers(decode.nixl_wrapper)  # type: ignore[arg-type]

    assert torch.all(d_raws["model.layers.0.mla"].view(3, -1)[0] == 0x33)
    assert torch.all(d_raws["model.layers.1.mla"].view(3, -1)[0] == 0x44)
    # Verify KDA state transferred cleanly from stage 1 to decode rank 1.
    p_conv, p_ssm = _unpack_kda_views(
        s1_raws["model.layers.2.kda"], p_kda, 3, mla_spec.page_size_bytes
    )
    d_conv, d_ssm = _unpack_kda_views(
        d_raws["model.layers.2.kda"], d_kda, 3, mla_spec.page_size_bytes
    )
    torch.testing.assert_close(d_ssm[1], p_ssm[1][4:8])
    if conv_layout == "DS":
        exp_conv = torch.cat(
            [p_conv[1][p * 32 + 16 : p * 32 + 32, :] for p in range(3)], dim=0
        )
    else:
        exp_conv = torch.cat(
            [p_conv[1][:, p * 32 + 16 : p * 32 + 32] for p in range(3)], dim=1
        )
    torch.testing.assert_close(d_conv[1], exp_conv)


@pytest.mark.cpu_test
@pytest.mark.parametrize("tp_size", [1, 4])
@pytest.mark.parametrize("conv_layout", ["DS", "SD"])
def test_nixl_homogeneous_tp_hybrid_kda_no_regression(
    monkeypatch, tp_size: int, conv_layout: str
):
    """Homogeneous TP (tp_p == tp_d) preserves bit-exact MLA + KDA transfer."""
    monkeypatch.setenv("VLLM_SSM_CONV_STATE_LAYOUT", conv_layout)
    get_conv_state_layout.cache_clear()

    block_size = 36
    kernel_block_size = 4
    mla_spec = MLAAttentionSpec(
        block_size=block_size, num_kv_heads=1, head_size=16, dtype=torch.bfloat16
    )
    kda_spec = _kda_spec(
        block_size=block_size,
        tp_size=tp_size,
        conv_layout=conv_layout,
        page_size_padded=mla_spec.page_size_bytes,
    )
    mla_layers = ["model.layers.0.mla"]
    kda_layers = ["model.layers.1.kda", "model.layers.2.kda"]

    for rank in range(tp_size):
        prefill, p_raws = _build_hybrid_mla_kda_worker(
            engine_id="prefill",
            tp_rank=rank,
            tp_size=tp_size,
            pp_size=1,
            mla_layers=mla_layers,
            kda_layers=kda_layers,
            mla_spec=mla_spec,
            kda_spec=kda_spec,
            kernel_block_size=kernel_block_size,
            num_logical_blocks=3,
            conv_layout=conv_layout,
            kv_role="kv_producer",
        )
        decode, d_raws = _build_hybrid_mla_kda_worker(
            engine_id="decode",
            tp_rank=rank,
            tp_size=tp_size,
            pp_size=1,
            mla_layers=mla_layers,
            kda_layers=kda_layers,
            mla_spec=mla_spec,
            kda_spec=kda_spec,
            kernel_block_size=kernel_block_size,
            num_logical_blocks=3,
            conv_layout=conv_layout,
            kv_role="kv_consumer",
        )
        assert isinstance(decode, NixlPullConnectorWorker)
        rng = torch.Generator().manual_seed(100 + rank)
        for name in (*mla_layers, *kda_layers):
            p_raws[name].copy_(
                torch.randint(
                    1, 120, p_raws[name].shape, dtype=torch.uint8, generator=rng
                )
            )
        p_meta = _decode_agent_meta(prefill)
        agent = decode.add_remote_agent(
            p_meta,
            remote_tp_rank=rank,
            remote_tp_size=tp_size,
            remote_pp_rank=0,
            remote_pp_size=1,
        )
        decode._remote_agents[p_meta.engine_id][(0, rank)] = agent

        meta = NixlConnectorMetadata()
        meta.add_new_req_to_recv(
            request_id=f"req-homo-{rank}",
            local_block_ids=([0], [1]),
            kv_transfer_params={
                "remote_block_ids": ([0], [1]),
                "remote_engine_id": "prefill",
                "remote_request_id": "prefill-req-homo",
                "remote_host": "prefill-host",
                "remote_port": 1234,
                "tp_size": tp_size,
                "pp_size": 1,
            },
        )
        decode.start_load_kv(meta)
        _execute_recorded_xfers(decode.nixl_wrapper)  # type: ignore[arg-type]

        torch.testing.assert_close(
            d_raws["model.layers.0.mla"].view(3, -1)[0],
            p_raws["model.layers.0.mla"].view(3, -1)[0],
        )
        for kda_name in kda_layers:
            p_conv, p_ssm = _unpack_kda_views(
                p_raws[kda_name], kda_spec, 3, mla_spec.page_size_bytes
            )
            d_conv, d_ssm = _unpack_kda_views(
                d_raws[kda_name], kda_spec, 3, mla_spec.page_size_bytes
            )
            torch.testing.assert_close(d_conv[1], p_conv[1])
            torch.testing.assert_close(d_ssm[1], p_ssm[1])


@pytest.mark.cpu_test
@pytest.mark.parametrize("decode_tp", [4, 2])
@pytest.mark.parametrize("conv_layout", ["DS", "SD"])
def test_nixl_push_pp4_tp1_to_tp4_and_tp2_hybrid_mla_kda(
    monkeypatch, decode_tp: int, conv_layout: str
):
    """Verify NixlPushConnectorWorker WRITE descriptors for P(PP4xTP1) -> D(TP4/TP2)."""
    monkeypatch.setenv("VLLM_SSM_CONV_STATE_LAYOUT", conv_layout)
    get_conv_state_layout.cache_clear()

    pp_size = 4
    global_heads = 8
    head_dim = 4
    conv_rows = 3
    kernel_block_size = 4
    local_block_size = 36  # ppl = 9 on both P and D (push requires matching ppl)
    num_logical = 3

    mla_spec = MLAAttentionSpec(
        block_size=local_block_size,
        num_kv_heads=1,
        head_size=16,
        dtype=torch.bfloat16,
    )
    p_kda_spec = _kda_spec(
        block_size=local_block_size,
        tp_size=1,
        conv_layout=conv_layout,
        global_heads=global_heads,
        head_dim=head_dim,
        conv_rows=conv_rows,
        page_size_padded=mla_spec.page_size_bytes,
    )
    d_kda_spec = _kda_spec(
        block_size=local_block_size,
        tp_size=decode_tp,
        conv_layout=conv_layout,
        global_heads=global_heads,
        head_dim=head_dim,
        conv_rows=conv_rows,
        page_size_padded=mla_spec.page_size_bytes,
    )
    all_mla = [f"model.layers.{4 * s}.mla" for s in range(pp_size)]
    all_kda = [
        f"model.layers.{4 * s + k}.kda" for s in range(pp_size) for k in (1, 2, 3)
    ]

    decodes: list[NixlPushConnectorWorker] = []
    decode_raws: list[dict[str, torch.Tensor]] = []
    for d_rank in range(decode_tp):
        d_worker, d_raw = _build_hybrid_mla_kda_worker(
            engine_id="decode",
            tp_rank=d_rank,
            tp_size=decode_tp,
            pp_size=1,
            mla_layers=all_mla,
            kda_layers=all_kda,
            mla_spec=mla_spec,
            kda_spec=d_kda_spec,
            kernel_block_size=kernel_block_size,
            num_logical_blocks=num_logical,
            conv_layout=conv_layout,
            worker_cls=NixlPushConnectorWorker,
            kv_role="kv_consumer",
        )
        assert isinstance(d_worker, NixlPushConnectorWorker)
        decodes.append(d_worker)
        decode_raws.append(d_raw)

    rng = torch.Generator().manual_seed(77)
    expected_mla: dict[str, torch.Tensor] = {}
    expected_conv: dict[str, torch.Tensor] = {}
    expected_ssm: dict[str, torch.Tensor] = {}

    for s in range(pp_size):
        s_mla = [all_mla[s]]
        s_kda = all_kda[3 * s : 3 * (s + 1)]
        p_worker, p_raw = _build_hybrid_mla_kda_worker(
            engine_id="prefill",
            tp_rank=0,
            tp_size=1,
            pp_size=pp_size,
            mla_layers=s_mla,
            kda_layers=s_kda,
            mla_spec=mla_spec,
            kda_spec=p_kda_spec,
            kernel_block_size=kernel_block_size,
            num_logical_blocks=num_logical,
            conv_layout=conv_layout,
            worker_cls=NixlPushConnectorWorker,
            kv_role="kv_producer",
        )
        assert isinstance(p_worker, NixlPushConnectorWorker)

        mla_name = s_mla[0]
        mla_block = torch.randint(
            1, 250, (mla_spec.page_size_bytes,), dtype=torch.uint8, generator=rng
        )
        p_raw[mla_name].view(num_logical, -1)[0].copy_(mla_block)
        expected_mla[mla_name] = mla_block

        conv_bytes = int(np.prod(p_kda_spec.shapes[0])) * 2
        ssm_bytes = int(np.prod(p_kda_spec.shapes[1])) * 4
        for kda_name in s_kda:
            qkv_ds = torch.randint(
                -500,
                500,
                (3, global_heads, head_dim, conv_rows),
                dtype=torch.int16,
                generator=rng,
            ).to(torch.bfloat16)
            conv_t = (
                qkv_ds.reshape(3 * global_heads * head_dim, conv_rows)
                if conv_layout == "DS"
                else qkv_ds.permute(3, 0, 1, 2)
                .contiguous()
                .reshape(conv_rows, 3 * global_heads * head_dim)
            )
            ssm_t = torch.randn(
                (global_heads, head_dim, head_dim), dtype=torch.float32, generator=rng
            )
            pages = p_raw[kda_name].view(num_logical, -1)
            pages[1, :conv_bytes].copy_(
                conv_t.contiguous().view(torch.uint8).reshape(-1)
            )
            pages[1, conv_bytes : conv_bytes + ssm_bytes].copy_(
                ssm_t.contiguous().view(torch.uint8).reshape(-1)
            )
            expected_conv[kda_name] = qkv_ds
            expected_ssm[kda_name] = ssm_t

        for d_rank, d_worker in enumerate(decodes):
            d_meta = _decode_agent_meta(d_worker)
            agent = p_worker.add_remote_agent(
                d_meta,
                remote_tp_rank=d_rank,
                remote_tp_size=decode_tp,
                remote_pp_rank=0,
                remote_pp_size=1,
            )
            p_worker._remote_agents[d_meta.engine_id][(0, d_rank)] = agent

        p_worker._reqs_to_process.add("req-push")
        p_worker._do_start_push_kv(
            request_id="req-push",
            local_block_ids=([0], [1]),
            registration_data={
                "decode_engine_id": "decode",
                "decode_host": "decode-host",
                "decode_port": 2345,
                "decode_tp_size": decode_tp,
                "local_block_ids": ([2], [1]),
                "request_id": "decode-req-push",
            },
        )
        nixl: _RecordingNixl = p_worker.nixl_wrapper  # type: ignore[assignment]
        assert len(nixl.xfers) == decode_tp
        _execute_recorded_xfers(nixl)

    local_heads = global_heads // decode_tp
    for d_rank, d_raw in enumerate(decode_raws):
        for mla_name in all_mla:
            torch.testing.assert_close(
                d_raw[mla_name].view(num_logical, -1)[2],
                expected_mla[mla_name],
            )
        h0, h1 = d_rank * local_heads, (d_rank + 1) * local_heads
        for kda_name in all_kda:
            actual_conv, actual_ssm = _unpack_kda_views(
                d_raw[kda_name], d_kda_spec, num_logical, mla_spec.page_size_bytes
            )
            qkv_slice = expected_conv[kda_name][:, h0:h1, :, :]
            exp_conv = (
                qkv_slice.reshape(3 * local_heads * head_dim, conv_rows)
                if conv_layout == "DS"
                else qkv_slice.permute(3, 0, 1, 2)
                .contiguous()
                .reshape(conv_rows, 3 * local_heads * head_dim)
            )
            torch.testing.assert_close(actual_conv[1], exp_conv)
            torch.testing.assert_close(actual_ssm[1], expected_ssm[kda_name][h0:h1])
