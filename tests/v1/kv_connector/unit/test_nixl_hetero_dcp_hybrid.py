# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for native NIXL pull-mode KV transfer across heterogeneous
DCP sizes on Hybrid MLA + Mamba/KDA + GQA/MLA-draft models.

Covers Kimi-K3.1-Pro + DSpark disaggregated topologies:
  - P(TP=4, DCP=4) -> D(TP=8, DCP=8) and P(TP=8, DCP=8) -> D(TP=4, DCP=4)
  - P(TP=4, DCP=1) -> D(TP=8, DCP=8) and P(TP=4, DCP=4) -> D(TP=8, DCP=1)
  - Simultaneous 5-group KV cache layout:
      0: non-transferable local group (`enable_kv_transfer=False`)
      1: Sparse MLA (`MLAAttentionSpec(dcp_sharded=True)`)
      2: DSA Indexer (`MLAAttentionSpec(dcp_sharded=True, INDEXER)`)
      3: KDA linear attention (`MambaSpec`, TP-sharded DS/SD conv + SSM in a
         decoupled SSM state pool, prefix-cache checkpoint trim, and
         `len(local) == len(remote) + 1` extra recompute slot)
      4: DSpark GQA draft (`AttentionSpec(dcp_sharded=False)`, TP-head-sharded)
  - DCP-replicated MLA draft (`MLAAttentionSpec(dcp_sharded=False)`) in pull
    mode across heterogeneous DCP sizes
  - Byte-for-byte tensor reconstruction across all Decode ranks and exact
    non-uniform per-producer-rank notification counts (`[3, 4, 4, 3]` for
    `4 -> 8`, `[1, 2, 2, 2, 2, 2, 2, 1]` for `8 -> 4`) through
    `KVOutputAggregator`.
"""

from __future__ import annotations

import ctypes
import json
import tempfile
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock, patch

import msgspec
import numpy as np
import pytest
import torch

from vllm.config import set_current_vllm_config
from vllm.distributed.kv_transfer.kv_connector.utils import (
    KVOutputAggregator,
    TransferTopology,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl import base_worker as bw
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    NixlAgentMetadata,
    NixlConnectorMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.pull_worker import (
    NixlPullConnectorWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.push_worker import (
    NixlPushConnectorWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.validation import (
    validate_remote_agent_handshake,
)
from vllm.model_executor.layers.mamba.mamba_utils import get_conv_state_layout
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    MambaManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheLayout,
    KVCacheTensor,
    MambaSpec,
    MLAAttentionSpec,
    SparseCacheRole,
    create_kv_cache_views,
)
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput

from .utils import (
    create_vllm_config,
    expand_strided_descs,
    gdn_spec,
    make_kv_cache_group,
)

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]


_ACTIVE_WORKERS: list[bw.NixlBaseConnectorWorker] = []
_OFFLINE_MODEL_TMPDIR: tempfile.TemporaryDirectory[str] | None = None


def _offline_opt_model_dir() -> str:
    global _OFFLINE_MODEL_TMPDIR
    if _OFFLINE_MODEL_TMPDIR is None:
        from transformers import OPTConfig

        _OFFLINE_MODEL_TMPDIR = tempfile.TemporaryDirectory()
        d = Path(_OFFLINE_MODEL_TMPDIR.name)
        OPTConfig().save_pretrained(d)
        (d / "vocab.json").write_text(
            json.dumps({"<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3, "a": 4, "b": 5})
        )
        (d / "merges.txt").write_text("#version: 0.2\na b\n")
        (d / "tokenizer_config.json").write_text(
            json.dumps({"tokenizer_class": "GPT2Tokenizer"})
        )
    return _OFFLINE_MODEL_TMPDIR.name


@pytest.fixture(autouse=True)
def _reset_conv_state_layout_and_workers():
    get_conv_state_layout.cache_clear()
    yield
    while _ACTIVE_WORKERS:
        w = _ACTIVE_WORKERS.pop()
        w.shutdown()
    get_conv_state_layout.cache_clear()


class _RecordingNixl:
    """In-memory NIXL transport recording descriptors, READs, and notifs."""

    def __init__(self, *args, **kwargs):
        self.dlists: dict[int, np.ndarray] = {}
        self.xfers: list[tuple[str, int, np.ndarray, int, np.ndarray]] = []
        self.sent_notifs: list[tuple[str, bytes]] = []
        self.inbox_notifs: list[bytes] = []
        self.agent_metadata_bytes: bytes = b"agent-meta"
        self._next_handle = 1

    def get_reg_descs(self, caches_data, mem_type):
        return caches_data

    def register_memory(self, descs, backends=None):
        pass

    def deregister_memory(self, descs):
        pass

    def get_agent_metadata(self):
        return self.agent_metadata_bytes

    def prep_xfer_dlist(self, agent, descs, mem_type=None):
        handle = self._next_handle
        self._next_handle += 1
        arr = np.asarray(descs, dtype=np.uint64).reshape(-1, 5)
        self.dlists[handle] = (
            expand_strided_descs(arr) if len(arr) else np.empty((0, 3), dtype=np.uint64)
        )
        return handle

    def add_remote_agent(self, metadata: bytes) -> str:
        return metadata.decode("utf-8")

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

    def send_notif(self, agent: str, notif_msg: bytes | None = None):
        assert notif_msg is not None
        self.sent_notifs.append((agent, notif_msg))

    def get_new_notifs(self) -> dict[str, list[bytes]]:
        if not self.inbox_notifs:
            return {}
        batch, self.inbox_notifs = self.inbox_notifs, []
        return {"remote": batch}

    def remove_remote_agent(self, agent):
        pass


def _execute_recorded_xfers(nixl: _RecordingNixl) -> int:
    total_bytes = 0
    for op, local_handle, local_ids, remote_handle, remote_ids in nixl.xfers:
        assert op == "READ"
        assert len(local_ids) == len(remote_ids)
        local_rows = nixl.dlists[local_handle]
        remote_rows = nixl.dlists[remote_handle]
        for lid, rid in zip(local_ids, remote_ids, strict=True):
            la, ll = int(local_rows[lid, 0]), int(local_rows[lid, 1])
            ra, rl = int(remote_rows[rid, 0]), int(remote_rows[rid, 1])
            assert ll == rl, f"descriptor length mismatch: local={ll}, remote={rl}"
            ctypes.memmove(la, ra, ll)
            total_bytes += ll
    return total_bytes


def _kda_spec(
    *,
    block_size: int,
    tp_size: int,
    conv_layout: str = "DS",
    global_heads: int = 8,
    head_dim: int = 4,
    conv_rows: int = 3,
) -> MambaSpec:
    local_heads = global_heads // tp_size
    local_proj = local_heads * head_dim
    conv_dim = 3 * local_proj
    conv_shape = (conv_dim, conv_rows) if conv_layout == "DS" else (conv_rows, conv_dim)
    return gdn_spec(
        conv_dim=0 if conv_layout == "DS" else 1,
        block_size=block_size,
        shapes=(conv_shape, (local_heads, head_dim, head_dim)),
        dtypes=(torch.bfloat16, torch.float32),
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )


def _unpack_kda_slot(
    slot_bytes: torch.Tensor, spec: MambaSpec
) -> tuple[torch.Tensor, torch.Tensor]:
    conv_shape, ssm_shape = spec.shapes
    conv_bytes = int(np.prod(conv_shape)) * 2
    ssm_bytes = int(np.prod(ssm_shape)) * 4
    conv = (
        slot_bytes[:conv_bytes].contiguous().view(torch.bfloat16).view(*conv_shape)
    )
    ssm = (
        slot_bytes[conv_bytes : conv_bytes + ssm_bytes]
        .contiguous()
        .view(torch.float32)
        .view(*ssm_shape)
    )
    return conv, ssm


def _build_hybrid_5group_worker(
    *,
    engine_id: str,
    tp_rank: int,
    tp_size: int,
    dcp_size: int,
    logical_block_size: int = 8,
    kernel_block_size: int = 4,
    num_kv_blocks: int = 24,
    num_ssm_blocks: int = 8,
    conv_layout: str = "DS",
    global_gqa_heads: int = 8,
    gqa_head_dim: int = 4,
    mla_draft: bool = False,
    kv_role: str = "kv_consumer",
    worker_cls: type[bw.NixlBaseConnectorWorker] = NixlPullConnectorWorker,
) -> tuple[bw.NixlBaseConnectorWorker, dict[str, torch.Tensor], dict[str, object]]:
    """Build a 5-group Kimi-K3.1-Pro + DSpark worker:
    group 0: local non-transferable MLA (`enable_kv_transfer=False`)
    group 1: DCP-sharded Sparse MLA (`MLAAttentionSpec(dcp_sharded=True)`)
    group 2: DCP-sharded DSA Indexer (`MLAAttentionSpec(dcp_sharded=True)`)
    group 3: Decoupled-pool TP-sharded KDA (`MambaSpec`, `ssm_state_pool=True`)
    group 4: Non-DCP draft (`AttentionSpec(dcp_sharded=False)` GQA head-sharded
             or `MLAAttentionSpec(dcp_sharded=False)` MLA replicated).
    """
    assert logical_block_size % kernel_block_size == 0
    ppl = logical_block_size // kernel_block_size

    mla_spec = MLAAttentionSpec(
        block_size=logical_block_size,
        num_kv_heads=1,
        head_size=16,
        dtype=torch.bfloat16,
        dcp_sharded=True,
    )
    idx_spec = MLAAttentionSpec(
        block_size=logical_block_size,
        num_kv_heads=1,
        head_size=8,
        dtype=torch.uint8,
        cache_role=SparseCacheRole.INDEXER,
        dcp_sharded=True,
    )
    kda_spec = _kda_spec(
        block_size=logical_block_size,
        tp_size=tp_size,
        conv_layout=conv_layout,
    )
    if mla_draft:
        draft_spec: AttentionSpec = MLAAttentionSpec(
            block_size=logical_block_size,
            num_kv_heads=1,
            head_size=12,
            dtype=torch.bfloat16,
            dcp_sharded=False,
        )
    else:
        draft_spec = AttentionSpec(
            block_size=logical_block_size,
            num_kv_heads=global_gqa_heads // tp_size,
            head_size=gqa_head_dim,
            dtype=torch.bfloat16,
            dcp_sharded=False,
        )

    mla_layers = ["model.layers.0.mla", "model.layers.2.mla"]
    idx_layers = ["model.layers.0.indexer", "model.layers.2.indexer"]
    kda_layers = ["model.layers.1.kda", "model.layers.3.kda"]
    draft_layers = ["draft_model.layers.0.attn", "draft_model.layers.1.attn"]

    groups = [
        make_kv_cache_group(["local.ephemeral.0"], mla_spec, enable_kv_transfer=False),
        make_kv_cache_group(mla_layers, mla_spec),
        make_kv_cache_group(idx_layers, idx_spec),
        make_kv_cache_group(
            kda_layers,
            kda_spec,
            MambaManager,
            MambaManager.config(num_speculative_blocks=0),
            ssm_state_pool=True,
        ),
        make_kv_cache_group(
            draft_layers,
            draft_spec,
            FullAttentionManager,
            FullAttentionManager.config(),
        ),
    ]

    kv_tensors: list[KVCacheTensor] = []
    caches: dict[str, torch.Tensor] = {}
    backings: dict[str, torch.Tensor] = {}

    for names, spec in (
        (mla_layers, mla_spec),
        (idx_layers, idx_spec),
        (draft_layers, draft_spec),
    ):
        for name in names:
            page_bytes = spec.page_size_bytes
            raw = torch.zeros(num_kv_blocks * page_bytes, dtype=torch.int8)
            tensor = KVCacheTensor(
                size=raw.nbytes,
                layers=[name],
                layer_stride=raw.nbytes,
                block_stride=page_bytes,
            )
            (view,) = create_kv_cache_views(
                raw,
                spec,
                num_kv_blocks,
                KVCacheLayout.LBHNC,
                tensor,
                kernel_block_size=kernel_block_size,
            )
            kv_tensors.append(tensor)
            caches[name] = view
            backings[name] = raw.view(torch.uint8)

    ssm_page_bytes = kda_spec.page_size_bytes
    for name in kda_layers:
        raw_u8 = torch.zeros(num_ssm_blocks * ssm_page_bytes, dtype=torch.uint8)
        kv_tensors.append(
            KVCacheTensor(
                size=raw_u8.nbytes,
                layers=[name],
                layer_stride=raw_u8.nbytes,
                block_stride=ssm_page_bytes,
                ssm_state_pool=True,
            )
        )
        caches[name] = raw_u8.view(num_ssm_blocks, 1, 1, ssm_page_bytes)
        backings[name] = raw_u8

    kv_cache_config = KVCacheConfig(
        num_blocks=num_kv_blocks,
        ssm_num_blocks=num_ssm_blocks,
        kv_cache_tensors=kv_tensors,
        kv_cache_groups=groups,
    )
    vllm_config = create_vllm_config(
        model=_offline_opt_model_dir(),
        block_size=logical_block_size,
        kv_role=kv_role,
    )
    vllm_config.cache_config.kv_cache_layout = "LBHNC"
    vllm_config.cache_config.enable_prefix_caching = True
    vllm_config.scheduler_config.disable_hybrid_kv_cache_manager = False
    assert vllm_config.kv_transfer_config is not None
    vllm_config.kv_transfer_config.kv_buffer_device = "cuda"
    vllm_config.parallel_config.tensor_parallel_size = tp_size
    vllm_config.parallel_config.decode_context_parallel_size = dcp_size

    fake_backend = MagicMock()
    fake_backend.get_supported_kernel_block_sizes.return_value = [kernel_block_size]
    fake_backend.get_name.return_value = "FLASHMLA_SPARSE"
    fake_backend.get_kv_transfer_name.return_value = "FLASHMLA_SPARSE"
    fake_backend.full_cls_name.return_value = "fake.FLASHMLA_SPARSE"
    fake_platform = MagicMock(device_type="cuda")
    fake_platform.get_nixl_memory_type.return_value = "VRAM"
    fake_platform.is_rocm.return_value = False

    def make_wrapper(*args, **kwargs):
        w = _RecordingNixl(*args, **kwargs)
        w.agent_metadata_bytes = f"{engine_id}-rank{tp_rank}".encode()
        return w

    with (
        patch.object(bw, "NixlWrapper", make_wrapper),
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

    info = {
        "mla_spec": mla_spec,
        "idx_spec": idx_spec,
        "kda_spec": kda_spec,
        "draft_spec": draft_spec,
        "mla_layers": mla_layers,
        "idx_layers": idx_layers,
        "kda_layers": kda_layers,
        "draft_layers": draft_layers,
        "ppl": ppl,
        "caches": caches,
    }
    worker._test_backings = backings  # type: ignore[attr-defined]
    worker._test_caches = caches  # type: ignore[attr-defined]
    _ACTIVE_WORKERS.append(worker)
    return worker, backings, info


def _agent_meta(worker: bw.NixlBaseConnectorWorker) -> NixlAgentMetadata:
    assert worker.xfer_handshake_metadata is not None
    return msgspec.msgpack.decode(
        worker.xfer_handshake_metadata.agent_metadata_bytes,
        type=NixlAgentMetadata,
    )


def _handshake_decode_with_prefill(
    d_worker: NixlPullConnectorWorker,
    p_workers: list[bw.NixlBaseConnectorWorker],
    p_tp: int,
    p_dcp: int,
) -> list[int]:
    """Perform handshake using ONLY `transfer_topo.handshake_target_ranks`."""
    assert d_worker.transfer_topo is not None
    target_ranks = d_worker.transfer_topo.handshake_target_ranks(p_tp, p_dcp)
    for p_rank in target_ranks:
        meta = _agent_meta(p_workers[p_rank])
        agent = d_worker.add_remote_agent(
            meta,
            remote_tp_rank=p_rank,
            remote_tp_size=p_tp,
            remote_dcp_size=p_dcp,
        )
        d_worker._remote_agents[meta.engine_id][(0, p_rank)] = agent
    return target_ranks


@pytest.mark.parametrize(
    "p_tp,p_dcp,d_tp,d_dcp,expected_notifs_per_p_rank",
    [
        # Kimi-K3.1-Pro + DSpark primary disagg topology: P(4,4) -> D(8,8)
        # Union({r % 4}, {r // 2}) for r in 0..7 yields degrees [3, 4, 4, 3]!
        (4, 4, 8, 8, [3, 4, 4, 3]),
        # Reverse heterogeneous DCP direction: P(8,8) -> D(4,4)
        # Union({r, r+4}, {2r, 2r+1}) for r in 0..3 yields degrees [1,2,2,2,2,2,2,1]!
        (8, 8, 4, 4, [1, 2, 2, 2, 2, 2, 2, 1]),
        # Non-DCP prefill -> DCP decode: P(4,1) -> D(8,8)
        (4, 1, 8, 8, [2, 2, 2, 2]),
        # DCP prefill -> Non-DCP decode: P(4,4) -> D(8,1)
        (4, 4, 8, 1, [8, 8, 8, 8]),
    ],
)
@pytest.mark.parametrize("conv_layout", ["DS", "SD"])
@pytest.mark.parametrize(
    "cached_global_blocks,p_ssm_slots,d_extra_recompute_ssm_slot",
    [
        # Cold prompt + D allocates 1 extra SSM state slot for recomputed final token:
        # len(local_ssm) == len(remote_ssm) + 1.
        (0, [2], True),
        # Partial prefix cache hit (first 8 global blocks cached on D) + P sends
        # 3 SSM checkpoint slots while D pulls only the uncached tail state:
        # len(local_ssm) < len(remote_ssm).
        (8, [1, 3, 5], False),
    ],
)
def test_hetero_dcp_hybrid_mla_kda_gqa_end_to_end_pull_and_notifs(
    monkeypatch,
    p_tp: int,
    p_dcp: int,
    d_tp: int,
    d_dcp: int,
    expected_notifs_per_p_rank: list[int],
    conv_layout: str,
    cached_global_blocks: int,
    p_ssm_slots: list[int],
    d_extra_recompute_ssm_slot: bool,
):
    monkeypatch.setenv("VLLM_SSM_CONV_STATE_LAYOUT", conv_layout)
    get_conv_state_layout.cache_clear()

    total_global_blocks = 16
    logical_bs = 8
    kernel_bs = 4
    global_kda_heads = 8
    kda_head_dim = 4
    conv_rows = 3
    global_gqa_heads = 8
    gqa_head_dim = 4

    rng = torch.Generator().manual_seed(2026)

    # Ground-truth global tensors across all 16 logical blocks:
    mla_layers = ["model.layers.0.mla", "model.layers.2.mla"]
    idx_layers = ["model.layers.0.indexer", "model.layers.2.indexer"]
    kda_layers = ["model.layers.1.kda", "model.layers.3.kda"]
    draft_layers = ["draft_model.layers.0.attn", "draft_model.layers.1.attn"]

    mla_page_bytes = logical_bs * 16 * 2  # 256B
    idx_page_bytes = logical_bs * 8 * 1  # 64B
    global_mla = {
        name: torch.randint(
            1,
            250,
            (total_global_blocks, mla_page_bytes),
            dtype=torch.uint8,
            generator=rng,
        )
        for name in mla_layers
    }
    global_idx = {
        name: torch.randint(
            1,
            250,
            (total_global_blocks, idx_page_bytes),
            dtype=torch.uint8,
            generator=rng,
        )
        for name in idx_layers
    }
    # GQA global KV: [total_global_blocks, global_gqa_heads, logical_bs, 2*D] bf16
    global_gqa = {
        name: torch.randint(
            -400,
            400,
            (total_global_blocks, global_gqa_heads, logical_bs, 2 * gqa_head_dim),
            dtype=torch.int16,
            generator=rng,
        ).to(torch.bfloat16)
        for name in draft_layers
    }
    # KDA global conv [S, 3, H, D, conv_rows] bf16 and SSM [S, H, D, D] fp32
    global_kda_conv = {
        name: torch.randint(
            -500,
            500,
            (len(p_ssm_slots), 3, global_kda_heads, kda_head_dim, conv_rows),
            dtype=torch.int16,
            generator=rng,
        ).to(torch.bfloat16)
        for name in kda_layers
    }
    global_kda_ssm = {
        name: torch.randn(
            (len(p_ssm_slots), global_kda_heads, kda_head_dim, kda_head_dim),
            dtype=torch.float32,
            generator=rng,
        )
        for name in kda_layers
    }

    # Build Prefill workers and populate per-rank shards.
    p_num_sharded_blocks = total_global_blocks // p_dcp
    p_sharded_block_ids = [2 + i for i in range(p_num_sharded_blocks)]
    p_draft_block_ids = [4 + i for i in range(total_global_blocks)]
    prefill_req_id = "prefill-req-hetero"

    p_workers: list[NixlPullConnectorWorker] = []
    p_heads_per_kda = global_kda_heads // p_tp
    p_heads_per_gqa = global_gqa_heads // p_tp

    for p_rank in range(p_tp):
        pw, p_raws, p_info = _build_hybrid_5group_worker(
            engine_id="prefill",
            tp_rank=p_rank,
            tp_size=p_tp,
            dcp_size=p_dcp,
            logical_block_size=logical_bs,
            kernel_block_size=kernel_bs,
            conv_layout=conv_layout,
            kv_role="kv_producer",
        )
        assert isinstance(pw, NixlPullConnectorWorker)
        p_dcp_rank = p_rank % p_dcp

        # Populate DCP-sharded MLA and DSA Indexer blocks owned by p_dcp_rank.
        for local_slot_idx, blk_id in enumerate(p_sharded_block_ids):
            global_blk_idx = p_dcp_rank + local_slot_idx * p_dcp
            for name in mla_layers:
                p_raws[name].view(-1, mla_page_bytes)[blk_id].copy_(
                    global_mla[name][global_blk_idx]
                )
            for name in idx_layers:
                p_raws[name].view(-1, idx_page_bytes)[blk_id].copy_(
                    global_idx[name][global_blk_idx]
                )

        # Populate TP-sharded KDA state slots in decoupled SSM pool.
        p_kda_spec: MambaSpec = p_info["kda_spec"]  # type: ignore[assignment]
        kh0, kh1 = p_rank * p_heads_per_kda, (p_rank + 1) * p_heads_per_kda
        conv_bytes = int(np.prod(p_kda_spec.shapes[0])) * 2
        ssm_bytes = int(np.prod(p_kda_spec.shapes[1])) * 4
        for s_idx, slot_id in enumerate(p_ssm_slots):
            for name in kda_layers:
                qkv = global_kda_conv[name][s_idx, :, kh0:kh1, :, :]
                if conv_layout == "DS":
                    conv_t = qkv.reshape(3 * p_heads_per_kda * kda_head_dim, conv_rows)
                else:
                    conv_t = (
                        qkv.permute(3, 0, 1, 2)
                        .contiguous()
                        .reshape(conv_rows, 3 * p_heads_per_kda * kda_head_dim)
                    )
                ssm_t = global_kda_ssm[name][s_idx, kh0:kh1]
                page = p_raws[name].view(-1, p_kda_spec.page_size_bytes)[slot_id]
                page[:conv_bytes].copy_(conv_t.contiguous().view(torch.uint8).view(-1))
                page[conv_bytes : conv_bytes + ssm_bytes].copy_(
                    ssm_t.contiguous().view(torch.uint8).view(-1)
                )

        # Populate TP-head-sharded, non-DCP GQA draft blocks (all 16 global blocks).
        gh0, gh1 = p_rank * p_heads_per_gqa, (p_rank + 1) * p_heads_per_gqa
        p_caches: dict[str, torch.Tensor] = p_info["caches"]  # type: ignore[assignment]
        ppl: int = p_info["ppl"]  # type: ignore[assignment]
        for global_blk_idx, blk_id in enumerate(p_draft_block_ids):
            for name in draft_layers:
                # Cache shape is [num_blocks * ppl, H_p, kernel_bs, 2 * D] in LBHNC.
                logical_slice = global_gqa[name][global_blk_idx, gh0:gh1]  # [H_p, 8, 8]
                for sub in range(ppl):
                    t0, t1 = sub * kernel_bs, (sub + 1) * kernel_bs
                    p_caches[name][blk_id * ppl + sub].copy_(logical_slice[:, t0:t1, :])

        # Register the outbound lease on every Prefill rank.
        p_send_meta = NixlConnectorMetadata()
        p_send_meta.reqs_in_batch.add(prefill_req_id)
        p_send_meta.reqs_to_send[prefill_req_id] = time.perf_counter() + 120.0
        pw.start_load_kv(p_send_meta)
        p_workers.append(pw)

    # Build Decode workers, pull KV, execute DMA, and verify tensors + notifs.
    assert cached_global_blocks % d_dcp == 0
    d_cached_sharded = cached_global_blocks // d_dcp
    d_total_sharded = total_global_blocks // d_dcp
    d_uncached_sharded_ids = [
        3 + i for i in range(d_total_sharded - d_cached_sharded)
    ]
    d_uncached_draft_ids = [
        5 + i for i in range(total_global_blocks - cached_global_blocks)
    ]
    d_ssm_load_slot = 4
    d_ssm_recompute_slot = 5
    d_ssm_ids = (
        [d_ssm_load_slot, d_ssm_recompute_slot]
        if d_extra_recompute_ssm_slot
        else [d_ssm_load_slot]
    )
    d_kv_canary_block = 22
    d_ssm_canary_slot = 7

    d_heads_per_kda = global_kda_heads // d_tp
    d_heads_per_gqa = global_gqa_heads // d_tp
    notifs_by_p_agent: dict[str, list[bytes]] = defaultdict(list)

    for d_rank in range(d_tp):
        dw, d_raws, d_info = _build_hybrid_5group_worker(
            engine_id="decode",
            tp_rank=d_rank,
            tp_size=d_tp,
            dcp_size=d_dcp,
            logical_block_size=logical_bs,
            kernel_block_size=kernel_bs,
            conv_layout=conv_layout,
            kv_role="kv_consumer",
        )
        assert isinstance(dw, NixlPullConnectorWorker)
        assert dw.compat_hash == p_workers[0].compat_hash

        # Stamp canary bytes in untouched KV & SSM slots (plus extra recompute slot).
        for name in mla_layers + idx_layers + draft_layers:
            page_sz = d_raws[name].numel() // 24
            d_raws[name].view(24, page_sz)[d_kv_canary_block].fill_(0xA5)
            # Also stamp cached prefix blocks to verify pull never overwrites them.
            d_raws[name].view(24, page_sz)[0].fill_(0x5A)
        d_kda_spec: MambaSpec = d_info["kda_spec"]  # type: ignore[assignment]
        for name in kda_layers:
            ssm_pages = d_raws[name].view(-1, d_kda_spec.page_size_bytes)
            ssm_pages[d_ssm_canary_slot].fill_(0xA5)
            if d_extra_recompute_ssm_slot:
                ssm_pages[d_ssm_recompute_slot].fill_(0xEE)

        target_p_ranks = _handshake_decode_with_prefill(dw, p_workers, p_tp, p_dcp)
        assert len(target_p_ranks) >= 1

        decode_req_id = f"decode-req-r{d_rank}"
        # 5-tuple matching all 5 kv_cache_groups (group 0 has enable_kv_transfer=False,
        # so transfer_group_ids == (1, 2, 3, 4)).
        local_num_computed = (
            999,  # group 0 (non-transferable; must be ignored via transfer_group_ids!)
            d_cached_sharded,
            d_cached_sharded,
            len(p_ssm_slots) - 1,
            cached_global_blocks,
        )
        recv_meta = NixlConnectorMetadata()
        recv_meta.add_new_req_to_recv(
            request_id=decode_req_id,
            local_block_ids=(
                d_uncached_sharded_ids,
                d_uncached_sharded_ids,
                d_ssm_ids,
                d_uncached_draft_ids,
            ),
            local_num_computed_blocks=local_num_computed,
            awaiting_kvs=True,
            kv_transfer_params={
                "remote_block_ids": (
                    p_sharded_block_ids,
                    p_sharded_block_ids,
                    p_ssm_slots,
                    p_draft_block_ids,
                ),
                "remote_engine_id": "prefill",
                "remote_request_id": prefill_req_id,
                "remote_host": "prefill-host",
                "remote_port": 1234,
                "tp_size": p_tp,
                "dcp_size": p_dcp,
                "remote_num_tokens": total_global_blocks * logical_bs,
            },
        )
        dw.start_load_kv(recv_meta)
        d_nixl: _RecordingNixl = dw.nixl_wrapper  # type: ignore[assignment]
        copied_bytes = _execute_recorded_xfers(d_nixl)
        assert copied_bytes > 0

        res = dw.get_transfer_results()
        assert res.finished_recving == {decode_req_id}
        assert not res.failed_recving

        # Every handshook P rank must receive exactly 1 notification from this D rank.
        assert len(d_nixl.sent_notifs) == len(target_p_ranks)
        assert {agent for agent, _ in d_nixl.sent_notifs} == {
            f"prefill-rank{r}" for r in target_p_ranks
        }
        for agent, msg in d_nixl.sent_notifs:
            notifs_by_p_agent[agent].append(msg)

        # 1. Verify DCP-sharded Sparse MLA & DSA Indexer byte-for-byte.
        d_dcp_rank = d_rank % d_dcp
        for idx_in_uncached, blk_id in enumerate(d_uncached_sharded_ids):
            global_blk_idx = (
                d_dcp_rank + (d_cached_sharded + idx_in_uncached) * d_dcp
            )
            for name in mla_layers:
                actual = d_raws[name].view(-1, mla_page_bytes)[blk_id]
                assert torch.equal(actual, global_mla[name][global_blk_idx])
            for name in idx_layers:
                actual = d_raws[name].view(-1, idx_page_bytes)[blk_id]
                assert torch.equal(actual, global_idx[name][global_blk_idx])

        # 2. Verify TP-sharded KDA [Q_r, K_r, V_r] conv + SSM state byte-for-byte
        #    (from the latest P checkpoint slot `p_ssm_slots[-1]`).
        kh0, kh1 = d_rank * d_heads_per_kda, (d_rank + 1) * d_heads_per_kda
        for name in kda_layers:
            ssm_pages = d_raws[name].view(-1, d_kda_spec.page_size_bytes)
            actual_conv, actual_ssm = _unpack_kda_slot(
                ssm_pages[d_ssm_load_slot], d_kda_spec
            )
            exp_qkv = global_kda_conv[name][-1, :, kh0:kh1, :, :]
            if conv_layout == "DS":
                exp_conv = exp_qkv.reshape(
                    3 * d_heads_per_kda * kda_head_dim, conv_rows
                )
            else:
                exp_conv = (
                    exp_qkv.permute(3, 0, 1, 2)
                    .contiguous()
                    .reshape(conv_rows, 3 * d_heads_per_kda * kda_head_dim)
                )
            assert torch.equal(actual_conv, exp_conv)
            assert torch.equal(actual_ssm, global_kda_ssm[name][-1, kh0:kh1])
            assert torch.all(ssm_pages[d_ssm_canary_slot] == 0xA5)
            if d_extra_recompute_ssm_slot:
                assert torch.all(ssm_pages[d_ssm_recompute_slot] == 0xEE)

        # 3. Verify TP-head-sharded, non-DCP GQA draft cache byte-for-byte.
        gh0, gh1 = d_rank * d_heads_per_gqa, (d_rank + 1) * d_heads_per_gqa
        d_caches: dict[str, torch.Tensor] = d_info["caches"]  # type: ignore[assignment]
        ppl = d_info["ppl"]  # type: ignore[assignment]
        for idx_in_uncached, blk_id in enumerate(d_uncached_draft_ids):
            global_blk_idx = cached_global_blocks + idx_in_uncached
            for name in draft_layers:
                expected_blk = global_gqa[name][global_blk_idx, gh0:gh1]
                reconstructed = torch.cat(
                    [d_caches[name][blk_id * ppl + sub] for sub in range(ppl)],
                    dim=1,
                )
                assert torch.equal(reconstructed, expected_blk)

        # 4. Verify untouched KV canaries and cached prefix sentinel bytes.
        for name in mla_layers + idx_layers + draft_layers:
            page_sz = d_raws[name].numel() // 24
            assert torch.all(d_raws[name].view(24, page_sz)[d_kv_canary_block] == 0xA5)
            assert torch.all(d_raws[name].view(24, page_sz)[0] == 0x5A)

    # 5. Verify exact per-producer-rank notif counts & KVOutputAggregator release.
    aggregator = KVOutputAggregator(expected_finished_count=p_tp)
    p_outputs: list[ModelRunnerOutput | None] = []
    for p_rank, pw in enumerate(p_workers):
        agent_key = f"prefill-rank{p_rank}"
        msgs = notifs_by_p_agent[agent_key]
        expected_cnt = expected_notifs_per_p_rank[p_rank]
        assert len(msgs) == expected_cnt, (
            f"P rank {p_rank} expected {expected_cnt} notifs, got {len(msgs)}: {msgs}"
        )
        assert all(m == f"{prefill_req_id}:{expected_cnt}".encode() for m in msgs)

        p_nixl: _RecordingNixl = pw.nixl_wrapper  # type: ignore[assignment]
        # Deliver first expected_cnt - 1 notifications: P rank must NOT free yet!
        for partial_msg in msgs[:-1]:
            p_nixl.inbox_notifs.append(partial_msg)
            partial_res = pw.get_transfer_results()
            assert partial_res.finished_sending == set()
            assert prefill_req_id in pw._reqs_to_send

        # Deliver the final expected notification: P rank frees immediately!
        p_nixl.inbox_notifs.append(msgs[-1])
        final_res = pw.get_transfer_results()
        assert final_res.finished_sending == {prefill_req_id}
        assert prefill_req_id not in pw._reqs_to_send
        assert prefill_req_id not in pw._reqs_to_process
        p_outputs.append(
            ModelRunnerOutput(
                req_ids=[prefill_req_id],
                sampled_token_ids=[[1]],
                logprobs=None,
                prompt_logprobs_dict={},
                pooler_output=None,
                kv_connector_output=KVConnectorOutput(
                    finished_sending=final_res.finished_sending
                ),
            )
        )

    agg = aggregator.aggregate(p_outputs, output_rank=0)
    assert agg is not None and agg.kv_connector_output is not None
    assert agg.kv_connector_output.finished_sending == {prefill_req_id}


@pytest.mark.parametrize("full_prefix_hit", [False, True])
def test_hetero_dcp_short_prompt_and_full_hit_notify_all_producer_ranks(
    monkeypatch, full_prefix_hit: bool
):
    """When a short prompt (< 8 global blocks) leaves trailing D DCP ranks with
    no MLA blocks on their paired P DCP rank (or on a full prefix-cache hit),
    every P rank still receives its exact `[3, 4, 4, 3]` notifications."""
    monkeypatch.setenv("VLLM_SSM_CONV_STATE_LAYOUT", "DS")
    get_conv_state_layout.cache_clear()

    p_tp, p_dcp, d_tp, d_dcp = 4, 4, 8, 8
    prefill_req_id = "prefill-short"
    p_workers: list[NixlPullConnectorWorker] = []
    for p_rank in range(p_tp):
        pw, _, _ = _build_hybrid_5group_worker(
            engine_id="prefill",
            tp_rank=p_rank,
            tp_size=p_tp,
            dcp_size=p_dcp,
            kv_role="kv_producer",
        )
        assert isinstance(pw, NixlPullConnectorWorker)
        send_meta = NixlConnectorMetadata()
        send_meta.reqs_in_batch.add(prefill_req_id)
        send_meta.reqs_to_send[prefill_req_id] = time.perf_counter() + 120.0
        pw.start_load_kv(send_meta)
        p_workers.append(pw)

    # 1 scheduler block on P (4 global blocks 0..3) -> D ranks 4..7 have
    # positions [4..7] with zero MLA blocks on P!
    notifs_by_p_agent: dict[str, list[bytes]] = defaultdict(list)
    for d_rank in range(d_tp):
        dw, _, _ = _build_hybrid_5group_worker(
            engine_id="decode",
            tp_rank=d_rank,
            tp_size=d_tp,
            dcp_size=d_dcp,
            kv_role="kv_consumer",
        )
        assert isinstance(dw, NixlPullConnectorWorker)
        _handshake_decode_with_prefill(dw, p_workers, p_tp, p_dcp)

        local_blocks: tuple[list[int], ...] = (
            () if full_prefix_hit else ([1], [1], [2], [1, 2, 3, 4])
        )
        recv_meta = NixlConnectorMetadata()
        recv_meta.add_new_req_to_recv(
            request_id=f"d-short-{d_rank}",
            local_block_ids=local_blocks,
            local_num_computed_blocks=(0, 0, 0, 0, 0),
            awaiting_kvs=not full_prefix_hit,
            kv_transfer_params={
                "remote_block_ids": ([1], [1], [2], [1, 2, 3, 4]),
                "remote_engine_id": "prefill",
                "remote_request_id": prefill_req_id,
                "remote_host": "prefill-host",
                "remote_port": 1234,
                "tp_size": p_tp,
                "dcp_size": p_dcp,
            },
        )
        dw.start_load_kv(recv_meta)
        d_nixl: _RecordingNixl = dw.nixl_wrapper  # type: ignore[assignment]
        if full_prefix_hit:
            assert len(d_nixl.xfers) == 0
        else:
            _execute_recorded_xfers(d_nixl)
        res = dw.get_transfer_results()
        expected_done = set() if full_prefix_hit else {f"d-short-{d_rank}"}
        assert res.finished_recving == expected_done
        for agent, msg in d_nixl.sent_notifs:
            notifs_by_p_agent[agent].append(msg)

    for p_rank, expected_cnt in enumerate([3, 4, 4, 3]):
        msgs = notifs_by_p_agent[f"prefill-rank{p_rank}"]
        assert msgs == [f"{prefill_req_id}:{expected_cnt}".encode()] * expected_cnt
        p_nixl = p_workers[p_rank].nixl_wrapper  # type: ignore[assignment]
        p_nixl.inbox_notifs.extend(msgs)
        assert p_workers[p_rank].get_transfer_results().finished_sending == {
            prefill_req_id
        }


@pytest.mark.parametrize(
    "p_tp,p_dcp,d_tp,d_dcp",
    [(4, 4, 8, 8), (8, 8, 4, 4)],
)
def test_hetero_dcp_pull_supports_dcp_replicated_mla_draft_group(
    monkeypatch, p_tp: int, p_dcp: int, d_tp: int, d_dcp: int
):
    """A DCP-replicated MLA draft (`MLAAttentionSpec(dcp_sharded=False)`) is
    pulled whole from a single source rank on every DCP decode rank."""
    monkeypatch.setenv("VLLM_SSM_CONV_STATE_LAYOUT", "DS")
    get_conv_state_layout.cache_clear()

    total_global_blocks = 8
    logical_bs = 8
    mla_draft_bytes = logical_bs * 12 * 2  # 192B
    rng = torch.Generator().manual_seed(99)
    expected_draft = {
        name: torch.randint(
            1,
            250,
            (total_global_blocks, mla_draft_bytes),
            dtype=torch.uint8,
            generator=rng,
        )
        for name in ("draft_model.layers.0.attn", "draft_model.layers.1.attn")
    }

    p_sharded_ids = list(range(1, 1 + cdiv(total_global_blocks, p_dcp)))
    p_draft_ids = list(range(2, 2 + total_global_blocks))
    p_workers: list[NixlPullConnectorWorker] = []
    for p_rank in range(p_tp):
        pw, p_raws, _ = _build_hybrid_5group_worker(
            engine_id="prefill",
            tp_rank=p_rank,
            tp_size=p_tp,
            dcp_size=p_dcp,
            logical_block_size=logical_bs,
            mla_draft=True,
            kv_role="kv_producer",
        )
        assert isinstance(pw, NixlPullConnectorWorker)
        assert pw._dcp_replicated_groups == {3}
        for blk_idx, blk_id in enumerate(p_draft_ids):
            for name, data in expected_draft.items():
                p_raws[name].view(-1, mla_draft_bytes)[blk_id].copy_(data[blk_idx])
        p_workers.append(pw)

    d_sharded_ids = list(range(1, 1 + cdiv(total_global_blocks, d_dcp)))
    d_draft_ids = list(range(3, 3 + total_global_blocks))
    for d_rank in range(d_tp):
        dw, d_raws, _ = _build_hybrid_5group_worker(
            engine_id="decode",
            tp_rank=d_rank,
            tp_size=d_tp,
            dcp_size=d_dcp,
            logical_block_size=logical_bs,
            mla_draft=True,
            kv_role="kv_consumer",
        )
        assert isinstance(dw, NixlPullConnectorWorker)
        assert dw._dcp_replicated_groups == {3}
        _handshake_decode_with_prefill(dw, p_workers, p_tp, p_dcp)
        # Replicated MLA draft group selects exactly 1 source rank per D rank.
        assert len(dw.source_ranks["prefill"][3]) == 1

        recv_meta = NixlConnectorMetadata()
        recv_meta.add_new_req_to_recv(
            request_id=f"d-mla-draft-{d_rank}",
            local_block_ids=(d_sharded_ids, d_sharded_ids, [1], d_draft_ids),
            local_num_computed_blocks=(0, 0, 0, 0, 0),
            awaiting_kvs=True,
            kv_transfer_params={
                "remote_block_ids": (p_sharded_ids, p_sharded_ids, [1], p_draft_ids),
                "remote_engine_id": "prefill",
                "remote_request_id": "p-mla-draft",
                "remote_host": "prefill-host",
                "remote_port": 1234,
                "tp_size": p_tp,
                "dcp_size": p_dcp,
            },
        )
        dw.start_load_kv(recv_meta)
        _execute_recorded_xfers(dw.nixl_wrapper)  # type: ignore[arg-type]
        assert dw.get_transfer_results().finished_recving == {f"d-mla-draft-{d_rank}"}
        for blk_idx, blk_id in enumerate(d_draft_ids):
            for name, data in expected_draft.items():
                actual = d_raws[name].view(-1, mla_draft_bytes)[blk_id]
                assert torch.equal(actual, data[blk_idx])


def test_validation_rejects_push_mode_and_non_divisible_tp_under_dcp(monkeypatch):
    monkeypatch.setenv("VLLM_SSM_CONV_STATE_LAYOUT", "DS")
    get_conv_state_layout.cache_clear()

    # 1. Push mode with DCP-replicated MLA draft is rejected even at equal DCP>1.
    push_p, _, _ = _build_hybrid_5group_worker(
        engine_id="push-p",
        tp_rank=0,
        tp_size=4,
        dcp_size=4,
        mla_draft=True,
        kv_role="kv_producer",
        worker_cls=NixlPushConnectorWorker,
    )
    push_d, _, _ = _build_hybrid_5group_worker(
        engine_id="push-d",
        tp_rank=0,
        tp_size=4,
        dcp_size=4,
        mla_draft=True,
        kv_role="kv_consumer",
        worker_cls=NixlPushConnectorWorker,
    )
    try:
        with pytest.raises(NotImplementedError, match="DCP-replicated MLA draft"):
            push_p.add_remote_agent(
                _agent_meta(push_d),
                remote_tp_rank=0,
                remote_tp_size=4,
                remote_dcp_size=4,
            )
    finally:
        push_p.shutdown()
        push_d.shutdown()

    # 2. Non-divisible TP sizes (e.g. local TP=6, DCP=2 vs remote TP=4, DCP=4)
    #    must be rejected both by handshake_target_ranks and handshake validation.
    pull_p, _, _ = _build_hybrid_5group_worker(
        engine_id="p4",
        tp_rank=0,
        tp_size=4,
        dcp_size=4,
        kv_role="kv_producer",
    )
    pull_d, _, _ = _build_hybrid_5group_worker(
        engine_id="d4",
        tp_rank=0,
        tp_size=4,
        dcp_size=2,
        kv_role="kv_consumer",
    )
    p_meta = _agent_meta(pull_p)
    pull_d.add_remote_agent(
        p_meta, remote_tp_rank=0, remote_tp_size=4, remote_dcp_size=4
    )
    assert pull_d.transfer_topo is not None
    pull_d.transfer_topo.tp_size = 6
    with pytest.raises(AssertionError, match="not divisible"):
        pull_d.transfer_topo.handshake_target_ranks(4, 4)
    with pytest.raises(RuntimeError, match="divisible local and remote TP sizes"):
        validate_remote_agent_handshake(
            pull_d, p_meta, remote_tp_size=4, remote_dcp_size=4
        )


def test_transfer_topology_hybrid_dcp_handshake_and_consumer_counts():
    topo_base = TransferTopology(
        tp_rank=0,
        tp_size=8,
        block_size=64,
        engine_id="decode",
        is_mla=True,
        is_mamba=True,
        total_num_kv_heads=1,
        attn_backends=[],
        dcp_size=8,
        has_sharded_dcp_groups=True,
        has_unsharded_dcp_groups=True,
    )
    targets = [
        replace(topo_base, tp_rank=r).handshake_target_ranks(4, 4) for r in range(8)
    ]
    assert targets == [[0], [0, 1], [1, 2], [1, 3], [0, 2], [1, 2], [2, 3], [3]]
    counts = [topo_base.dcp_consumer_count(4, 4, remote_rank=p) for p in range(4)]
    assert counts == [3, 4, 4, 3]
