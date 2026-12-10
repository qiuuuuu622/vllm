# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for decoupled SSM/KDA state pool and fine-grained MLA KV pages.

Covers:
  - Opt-in flag/env/CLI activation with unchanged default coupled behavior
  - Platform block-size configuration keeping MLA blocks fine-grained (64/128)
  - Dual-pool `get_kv_cache_configs` separation, PP convergence, and tensor views
  - Independent `KVCacheManager` block pools for MLA pages and SSM state slots
  - Quantified tail-fragmentation and usable-capacity comparison on 83.05 GiB
    6000D at 200 concurrent sequences (`block_size=3584` vs decoupled `64`/`128`)
  - NIXL hetero-TP decoupled geometry handshake and bit-exact Pull/Push KV +
    KDA state transfer
"""

from __future__ import annotations

import ctypes
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import msgspec
import numpy as np
import pytest
import torch

from tests.v1.core.utils import full_layer, mamba_layer
from tests.v1.kv_connector.unit.utils import (
    create_vllm_config,
    expand_strided_descs,
    gdn_spec,
)
from vllm.config import CacheConfig
from vllm.distributed.kv_transfer.kv_connector.utils import clip_ssm_state_blocks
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
from vllm.engine.arg_utils import EngineArgs
from vllm.model_executor.layers.mamba.mamba_utils import get_conv_state_layout
from vllm.platforms.interface import Platform
from vllm.utils.argparse_utils import FlexibleArgumentParser
from vllm.utils.mem_constants import GiB_bytes
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_planning import (
    finalize_extensible_kv_cache,
    get_global_kv_cache_groups,
    get_kv_cache_configs,
    get_kv_cache_groups,
    shrink_kv_cache_configs_with_ssm_pool,
)
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    KVCacheBlock,
    KVCacheBlockCopy,
    generate_scheduler_kv_cache_config,
    get_kv_cache_capacity,
    get_max_concurrency_for_kv_cache_config,
    resolve_kv_cache_block_sizes,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    FullAttentionManager,
    MambaManager,
)
from vllm.v1.kv_cache_interface import (
    DS_MLA_STATE_CONTENT_BYTES,
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroup,
    KVCacheLayerConfig,
    KVCacheTensor,
    KVQuantMode,
    MambaSpec,
    MLAAttentionSpec,
)
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.request import Request
from vllm.v1.worker.utils import (
    allocate_kv_cache,
    copy_kv_cache_blocks_inplace,
    split_device_kv_caches_by_pool,
)

pytestmark = pytest.mark.cpu_test


@pytest.fixture(autouse=True)
def _reset_conv_layout_cache():
    get_conv_state_layout.cache_clear()
    yield
    get_conv_state_layout.cache_clear()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_planning_config(
    *,
    block_size: int,
    max_model_len: int = 131072,
    max_num_seqs: int = 200,
    enable_prefix_caching: bool = True,
    decouple_ssm_kv_pages: bool = False,
    ssm_state_pool_checkpoint_slots: int | None = None,
    ssm_state_pool_memory_fraction: float | None = None,
    layout: KVCacheLayout = KVCacheLayout.LBNHC,
    tp_size: int = 1,
    pp_size: int = 1,
    num_gpu_blocks_override: int | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        model_config=SimpleNamespace(
            max_model_len=max_model_len,
            original_max_model_len=max_model_len,
            is_hybrid=True,
            use_mla=True,
            dtype=torch.bfloat16,
            supports_kv_cache_grouping=False,
        ),
        cache_config=SimpleNamespace(
            block_size=block_size,
            user_specified_block_size=True,
            cache_dtype="fp8_ds_mla",
            enable_prefix_caching=enable_prefix_caching,
            prefix_cache_retention_interval=0,
            prefix_match_unit=None,
            decouple_ssm_kv_pages=decouple_ssm_kv_pages,
            ssm_state_pool_checkpoint_slots=ssm_state_pool_checkpoint_slots,
            ssm_state_pool_memory_fraction=ssm_state_pool_memory_fraction,
            mamba_block_size=block_size if enable_prefix_caching else max_model_len,
            mamba_page_size_padded=None,
            kv_cache_dtype_skip_layers=[],
            num_gpu_blocks_override=num_gpu_blocks_override,
            enable_extensible_kv_cache=False,
            resolved_gpu_memory_utilization=0.92,
            kv_cache_layout=layout.name,
            get_resolved_kv_cache_layout=lambda: layout,
        ),
        scheduler_config=SimpleNamespace(
            max_num_seqs=max_num_seqs,
            max_num_batched_tokens=8192,
            disable_hybrid_kv_cache_manager=False,
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp_size,
            pipeline_parallel_size=pp_size,
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
            world_size=tp_size * pp_size,
        ),
        attention_config=SimpleNamespace(hisparse_config=None),
        device_config=SimpleNamespace(device_type="cuda"),
        kv_transfer_config=None,
        max_in_flight_tokens=8192,
        num_reprefillable_tokens=0,
    )


def _glm53_flash_layer_configs(
    *,
    mla_block_size: int,
    tp_size: int = 4,
    num_mla_layers: int = 11,
    num_kda_layers: int = 34,
    enable_prefix_caching: bool = True,
    mamba_page_size_padded: int | None = None,
    conv_layout: str = "SD",
    global_kda_heads: int = 64,
    kda_head_dim: int = 128,
    conv_rows: int = 3,
    mla_bytes_per_token: int = DS_MLA_STATE_CONTENT_BYTES["fp8_ds_mla"],
    num_prefill_checkpoint_blocks: int = 1,
) -> dict[str, KVCacheLayerConfig]:
    """Build GLM-5.3-Flash layer specs (34 KDA + 11 DSA MLA)."""
    local_heads = global_kda_heads // tp_size
    conv_dim = 3 * local_heads * kda_head_dim
    conv_shape = (conv_dim, conv_rows) if conv_layout == "DS" else (conv_rows, conv_dim)
    kda_spec = MambaSpec(
        block_size=mla_block_size,
        shapes=(conv_shape, (local_heads, kda_head_dim, kda_head_dim)),
        dtypes=(torch.bfloat16, torch.float32),
        page_size_padded=mamba_page_size_padded,
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )
    mla_spec = MLAAttentionSpec(
        block_size=mla_block_size,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.uint8,
        cache_dtype_str="fp8_ds_mla",
        kv_quant_mode=KVQuantMode.FP8_PER_TENSOR,
        state_content_bytes=mla_bytes_per_token,
    )

    layers: dict[str, KVCacheLayerConfig] = {}
    # Interleave 3 KDA layers per MLA layer to match GLM-5.3-Flash depth layout.
    kda_emitted = 0
    mla_emitted = 0
    layer_idx = 0
    while kda_emitted < num_kda_layers or mla_emitted < num_mla_layers:
        for _ in range(3):
            if kda_emitted < num_kda_layers:
                layers[f"model.layers.{layer_idx}.linear_attn"] = mamba_layer(
                    kda_spec,
                    enable_prefix_caching=enable_prefix_caching,
                    num_speculative_blocks=0,
                    num_prefill_checkpoint_blocks=(
                        num_prefill_checkpoint_blocks if enable_prefix_caching else 0
                    ),
                )
                kda_emitted += 1
                layer_idx += 1
        if mla_emitted < num_mla_layers:
            layers[f"model.layers.{layer_idx}.self_attn"] = full_layer(mla_spec)
            mla_emitted += 1
            layer_idx += 1
    return layers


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


def _decode_agent_meta(worker: bw.NixlBaseConnectorWorker) -> NixlAgentMetadata:
    assert worker.xfer_handshake_metadata is not None
    return msgspec.msgpack.decode(
        worker.xfer_handshake_metadata.agent_metadata_bytes,
        type=NixlAgentMetadata,
    )


def _unpack_kda_views(
    raw_bytes: torch.Tensor,
    spec: MambaSpec,
    num_slots: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    pages = raw_bytes.view(num_slots, spec.page_size_bytes)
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


def _build_decoupled_nixl_worker(
    *,
    engine_id: str,
    tp_rank: int,
    tp_size: int,
    pp_size: int,
    mla_layers: list[str],
    kda_layers: list[str],
    mla_block_size: int,
    num_mla_blocks: int,
    ssm_num_blocks: int,
    conv_layout: str,
    global_heads: int = 8,
    head_dim: int = 4,
    conv_rows: int = 3,
    mla_head_size: int = 16,
    enable_prefix_caching: bool = True,
    worker_cls: type[bw.NixlBaseConnectorWorker] = NixlPullConnectorWorker,
    kv_role: str = "kv_consumer",
    kernel_block_size: int | None = None,
) -> tuple[bw.NixlBaseConnectorWorker, dict[str, torch.Tensor], MambaSpec]:
    """Build a NIXL worker backed by decoupled MLA KV pages and KDA state slots.

    MLA layers run kernel blocks of `kernel_block_size` tokens (default: the
    whole block)."""
    kernel_block_size = kernel_block_size or mla_block_size
    mla_spec = MLAAttentionSpec(
        block_size=mla_block_size,
        num_kv_heads=1,
        head_size=mla_head_size,
        dtype=torch.bfloat16,
    )
    local_heads = global_heads // tp_size
    conv_dim = 3 * local_heads * head_dim
    conv_shape = (conv_dim, conv_rows) if conv_layout == "DS" else (conv_rows, conv_dim)
    kda_spec = gdn_spec(
        conv_dim=0 if conv_layout == "DS" else 1,
        block_size=mla_block_size,
        shapes=(conv_shape, (local_heads, head_dim, head_dim)),
        dtypes=(torch.bfloat16, torch.float32),
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )

    mla_group = KVCacheGroup(
        dict.fromkeys(mla_layers, mla_spec),
        FullAttentionManager.config(),
        mla_block_size,
        unprojected_specs=(mla_spec,),
        ssm_state_pool=False,
    )
    kda_group = KVCacheGroup(
        dict.fromkeys(kda_layers, kda_spec),
        MambaManager.config(
            enable_prefix_caching=enable_prefix_caching,
            num_speculative_blocks=0,
        ),
        mla_block_size,
        unprojected_specs=(kda_spec,),
        ssm_state_pool=True,
    )

    kv_tensors: list[KVCacheTensor] = []
    if mla_layers:
        mla_page = mla_spec.page_size_bytes
        mla_layer_stride = num_mla_blocks * mla_page
        kv_tensors.append(
            KVCacheTensor(
                size=len(mla_layers) * mla_layer_stride,
                layers=list(mla_layers),
                layer_stride=mla_layer_stride,
                block_stride=mla_page,
                offset=0,
                ssm_state_pool=False,
            )
        )
    if kda_layers:
        kda_page = kda_spec.page_size_bytes
        kda_layer_stride = ssm_num_blocks * kda_page
        kv_tensors.append(
            KVCacheTensor(
                size=len(kda_layers) * kda_layer_stride,
                layers=list(kda_layers),
                layer_stride=kda_layer_stride,
                block_stride=kda_page,
                offset=0,
                ssm_state_pool=True,
            )
        )

    kv_cache_config = KVCacheConfig(
        num_blocks=num_mla_blocks,
        ssm_num_blocks=ssm_num_blocks,
        kv_cache_tensors=kv_tensors,
        kv_cache_groups=[mla_group, kda_group],
    )
    caches = allocate_kv_cache(
        kv_cache_config,
        device=torch.device("cpu"),
        layout=KVCacheLayout.LBNHC,
        kernel_block_sizes=[kernel_block_size, mla_block_size],
    )

    vllm_config = create_vllm_config(block_size=mla_block_size, kv_role=kv_role)
    assert vllm_config.kv_transfer_config is not None
    vllm_config.cache_config.enable_prefix_caching = enable_prefix_caching
    vllm_config.cache_config.decouple_ssm_kv_pages = True
    vllm_config.scheduler_config.disable_hybrid_kv_cache_manager = False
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
    ):
        worker = worker_cls(vllm_config, engine_id, kv_cache_config)
        worker.use_mla = True
        worker.register_kv_caches(caches)

    raw_by_layer = {
        name: tensor.contiguous().view(torch.uint8).view(-1)
        if not tensor.is_contiguous()
        else tensor.view(torch.uint8).view(-1)
        for name, tensor in caches.items()
    }
    worker._test_caches = caches  # type: ignore
    return worker, raw_by_layer, kda_spec


# ---------------------------------------------------------------------------
# 1. Config, Env Var, CLI, and Platform Block-Size Alignment
# ---------------------------------------------------------------------------


def test_decouple_ssm_kv_pages_env_and_cli_activation(monkeypatch, tmp_path):
    monkeypatch.delenv("VLLM_DECOUPLE_SSM_KV_PAGES", raising=False)
    default_cfg = CacheConfig()
    assert default_cfg.decouple_ssm_kv_pages is False
    assert default_cfg.ssm_state_pool_checkpoint_slots is None

    monkeypatch.setenv("VLLM_DECOUPLE_SSM_KV_PAGES", "1")
    env_cfg = CacheConfig()
    assert env_cfg.decouple_ssm_kv_pages is True

    monkeypatch.delenv("VLLM_DECOUPLE_SSM_KV_PAGES", raising=False)
    monkeypatch.setattr("vllm.platforms.current_platform.device_type", "cpu")
    parser = FlexibleArgumentParser()
    EngineArgs.add_cli_args(parser)
    parsed = parser.parse_args(
        [
            "--model",
            str(tmp_path),
            "--decouple-ssm-kv-pages",
            "--ssm-state-pool-checkpoint-slots",
            "128",
        ]
    )
    args = EngineArgs.from_cli_args(parsed)
    assert args.decouple_ssm_kv_pages is True
    assert args.ssm_state_pool_checkpoint_slots == 128


@pytest.mark.parametrize("attn_block_size", [64, 128])
def test_platform_decoupled_block_size_avoids_mamba_inflation(attn_block_size: int):
    """Decoupled mode keeps MLA block_size at 64/128 and skips page padding."""
    fake_backend = MagicMock()
    fake_backend.get_name.return_value = "FLASHMLA"
    fake_backend.get_supported_kernel_block_sizes.return_value = [64, 128]
    fake_backend.supports_block_size.side_effect = lambda bs: bs in (64, 128)
    fake_backend.supported_kv_cache_layouts.return_value = [KVCacheLayout.LBNHC]

    cfg = _make_planning_config(
        block_size=attn_block_size,
        decouple_ssm_kv_pages=True,
        enable_prefix_caching=True,
    )
    cfg.cache_config.mamba_block_size = None
    cfg.quant_config = None
    cfg.compilation_config = SimpleNamespace(static_forward_context={})

    with (
        patch.object(Platform, "_find_non_ssm_backends", return_value=[fake_backend]),
        patch.object(
            Platform,
            "_align_hybrid_block_size",
            side_effect=AssertionError("must skip coupled hybrid alignment"),
        ),
        patch(
            "vllm.model_executor.layers.mamba.abstract."
            "get_mamba_prefill_checkpoint_alignment",
            return_value=64,
        ),
    ):
        Platform.update_block_size_for_backend(cfg)

    assert cfg.cache_config.block_size == attn_block_size
    assert cfg.cache_config.mamba_block_size == attn_block_size
    assert cfg.cache_config.mamba_page_size_padded is None


# ---------------------------------------------------------------------------
# 2. Dual-Pool Separation, Worker Allocation, and KVCacheManager Runtime
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mla_block_size", [64, 128])
def test_get_kv_cache_configs_separates_mla_and_kda_pools(mla_block_size: int):
    """Decoupled planning creates two independent pools with zero KDA padding."""
    vllm_config = _make_planning_config(
        block_size=mla_block_size,
        max_model_len=131072,
        max_num_seqs=200,
        enable_prefix_caching=True,
        decouple_ssm_kv_pages=True,
        ssm_state_pool_checkpoint_slots=200,
        tp_size=4,
    )
    layers = _glm53_flash_layer_configs(
        mla_block_size=mla_block_size,
        tp_size=4,
        num_mla_layers=11,
        num_kda_layers=34,
    )

    global_groups = get_global_kv_cache_groups(vllm_config, [layers])
    assert len(global_groups) == 2

    mla_group, kda_group = global_groups
    assert not mla_group.ssm_state_pool
    assert kda_group.ssm_state_pool
    assert len(mla_group.layer_names) == 11
    assert len(kda_group.layer_names) == 34
    assert mla_group.block_size == mla_block_size
    assert kda_group.block_size == mla_block_size

    # 83.05 GiB KV memory budget.
    avail_bytes = int(83.05 * GiB_bytes)
    configs = get_kv_cache_configs(vllm_config, [layers], [avail_bytes], global_groups)
    assert len(configs) == 1
    cfg = configs[0]
    assert cfg.has_decoupled_ssm_pool

    # 1 null slot + 200 seqs * 3 slots/req (2 + 1 prefill checkpoint) + 200 cp slots.
    expected_ssm_slots = 1 + 200 * 3 + 200
    assert cfg.ssm_num_blocks == expected_ssm_slots

    mla_tensors = [t for t in cfg.kv_cache_tensors if not t.ssm_state_pool]
    ssm_tensors = [t for t in cfg.kv_cache_tensors if t.ssm_state_pool]
    assert len(mla_tensors) == 1
    assert len(ssm_tensors) == 1
    assert len(mla_tensors[0].layers) == 11
    assert len(ssm_tensors[0].layers) == 34
    assert mla_tensors[0].size + ssm_tensors[0].size <= avail_bytes
    assert mla_tensors[0].size != ssm_tensors[0].size

    # Verify separate physical buffers and exact tensor shapes on a smaller allocation.
    small_cfg = _make_planning_config(
        block_size=mla_block_size,
        max_model_len=2048,
        max_num_seqs=4,
        enable_prefix_caching=True,
        decouple_ssm_kv_pages=True,
        ssm_state_pool_checkpoint_slots=4,
        tp_size=4,
        num_gpu_blocks_override=32,
    )
    small_layers = _glm53_flash_layer_configs(
        mla_block_size=mla_block_size,
        tp_size=4,
        num_mla_layers=2,
        num_kda_layers=3,
        global_kda_heads=16,
        kda_head_dim=16,
    )
    small_groups = get_global_kv_cache_groups(small_cfg, [small_layers])
    small_kv_cfg = get_kv_cache_configs(
        small_cfg, [small_layers], [1 * GiB_bytes], small_groups
    )[0]
    allocated = allocate_kv_cache(
        small_kv_cfg,
        device=torch.device("cpu"),
        layout=KVCacheLayout.LBNHC,
    )
    mla_ptrs = {
        allocated[n].untyped_storage().data_ptr() for n in small_groups[0].layer_names
    }
    kda_ptrs = {
        allocated[n].untyped_storage().data_ptr() for n in small_groups[1].layer_names
    }
    assert len(mla_ptrs) == 1
    assert len(kda_ptrs) == 1
    assert mla_ptrs.isdisjoint(kda_ptrs)
    for name in small_groups[0].layer_names:
        assert allocated[name].shape == (
            small_kv_cfg.num_blocks,
            1,
            mla_block_size,
            DS_MLA_STATE_CONTENT_BYTES["fp8_ds_mla"],
        )
    for name in small_groups[1].layer_names:
        kda_page = small_groups[1].kv_cache_specs[name].page_size_bytes
        assert allocated[name].shape == (small_kv_cfg.ssm_num_blocks, 1, 1, kda_page)


@pytest.mark.parametrize("fraction", [0.1, 0.5])
def test_ssm_state_pool_memory_fraction_sets_the_split(fraction: float):
    """An explicit SSM share sizes the state pool by memory, not by
    max_num_seqs, and leaves the rest to attention pages. The context is short
    enough that one full-length request never caps the share."""
    vllm_config = _make_planning_config(
        block_size=256,
        max_model_len=262144,
        max_num_seqs=128,
        decouple_ssm_kv_pages=True,
        ssm_state_pool_memory_fraction=fraction,
        tp_size=4,
    )
    layers = _glm53_flash_layer_configs(
        mla_block_size=256, tp_size=4, num_mla_layers=11, num_kda_layers=34
    )
    groups = get_global_kv_cache_groups(vllm_config, [layers])
    avail_bytes = int(13.29 * GiB_bytes)
    cfg = get_kv_cache_configs(vllm_config, [layers], [avail_bytes], groups)[0]

    ssm_bytes = sum(t.size for t in cfg.kv_cache_tensors if t.ssm_state_pool)
    attn_bytes = sum(t.size for t in cfg.kv_cache_tensors if not t.ssm_state_pool)
    assert cfg.ssm_num_blocks is not None
    ssm_block_bytes = ssm_bytes // cfg.ssm_num_blocks
    assert abs(ssm_bytes - fraction * avail_bytes) < ssm_block_bytes
    assert ssm_bytes + attn_bytes <= avail_bytes


def test_default_coupled_mode_remains_single_pool():
    """With decouple_ssm_kv_pages=False, existing coupled grouping is unchanged."""
    vllm_config = _make_planning_config(
        block_size=3584,
        max_model_len=131072,
        max_num_seqs=200,
        enable_prefix_caching=True,
        decouple_ssm_kv_pages=False,
        tp_size=4,
    )
    mla_page = 3584 * DS_MLA_STATE_CONTENT_BYTES["fp8_ds_mla"]
    layers = _glm53_flash_layer_configs(
        mla_block_size=3584,
        tp_size=4,
        num_mla_layers=11,
        num_kda_layers=34,
        mamba_page_size_padded=mla_page,
    )
    groups = get_kv_cache_groups(vllm_config, layers)
    # Coupled uniform-page-size splits 34 KDA into 4 groups of 11 (10 padding layers)
    # alongside 1 group of 11 MLA layers -> 5 groups sharing one device pool.
    assert len(groups) == 5
    assert all(not g.ssm_state_pool for g in groups)

    cfg = get_kv_cache_configs(vllm_config, [layers], [int(83.05 * GiB_bytes)], groups)[
        0
    ]
    assert cfg.ssm_num_blocks is None
    assert not cfg.has_decoupled_ssm_pool
    assert all(not t.ssm_state_pool for t in cfg.kv_cache_tensors)


def test_decoupled_kv_cache_configs_pp_convergence():
    """PP stages (including an MLA-only stage) converge to shared pool sizes."""
    vllm_config = _make_planning_config(
        block_size=64,
        max_model_len=8192,
        max_num_seqs=16,
        enable_prefix_caching=True,
        decouple_ssm_kv_pages=True,
        ssm_state_pool_checkpoint_slots=16,
        tp_size=1,
        pp_size=4,
    )
    all_layers = _glm53_flash_layer_configs(
        mla_block_size=64,
        tp_size=4,
        num_mla_layers=4,
        num_kda_layers=9,
        global_kda_heads=16,
        kda_head_dim=32,
    )
    mla_items = [
        (k, v) for k, v in all_layers.items() if isinstance(v.spec, MLAAttentionSpec)
    ]
    kda_items = [(k, v) for k, v in all_layers.items() if isinstance(v.spec, MambaSpec)]
    # Stage 0: MLA-only, Stage 1..2: mixed, Stage 3: KDA-heavy
    stage_layers = [
        dict(mla_items[:2]),
        dict(mla_items[2:3] + kda_items[:3]),
        dict(mla_items[3:4] + kda_items[3:6]),
        dict(kda_items[6:]),
    ]
    global_groups = get_global_kv_cache_groups(vllm_config, stage_layers)
    configs = get_kv_cache_configs(
        vllm_config,
        stage_layers,
        [2 * GiB_bytes, 2 * GiB_bytes, 2 * GiB_bytes, 2 * GiB_bytes],
        global_groups,
    )
    assert len({c.num_blocks for c in configs}) == 1
    assert len({c.ssm_num_blocks for c in configs}) == 1
    assert configs[0].num_blocks > 0
    assert configs[0].ssm_num_blocks == 1 + 16 * 3 + 16
    # MLA-only stage creates only MLA tensors; KDA-only stage creates only SSM tensors.
    assert all(not t.ssm_state_pool for t in configs[0].kv_cache_tensors)
    assert all(t.ssm_state_pool for t in configs[3].kv_cache_tensors)
    sched_cfg = generate_scheduler_kv_cache_config(configs)
    assert sched_cfg.num_blocks == configs[0].num_blocks
    assert sched_cfg.ssm_num_blocks == configs[0].ssm_num_blocks


def _make_req(
    req_id: str,
    seed: int,
    n_tokens: int,
    block_size: int,
    single_token_output: bool = False,
) -> Request:
    req = MagicMock(spec=Request)
    req.request_id = req_id
    req.single_token_output = single_token_output
    req.num_tokens = n_tokens
    req.num_prompt_tokens = n_tokens
    req.num_computed_tokens = 0
    req.num_in_flight_tokens = 0
    req.status = MagicMock()
    req.prefix_cache_hit_limit = None
    req.shared_prefix_boundary = 0
    req.mm_features = []
    req.lora_request = None
    req.cache_salt = None
    req.prompt_embeds = None
    req.all_token_ids = list(range(seed, seed + n_tokens))
    req._all_token_ids = req.all_token_ids
    req.block_hashes = [
        BlockHash(f"{seed}-{i}".encode()) for i in range(n_tokens // block_size)
    ]
    req.get_max_cache_hit_length = lambda limit=None: (
        n_tokens - 1 if limit is None else min(limit, n_tokens - 1)
    )
    return req


def test_decoupled_kv_cache_manager_separate_pools_and_admission():
    """KVCacheManager enforces independent capacity on MLA and SSM block pools."""
    block_size = 64
    mla_spec = MLAAttentionSpec(
        block_size=block_size, num_kv_heads=1, head_size=64, dtype=torch.bfloat16
    )
    kda_spec = MambaSpec(
        block_size=block_size,
        shapes=((3, 24), (4, 8, 8)),
        dtypes=(torch.bfloat16, torch.float32),
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )
    kv_cfg = KVCacheConfig(
        num_blocks=64,
        ssm_num_blocks=5,  # 1 null + 4 usable SSM state slots
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroup(
                {"layer.0.mla": mla_spec},
                FullAttentionManager.config(),
                block_size,
                ssm_state_pool=False,
            ),
            KVCacheGroup(
                {"layer.1.kda": kda_spec},
                MambaManager.config(enable_prefix_caching=True),
                block_size,
                ssm_state_pool=True,
            ),
        ],
    )
    vllm_cfg = _make_planning_config(
        block_size=block_size,
        max_model_len=1024,
        max_num_seqs=4,
        decouple_ssm_kv_pages=True,
    )
    sched_bs, hash_bs = resolve_kv_cache_block_sizes(kv_cfg, vllm_cfg)
    assert sched_bs == hash_bs == block_size

    mgr = KVCacheManager(
        kv_cache_config=kv_cfg,
        max_model_len=1024,
        scheduler_block_size=sched_bs,
        hash_block_size=hash_bs,
        enable_caching=True,
    )
    assert mgr.ssm_block_pool is not None
    assert mgr.ssm_block_pool is not mgr.block_pool
    assert mgr.block_pool.get_num_free_blocks() == 63
    assert mgr.ssm_block_pool.get_num_free_blocks() == 4

    # Allocate 4 requests consuming 1 SSM slot + 2 MLA blocks each -> fills SSM pool.
    reqs = [_make_req(f"r{i}", i * 1000, 128, block_size) for i in range(5)]
    for i in range(4):
        blks = mgr.allocate_slots(reqs[i], num_new_tokens=128)
        assert blks is not None
        assert len(blks.blocks[0]) == 2  # MLA fine-grained blocks
        assert len(blks.blocks[1]) == 2  # [null_block, active KDA slot]
        assert blks.blocks[1][0].block_id == 0
        assert blks.blocks[1][1].block_id > 0

    assert mgr.ssm_block_pool.get_num_free_blocks() == 0
    assert mgr.block_pool.get_num_free_blocks() == 63 - 8

    # 5th request must be cleanly rejected due to SSM pool exhaustion despite
    # abundant free MLA blocks.
    assert mgr.allocate_slots(reqs[4], num_new_tokens=128) is None

    # Free one request -> returns 2 blocks to MLA pool and 1 slot to SSM pool.
    mgr.free(reqs[0])
    assert mgr.ssm_block_pool.get_num_free_blocks() == 1
    assert mgr.block_pool.get_num_free_blocks() == 63 - 6

    # Prefix-cache lookup matches fine-grained 64-token boundary from freed req0.
    sibling = _make_req("r0-sibling", 0, 192, block_size)
    sibling.block_hashes = [
        reqs[0].block_hashes[0],
        reqs[0].block_hashes[1],
        BlockHash(b"sibling-tail"),
    ]
    hit_blocks, hit_tokens, _ = mgr.get_computed_blocks(sibling)
    assert hit_tokens == 128
    assert len(hit_blocks.blocks[0]) == 2

    # The dirty SSM slot of r1 overlaps the numeric ID of an unrelated MLA page.
    ssm_slot = mgr.coordinator.single_type_managers[1].req_to_blocks["r1"][-1]
    other_mla = mgr.block_pool.blocks[ssm_slot.block_id]
    assert other_mla.block_hash is not None and ssm_slot.block_hash is not None
    mgr.coordinator.evict_written_blocks("r1", 127, 128)
    assert other_mla.block_hash is not None
    assert ssm_slot.block_hash is None


def test_held_request_releases_speculative_ssm_slots():
    """A request held for a KV transfer keeps only its running SSM state: its
    speculative scratch slots return to the SSM pool, so held requests no
    longer crowd out new ones."""
    block_size = 64
    mla_spec = MLAAttentionSpec(
        block_size=block_size, num_kv_heads=1, head_size=64, dtype=torch.bfloat16
    )
    kda_spec = MambaSpec(
        block_size=block_size,
        shapes=((3, 24), (4, 8, 8)),
        dtypes=(torch.bfloat16, torch.float32),
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )
    num_spec = 2
    kv_cfg = KVCacheConfig(
        num_blocks=64,
        ssm_num_blocks=7,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroup(
                {"layer.0.mla": mla_spec},
                FullAttentionManager.config(),
                block_size,
                ssm_state_pool=False,
            ),
            KVCacheGroup(
                {"layer.1.kda": kda_spec},
                MambaManager.config(
                    enable_prefix_caching=True, num_speculative_blocks=num_spec
                ),
                block_size,
                ssm_state_pool=True,
            ),
        ],
    )
    vllm_cfg = _make_planning_config(
        block_size=block_size,
        max_model_len=1024,
        max_num_seqs=4,
        decouple_ssm_kv_pages=True,
    )
    sched_bs, hash_bs = resolve_kv_cache_block_sizes(kv_cfg, vllm_cfg)
    mgr = KVCacheManager(
        kv_cache_config=kv_cfg,
        max_model_len=1024,
        scheduler_block_size=sched_bs,
        hash_block_size=hash_bs,
        enable_caching=True,
    )
    assert mgr.ssm_block_pool is not None
    ssm = mgr.coordinator.single_type_managers[1]

    reqs = [_make_req(f"r{i}", i * 1000, 128, block_size) for i in range(3)]
    for req in reqs[:2]:
        assert mgr.allocate_slots(req, num_new_tokens=128) is not None
    assert mgr.allocate_slots(reqs[2], num_new_tokens=128) is None

    # r0 and r1 finish and wait for their transfers.
    for req in reqs[:2]:
        running = [b for b in ssm.req_to_blocks[req.request_id] if not b.is_null][0]
        released = mgr.release_speculative_blocks(req.request_id)
        assert len(released) == num_spec and running not in released
        mgr.block_pool.free_blocks(released)
        live = [b for b in ssm.req_to_blocks[req.request_id] if not b.is_null]
        assert live == [running]
    assert mgr.allocate_slots(reqs[2], num_new_tokens=128) is not None

    # The final free returns the running states once, nothing twice.
    free_before = mgr.ssm_block_pool.get_num_free_blocks()
    for req in reqs[:2]:
        mgr.free(req)
    assert mgr.ssm_block_pool.get_num_free_blocks() == free_before + 2


def test_single_token_request_holds_no_scratch_ssm_slots():
    """A request that ends with its first token never verifies drafts: it is
    laid out without speculative scratch slots in every chunk, including a
    chunk that advances less than the scratch window, and its transferable
    state is its running state."""
    block_size = 64
    mla_spec = MLAAttentionSpec(
        block_size=block_size, num_kv_heads=1, head_size=64, dtype=torch.bfloat16
    )
    kda_spec = MambaSpec(
        block_size=block_size,
        shapes=((3, 24), (4, 8, 8)),
        dtypes=(torch.bfloat16, torch.float32),
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )
    num_spec = 2
    kv_cfg = KVCacheConfig(
        num_blocks=64,
        ssm_num_blocks=16,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroup(
                {"layer.0.mla": mla_spec},
                FullAttentionManager.config(),
                block_size,
                ssm_state_pool=False,
            ),
            KVCacheGroup(
                {"layer.1.kda": kda_spec},
                MambaManager.config(
                    enable_prefix_caching=True, num_speculative_blocks=num_spec
                ),
                block_size,
                ssm_state_pool=True,
            ),
        ],
    )
    vllm_cfg = _make_planning_config(
        block_size=block_size,
        max_model_len=1024,
        max_num_seqs=4,
        decouple_ssm_kv_pages=True,
    )
    sched_bs, hash_bs = resolve_kv_cache_block_sizes(kv_cfg, vllm_cfg)
    mgr = KVCacheManager(
        kv_cache_config=kv_cfg,
        max_model_len=1024,
        scheduler_block_size=sched_bs,
        hash_block_size=hash_bs,
        enable_caching=True,
    )
    assert mgr.ssm_block_pool is not None
    ssm = mgr.coordinator.single_type_managers[1]
    assert isinstance(ssm, MambaManager)

    decoding = _make_req("decoding", 0, 5 * block_size, block_size)
    single = _make_req(
        "single", 5000, 5 * block_size, block_size, single_token_output=True
    )
    for req in (decoding, single):
        # A four-block chunk, then a one-block tail.
        assert mgr.allocate_slots(req, num_new_tokens=4 * block_size) is not None
        req.num_computed_tokens = 4 * block_size
        assert mgr.allocate_slots(req, num_new_tokens=block_size) is not None

    def live(req: Request) -> list[KVCacheBlock]:
        return [b for b in ssm.req_to_blocks[req.request_id] if not b.is_null]

    assert len(ssm.req_to_blocks["decoding"]) == 5 + num_spec
    assert len(ssm.req_to_blocks["single"]) == 5
    assert len(live(decoding)) - len(live(single)) == num_spec
    state = ssm.req_to_blocks["single"][-1]
    assert not state.is_null
    single_ids = [b.block_id for b in ssm.req_to_blocks["single"]]
    assert clip_ssm_state_blocks(single_ids, num_spec, single) == [state.block_id]
    assert mgr.release_speculative_blocks("single") == []

    free_before = mgr.ssm_block_pool.get_num_free_blocks()
    held = len(live(single))
    mgr.free(single)
    assert mgr.ssm_block_pool.get_num_free_blocks() == free_before + held
    assert "single" not in ssm._no_scratch_reqs


# ---------------------------------------------------------------------------
# 3. Quantified Fragmentation & Capacity Accounting (6000D 83.05 GiB, 200 seqs)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("decoupled_block_size", [64, 128, 256])
def test_quantified_fragmentation_and_capacity_6000d_83gib(
    decoupled_block_size: int,
):
    """Quantify usable MLA KV tokens and wasted tail tokens on 83.05 GiB 6000D
    at 200 concurrent sequences: unified `block_size=3584` vs decoupled
    `64`/`128`/`256` (GLM-5.3-Flash sparse indexer minimum)."""
    avail_kv_bytes = int(83.05 * GiB_bytes)
    concurrent_seqs = 200
    max_model_len = 131072
    tp_size = 4
    mla_row_bytes = DS_MLA_STATE_CONTENT_BYTES["fp8_ds_mla"]  # 656 B/token

    # --- Baseline: coupled unified block_size=3584 ---
    unified_bs = 3584
    unified_mla_page = unified_bs * mla_row_bytes
    coupled_cfg = _make_planning_config(
        block_size=unified_bs,
        max_model_len=max_model_len,
        max_num_seqs=concurrent_seqs,
        enable_prefix_caching=True,
        decouple_ssm_kv_pages=False,
        tp_size=tp_size,
    )
    coupled_layers = _glm53_flash_layer_configs(
        mla_block_size=unified_bs,
        tp_size=tp_size,
        num_mla_layers=11,
        num_kda_layers=34,
        mamba_page_size_padded=unified_mla_page,
    )
    coupled_groups = get_global_kv_cache_groups(coupled_cfg, [coupled_layers])
    coupled_kv = get_kv_cache_configs(
        coupled_cfg, [coupled_layers], [avail_kv_bytes], coupled_groups
    )[0]

    # Coupled holds 1 MLA group (11 layers) + 4 KDA groups (11 layers each, 10 padded).
    coupled_kda_groups = [
        g for g in coupled_kv.kv_cache_groups if issubclass(g.manager_cls, MambaManager)
    ]
    assert len(coupled_kda_groups) == 4
    coupled_kda_blocks_per_seq = 0
    for g in coupled_kda_groups:
        coupled_kda_blocks_per_seq += g.max_allocated_blocks_per_request(coupled_cfg)
    coupled_usable_pool_blocks = coupled_kv.num_blocks - 1
    # Blocks left for MLA tokens once 200 active seqs hold their KDA state blocks.
    coupled_mla_blocks_at_200 = (
        coupled_usable_pool_blocks - concurrent_seqs * coupled_kda_blocks_per_seq
    )
    coupled_gross_mla_tokens = coupled_mla_blocks_at_200 * unified_bs
    coupled_avg_tail_waste = concurrent_seqs * (unified_bs // 2)  # 358,400 tokens
    coupled_net_usable_tokens = coupled_gross_mla_tokens - coupled_avg_tail_waste

    # --- Decoupled: fine-grained MLA block_size=64/128 + fixed O(1) KDA state pool ---
    decoupled_cfg = _make_planning_config(
        block_size=decoupled_block_size,
        max_model_len=max_model_len,
        max_num_seqs=concurrent_seqs,
        enable_prefix_caching=True,
        decouple_ssm_kv_pages=True,
        ssm_state_pool_checkpoint_slots=concurrent_seqs,
        tp_size=tp_size,
    )
    decoupled_layers = _glm53_flash_layer_configs(
        mla_block_size=decoupled_block_size,
        tp_size=tp_size,
        num_mla_layers=11,
        num_kda_layers=34,
    )
    decoupled_groups = get_global_kv_cache_groups(decoupled_cfg, [decoupled_layers])
    decoupled_kv = get_kv_cache_configs(
        decoupled_cfg, [decoupled_layers], [avail_kv_bytes], decoupled_groups
    )[0]

    assert decoupled_kv.ssm_num_blocks == 1 + concurrent_seqs * 3 + concurrent_seqs
    decoupled_usable_mla_blocks = decoupled_kv.num_blocks - 1
    decoupled_gross_mla_tokens = decoupled_usable_mla_blocks * decoupled_block_size
    decoupled_avg_tail_waste = concurrent_seqs * (decoupled_block_size // 2)
    decoupled_net_usable_tokens = decoupled_gross_mla_tokens - decoupled_avg_tail_waste

    # Tail fragmentation drops by >92% at bs=256 and >96% at bs=64/128.
    assert coupled_avg_tail_waste == 358_400
    assert decoupled_avg_tail_waste == concurrent_seqs * (decoupled_block_size // 2)
    tail_waste_reduction = 1.0 - decoupled_avg_tail_waste / coupled_avg_tail_waste
    assert tail_waste_reduction > (0.96 if decoupled_block_size <= 128 else 0.92)

    # Decoupled delivers vastly more net usable MLA KV tokens at 200 concurrent seqs
    # because KDA uses compact unpadded O(1) slots with zero padding layers and
    # MLA eliminates 358k-token large-block tail holes.
    assert decoupled_net_usable_tokens > coupled_net_usable_tokens * 2.0
    assert decoupled_gross_mla_tokens > 8_000_000

    # Group-aware capacity accounting works cleanly on decoupled KVCacheConfig.
    decoupled_cap_tokens, decoupled_concurrency = get_kv_cache_capacity(
        decoupled_cfg, decoupled_kv
    )
    assert decoupled_cap_tokens > 8_000_000
    assert decoupled_concurrency == pytest.approx(
        get_max_concurrency_for_kv_cache_config(decoupled_cfg, decoupled_kv)
    )


# ---------------------------------------------------------------------------
# 4. NIXL / P/D Hetero-TP Decoupled Geometry & Bit-Exact Transfer
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("decode_tp", [4, 2])
@pytest.mark.parametrize("mla_block_size", [64, 128])
@pytest.mark.parametrize("conv_layout", ["DS", "SD"])
@pytest.mark.parametrize("mode", ["pull", "push"])
def test_nixl_decoupled_hetero_tp_geometry_and_bit_exact_transfer(
    monkeypatch,
    decode_tp: int,
    mla_block_size: int,
    conv_layout: str,
    mode: str,
):
    """P(TP=1) -> D(TP=4/2) with decoupled fine-grained MLA (64/128) and
    TP-dependent KDA state strides passes handshake validation and transfers
    MLA pages + KDA boundary/running states bit-exact."""
    monkeypatch.setenv("VLLM_SSM_CONV_STATE_LAYOUT", conv_layout)
    get_conv_state_layout.cache_clear()

    mla_layers = ["model.layers.0.self_attn", "model.layers.4.self_attn"]
    kda_layers = [
        "model.layers.1.linear_attn",
        "model.layers.2.linear_attn",
        "model.layers.3.linear_attn",
    ]
    worker_cls = NixlPullConnectorWorker if mode == "pull" else NixlPushConnectorWorker

    # Prefill (TP=1): full 8 global heads KDA state stride, distinct pool sizes.
    p_worker, p_raw, p_kda_spec = _build_decoupled_nixl_worker(
        engine_id="prefill-tp1",
        tp_rank=0,
        tp_size=1,
        pp_size=1,
        mla_layers=mla_layers,
        kda_layers=kda_layers,
        mla_block_size=mla_block_size,
        num_mla_blocks=16,
        ssm_num_blocks=6,
        conv_layout=conv_layout,
        worker_cls=worker_cls,
        kv_role="kv_producer",
    )
    p_meta = _decode_agent_meta(p_worker)
    assert p_meta.ssm_num_blocks == 6
    assert p_meta.block_size == mla_block_size
    assert p_meta.physical_blocks_per_group == [1, 1]

    # Seed distinct deterministic byte patterns into P's MLA blocks and KDA slots.
    rng = np.random.default_rng(42)
    for layer in mla_layers:
        p_raw[layer].copy_(
            torch.from_numpy(
                rng.integers(0, 256, size=p_raw[layer].numel(), dtype=np.uint8)
            )
        )
    for layer in kda_layers:
        p_raw[layer].copy_(
            torch.from_numpy(
                rng.integers(0, 256, size=p_raw[layer].numel(), dtype=np.uint8)
            )
        )

    # Decode ranks (TP=decode_tp): KDA state row stride is decode_tp-times smaller,
    # MLA page length matches P's fine-grained MLA page length!
    p_mla_blocks = [2, 5, 9]
    d_mla_blocks = [3, 7, 11]
    # 2 KDA slots: [boundary_checkpoint_slot, running_state_slot].
    p_kda_slots = [1, 4]
    d_kda_slots = [2, 5]

    d_workers = []
    for d_rank in range(decode_tp):
        d_worker, d_raw, d_kda_spec = _build_decoupled_nixl_worker(
            engine_id="decode-hetero",
            tp_rank=d_rank,
            tp_size=decode_tp,
            pp_size=1,
            mla_layers=mla_layers,
            kda_layers=kda_layers,
            mla_block_size=mla_block_size,
            num_mla_blocks=24,
            ssm_num_blocks=10,
            conv_layout=conv_layout,
            worker_cls=worker_cls,
            kv_role="kv_consumer",
        )
        d_meta = _decode_agent_meta(d_worker)
        assert d_meta.ssm_num_blocks == 10
        assert p_kda_spec.page_size_bytes == d_kda_spec.page_size_bytes * decode_tp
        d_workers.append((d_rank, d_worker, d_raw, d_kda_spec, d_meta))

    if mode == "pull":
        for _, d_worker, _, _, _ in d_workers:
            assert isinstance(d_worker, NixlPullConnectorWorker)
            agent = d_worker.add_remote_agent(
                _decode_agent_meta(p_worker),
                remote_tp_rank=0,
                remote_tp_size=1,
                remote_pp_rank=0,
                remote_pp_size=1,
            )
            d_worker._remote_agents[p_meta.engine_id][(0, 0)] = agent

            conn_meta = NixlConnectorMetadata()
            conn_meta.add_new_req_to_recv(
                request_id="req-decoupled",
                local_block_ids=(d_mla_blocks, d_kda_slots),
                kv_transfer_params={
                    "remote_block_ids": (p_mla_blocks, p_kda_slots),
                    "remote_engine_id": p_meta.engine_id,
                    "remote_request_id": "req-decoupled",
                    "remote_host": "127.0.0.1",
                    "remote_port": 5555,
                    "tp_size": 1,
                    "pp_size": 1,
                },
                awaiting_kvs=True,
            )
            d_worker.start_load_kv(conn_meta)
            xfer_bytes = _execute_recorded_xfers(d_worker.nixl_wrapper)
            assert xfer_bytes > 0
    else:
        # Push mode: P registers all D ranks and writes MLA + KDA shards to D.
        assert isinstance(p_worker, NixlPushConnectorWorker)
        for d_rank, _, _, _, d_meta in d_workers:
            d_agent = p_worker.add_remote_agent(
                d_meta,
                remote_tp_rank=d_rank,
                remote_tp_size=decode_tp,
                remote_pp_rank=0,
                remote_pp_size=1,
            )
            p_worker._remote_agents[d_meta.engine_id][(0, d_rank)] = d_agent
        p_worker._reqs_to_process.add("req-push")
        p_worker.nixl_wrapper.xfers.clear()
        p_worker._do_start_push_kv(
            request_id="req-push",
            local_block_ids=(p_mla_blocks, p_kda_slots),
            registration_data={
                "decode_engine_id": "decode-hetero",
                "decode_host": "127.0.0.1",
                "decode_port": 5556,
                "decode_tp_size": decode_tp,
                "local_block_ids": (d_mla_blocks, d_kda_slots),
                "request_id": "decode-req-push",
            },
        )
        assert len(p_worker.nixl_wrapper.xfers) == decode_tp
        xfer_bytes = _execute_recorded_xfers(p_worker.nixl_wrapper)
        assert xfer_bytes > 0

    mla_page = mla_block_size * 16 * 2
    local_heads = 8 // decode_tp
    local_proj = local_heads * 4
    full_proj = 8 * 4
    for d_rank, _, d_raw, d_kda_spec, _ in d_workers:
        # Verify bit-exact MLA page replication on every D rank.
        for layer in mla_layers:
            p_pages = p_raw[layer].view(16, mla_page)
            d_pages = d_raw[layer].view(24, mla_page)
            for pb, db in zip(p_mla_blocks, d_mla_blocks, strict=True):
                assert torch.equal(d_pages[db], p_pages[pb])

        # Verify bit-exact KDA [Q_r, K_r, V_r] conv + head-sharded recurrent state
        # for both boundary checkpoint slot and running state slot.
        for layer in kda_layers:
            p_conv, p_ssm = _unpack_kda_views(p_raw[layer], p_kda_spec, 6)
            d_conv, d_ssm = _unpack_kda_views(d_raw[layer], d_kda_spec, 10)
            for ps, ds in zip(p_kda_slots, d_kda_slots, strict=True):
                h_start = d_rank * local_heads
                h_end = h_start + local_heads
                assert torch.equal(
                    d_ssm[ds].contiguous().view(torch.uint8),
                    p_ssm[ps, h_start:h_end].contiguous().view(torch.uint8),
                )
                if conv_layout == "DS":
                    expected_conv = torch.cat(
                        [
                            p_conv[
                                ps,
                                proj * full_proj + d_rank * local_proj : proj
                                * full_proj
                                + (d_rank + 1) * local_proj,
                                :,
                            ]
                            for proj in range(3)
                        ],
                        dim=0,
                    )
                else:
                    expected_conv = torch.cat(
                        [
                            p_conv[
                                ps,
                                :,
                                proj * full_proj + d_rank * local_proj : proj
                                * full_proj
                                + (d_rank + 1) * local_proj,
                            ]
                            for proj in range(3)
                        ],
                        dim=1,
                    )
                assert torch.equal(
                    d_conv[ds].contiguous().view(torch.uint8),
                    expected_conv.contiguous().view(torch.uint8),
                )


def test_nixl_decoupled_hetero_mla_block_size_64_to_128_pull(monkeypatch):
    """P(TP=1, MLA bs=64) -> D(TP=4, MLA bs=128) passes decoupled handshake
    (block_size_ratio=2) and transfers MLA sub-blocks + KDA slots bit-exact."""
    monkeypatch.setenv("VLLM_SSM_CONV_STATE_LAYOUT", "SD")
    get_conv_state_layout.cache_clear()

    mla_layers = ["model.layers.0.self_attn"]
    kda_layers = ["model.layers.1.linear_attn"]

    p_worker, p_raw, p_kda_spec = _build_decoupled_nixl_worker(
        engine_id="prefill-bs64",
        tp_rank=0,
        tp_size=1,
        pp_size=1,
        mla_layers=mla_layers,
        kda_layers=kda_layers,
        mla_block_size=64,
        num_mla_blocks=16,
        ssm_num_blocks=6,
        conv_layout="SD",
        kv_role="kv_producer",
    )
    d_worker, d_raw, d_kda_spec = _build_decoupled_nixl_worker(
        engine_id="decode-bs128",
        tp_rank=2,
        tp_size=4,
        pp_size=1,
        mla_layers=mla_layers,
        kda_layers=kda_layers,
        mla_block_size=128,
        num_mla_blocks=12,
        ssm_num_blocks=8,
        conv_layout="SD",
        kv_role="kv_consumer",
    )
    rng = np.random.default_rng(7)
    for layer in (*mla_layers, *kda_layers):
        p_raw[layer].copy_(
            torch.from_numpy(
                rng.integers(0, 256, size=p_raw[layer].numel(), dtype=np.uint8)
            )
        )

    p_meta = _decode_agent_meta(p_worker)
    agent = d_worker.add_remote_agent(
        p_meta,
        remote_tp_rank=0,
        remote_tp_size=1,
        remote_pp_rank=0,
        remote_pp_size=1,
    )
    d_worker._remote_agents[p_meta.engine_id][(0, 0)] = agent

    conn_meta = NixlConnectorMetadata()
    conn_meta.add_new_req_to_recv(
        request_id="req-bs-ratio-2",
        local_block_ids=([3, 5], [4]),
        kv_transfer_params={
            "remote_block_ids": ([1, 2, 6, 7], [2]),
            "remote_engine_id": p_meta.engine_id,
            "remote_request_id": "req-bs-ratio-2",
            "remote_host": "127.0.0.1",
            "remote_port": 5557,
            "remote_num_tokens": 256,
            "tp_size": 1,
            "pp_size": 1,
        },
        awaiting_kvs=True,
    )
    assert isinstance(d_worker, NixlPullConnectorWorker)
    d_worker.start_load_kv(conn_meta)
    assert _execute_recorded_xfers(d_worker.nixl_wrapper) > 0

    mla_64_page = 64 * 16 * 2
    p_pages = p_raw[mla_layers[0]].view(16, mla_64_page)
    d_subpages = d_raw[mla_layers[0]].view(12, 2, mla_64_page)
    assert torch.equal(d_subpages[3, 0], p_pages[1])
    assert torch.equal(d_subpages[3, 1], p_pages[2])
    assert torch.equal(d_subpages[5, 0], p_pages[6])
    assert torch.equal(d_subpages[5, 1], p_pages[7])

    p_conv, p_ssm = _unpack_kda_views(p_raw[kda_layers[0]], p_kda_spec, 6)
    d_conv, d_ssm = _unpack_kda_views(d_raw[kda_layers[0]], d_kda_spec, 8)
    assert torch.equal(
        d_ssm[4].contiguous().view(torch.uint8),
        p_ssm[2, 4:6].contiguous().view(torch.uint8),
    )


def test_nixl_decoupled_handshake_rejects_mismatched_geometry(monkeypatch):
    """Handshake rejects a decoupled/coupled mismatch and peers whose MLA page
    or KDA state views differ."""
    monkeypatch.setenv("VLLM_SSM_CONV_STATE_LAYOUT", "SD")
    get_conv_state_layout.cache_clear()

    mla_layers = ["model.layers.0.self_attn"]
    kda_layers = ["model.layers.1.linear_attn"]

    p_worker, _, _ = _build_decoupled_nixl_worker(
        engine_id="prefill-check",
        tp_rank=0,
        tp_size=1,
        pp_size=1,
        mla_layers=mla_layers,
        kda_layers=kda_layers,
        mla_block_size=64,
        num_mla_blocks=16,
        ssm_num_blocks=6,
        conv_layout="SD",
        kv_role="kv_producer",
    )
    d_worker, _, _ = _build_decoupled_nixl_worker(
        engine_id="decode-check",
        tp_rank=0,
        tp_size=4,
        pp_size=1,
        mla_layers=mla_layers,
        kda_layers=kda_layers,
        mla_block_size=64,
        num_mla_blocks=20,
        ssm_num_blocks=8,
        conv_layout="SD",
        kv_role="kv_consumer",
    )

    # 1. Coupled remote vs decoupled local -> RuntimeError.
    bad_mode_meta = _decode_agent_meta(p_worker)
    bad_mode_meta.ssm_num_blocks = None
    with pytest.raises(RuntimeError, match="decoupled SSM KV pages"):
        d_worker.add_remote_agent(bad_mode_meta, remote_tp_rank=0, remote_tp_size=1)

    def widen(meta: NixlAgentMetadata, layer: str, component: str) -> None:
        offset, shape, strides = meta.layer_meta_tensors[layer][component]
        meta.layer_meta_tensors[layer][component] = (
            offset,
            (*shape[:-1], 2 * shape[-1]),
            strides,
        )

    # 2. Mismatched MLA page -> the MLA views do not pair.
    bad_mla_meta = _decode_agent_meta(p_worker)
    widen(bad_mla_meta, mla_layers[0], "")
    with pytest.raises(NotImplementedError, match="do not shard this layer"):
        d_worker.add_remote_agent(bad_mla_meta, remote_tp_rank=0, remote_tp_size=1)

    # 3. Mismatched SSM state for hetero-TP -> the recurrent state views do not pair.
    bad_ssm_meta = _decode_agent_meta(p_worker)
    widen(bad_ssm_meta, kda_layers[0], "temporal")
    with pytest.raises(NotImplementedError, match="do not shard this layer"):
        d_worker.add_remote_agent(bad_ssm_meta, remote_tp_rank=0, remote_tp_size=1)


def test_nixl_decoupled_pools_pair_different_kernel_blocks_with_prefix_caching(
    monkeypatch,
):
    """With decoupled SSM pools on both sides, prefix caching accepts P and D
    splitting their 128-token blocks into different kernel blocks: the MLA
    pages pair by token and the KDA state slot moves whole."""
    monkeypatch.setenv("VLLM_SSM_CONV_STATE_LAYOUT", "SD")
    get_conv_state_layout.cache_clear()

    mla_layers = ["model.layers.0.self_attn"]
    kda_layers = ["model.layers.1.linear_attn"]
    p_worker, p_raw, p_kda_spec = _build_decoupled_nixl_worker(
        engine_id="prefill-kernel64",
        tp_rank=0,
        tp_size=1,
        pp_size=1,
        mla_layers=mla_layers,
        kda_layers=kda_layers,
        mla_block_size=128,
        kernel_block_size=64,
        num_mla_blocks=8,
        ssm_num_blocks=6,
        conv_layout="SD",
        kv_role="kv_producer",
    )
    d_worker, d_raw, _ = _build_decoupled_nixl_worker(
        engine_id="decode-kernel128",
        tp_rank=0,
        tp_size=1,
        pp_size=1,
        mla_layers=mla_layers,
        kda_layers=kda_layers,
        mla_block_size=128,
        num_mla_blocks=10,
        ssm_num_blocks=8,
        conv_layout="SD",
        kv_role="kv_consumer",
    )
    assert p_worker._physical_blocks_per_logical_kv_block == 2
    assert d_worker._physical_blocks_per_logical_kv_block == 1
    assert d_worker.vllm_config.cache_config.enable_prefix_caching
    rng = np.random.default_rng(11)
    for layer in (*mla_layers, *kda_layers):
        p_raw[layer].copy_(
            torch.from_numpy(
                rng.integers(0, 256, size=p_raw[layer].numel(), dtype=np.uint8)
            )
        )

    p_meta = _decode_agent_meta(p_worker)
    assert p_meta.physical_blocks_per_group == [2, 1]
    agent = d_worker.add_remote_agent(p_meta, remote_tp_rank=0, remote_tp_size=1)
    d_worker._remote_agents[p_meta.engine_id][(0, 0)] = agent

    conn_meta = NixlConnectorMetadata()
    conn_meta.add_new_req_to_recv(
        request_id="req-kernel-blocks",
        local_block_ids=([3, 5], [4]),
        kv_transfer_params={
            "remote_block_ids": ([1, 6], [2]),
            "remote_engine_id": p_meta.engine_id,
            "remote_request_id": "req-kernel-blocks",
            "remote_host": "127.0.0.1",
            "remote_port": 5558,
            "remote_num_tokens": 256,
            "tp_size": 1,
            "pp_size": 1,
        },
        awaiting_kvs=True,
    )
    assert isinstance(d_worker, NixlPullConnectorWorker)
    d_worker.start_load_kv(conn_meta)
    assert _execute_recorded_xfers(d_worker.nixl_wrapper) > 0

    mla_page = 128 * 16 * 2
    p_pages = p_raw[mla_layers[0]].view(8, mla_page)
    d_pages = d_raw[mla_layers[0]].view(10, mla_page)
    assert torch.equal(d_pages[3], p_pages[1])
    assert torch.equal(d_pages[5], p_pages[6])
    state_bytes = p_kda_spec.state_content_size_bytes
    p_states = p_raw[kda_layers[0]].view(6, -1)[:, :state_bytes]
    d_states = d_raw[kda_layers[0]].view(8, -1)[:, :state_bytes]
    assert torch.equal(d_states[4], p_states[2])

    # Without a decoupled pool on one side, the two must agree first.
    coupled_meta = _decode_agent_meta(p_worker)
    coupled_meta.engine_id = "prefill-coupled"
    coupled_meta.ssm_num_blocks = None
    with pytest.raises(RuntimeError, match="decoupled SSM KV pages"):
        d_worker.add_remote_agent(coupled_meta, remote_tp_rank=0, remote_tp_size=1)


@pytest.mark.parametrize(
    ("requested_bs", "expected_bs"),
    [(64, 256), (128, 256), (256, 256), (512, 512)],
)
def test_platform_decoupled_block_size_respects_glm5_indexer(
    requested_bs: int, expected_bs: int
):
    """Decoupled mode raises block_size to the smallest common size supported
    by all non-SSM backends (e.g. 64/128 -> 256 for Glm5NextIndexerBackend),
    preserves valid multiples (256/512), and aligns mamba_block_size after."""
    from vllm.v1.attention.backend import AttentionBackend
    from vllm.v1.attention.backends.mla.indexer import (
        Glm5NextIndexerBackend,
        KpoolTailBackend,
    )

    class _FakeFlashMLA(AttentionBackend):
        @staticmethod
        def get_name() -> str:
            return "FLASHMLA"

        @staticmethod
        def get_supported_kernel_block_sizes(kv_cache_spec=None):
            return [64]

        @staticmethod
        def get_impl_cls():
            raise NotImplementedError

        @staticmethod
        def get_builder_cls():
            raise NotImplementedError

        @staticmethod
        def get_kv_cache_shape(*args, **kwargs):
            raise NotImplementedError

    cfg = _make_planning_config(
        block_size=requested_bs,
        decouple_ssm_kv_pages=True,
        enable_prefix_caching=True,
    )
    cfg.model_config.hf_text_config = SimpleNamespace(index_kpool=4)
    cfg.cache_config.mamba_block_size = None
    cfg.quant_config = None
    cfg.compilation_config = SimpleNamespace(static_forward_context={})

    backends = [_FakeFlashMLA, Glm5NextIndexerBackend, KpoolTailBackend]
    with (
        patch.object(Platform, "_find_non_ssm_backends", return_value=backends),
        patch(
            "vllm.v1.attention.backends.mla.indexer.current_platform."
            "is_device_capability_family",
            side_effect=lambda family: family == 120,
        ),
        patch(
            "vllm.model_executor.layers.mamba.abstract."
            "get_mamba_prefill_checkpoint_alignment",
            return_value=64,
        ),
    ):
        Platform.update_block_size_for_backend(cfg)

    assert cfg.cache_config.block_size == expected_bs
    assert cfg.cache_config.mamba_block_size == expected_bs
    assert cfg.cache_config.mamba_page_size_padded is None


def test_platform_decoupled_block_size_raises_on_incompatible_backends():
    """No common block size >= requested across non-SSM backends fails early."""
    from vllm.v1.attention.backend import AttentionBackend

    class _Exact64Backend(AttentionBackend):
        @staticmethod
        def get_name() -> str:
            return "EXACT_64"

        @staticmethod
        def get_supported_kernel_block_sizes(kv_cache_spec=None):
            return [64]

        @classmethod
        def supports_block_size(cls, block_size: int | None) -> bool:
            return block_size == 64

        @staticmethod
        def get_impl_cls():
            raise NotImplementedError

        @staticmethod
        def get_builder_cls():
            raise NotImplementedError

        @staticmethod
        def get_kv_cache_shape(*args, **kwargs):
            raise NotImplementedError

    class _Exact256Backend(AttentionBackend):
        @staticmethod
        def get_name() -> str:
            return "EXACT_256"

        @staticmethod
        def get_supported_kernel_block_sizes(kv_cache_spec=None):
            return [256]

        @classmethod
        def supports_block_size(cls, block_size: int | None) -> bool:
            return block_size == 256

        @staticmethod
        def get_impl_cls():
            raise NotImplementedError

        @staticmethod
        def get_builder_cls():
            raise NotImplementedError

        @staticmethod
        def get_kv_cache_shape(*args, **kwargs):
            raise NotImplementedError

    cfg = _make_planning_config(
        block_size=128,
        decouple_ssm_kv_pages=True,
        enable_prefix_caching=True,
    )
    cfg.cache_config.mamba_block_size = None
    cfg.quant_config = None
    cfg.compilation_config = SimpleNamespace(static_forward_context={})

    with (
        patch.object(
            Platform,
            "_find_non_ssm_backends",
            return_value=[_Exact64Backend, _Exact256Backend],
        ),
        pytest.raises(ValueError, match="no common block size"),
    ):
        Platform.update_block_size_for_backend(cfg)


def _make_three_group_decoupled_config(
    *, num_blocks: int = 4096, ssm_num_blocks: int = 33, block_size: int = 256
) -> KVCacheConfig:
    mla_spec = MLAAttentionSpec(
        block_size=block_size, num_kv_heads=1, head_size=64, dtype=torch.bfloat16
    )
    tail_spec = AttentionSpec(
        block_size=block_size, num_kv_heads=1, head_size=16, dtype=torch.bfloat16
    )
    kda_spec = MambaSpec(
        block_size=block_size,
        shapes=((3, 24), (4, 8, 8)),
        dtypes=(torch.bfloat16, torch.float32),
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )
    return KVCacheConfig(
        num_blocks=num_blocks,
        ssm_num_blocks=ssm_num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroup(
                {"layer.0.mla": mla_spec},
                FullAttentionManager.config(),
                block_size,
                ssm_state_pool=False,
            ),
            KVCacheGroup(
                {"layer.0.kpool_tail": tail_spec},
                CircularBufferManager.config(),
                block_size,
                ssm_state_pool=False,
            ),
            KVCacheGroup(
                {"layer.1.kda": kda_spec},
                MambaManager.config(
                    enable_prefix_caching=True, num_speculative_blocks=0
                ),
                block_size,
                ssm_state_pool=True,
            ),
        ],
    )


def test_gpu_and_cpu_warmup_isolate_primary_and_ssm_block_pools(monkeypatch):
    """Warmup allocates primary (MLA + KpoolTail) and decoupled SSM (KDA)
    block IDs from independent counters, caps reqs against ssm_num_blocks, and
    commits only primary pool blocks to ExtensibleKVCache."""
    from vllm.v1.worker.cpu import warmup as cpu_warmup
    from vllm.v1.worker.gpu import warmup as gpu_warmup

    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)

    kv_cfg = _make_three_group_decoupled_config(
        num_blocks=4096, ssm_num_blocks=33, block_size=256
    )

    class _StubExtensible:
        def __init__(self, committable: int) -> None:
            self.warmup_committable_blocks = committable
            self.commits: list[int] = []

        def commit(self, num_blocks: int) -> None:
            self.commits.append(num_blocks)

    def _make_stub_runner(
        *, max_model_len: int = 2048, max_num_seqs: int = 96
    ) -> tuple[SimpleNamespace, _StubExtensible, _StubExtensible]:
        ext = _StubExtensible(4096)
        ssm_ext = _StubExtensible(33)
        runner = SimpleNamespace(
            speculative_config=None,
            adaptive_verification=None,
            speculator=None,
            rejection_sampler=None,
            decode_query_len=1,
            is_pooling_model=False,
            is_encoder_decoder=False,
            is_last_pp_rank=True,
            max_num_reqs=max_num_seqs,
            max_num_tokens=65536,
            max_model_len=max_model_len,
            model_config=SimpleNamespace(get_vocab_size=lambda: 64),
            model_state=SimpleNamespace(max_encoder_len=0),
            scheduler_config=SimpleNamespace(
                max_num_seqs=max_num_seqs, max_num_batched_tokens=65536
            ),
            kv_cache_config=kv_cfg,
            vllm_config=SimpleNamespace(
                num_lookahead_tokens=0,
                num_scheduled_spec_tokens=0,
                is_mm_encoder_only=False,
                cache_config=SimpleNamespace(enable_prefix_caching=True),
                parallel_config=SimpleNamespace(decode_context_parallel_size=1),
            ),
            block_tables=SimpleNamespace(redirect_writes_to_null_block=False),
            kv_block_zeroer=None,
            kv_connector=SimpleNamespace(set_disabled=lambda disabled: None),
            extensible_kv_cache=ext,
            ssm_extensible_kv_cache=ssm_ext,
        )
        return runner, ext, ssm_ext

    def _collect_pool_block_ids(
        outputs: list,
    ) -> tuple[list[int], list[int], list[int]]:
        g0, g1, g2 = [], [], []
        for out in outputs:
            for req in out.scheduled_new_reqs:
                g0.extend(req.block_ids[0])
                g1.extend(req.block_ids[1])
                g2.extend(req.block_ids[2])
            for new_ids in out.scheduled_cached_reqs.new_block_ids:
                if new_ids is not None:
                    g0.extend(new_ids[0])
                    g1.extend(new_ids[1])
                    g2.extend(new_ids[2])
        return g0, g1, g2

    # 1. GPU _warmup_kernels: 96 seqs capped to 32 by ssm_num_blocks=33.
    runner, ext, ssm_ext = _make_stub_runner()
    outputs: list = []
    gpu_warmup._warmup_kernels(runner, outputs.append, lambda _: None)
    g0, g1, g2 = _collect_pool_block_ids(outputs)
    assert len(outputs[0].scheduled_new_reqs) == 32
    assert g2 == list(range(1, 33))
    assert all(1 <= bid < 33 for bid in g2)
    assert all(1 <= bid < 4096 for bid in (*g0, *g1))
    assert set(g0).isdisjoint(set(g1))
    assert ext.commits == [1 + len(g0) + len(g1)]
    assert ssm_ext.commits == [1 + len(g2)]

    # 2. GPU run_mixed_prefill_decode_warmup: prefill requests trimmed to fit
    # ssm_num_blocks=33, committing primary and SSM pools independently.
    runner, ext, ssm_ext = _make_stub_runner(max_model_len=256, max_num_seqs=96)
    outputs = []
    assert gpu_warmup.run_mixed_prefill_decode_warmup(
        runner, outputs.append, lambda _: None, num_tokens=12_000
    )
    g0, g1, g2 = _collect_pool_block_ids(outputs)
    assert g2 and all(1 <= bid < 33 for bid in g2)
    assert len(g2) == 32
    assert all(1 <= bid < 4096 for bid in (*g0, *g1))
    assert set(g0).isdisjoint(set(g1))
    assert ext.commits == [1 + len(g0) + len(g1)]
    assert ssm_ext.commits == [1 + len(g2)]

    # 3. GPU run_context_prefill_warmup: capped by ssm_num_blocks=33.
    runner, ext, ssm_ext = _make_stub_runner(max_model_len=512, max_num_seqs=96)
    outputs = []
    assert gpu_warmup.run_context_prefill_warmup(
        runner, outputs.append, lambda _: None, num_context_tokens=50 * 512
    )
    g0, g1, g2 = _collect_pool_block_ids(outputs)
    assert g2 and all(1 <= bid < 33 for bid in g2)
    assert all(1 <= bid < 4096 for bid in (*g0, *g1))
    assert set(g0).isdisjoint(set(g1))
    assert ext.commits == [1 + len(g0) + len(g1)]
    assert ssm_ext.commits == [1 + len(g2)]

    # 4. CPU warmup_kernels stays consistent with decoupled pools.
    runner, _, _ = _make_stub_runner()
    outputs = []
    cpu_warmup.warmup_kernels(runner, outputs.append, lambda _: None)
    g0, g1, g2 = _collect_pool_block_ids(outputs)
    assert len(outputs[0].scheduled_new_reqs) == 32
    assert g2 == list(range(1, 33))
    assert set(g0).isdisjoint(set(g1))


def test_dummy_context_and_state_slots_respect_ssm_pool_bounds():
    """set_dummy_context and prepare_dummy_attn(valid_state_slots=True) keep
    SSM block IDs strictly below ssm_num_blocks."""
    from vllm.v1.worker.gpu.input_batch import set_dummy_context
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    num_reqs = 40
    block_tables_tensors = tuple(
        torch.zeros((num_reqs, 8), dtype=torch.int32) for _ in range(3)
    )
    input_batch = SimpleNamespace(
        num_reqs=num_reqs,
        num_reqs_after_padding=num_reqs,
        num_tokens=num_reqs,
        num_tokens_after_padding=num_reqs,
        max_query_len=1,
        num_scheduled_tokens=np.ones(num_reqs, dtype=np.int32),
        seq_lens=torch.ones(num_reqs, dtype=torch.int32),
        seq_lens_cpu_upper_bound=torch.ones(num_reqs, dtype=torch.int32),
        num_computed_tokens_np=np.zeros(num_reqs, dtype=np.int32),
        num_computed_prefill_tokens_np=np.zeros(num_reqs, dtype=np.int32),
        query_start_loc_np=np.arange(num_reqs + 1, dtype=np.int32),
        positions=torch.zeros(num_reqs, dtype=torch.int64),
    )
    bt_stub = SimpleNamespace(
        input_block_tables=block_tables_tensors,
        block_sizes=[256, 256, 256],
    )
    set_dummy_context(
        input_batch,  # type: ignore[arg-type]
        bt_stub,  # type: ignore[arg-type]
        context_len=512,
        num_kv_blocks_per_group=[4096, 4096, 16],
        max_model_len=2048,
        input_block_tables=block_tables_tensors,
    )
    assert int(block_tables_tensors[0][:, :3].max()) < 4096
    assert int(block_tables_tensors[1][:, :3].max()) < 4096
    assert set(block_tables_tensors[0][:, :3].reshape(-1).tolist()).isdisjoint(
        set(block_tables_tensors[1][:, :3].reshape(-1).tolist())
    )
    ssm_ids = block_tables_tensors[2][:, :3]
    assert int(ssm_ids.min()) >= 1
    assert int(ssm_ids.max()) < 16

    # prepare_dummy_attn(valid_state_slots=True) bounds SSM slots to [1, 15].
    kv_cfg = _make_three_group_decoupled_config(
        num_blocks=4096, ssm_num_blocks=16, block_size=256
    )
    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner.device = torch.device("cpu")
    runner.pcp_manager = None
    runner.kv_cache_config = kv_cfg
    runner.extensible_kv_cache = None
    runner.block_tables = SimpleNamespace(
        get_dummy_block_tables=lambda n: tuple(
            torch.zeros((n, 4), dtype=torch.int32) for _ in range(3)
        ),
        get_dummy_slot_mappings=lambda n: torch.zeros((3, n), dtype=torch.int64),
    )
    out_tables, _ = runner.prepare_dummy_attn(
        input_batch,  # type: ignore[arg-type]
        valid_state_slots=True,
    )
    assert out_tables[0][:, 0].tolist() == list(range(1, num_reqs + 1))
    assert out_tables[1][:, 0].tolist() == list(range(1, num_reqs + 1))
    assert int(out_tables[2][:, 0].min()) == 1
    assert int(out_tables[2][:, 0].max()) == 15

    # With extensible primary and SSM caches having only the null block
    # committed, both pools stay safely at slot 0; raising committed SSM slots
    # bounds dummy slots strictly to [1, num_committed_blocks - 1].
    runner.extensible_kv_cache = SimpleNamespace(num_committed_blocks=1)  # type: ignore[assignment]
    runner.ssm_extensible_kv_cache = SimpleNamespace(num_committed_blocks=4)  # type: ignore[assignment]
    out_tables_ext, _ = runner.prepare_dummy_attn(
        input_batch,  # type: ignore[arg-type]
        valid_state_slots=True,
    )
    assert torch.all(out_tables_ext[0][:, 0] == 0)
    assert torch.all(out_tables_ext[1][:, 0] == 0)
    assert int(out_tables_ext[2][:, 0].min()) == 1
    assert int(out_tables_ext[2][:, 0].max()) == 3

    runner.ssm_extensible_kv_cache = SimpleNamespace(num_committed_blocks=1)  # type: ignore[assignment]
    out_tables_ext_null, _ = runner.prepare_dummy_attn(
        input_batch,  # type: ignore[arg-type]
        valid_state_slots=True,
    )
    assert torch.all(out_tables_ext_null[2][:, 0] == 0)


def test_decoupled_cow_copies_isolate_primary_and_ssm_pools(monkeypatch):
    """MambaManager CoW copies drain via take_ssm_kv_cache_block_copies() and
    execute on ssm_kv_caches with ssm_num_blocks without touching primary."""
    monkeypatch.setattr("vllm.utils.torch_utils.PIN_MEMORY", False)
    block_size = 64
    vllm_cfg = _make_planning_config(
        block_size=block_size,
        max_model_len=1024,
        max_num_seqs=4,
        enable_prefix_caching=True,
        decouple_ssm_kv_pages=True,
        ssm_state_pool_checkpoint_slots=4,
        tp_size=4,
        num_gpu_blocks_override=32,
    )
    layers = _glm53_flash_layer_configs(
        mla_block_size=block_size,
        tp_size=4,
        num_mla_layers=2,
        num_kda_layers=3,
        global_kda_heads=16,
        kda_head_dim=16,
    )
    groups = get_global_kv_cache_groups(vllm_cfg, [layers])
    kv_cfg = get_kv_cache_configs(vllm_cfg, [layers], [1 * GiB_bytes], groups)[0]
    assert kv_cfg.num_blocks == 32
    assert kv_cfg.ssm_num_blocks is not None
    assert kv_cfg.ssm_num_blocks != kv_cfg.num_blocks

    caches_by_layer = allocate_kv_cache(
        kv_cfg, device=torch.device("cpu"), layout=KVCacheLayout.LBNHC
    )
    all_caches, primary_caches, ssm_caches = split_device_kv_caches_by_pool(
        caches_by_layer, kv_cfg, torch.device("cpu")
    )
    assert len(primary_caches) == 2
    assert len(ssm_caches) == 3
    assert len(all_caches) == 5

    sched_bs, hash_bs = resolve_kv_cache_block_sizes(kv_cfg, vllm_cfg)
    mgr = KVCacheManager(
        kv_cache_config=kv_cfg,
        max_model_len=1024,
        scheduler_block_size=sched_bs,
        hash_block_size=hash_bs,
        enable_caching=True,
    )
    assert mgr.ssm_block_pool is not None

    # Enqueue a CoW copy on the decoupled MambaManager (simulating a partial
    # prefix-cache hit) and verify pool-separated draining and retention.
    mamba_mgr = next(
        m for m in mgr.coordinator.single_type_managers if isinstance(m, MambaManager)
    )
    src_blk = mgr.ssm_block_pool.get_new_blocks(1)[0]
    dst_blk = mgr.ssm_block_pool.get_new_blocks(1)[0]
    src_blk.ref_cnt += 1
    dst_blk.ref_cnt += 1
    mamba_mgr._pending_cow_copies.append((src_blk, dst_blk))

    primary_copies, primary_retained = mgr.take_kv_cache_block_copies()
    ssm_copies, ssm_retained = mgr.take_ssm_kv_cache_block_copies()
    assert primary_copies == []
    assert primary_retained == []
    assert ssm_copies == [
        KVCacheBlockCopy(src_block_id=src_blk.block_id, dst_block_id=dst_blk.block_id)
    ]
    assert ssm_retained == [src_blk, dst_blk]

    # Seed distinct bytes into SSM src slot and primary canary, then copy.
    for cache in primary_caches:
        cache.fill_(7)
    for idx, cache in enumerate(ssm_caches):
        cache.zero_()
        cache[src_blk.block_id].fill_(10 + idx)

    # Running with ssm_caches and ssm_num_blocks succeeds with zero error and
    # copies exact SSM state without touching primary caches.
    copy_kv_cache_blocks_inplace(ssm_caches, kv_cfg.ssm_num_blocks, ssm_copies)
    for idx, cache in enumerate(ssm_caches):
        assert torch.all(cache[dst_blk.block_id] == 10 + idx)
    for cache in primary_caches:
        assert torch.all(cache == 7)

    # Primary CoW copies also run cleanly on primary_caches with num_blocks.
    primary_caches[0][1].fill_(42)
    primary_caches[0][2].zero_()
    copy_kv_cache_blocks_inplace(
        primary_caches, kv_cfg.num_blocks, [KVCacheBlockCopy(1, 2)]
    )
    assert torch.all(primary_caches[0][2] == 42)

    # Freeing retained SSM endpoints through primary block_pool routes back to
    # ssm_block_pool cleanly.
    ssm_free_before = mgr.ssm_block_pool.get_num_free_blocks()
    mgr.block_pool.free_blocks(ssm_retained)
    mgr.ssm_block_pool.free_blocks([src_blk, dst_blk])
    assert mgr.ssm_block_pool.get_num_free_blocks() == ssm_free_before + 2


def test_minimal_kv_cache_for_profiling_uses_minimal_ssm_slots():
    """CUDA graph memory profiling allocates only min_blocks + 1 SSM slots
    rather than the full production desired_ssm_num_blocks."""
    from vllm.v1.worker.gpu.cudagraph_utils import (
        _init_minimal_kv_cache_for_profiling,
    )

    vllm_cfg = _make_planning_config(
        block_size=256,
        max_model_len=131072,
        max_num_seqs=200,
        enable_prefix_caching=True,
        decouple_ssm_kv_pages=True,
        ssm_state_pool_checkpoint_slots=200,
        tp_size=4,
    )
    layers = _glm53_flash_layer_configs(
        mla_block_size=256,
        tp_size=4,
        num_mla_layers=2,
        num_kda_layers=3,
        global_kda_heads=16,
        kda_head_dim=16,
    )
    captured: list[KVCacheConfig] = []

    def _capture_init(cfg: KVCacheConfig, is_profiling: bool = False) -> None:
        assert is_profiling is True
        captured.append(cfg)

    runner = SimpleNamespace(
        vllm_config=vllm_cfg,
        cache_config=vllm_cfg.cache_config,
        compilation_config=SimpleNamespace(max_cudagraph_capture_size=8),
        max_num_reqs=200,
        get_kv_cache_layer_configs=lambda: layers,
        initialize_kv_cache=_capture_init,
    )
    _init_minimal_kv_cache_for_profiling(runner)  # type: ignore[arg-type]
    assert len(captured) == 1
    minimal = captured[0]
    assert minimal.num_blocks == 8
    assert minimal.ssm_num_blocks == 9
    assert minimal.has_decoupled_ssm_pool


class _FakeExtensibleTensor:
    """CPU stand-in for ExtensibleTensor supporting segmented commit/views."""

    def __init__(
        self,
        size: int,
        device: torch.device,
        segment_capacities: list[int],
        export_handle_types: int = 0,
    ) -> None:
        self.size = size
        self.device = device
        self.granularity = 4096
        self._segment_capacities = list(segment_capacities)
        self._segment_offsets: list[int] = []
        offset = 0
        for cap in self._segment_capacities:
            self._segment_offsets.append(offset)
            offset += cap
        self._buf = torch.zeros(size, dtype=torch.int8, device=device)
        self._segment_sizes = [0] * len(segment_capacities)

    def full_view(self) -> torch.Tensor:
        return self._buf

    def segments_backed_by_one_chunk(self, sizes: list[int]) -> list[bool]:
        return [True] * len(sizes)

    def release_physical(self) -> None:
        self._buf.zero_()
        self._segment_sizes = [0] * len(self._segment_capacities)

    def resize_segments_(self, sizes: list[int], zero_new: bool = True) -> None:
        for i, (old, new) in enumerate(zip(self._segment_sizes, sizes, strict=True)):
            if zero_new and new > old:
                start = self._segment_offsets[i]
                self._buf[start + old : start + new].zero_()
        self._segment_sizes = list(sizes)

    def segment_view(self, segment: int) -> torch.Tensor:
        start = self._segment_offsets[segment]
        size = self._segment_sizes[segment]
        # Give each segment its own tight storage matching committed bytes.
        return self._buf[start : start + size].clone()

    @property
    def physical_bytes(self) -> int:
        return sum(self._segment_sizes)

    def free(self) -> None:
        self._segment_sizes = [0] * len(self._segment_capacities)


@pytest.mark.parametrize("layout", [KVCacheLayout.LBNHC, KVCacheLayout.BLHNC])
def test_extensible_kv_cache_full_lifecycle_with_decoupled_ssm(
    monkeypatch, layout: KVCacheLayout
):
    """Extensible KV cache backs BOTH primary MLA and decoupled SSM pools so
    neither eagerly consumes full GPU memory before post-warmup sizing."""
    from vllm.v1.executor.abstract import Executor
    from vllm.v1.worker import extensible_kv_cache as ekv
    from vllm.v1.worker.gpu.attn_utils import bind_kv_caches

    monkeypatch.setattr(ekv, "ExtensibleTensor", _FakeExtensibleTensor)

    block_size = 256
    vllm_cfg = _make_planning_config(
        block_size=block_size,
        max_model_len=2048,
        max_num_seqs=4,
        enable_prefix_caching=True,
        decouple_ssm_kv_pages=True,
        ssm_state_pool_checkpoint_slots=4,
        layout=layout,
        tp_size=4,
    )
    vllm_cfg.cache_config.enable_extensible_kv_cache = True
    vllm_cfg.cache_config.use_replayssm = False
    vllm_cfg.kv_transfer_config = None
    layers = _glm53_flash_layer_configs(
        mla_block_size=block_size,
        tp_size=4,
        num_mla_layers=2,
        num_kda_layers=3,
        global_kda_heads=16,
        kda_head_dim=16,
    )

    # 1. Executor.extensible_kv_cache_unsupported_reason returns None.
    exec_stub = SimpleNamespace(
        vllm_config=vllm_cfg,
        collective_rpc=lambda method: [None],
    )
    assert Executor.extensible_kv_cache_unsupported_reason(exec_stub, [layers]) is None

    # 2. Plan capacity config and pad segments independently per pool.
    global_groups = get_global_kv_cache_groups(vllm_cfg, [layers])
    worker_cfgs = get_kv_cache_configs(
        vllm_cfg, [layers], [256 * (1 << 20)], global_groups
    )
    sched_cfg = generate_scheduler_kv_cache_config(worker_cfgs)
    cfg = worker_cfgs[0]
    assert cfg.has_decoupled_ssm_pool
    assert cfg.ssm_num_blocks == 1 + 4 * 3 + 4  # 17 slots

    granule = 4096
    padded_cfg = ekv.pad_kv_cache_segments(cfg, layout, granule)
    padded_ssm_tensors = [t for t in padded_cfg.kv_cache_tensors if t.ssm_state_pool]
    if layout.is_block_outermost:
        assert padded_ssm_tensors == [
            t for t in cfg.kv_cache_tensors if t.ssm_state_pool
        ]
    else:
        assert all(t.layer_stride % granule == 0 for t in padded_ssm_tensors)
        assert all(t.offset % granule == 0 for t in padded_ssm_tensors)

    # 3. Construct ExtensibleKVCache for BOTH pools and allocate minimal commits.
    ext_cache = ekv.ExtensibleKVCache(
        padded_cfg, torch.device("cpu"), layout, ssm_state_pool=False
    )
    ssm_ext_cache = ekv.ExtensibleKVCache(
        padded_cfg, torch.device("cpu"), layout, ssm_state_pool=True
    )
    assert ext_cache.capacity_blocks == padded_cfg.num_blocks
    assert ssm_ext_cache.capacity_blocks == padded_cfg.ssm_num_blocks
    views = allocate_kv_cache(
        padded_cfg,
        torch.device("cpu"),
        layout,
        allocate=ext_cache.allocate,
        allocate_ssm=ssm_ext_cache.allocate,
    )
    mla_names = list(global_groups[0].layer_names)
    kda_names = list(global_groups[1].layer_names)
    assert views[mla_names[0]].shape[0] == padded_cfg.num_blocks
    assert views[kda_names[0]].shape[0] == padded_cfg.ssm_num_blocks
    assert ext_cache.num_committed_blocks == ext_cache.min_committed_blocks
    assert ssm_ext_cache.num_committed_blocks == ssm_ext_cache.min_committed_blocks
    assert (
        views[mla_names[0]].untyped_storage().data_ptr()
        != views[kda_names[0]].untyped_storage().data_ptr()
    )

    # 4. Finalize with measured smaller primary AND SSM counts (and verify
    # auto-fit evaluates primary groups against primary usable bytes alone).
    final_num_blocks = 12  # 11 usable blocks * 256 = 2816 tokens > max_model_len=2048
    final_ssm_blocks = 10  # shrunk from 17 slots (still >= min_ssm_blocks=4)
    vllm_cfg.model_config.original_max_model_len = -1
    vllm_cfg.model_config.max_model_len = 4096
    resolved_blocks = finalize_extensible_kv_cache(
        vllm_cfg,
        worker_cfgs,
        sched_cfg,
        [
            SimpleNamespace(
                num_kv_blocks=final_num_blocks,
                ssm_num_kv_blocks=final_ssm_blocks,
            )  # type: ignore[list-item]
        ],
    )
    assert resolved_blocks == final_num_blocks
    assert vllm_cfg.model_config.max_model_len == 2816
    assert worker_cfgs[0].num_blocks == final_num_blocks
    assert worker_cfgs[0].ssm_num_blocks == final_ssm_blocks
    assert sched_cfg.num_blocks == final_num_blocks
    assert sched_cfg.ssm_num_blocks == final_ssm_blocks

    # Too-small SSM pool is rejected by shrink_kv_cache_configs_with_ssm_pool.
    bad_cfg = generate_scheduler_kv_cache_config(worker_cfgs)
    with pytest.raises(ValueError, match="Decoupled SSM state pool"):
        shrink_kv_cache_configs_with_ssm_pool(
            vllm_cfg, [bad_cfg], final_num_blocks, ssm_num_blocks=1
        )

    # 5. Run extend_kv_cache end-to-end and verify BOTH primary and SSM pools
    # commit to their measured sizes, rebind tight views, and register cleanly.
    bound_layers: dict[str, torch.Tensor] = {}

    class _FakeLayer:
        def __init__(self, name: str) -> None:
            self.name = name

        def bind_kv_cache(self, kv_cache: torch.Tensor) -> None:
            bound_layers[self.name] = kv_cache

    forward_context = {name: _FakeLayer(name) for name in (*mla_names, *kda_names)}
    connector_seen_cfgs: list[KVCacheConfig] = []
    connector_seen_caches: list[dict[str, torch.Tensor]] = []

    runner = SimpleNamespace(
        extensible_kv_cache=ext_cache,
        ssm_extensible_kv_cache=ssm_ext_cache,
        cache_config=vllm_cfg.cache_config,
        vllm_config=vllm_cfg,
        kv_cache_config=padded_cfg,
        device=torch.device("cpu"),
        kernel_block_sizes=None,
        compilation_config=SimpleNamespace(static_forward_context=forward_context),
        attn_groups=[],
        speculator=None,
        kv_caches_by_layer=dict(views),
        kv_caches=[],
        primary_kv_caches=[],
        ssm_kv_caches=[],
        kv_connector=None,
    )
    with (
        patch.object(
            ekv,
            "ensure_kv_transfer_initialized",
            side_effect=lambda _vc, kvc: connector_seen_cfgs.append(kvc),
        ),
        patch.object(ekv, "has_kv_transfer_group", return_value=False),
        patch.object(
            ekv,
            "get_kv_connector",
            side_effect=lambda _vc, caches: connector_seen_caches.append(dict(caches)),
        ),
        patch(
            "vllm.v1.worker.gpu.attn_utils.get_shared_kv_cache_layers",
            return_value={"shared.mla.layer": "missing.target"},
        ),
    ):
        ekv.extend_kv_cache(
            runner,  # type: ignore[arg-type]
            padded_cfg,
            final_num_blocks,
            ssm_num_blocks=final_ssm_blocks,
        )

    # Connector saw updated primary AND SSM tensors with committed extents.
    assert len(connector_seen_cfgs) == 1
    conn_cfg = connector_seen_cfgs[0]
    assert conn_cfg.num_blocks == final_num_blocks
    assert conn_cfg.ssm_num_blocks == final_ssm_blocks
    conn_ssm_tensors = [t for t in conn_cfg.kv_cache_tensors if t.ssm_state_pool]
    assert conn_ssm_tensors
    assert all(
        t.size == final_ssm_blocks * ssm_ext_cache.bytes_per_block
        for t in conn_ssm_tensors
    )

    # Both primary and SSM layers were rebound to tight committed views.
    assert set(bound_layers) == set(mla_names) | set(kda_names)
    assert len(runner.primary_kv_caches) == len(mla_names)
    assert len(runner.ssm_kv_caches) == len(kda_names)
    assert len(runner.kv_caches) == len(mla_names) + len(kda_names)

    # Connector received committed views matching both final pool sizes.
    assert len(connector_seen_caches) == 1
    reg = connector_seen_caches[0]
    assert set(reg) == set(mla_names) | set(kda_names)
    for name in mla_names:
        assert reg[name].shape[0] == final_num_blocks
    for name in kda_names:
        assert reg[name].shape[0] == final_ssm_blocks

    # bind_kv_caches tolerates shared-KV targets missing from partial dicts.
    partial = {mla_names[0]: views[mla_names[0]]}
    with patch(
        "vllm.v1.worker.gpu.attn_utils.get_shared_kv_cache_layers",
        return_value={"shared.layer": "absent.layer"},
    ):
        out = bind_kv_caches(partial, {}, padded_cfg, vllm_cfg)
    assert "shared.layer" not in out
    ext_cache.free()
    ssm_ext_cache.free()


def test_platform_decoupled_block_size_syncs_mamba_model_config_auto_value():
    """When MambaModelConfig pre-fills mamba_block_size from the pre-raise
    block_size (e.g. --block-size 128 without --mamba-block-size), raising
    block_size to 256 for Glm5NextIndexerBackend syncs mamba_block_size to 256,
    while an explicit incompatible --mamba-block-size still raises."""
    from vllm.model_executor.models.config import MambaModelConfig
    from vllm.v1.attention.backend import AttentionBackend
    from vllm.v1.attention.backends.mla.indexer import (
        Glm5NextIndexerBackend,
        KpoolTailBackend,
    )

    class _FakeFlashMLA(AttentionBackend):
        @staticmethod
        def get_name() -> str:
            return "FLASHMLA"

        @staticmethod
        def get_supported_kernel_block_sizes(kv_cache_spec=None):
            return [64]

        @staticmethod
        def get_impl_cls():
            raise NotImplementedError

        @staticmethod
        def get_builder_cls():
            raise NotImplementedError

        @staticmethod
        def get_kv_cache_shape(*args, **kwargs):
            raise NotImplementedError

    backends = [_FakeFlashMLA, Glm5NextIndexerBackend, KpoolTailBackend]

    def _run(block_size: int | None, mamba_block_size: int | None) -> CacheConfig:
        cache_cfg = CacheConfig(
            block_size=block_size,  # type: ignore[arg-type]
            mamba_block_size=mamba_block_size,
            enable_prefix_caching=True,
            decouple_ssm_kv_pages=True,
        )
        vllm_cfg = SimpleNamespace(
            cache_config=cache_cfg,
            model_config=SimpleNamespace(
                is_hybrid=True,
                max_model_len=202752,
                hf_text_config=SimpleNamespace(index_kpool=4),
            ),
            scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
            attention_config=SimpleNamespace(hisparse_config=None),
            quant_config=None,
            compilation_config=SimpleNamespace(static_forward_context={}),
        )
        # Replicate VllmConfig.__post_init__ order: MambaModelConfig runs first.
        MambaModelConfig.verify_and_update_config(vllm_cfg)  # type: ignore[arg-type]
        with (
            patch.object(Platform, "_find_non_ssm_backends", return_value=backends),
            patch(
                "vllm.v1.attention.backends.mla.indexer.current_platform."
                "is_device_capability_family",
                side_effect=lambda family: family == 120,
            ),
            patch(
                "vllm.model_executor.layers.mamba.abstract."
                "get_mamba_prefill_checkpoint_alignment",
                return_value=64,
            ),
        ):
            Platform.update_block_size_for_backend(vllm_cfg)  # type: ignore[arg-type]
        return cache_cfg

    # 1. --block-size 128 (omitted --mamba-block-size) -> both sync to 256.
    cfg_128 = _run(block_size=128, mamba_block_size=None)
    assert cfg_128.block_size == 256
    assert cfg_128.mamba_block_size == 256
    assert not cfg_128.user_specified_mamba_block_size

    # 2. Omitted --block-size (default 64) and --mamba-block-size -> both sync to 256.
    cfg_default = _run(block_size=None, mamba_block_size=None)
    assert cfg_default.block_size == 256
    assert cfg_default.mamba_block_size == 256

    # 3. Explicit compatible --mamba-block-size 512 is preserved.
    cfg_512 = _run(block_size=128, mamba_block_size=512)
    assert cfg_512.block_size == 256
    assert cfg_512.mamba_block_size == 512
    assert cfg_512.user_specified_mamba_block_size

    # 4. Explicit incompatible --mamba-block-size 128 still raises ValueError.
    with pytest.raises(ValueError, match="must be a multiple of attention block_size"):
        _run(block_size=128, mamba_block_size=128)


@pytest.mark.parametrize("checkpoint_slots", [None, 0])
def test_decoupled_pp2_tp2_6000d_extensible_post_warmup_sizing(
    monkeypatch, checkpoint_slots: int | None
):
    """Reproduce GPU036 GLM-5.3-Flash PP2xTP2 prefill (gpu_memory_utilization=0.88,
    max_num_seqs=128, block_size=256, BLHNC): dual extensible pools avoid eager
    13-17 GiB pre-warmup SSM consumption and split post-warmup memory without
    starving primary MLA blocks."""
    from vllm.v1.worker import extensible_kv_cache as ekv

    class _VirtualOnlyExtensibleTensor:
        """Accounting-only stand-in for ExtensibleTensor (no GiB host buffers)."""

        def __init__(
            self,
            size: int,
            device: torch.device,
            segment_capacities: list[int],
            export_handle_types: int = 0,
        ) -> None:
            self.size = size
            self.device = device
            self.granularity = 2 << 20  # 2 MiB CUDA VMM granule
            self._segment_sizes = [0] * len(segment_capacities)

        def resize_segments_(self, sizes: list[int], zero_new: bool = True) -> None:
            self._segment_sizes = [
                -(-s // self.granularity) * self.granularity for s in sizes
            ]

        def release_physical(self) -> None:
            self._segment_sizes = [0] * len(self._segment_sizes)

        def segments_backed_by_one_chunk(self, sizes: list[int]) -> list[bool]:
            return [True] * len(sizes)

        @property
        def physical_bytes(self) -> int:
            return sum(self._segment_sizes)

        def free(self) -> None:
            self._segment_sizes = [0] * len(self._segment_sizes)

    monkeypatch.setattr(ekv, "ExtensibleTensor", _VirtualOnlyExtensibleTensor)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.accelerator, "memory_reserved", lambda _dev: 0)
    monkeypatch.setattr(
        torch.accelerator,
        "get_memory_info",
        lambda _dev: (int(30 * GiB_bytes), int(95.6 * GiB_bytes)),
    )
    monkeypatch.setattr(
        torch.cuda, "set_per_process_memory_fraction", lambda _f, _d: None
    )

    block_size = 256
    cfg = _make_planning_config(
        block_size=block_size,
        max_model_len=202752,
        max_num_seqs=128,
        enable_prefix_caching=True,
        decouple_ssm_kv_pages=True,
        ssm_state_pool_checkpoint_slots=checkpoint_slots,
        layout=KVCacheLayout.BLHNC,
        tp_size=2,
        pp_size=2,
    )
    cfg.cache_config.enable_extensible_kv_cache = True
    cfg.cache_config.gpu_memory_utilization = 0.88
    cfg.cache_config.resolved_gpu_memory_utilization = 0.88
    cfg.model_config.multimodal_config = None

    local_heads = 64 // 2  # TP2 = 32
    conv_shape = (3, 3 * local_heads * 128)
    kda_spec = MambaSpec(
        block_size=block_size,
        shapes=(conv_shape, (local_heads, 128, 128)),
        dtypes=(torch.bfloat16, torch.float32),
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )
    mla_spec = MLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.uint8,
        cache_dtype_str="fp8_ds_mla",
        kv_quant_mode=KVQuantMode.FP8_PER_TENSOR,
        state_content_bytes=DS_MLA_STATE_CONTENT_BYTES["fp8_ds_mla"],
    )
    idx_spec = MLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=132,
        dtype=torch.uint8,
        tokens_per_state=4,
    )
    tail_spec = AttentionSpec(
        block_size=4,
        num_kv_heads=2,
        head_size=128,
        head_size_v=0,
        dtype=torch.bfloat16,
        dcp_sharded=False,
    )
    stages: list[dict[str, KVCacheLayerConfig]] = [{}, {}]
    for s, (n_mla, n_kda) in enumerate([(5, 17), (6, 17)]):
        for i in range(n_mla):
            stages[s][f"s{s}.mla.{i}"] = full_layer(mla_spec)
            stages[s][f"s{s}.idx.{i}"] = full_layer(idx_spec)
            stages[s][f"s{s}.tail.{i}"] = CircularBufferManager.layer_config(tail_spec)
        for i in range(n_kda):
            stages[s][f"s{s}.kda.{i}"] = mamba_layer(
                kda_spec,
                enable_prefix_caching=True,
                num_prefill_checkpoint_blocks=1,
            )

    # Pre-warmup profiling estimate (profile_cudagraph_memory=0 under extensible).
    avail_pre = int(22.0 * GiB_bytes)
    groups = get_global_kv_cache_groups(cfg, stages)
    worker_cfgs = get_kv_cache_configs(cfg, stages, [avail_pre, avail_pre], groups)
    sched_cfg = generate_scheduler_kv_cache_config(worker_cfgs)

    # Create dual extensible caches per PP stage with minimal initial commits
    # (simulating cuMemAddressReserve without eagerly consuming 13-17 GiB).
    stage_caches = []
    for kc in worker_cfgs:
        pri = ekv.ExtensibleKVCache(
            kc, torch.device("cpu"), KVCacheLayout.BLHNC, ssm_state_pool=False
        )
        ssm = ekv.ExtensibleKVCache(
            kc, torch.device("cpu"), KVCacheLayout.BLHNC, ssm_state_pool=True
        )
        # Allocate minimal prefix (2 blocks in BLHNC) rather than full pool.
        pri.commit(pri.min_committed_blocks)
        ssm.commit(ssm.min_committed_blocks)
        pri.reserved_headroom_bytes = int(4.5 * GiB_bytes)
        pri.torch_reserve_growth_bytes = int(5.0 * GiB_bytes)
        ssm.reserved_headroom_bytes = pri.reserved_headroom_bytes
        ssm.torch_reserve_growth_bytes = pri.torch_reserve_growth_bytes
        assert (pri.physical_bytes + ssm.physical_bytes) < int(0.2 * GiB_bytes)
        stage_caches.append((pri, ssm))

    # Simulate post-warmup GPU036 state: 94.5 GiB init_free, 84.1 GiB requested
    # (0.88), 63.9 GiB weights+CUDA graphs -> ~30.5 GiB free (NOT 12.99 GiB!).
    init_free = int(94.5 * GiB_bytes)
    requested = int(84.1 * GiB_bytes)
    weights_and_graphs = int(63.9 * GiB_bytes)

    # Measure stage 1 (limiting 6 MLA + 17 KDA stage) and verify balanced split.
    pri1, ssm1 = stage_caches[1]
    free_after_warmup = (
        init_free - weights_and_graphs - pri1.physical_bytes - ssm1.physical_bytes
    )
    assert free_after_warmup > int(30.0 * GiB_bytes)
    monkeypatch.setattr(
        ekv.current_platform,
        "free_device_memory",
        lambda _dev=None: free_after_warmup,
    )
    measured_primary, measured_ssm = ekv.measure_decoupled_kv_cache_blocks(
        pri1,
        ssm1,
        worker_cfgs[1],
        cfg,
        torch.device("cpu"),
        init_free_memory=init_free,
        requested_memory=requested,
        min_across_ranks=lambda x: x,
    )
    assert measured_ssm >= 100
    assert measured_primary > 8000

    # finalize_extensible_kv_cache succeeds cleanly with > 2M KV tokens.
    from vllm.v1.worker.worker_base import CompilationTimes

    final_blocks = finalize_extensible_kv_cache(
        cfg,
        worker_cfgs,
        sched_cfg,
        [
            CompilationTimes(
                language_model=0.0,
                encoder=0.0,
                num_kv_blocks=measured_primary,
                ssm_num_kv_blocks=measured_ssm,
            )
            for _ in range(2)
        ],
    )
    assert final_blocks == measured_primary
    assert sched_cfg.num_blocks == measured_primary
    assert sched_cfg.ssm_num_blocks == measured_ssm
    cap_tokens, _ = get_kv_cache_capacity(cfg, sched_cfg)
    assert cap_tokens > 2_000_000
    for pri, ssm in stage_caches:
        pri.free()
        ssm.free()
