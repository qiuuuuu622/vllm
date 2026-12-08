# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for SimpleCPUOffloadConnector with decoupled SSM state pools."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from tests.v1.kv_connector.unit.offloading_connector.utils import make_kv_cache_group
from vllm import SamplingParams
from vllm.config import (
    CacheConfig,
    DeviceConfig,
    KVTransferConfig,
    ModelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.distributed.kv_transfer.kv_connector.v1 import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.simple_cpu_offload_connector import (
    SimpleCPUOffloadConnector,
)
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import (
    get_request_block_hasher,
    init_none_hash,
    make_block_hash_with_group_id,
)
from vllm.v1.core.sched.output import (
    CachedRequestData,
    KVConnectorBlockState,
    NewRequestData,
    SchedulerOutput,
)
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheTensor,
    MambaSpec,
)
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import Request
from vllm.v1.simple_kv_offload.manager import SimpleCPUOffloadScheduler
from vllm.v1.simple_kv_offload.metadata import (
    LoadSpec,
    SimpleCPUOffloadMetadata,
    SimpleCPUOffloadWorkerMetadata,
)
from vllm.v1.simple_kv_offload.sizing import resolve_decoupled_offload_blocks
from vllm.v1.simple_kv_offload.worker import SimpleCPUOffloadWorker

pytestmark = pytest.mark.skip_global_cleanup

BLOCK_SIZE = 16
ATTN_BYTES_PER_BLOCK = BLOCK_SIZE * 2 * 16 * 2 * 2  # 2048 B
SSM_SHAPE = (4, 16)
SSM_BYTES_PER_BLOCK = 4 * 16 * 4  # float32 -> 256 B

init_none_hash(sha256)


def _make_offline_model_dir(tmp_path: Path) -> str:
    model_dir = tmp_path / "tiny_opt"
    model_dir.mkdir(exist_ok=True)
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["OPTForCausalLM"],
                "model_type": "opt",
                "hidden_size": 128,
                "ffn_dim": 256,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "vocab_size": 2048,
                "max_position_embeddings": 256,
            }
        )
    )
    return str(model_dir)


def _make_decoupled_vllm_config(
    tmp_path: Path, *, lazy_offload: bool = False
) -> VllmConfig:
    return VllmConfig(
        model_config=ModelConfig(
            model=_make_offline_model_dir(tmp_path),
            dtype=torch.float16,
            max_model_len=256,
            skip_tokenizer_init=True,
        ),
        cache_config=CacheConfig(
            block_size=BLOCK_SIZE,
            enable_prefix_caching=True,
            decouple_ssm_kv_pages=True,
        ),
        scheduler_config=SchedulerConfig(
            max_num_batched_tokens=256,
            max_num_seqs=16,
            max_model_len=256,
            is_encoder_decoder=False,
        ),
        device_config=DeviceConfig(device="cpu"),
        kv_transfer_config=KVTransferConfig(
            kv_connector="SimpleCPUOffloadConnector",
            kv_role="kv_both",
            kv_connector_extra_config={
                "cpu_bytes_to_use_per_rank": 64 * 1024,
                "lazy_offload": lazy_offload,
            },
        ),
    )


def _make_decoupled_kv_cache_config(
    *,
    num_attn_blocks: int = 16,
    num_ssm_blocks: int = 8,
) -> KVCacheConfig:
    attn_spec = AttentionSpec(
        block_size=BLOCK_SIZE,
        num_kv_heads=2,
        head_size=16,
        dtype=torch.float16,
    )
    ssm_spec = MambaSpec(
        shapes=(SSM_SHAPE,),
        dtypes=(torch.float32,),
        block_size=BLOCK_SIZE,
    )
    attn_group = make_kv_cache_group(["attn_0"], attn_spec)
    ssm_group = make_kv_cache_group(
        ["mamba_0"],
        ssm_spec,
        manager_config=MambaManager.config(
            enable_prefix_caching=True,
            num_speculative_blocks=1,
            num_prefill_checkpoint_blocks=1,
        ),
    )
    ssm_group.ssm_state_pool = True

    attn_tensor = KVCacheTensor(
        size=num_attn_blocks * ATTN_BYTES_PER_BLOCK,
        layers=["attn_0"],
        layer_stride=num_attn_blocks * ATTN_BYTES_PER_BLOCK,
        block_stride=ATTN_BYTES_PER_BLOCK,
        offset=0,
        ssm_state_pool=False,
    )
    ssm_tensor = KVCacheTensor(
        size=num_ssm_blocks * SSM_BYTES_PER_BLOCK,
        layers=["mamba_0"],
        layer_stride=num_ssm_blocks * SSM_BYTES_PER_BLOCK,
        block_stride=SSM_BYTES_PER_BLOCK,
        offset=0,
        ssm_state_pool=True,
    )
    return KVCacheConfig(
        num_blocks=num_attn_blocks,
        ssm_num_blocks=num_ssm_blocks,
        kv_cache_tensors=[attn_tensor, ssm_tensor],
        kv_cache_groups=[attn_group, ssm_group],
    )


def _make_request(req_id: str, tokens: list[int]) -> Request:
    hasher = get_request_block_hasher(BLOCK_SIZE, sha256)
    return Request(
        request_id=req_id,
        prompt_token_ids=tokens,
        sampling_params=SamplingParams(max_tokens=16),
        pooling_params=None,
        block_hasher=hasher,
    )


def test_decoupled_offload_sizing_consistent_between_scheduler_and_worker() -> None:
    gpu_cfg = _make_decoupled_kv_cache_config(num_attn_blocks=16, num_ssm_blocks=8)
    capacity = 64 * 1024
    primary_blocks, ssm_blocks = resolve_decoupled_offload_blocks(gpu_cfg, capacity)
    assert primary_blocks >= 2
    assert ssm_blocks >= 2
    assert (
        primary_blocks * ATTN_BYTES_PER_BLOCK + ssm_blocks * SSM_BYTES_PER_BLOCK
        <= capacity
    )

    cpu_cfg = SimpleCPUOffloadScheduler._derive_cpu_config(gpu_cfg, capacity)
    assert cpu_cfg.num_blocks == primary_blocks
    assert cpu_cfg.ssm_num_blocks == ssm_blocks
    assert cpu_cfg.has_decoupled_ssm_pool
    assert cpu_cfg.kv_cache_tensors[0].ssm_state_pool is False
    assert cpu_cfg.kv_cache_tensors[0].size == primary_blocks * ATTN_BYTES_PER_BLOCK
    assert cpu_cfg.kv_cache_tensors[1].ssm_state_pool is True
    assert cpu_cfg.kv_cache_tensors[1].size == ssm_blocks * SSM_BYTES_PER_BLOCK

    # Explicit num_cpu_blocks override stays inside budget and leaves room for SSM.
    p2, s2 = resolve_decoupled_offload_blocks(gpu_cfg, capacity, num_cpu_blocks=20)
    assert p2 == 20
    assert s2 == (capacity - 20 * ATTN_BYTES_PER_BLOCK) // SSM_BYTES_PER_BLOCK


def test_decoupled_ssm_eager_store_and_load_isolated_pools(tmp_path: Path) -> None:
    vllm_cfg = _make_decoupled_vllm_config(tmp_path, lazy_offload=False)
    gpu_cfg = _make_decoupled_kv_cache_config(num_attn_blocks=16, num_ssm_blocks=8)
    kv_mgr = KVCacheManager(
        kv_cache_config=gpu_cfg,
        max_model_len=256,
        enable_caching=True,
        scheduler_block_size=BLOCK_SIZE,
        hash_block_size=BLOCK_SIZE,
    )
    connector = SimpleCPUOffloadConnector(vllm_cfg, KVConnectorRole.SCHEDULER, gpu_cfg)
    connector.bind_kv_cache_manager(kv_mgr)
    sched = connector.scheduler_manager
    assert sched is not None
    assert sched.cpu_ssm_block_pool is not None
    assert sched._gpu_ssm_block_pool is kv_mgr.coordinator.ssm_block_pool

    # Request 1 computes 32 tokens (2 blocks). Both primary and SSM allocate id=1
    # in their respective pools, exercising overlapping numerical block IDs.
    tokens = list(range(100, 132)) + [999]
    req1 = _make_request("req1", tokens)
    blocks1 = kv_mgr.allocate_slots(req1, num_new_tokens=32)
    assert blocks1 is not None
    req1.num_computed_tokens = 32
    attn_ids, ssm_ids = blocks1.get_block_ids()
    assert len(attn_ids) == 2 and len(ssm_ids) >= 1
    # Hash primary blocks and SSM boundary block in their respective GPU pools.
    for i, bid in enumerate(attn_ids):
        blk = kv_mgr.block_pool.blocks[bid]
        bhash = make_block_hash_with_group_id(req1.block_hashes[i], 0)
        kv_mgr.block_pool._insert_block_hash(bhash, blk, num_tokens=BLOCK_SIZE)
    ssm_bid = ssm_ids[-1]
    assert kv_mgr.coordinator.ssm_block_pool is not None
    ssm_blk = kv_mgr.coordinator.ssm_block_pool.blocks[ssm_bid]
    ssm_hash = make_block_hash_with_group_id(req1.block_hashes[1], 1)
    kv_mgr.coordinator.ssm_block_pool._insert_block_hash(
        ssm_hash, ssm_blk, num_tokens=32
    )

    sched.update_state_after_alloc(req1, blocks1, num_external_tokens=0)

    out = SchedulerOutput(
        scheduled_new_reqs=[
            NewRequestData.from_request(
                req1,
                block_ids=blocks1.get_block_ids(),
                prefill_token_ids=tokens,
            )
        ],
        scheduled_cached_reqs=CachedRequestData.make_empty(),
        num_scheduled_tokens={"req1": 32},
        total_num_scheduled_tokens=32,
        scheduled_spec_decode_tokens={},
        scheduled_encoder_inputs={},
        finished_req_ids=set(),
        free_encoder_mm_hashes=[],
        kv_connector_block_state=KVConnectorBlockState(
            req_ids={"req1"},
            resolve_block_ids=lambda _: blocks1.get_block_ids(),
            boundary_state_offloads={"req1": [(1, ssm_bid, 32)]},
        ),
    )
    meta = sched.build_connector_meta(out)
    assert meta.store_event >= 0
    assert meta.store_gpu_blocks == list(attn_ids)
    assert meta.store_ssm_gpu_blocks == [ssm_bid]
    assert len(meta.store_cpu_blocks) == len(attn_ids)
    assert len(meta.store_ssm_cpu_blocks) == 1

    # Complete the store event; both CPU pools must index their own blocks.
    sched.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=SimpleCPUOffloadWorkerMetadata(
                completed_store_events={meta.store_event: 1}
            )
        )
    )
    assert (
        sched.cpu_block_pool.cached_block_hash_to_block.get_one_block(
            make_block_hash_with_group_id(req1.block_hashes[0], 0)
        )
        is not None
    )
    assert (
        sched.cpu_ssm_block_pool.cached_block_hash_to_block.get_one_block(ssm_hash)
        is not None
    )

    # Request 2 shares the 32-token prefix -> must hit CPU across both pools.
    req2 = _make_request("req2", tokens)
    hit_tokens, is_async = sched.get_num_new_matched_tokens(req2, 0)
    assert hit_tokens == 32 and is_async is True

    blocks2 = kv_mgr.allocate_slots(req2, num_new_tokens=32)
    assert blocks2 is not None
    sched.update_state_after_alloc(req2, blocks2, num_external_tokens=32)

    load_meta = sched.build_connector_meta(
        SchedulerOutput(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=CachedRequestData.make_empty(),
            num_scheduled_tokens={},
            total_num_scheduled_tokens=0,
            scheduled_spec_decode_tokens={},
            scheduled_encoder_inputs={},
            finished_req_ids=set(),
            free_encoder_mm_hashes=[],
        )
    )
    assert len(load_meta.loads) == 1
    load_spec = load_meta.loads[0]
    assert load_spec.load_event >= 0
    assert len(load_spec.gpu_blocks) == 2
    assert len(load_spec.ssm_gpu_blocks) == 1
    assert len(load_spec.ssm_cpu_blocks) == 1

    # Complete load -> refs released cleanly, reset clears both pools.
    sched.update_connector_output(KVConnectorOutput(finished_recving={"req2"}))
    assert sched.reset() is True
    assert (
        sched.cpu_ssm_block_pool.cached_block_hash_to_block.get_one_block(ssm_hash)
        is None
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
def test_decoupled_ssm_worker_dma_roundtrip(tmp_path: Path) -> None:
    vllm_cfg = _make_decoupled_vllm_config(tmp_path, lazy_offload=False)
    gpu_cfg = _make_decoupled_kv_cache_config(num_attn_blocks=8, num_ssm_blocks=4)
    device = torch.device("cuda:0")

    attn_raw = torch.zeros(8 * ATTN_BYTES_PER_BLOCK, dtype=torch.int8, device=device)
    ssm_raw = torch.zeros(4 * SSM_BYTES_PER_BLOCK, dtype=torch.int8, device=device)
    attn_cache = attn_raw.view(torch.float16).view(8, BLOCK_SIZE, 2, 2, 16)
    ssm_cache = ssm_raw.view(torch.float32).view(4, *SSM_SHAPE)

    worker = SimpleCPUOffloadWorker(vllm_cfg, gpu_cfg, cpu_capacity_bytes=64 * 1024)
    worker.register_kv_caches({"attn_0": attn_cache, "mamba_0": ssm_cache})
    try:
        assert worker.cpu_kv_caches is not None
        assert worker.cpu_ssm_kv_caches is not None
        assert worker.num_ssm_cpu_blocks >= 2

        # Write distinct patterns at overlapping block ID 1 in both GPU pools.
        attn_pattern = torch.randn_like(attn_cache[1])
        ssm_pattern = torch.randn_like(ssm_cache[1])
        attn_cache[1].copy_(attn_pattern)
        ssm_cache[1].copy_(ssm_pattern)
        torch.accelerator.synchronize()

        # Store GPU block 1 -> CPU block 2 in both pools.
        store_meta = SimpleCPUOffloadMetadata(
            store_event=0,
            store_gpu_blocks=[1],
            store_cpu_blocks=[2],
            store_ssm_gpu_blocks=[1],
            store_ssm_cpu_blocks=[2],
        )
        worker.bind_connector_metadata(store_meta)
        worker.wait_for_save()
        worker._flush_and_sync_all()
        worker.clear_connector_metadata()

        # Zero GPU block 3 in both pools, then load CPU block 2 -> GPU block 3.
        attn_cache[3].zero_()
        ssm_cache[3].zero_()
        torch.accelerator.synchronize()
        load_meta = SimpleCPUOffloadMetadata(
            loads=[
                LoadSpec(
                    load_event=0,
                    gpu_blocks=[3],
                    cpu_blocks=[2],
                    ssm_gpu_blocks=[3],
                    ssm_cpu_blocks=[2],
                )
            ],
            load_event_to_reqs={0: ["req_rt"]},
        )
        worker.bind_connector_metadata(load_meta)
        worker.start_load_kv()
        worker._flush_and_sync_all()
        worker.clear_connector_metadata()

        assert torch.equal(attn_cache[3], attn_pattern)
        assert torch.equal(ssm_cache[3], ssm_pattern)
    finally:
        worker.shutdown()
