# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for hybrid cross-tier prefix cache assembly (GPU-Primary + CPU-SSM)
and safe lazy primary offload with decoupled SSM pools (0rz/vllm#401)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch

from tests.v1.kv_connector.unit.offloading_connector.utils import make_kv_cache_group
from tests.v1.kv_connector.unit.utils import create_scheduler
from vllm import SamplingParams
from vllm.config import (
    CacheConfig,
    DeviceConfig,
    KVTransferConfig,
    ModelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.distributed.kv_transfer.kv_connector.v1 import KVConnectorBase_V1
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
    MultiConnector,
)
from vllm.distributed.kv_transfer.kv_connector.v1.simple_cpu_offload_connector import (
    SimpleCPUOffloadConnector,
)
from vllm.utils.hashing import sha256
from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_utils import (
    get_request_block_hasher,
    init_none_hash,
    make_block_hash_with_group_id,
    resolve_cache_hit_alignment_tokens,
)
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import (
    DFlashSlidingWindowManager,
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheTensor,
    MambaSpec,
)
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.simple_kv_offload import manager as offload_manager_mod
from vllm.v1.simple_kv_offload.manager import SimpleCPUOffloadScheduler
from vllm.v1.simple_kv_offload.metadata import (
    LoadSpec,
    SimpleCPUOffloadMetadata,
    SimpleCPUOffloadWorkerMetadata,
)

pytestmark = [pytest.mark.skip_global_cleanup, pytest.mark.cpu_test]

# DCP8 3-group geometry mirroring Kimi-K3.1-Pro:
#   Group 0: MLA FullAttention (group_block=64, DCP=8 -> effective block_size=512)
#   Group 1: Mamba/KDA SSM (block_size=64, decoupled ssm_state_pool=True)
#   Group 2: DFlash SWA (block_size=64, sliding_window=512, replicated)
DCP_WORLD_SIZE = 8
HASH_BLOCK_SIZE = 64
SCHED_BLOCK_SIZE = HASH_BLOCK_SIZE * DCP_WORLD_SIZE  # 512
DFLASH_SLIDING_WINDOW = 512

init_none_hash(sha256)


def _make_offline_model_dir(tmp_path: Path) -> str:
    model_dir = tmp_path / "tiny_opt_hybrid"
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
                "vocab_size": 65536,
                "max_position_embeddings": 8192,
            }
        )
    )
    return str(model_dir)


def _make_dcp8_3group_engine(
    tmp_path: Path,
    *,
    num_primary_blocks: int = 128,
    num_ssm_blocks: int = 16,
    lazy_offload: bool = False,
    decouple_ssm: bool = True,
    plain_swa: bool = False,
    retention_interval: int | None = 0,
    num_spec_blocks: int = 1,
    max_num_batched_tokens: int = 4096,
) -> tuple[Scheduler, SimpleCPUOffloadScheduler]:
    """Build a real Scheduler with SimpleCPUOffloadConnector on a DCP8 3-group
    (MLA blk=512 + Mamba blk=64 + DFlash/plain SWA blk=64) layout."""
    vllm_config = VllmConfig(
        model_config=ModelConfig(
            model=_make_offline_model_dir(tmp_path),
            dtype=torch.float16,
            max_model_len=8192,
            skip_tokenizer_init=True,
        ),
        cache_config=CacheConfig(
            block_size=HASH_BLOCK_SIZE,
            enable_prefix_caching=True,
            prefix_match_unit=HASH_BLOCK_SIZE,
            prefix_cache_retention_interval=retention_interval,
            decouple_ssm_kv_pages=decouple_ssm,
        ),
        scheduler_config=SchedulerConfig(
            max_num_batched_tokens=max_num_batched_tokens,
            max_num_seqs=16,
            max_model_len=8192,
            is_encoder_decoder=False,
            async_scheduling=False,
            enable_chunked_prefill=True,
        ),
        device_config=DeviceConfig(device="cpu"),
        kv_transfer_config=KVTransferConfig(
            kv_connector="SimpleCPUOffloadConnector",
            kv_role="kv_both",
            kv_connector_extra_config={
                "cpu_bytes_to_use_per_rank": 64 * 1024 * 1024,
                "lazy_offload": lazy_offload,
            },
        ),
    )
    vllm_config.parallel_config.decode_context_parallel_size = DCP_WORLD_SIZE

    mla_spec = AttentionSpec(
        block_size=HASH_BLOCK_SIZE,
        num_kv_heads=1,
        head_size=16,
        dtype=torch.float16,
        dcp_sharded=True,
    )
    ssm_spec = MambaSpec(
        shapes=((4, 16),),
        dtypes=(torch.float32,),
        block_size=HASH_BLOCK_SIZE,
    )
    swa_spec = AttentionSpec(
        block_size=HASH_BLOCK_SIZE,
        num_kv_heads=1,
        head_size=16,
        dtype=torch.float16,
        dcp_sharded=False,
    )

    mla_group = make_kv_cache_group(["mla_0"], mla_spec)
    ssm_group = make_kv_cache_group(
        ["mamba_0"],
        ssm_spec,
        manager_config=MambaManager.config(
            enable_prefix_caching=True,
            num_speculative_blocks=num_spec_blocks,
            num_prefill_checkpoint_blocks=1,
            prefill_checkpoint_alignment=HASH_BLOCK_SIZE,
        ),
    )
    ssm_group.ssm_state_pool = decouple_ssm
    if plain_swa:
        swa_group = make_kv_cache_group(
            ["swa_0"],
            swa_spec,
            SlidingWindowManager,
            SlidingWindowManager.config(sliding_window=DFLASH_SLIDING_WINDOW),
        )
    else:
        swa_group = make_kv_cache_group(
            ["dflash_0"],
            swa_spec,
            DFlashSlidingWindowManager,
            DFlashSlidingWindowManager.config(
                sliding_window=DFLASH_SLIDING_WINDOW,
                num_speculative_tokens=1,
                max_in_flight_steps=1,
                num_lookahead_tokens=1,
            ),
        )

    groups = [mla_group, ssm_group, swa_group]
    if decouple_ssm:
        primary_groups = [mla_group, swa_group]
        tensors = [
            KVCacheTensor(
                size=g.page_size_bytes * num_primary_blocks,
                layers=list(g.layer_names),
                layer_stride=g.page_size_bytes * num_primary_blocks,
                block_stride=g.page_size_bytes,
                offset=0,
                ssm_state_pool=False,
            )
            for g in primary_groups
        ] + [
            KVCacheTensor(
                size=ssm_group.page_size_bytes * num_ssm_blocks,
                layers=list(ssm_group.layer_names),
                layer_stride=ssm_group.page_size_bytes * num_ssm_blocks,
                block_stride=ssm_group.page_size_bytes,
                offset=0,
                ssm_state_pool=True,
            )
        ]
    else:
        tensors = [
            KVCacheTensor(
                size=g.page_size_bytes * num_primary_blocks,
                layers=list(g.layer_names),
                layer_stride=g.page_size_bytes * num_primary_blocks,
                block_stride=g.page_size_bytes,
                offset=0,
                ssm_state_pool=False,
            )
            for g in groups
        ]

    kv_cache_config = KVCacheConfig(
        num_blocks=num_primary_blocks,
        ssm_num_blocks=num_ssm_blocks if decouple_ssm else None,
        kv_cache_tensors=tensors,
        kv_cache_groups=groups,
        prefix_cache_retention_interval=retention_interval,
    )
    kv_cache_config.cache_hit_alignment_tokens = resolve_cache_hit_alignment_tokens(
        kv_cache_config, vllm_config, SCHED_BLOCK_SIZE, HASH_BLOCK_SIZE
    )
    assert kv_cache_config.cache_hit_alignment_tokens == HASH_BLOCK_SIZE

    engine = create_scheduler(
        vllm_config,
        num_blocks=num_primary_blocks,
        kv_cache_config=kv_cache_config,
        hash_block_size=HASH_BLOCK_SIZE,
        scheduler_block_size=SCHED_BLOCK_SIZE,
    )
    assert isinstance(engine, Scheduler)
    assert isinstance(engine.connector, SimpleCPUOffloadConnector)
    sched = engine.connector.scheduler_manager
    assert isinstance(sched, SimpleCPUOffloadScheduler)
    return engine, sched


def _make_req(
    req_id: str,
    tokens: list[int],
    *,
    max_tokens: int = 1,
    skip_reading_prefix_cache: bool = False,
) -> Request:
    return Request(
        request_id=req_id,
        prompt_token_ids=tokens,
        sampling_params=SamplingParams(
            max_tokens=max_tokens,
            skip_reading_prefix_cache=skip_reading_prefix_cache,
        ),
        pooling_params=None,
        block_hasher=get_request_block_hasher(HASH_BLOCK_SIZE, sha256),
    )


def _assert_zero_refcounts_all_pools(
    engine: Scheduler, sched: SimpleCPUOffloadScheduler
) -> None:
    """Verify every non-null block in all GPU/CPU primary & SSM pools has ref_cnt==0."""
    pools = [
        ("gpu_primary", engine.kv_cache_manager.block_pool),
        ("cpu_primary", sched.cpu_block_pool),
    ]
    if engine.kv_cache_manager.ssm_block_pool is not None:
        pools.append(("gpu_ssm", engine.kv_cache_manager.ssm_block_pool))
    if sched.cpu_ssm_block_pool is not None:
        pools.append(("cpu_ssm", sched.cpu_ssm_block_pool))
    for name, pool in pools:
        leaked = [
            (b.block_id, b.ref_cnt)
            for b in pool.blocks
            if not b.is_null and b.ref_cnt != 0
        ]
        assert not leaked, f"ref_cnt leak in {name}: {leaked}"
    assert not sched._pending_cpu_hits
    assert not sched._pending_ssm_state_hits
    assert not sched._pending_local_hits
    assert not sched._reqs_to_load
    assert not sched._reqs_to_store


def _run_request(
    engine: Scheduler,
    sched: SimpleCPUOffloadScheduler,
    req: Request,
    *,
    decode_tokens: list[int] | None = None,
) -> dict:
    """Drive a single request to completion (plus drain pending stores).

    Returns trace dict with recorded loads, stores, block tables, CoW copies,
    and hit_tokens.
    """
    engine.add_request(req)
    loads: list[LoadSpec] = []
    store_primary_blocks: list[int] = []
    store_ssm_blocks: list[int] = []
    cow_copies: list = []
    new_req_block_ids: tuple[list[int], ...] | None = None
    hit_tokens: int | None = None
    loaded_req_ids: set[str] = set()
    decode_idx = 0
    gen_tokens = decode_tokens or [9001]

    while not req.is_finished() or sched.has_pending_stores():
        out = engine.schedule()
        if out.kv_cache_block_copies:
            cow_copies.extend(out.kv_cache_block_copies)
        for new_req in out.scheduled_new_reqs:
            if new_req.req_id == req.request_id:
                hit_tokens = new_req.num_computed_tokens
                new_req_block_ids = tuple(list(g) for g in new_req.block_ids)

        meta = out.kv_connector_metadata
        assert isinstance(meta, SimpleCPUOffloadMetadata)
        if meta.loads:
            loads.extend(meta.loads)
        if meta.store_gpu_blocks:
            store_primary_blocks.extend(meta.store_gpu_blocks)
        if meta.store_ssm_gpu_blocks:
            store_ssm_blocks.extend(meta.store_ssm_gpu_blocks)

        req_ids = list(out.num_scheduled_tokens)
        sampled: list[list[int]] = []
        for rid in req_ids:
            r = engine.requests[rid]
            if r.num_computed_tokens >= r.num_tokens:
                tok = gen_tokens[min(decode_idx, len(gen_tokens) - 1)]
                decode_idx += 1
                sampled.append([tok])
            else:
                sampled.append([])

        completed_stores = {meta.store_event: 1} if meta.store_event >= 0 else {}
        worker_meta = (
            SimpleCPUOffloadWorkerMetadata(completed_store_events=completed_stores)
            if completed_stores
            else None
        )
        # Deliver loads that were launched on the previous step, plus any stores
        # launched on this step.
        next_loaded = {req.request_id} if meta.loads else set()
        engine.update_from_output(
            out,
            ModelRunnerOutput(
                req_ids=req_ids,
                sampled_token_ids=sampled,
                kv_connector_output=KVConnectorOutput(
                    finished_recving=loaded_req_ids or None,
                    kv_connector_worker_meta=worker_meta,
                ),
            ),
        )
        loaded_req_ids = next_loaded

    return {
        "hit_tokens": hit_tokens,
        "loads": loads,
        "store_primary_blocks": store_primary_blocks,
        "store_ssm_blocks": store_ssm_blocks,
        "cow_copies": cow_copies,
        "block_ids": new_req_block_ids,
    }


# ---------------------------------------------------------------------------
# Case 1: Decoupled DCP8 3-group (MLA 512 + Mamba 64 + DFlash SWA 64)
#         Both 512-aligned and partial-tail (H % 512 != 0)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("checkpoint_tokens", "expect_cow"),
    [
        (1024, False),  # 512-aligned (2 full MLA blocks)
        (1216, True),  # partial-tail: 2*512 + 192 (3rd MLA block CoW)
        (704, True),  # partial-tail: 1*512 + 192 (2nd MLA block CoW)
    ],
)
def test_decoupled_dcp8_hybrid_ssm_only_assembly(
    tmp_path: Path, checkpoint_tokens: int, expect_cow: bool
) -> None:
    """Evicting GPU SSM while keeping GPU MLA+DFlash must restore ONLY the 1
    CPU SSM block (gpu_blocks==[], ssm_gpu_blocks==[1]) for both 512-aligned
    and partial-tail boundaries, with exact block tables and zero leaks."""
    engine, sched = _make_dcp8_3group_engine(tmp_path, lazy_offload=False)
    assert engine.connector is not None
    assert engine.connector.supports_hybrid_state_assembly is True

    # Turn 1 primes GPU (MLA + Mamba + DFlash) and CPU (MLA + Mamba + DFlash).
    base_tokens = [100 + i for i in range(checkpoint_tokens + 1)]
    r1 = _run_request(engine, sched, _make_req("turn1", base_tokens))
    assert r1["hit_tokens"] == 0
    assert r1["block_ids"] is not None
    turn1_mla_blocks = r1["block_ids"][0]
    turn1_dflash_blocks = r1["block_ids"][2]
    _assert_zero_refcounts_all_pools(engine, sched)

    # Evict ONLY GPU SSM pool; GPU MLA + DFlash remain resident in HBM.
    assert engine.kv_cache_manager.ssm_block_pool is not None
    assert engine.kv_cache_manager.ssm_block_pool.reset_prefix_cache() is True

    # Turn 2 extends past checkpoint_tokens.
    turn2_tokens = base_tokens[:checkpoint_tokens] + [20000 + i for i in range(200)]
    r2 = _run_request(engine, sched, _make_req("turn2", turn2_tokens))

    assert r2["hit_tokens"] == checkpoint_tokens
    assert sched.hybrid_ssm_loads == 1
    assert len(r2["loads"]) == 1
    load = r2["loads"][0]
    assert load.gpu_blocks == []
    assert load.cpu_blocks == []
    assert len(load.ssm_gpu_blocks) == 1
    assert len(load.ssm_cpu_blocks) == 1

    # Verify GPU MLA blocks were reused directly (and partial tail CoW'd).
    assert r2["block_ids"] is not None
    full_mla_cnt = checkpoint_tokens // SCHED_BLOCK_SIZE
    assert r2["block_ids"][0][:full_mla_cnt] == turn1_mla_blocks[:full_mla_cnt]
    if expect_cow:
        # Partial tail block must be CoW-redirected from Turn 1's shared block.
        src_tail_bid = turn1_mla_blocks[full_mla_cnt]
        dst_tail_bid = r2["block_ids"][0][full_mla_cnt]
        assert dst_tail_bid != src_tail_bid
        assert any(
            c.src_block_id == src_tail_bid and c.dst_block_id == dst_tail_bid
            for c in r2["cow_copies"]
        )
    else:
        assert not r2["cow_copies"]

    # Verify loaded GPU SSM destination block sits at cdiv(H_ssm, 64) - 1.
    expected_ssm_idx = cdiv(checkpoint_tokens, HASH_BLOCK_SIZE) - 1
    assert r2["block_ids"][1][expected_ssm_idx] == load.ssm_gpu_blocks[0]

    # Verify DFlash blocks within the draft read window were reused from HBM.
    first_read_blk = max(len(turn2_tokens) - (DFLASH_SLIDING_WINDOW - 1), 0) // (
        HASH_BLOCK_SIZE
    )
    end_hit_blk = checkpoint_tokens // HASH_BLOCK_SIZE
    if first_read_blk < end_hit_blk:
        assert (
            r2["block_ids"][2][first_read_blk:end_hit_blk]
            == turn1_dflash_blocks[first_read_blk:end_hit_blk]
        )

    _assert_zero_refcounts_all_pools(engine, sched)


def test_decoupled_dcp8_hybrid_sub_prefix_partial_tail_cow(tmp_path: Path) -> None:
    """When GPU MLA holds [0..1024) full blocks, GPU SSM is evicted, and CPU SSM
    only holds an earlier partial-tail boundary H_ssm=704 (< 1024), hybrid
    assembly must slice GPU MLA to 2 blocks, CoW block 1, load ONLY 1 SSM block
    at index cdiv(704,64)-1=10, and pin shared_prefix_boundary=1024."""
    engine, sched = _make_dcp8_3group_engine(tmp_path, lazy_offload=False)
    prompt_1025 = [500 + i for i in range(1025)]

    # Prime CPU SSM at 704 first.
    _run_request(engine, sched, _make_req("prime-704", prompt_1025[:705]))
    # Prime GPU MLA+DFlash up to 1024.
    r1024 = _run_request(engine, sched, _make_req("prime-1024", prompt_1025))
    assert r1024["block_ids"] is not None
    gpu_mla_blk0, gpu_mla_blk1 = r1024["block_ids"][0][:2]

    # Evict all GPU SSM blocks AND evict only the 1024 checkpoint from CPU SSM
    # so CPU SSM's best boundary in (0, 1024] is 704.
    assert engine.kv_cache_manager.ssm_block_pool is not None
    assert engine.kv_cache_manager.ssm_block_pool.reset_prefix_cache() is True
    assert sched.cpu_ssm_block_pool is not None
    probe_req = _make_req("probe", prompt_1025)
    hash_1024 = make_block_hash_with_group_id(
        probe_req.block_hashes[1024 // HASH_BLOCK_SIZE - 1], 1
    )
    blk_1024 = sched.cpu_ssm_block_pool.cached_block_hash_to_block.get_one_block(
        hash_1024
    )
    assert blk_1024 is not None
    sched.cpu_ssm_block_pool.evict_blocks({blk_1024.block_id})

    turn2 = _make_req(
        "sub-prefix-704", prompt_1025[:1024] + [30000 + i for i in range(100)]
    )
    r2 = _run_request(engine, sched, turn2)
    assert r2["hit_tokens"] == 704
    assert turn2.shared_prefix_boundary == 1024
    assert len(r2["loads"]) == 1
    load = r2["loads"][0]
    assert load.gpu_blocks == []
    assert load.cpu_blocks == []
    assert len(load.ssm_gpu_blocks) == 1
    assert r2["block_ids"] is not None
    assert r2["block_ids"][0][0] == gpu_mla_blk0
    assert r2["block_ids"][0][1] != gpu_mla_blk1
    assert any(
        c.src_block_id == gpu_mla_blk1 and c.dst_block_id == r2["block_ids"][0][1]
        for c in r2["cow_copies"]
    )
    assert r2["block_ids"][1][cdiv(704, HASH_BLOCK_SIZE) - 1] == load.ssm_gpu_blocks[0]
    _assert_zero_refcounts_all_pools(engine, sched)


# ---------------------------------------------------------------------------
# Case 2: Region 2 delta assembly (GPU MLA [0..N), CPU [0..M) with M > N)
# ---------------------------------------------------------------------------
def test_region2_delta_assembly_with_evicted_gpu_ssm(tmp_path: Path) -> None:
    """When GPU MLA holds [0..1024), CPU holds [0..1536), and GPU SSM is
    evicted, Region 2 must keep GPU MLA [0..1024) in place and load ONLY the
    delta MLA block [1024..1536) (+ delta DFlash) + 1 CPU SSM block."""
    engine, sched = _make_dcp8_3group_engine(tmp_path, lazy_offload=False)
    prompt_1537 = [1000 + i for i in range(1537)]

    # Prime CPU with full [0..1536).
    _run_request(engine, sched, _make_req("seed-1536", prompt_1537))
    assert engine.kv_cache_manager.reset_prefix_cache() is True

    # Re-populate GPU MLA+DFlash with only [0..1024) (skip reading CPU).
    seed_gpu = _make_req(
        "seed-gpu-1024", prompt_1537[:1025], skip_reading_prefix_cache=True
    )
    r_gpu = _run_request(engine, sched, seed_gpu)
    assert r_gpu["block_ids"] is not None
    gpu_mla_prefix = r_gpu["block_ids"][0][:2]

    # Evict GPU SSM so L_gpu_full == 0 while L_gpu_non_ssm == 1024.
    assert engine.kv_cache_manager.ssm_block_pool is not None
    assert engine.kv_cache_manager.ssm_block_pool.reset_prefix_cache() is True

    # Run consumer extending [0..1536): Region 2 must keep GPU MLA [0..1024) and
    # load ONLY the delta 512 tokens + 1 SSM state.
    consumer_tokens = prompt_1537[:1536] + [40000 + i for i in range(128)]
    r_cons = _run_request(engine, sched, _make_req("consumer-r2", consumer_tokens))
    assert r_cons["hit_tokens"] == 1536
    assert sched.hybrid_ssm_loads == 0
    assert len(r_cons["loads"]) == 1
    load = r_cons["loads"][0]
    assert len(load.ssm_gpu_blocks) == 1
    assert len(load.ssm_cpu_blocks) == 1
    # GPU MLA blocks [0, 1] must be untouched from GPU HBM; only block 2 is loaded.
    assert r_cons["block_ids"] is not None
    assert r_cons["block_ids"][0][:2] == gpu_mla_prefix
    assert r_cons["block_ids"][0][2] in load.gpu_blocks
    assert gpu_mla_prefix[0] not in load.gpu_blocks
    assert gpu_mla_prefix[1] not in load.gpu_blocks
    _assert_zero_refcounts_all_pools(engine, sched)


# ---------------------------------------------------------------------------
# Case 3: Fallback when CPU SSM misses (and plain SWA re-verification fallback)
# ---------------------------------------------------------------------------
def test_fallback_when_cpu_ssm_also_misses(tmp_path: Path) -> None:
    """When GPU SSM is evicted AND CPU SSM also misses, scheduler must
    reconcile cleanly to L_gpu_full, pin shared_prefix_boundary, and leak zero
    pins."""
    engine, sched = _make_dcp8_3group_engine(tmp_path, lazy_offload=False)
    prompt = [2000 + i for i in range(1025)]

    _run_request(engine, sched, _make_req("seed", prompt))
    assert engine.kv_cache_manager.ssm_block_pool is not None
    assert engine.kv_cache_manager.ssm_block_pool.reset_prefix_cache() is True
    assert sched.cpu_ssm_block_pool is not None
    assert sched.cpu_ssm_block_pool.reset_prefix_cache() is True

    req2 = _make_req("miss-both-ssm", prompt[:1024] + [50000 + i for i in range(64)])
    r2 = _run_request(engine, sched, req2)
    assert r2["hit_tokens"] == 0
    assert r2["loads"] == []
    assert sched.hybrid_ssm_loads == 0
    assert req2.shared_prefix_boundary == 1024
    _assert_zero_refcounts_all_pools(engine, sched)


def test_plain_swa_reverification_fallback_releases_ssm_pin(tmp_path: Path) -> None:
    """With a plain (non-DFlash) SlidingWindowManager, if CPU SSM matches a
    shorter H_ssm < L_gpu_non_ssm whose shifted SWA window is no longer cached
    in GPU, slice_hybrid_assembly_blocks returns None, falls back to L_gpu_full,
    and releases the pending CPU SSM pin immediately."""
    engine, sched = _make_dcp8_3group_engine(
        tmp_path, lazy_offload=False, plain_swa=True
    )
    prompt_1537 = [3000 + i for i in range(1537)]

    # Seed CPU SSM at 512.
    _run_request(engine, sched, _make_req("seed-512", prompt_1537[:513]))
    # Seed GPU with 1536 (MLA [0..1536), plain SWA caches only window [1024..1536)
    # under sparse retention=0!).
    _run_request(engine, sched, _make_req("seed-1536", prompt_1537))

    # Evict GPU SSM, evict GPU SWA blocks covering [0..512), and evict CPU SSM at
    # 1536 so CPU SSM matches H_ssm=512 while GPU non-SSM hits 1536.
    assert engine.kv_cache_manager.ssm_block_pool is not None
    assert engine.kv_cache_manager.ssm_block_pool.reset_prefix_cache() is True
    assert sched.cpu_ssm_block_pool is not None
    probe = _make_req("probe-swa", prompt_1537)
    h1536 = make_block_hash_with_group_id(
        probe.block_hashes[1536 // HASH_BLOCK_SIZE - 1], 1
    )
    blk_1536 = sched.cpu_ssm_block_pool.cached_block_hash_to_block.get_one_block(h1536)
    assert blk_1536 is not None
    sched.cpu_ssm_block_pool.evict_blocks({blk_1536.block_id})
    # Evict GPU plain-SWA blocks in [0..512) so shifting to H_ssm=512 misses SWA.
    gpu_pool = engine.kv_cache_manager.block_pool
    swa_to_evict: set[int] = set()
    for idx in range(512 // HASH_BLOCK_SIZE):
        gh = make_block_hash_with_group_id(probe.block_hashes[idx], 2)
        if blk := gpu_pool.cached_block_hash_to_block.get_one_block(gh):
            swa_to_evict.add(blk.block_id)
    if swa_to_evict:
        gpu_pool.evict_blocks(swa_to_evict)

    # Also evict CPU primary so Region 2 doesn't pick up a full CPU hit.
    assert sched.cpu_block_pool.reset_prefix_cache() is True

    req = _make_req("swa-fallback", prompt_1537[:1536] + [60000 + i for i in range(64)])
    r = _run_request(engine, sched, req)
    assert r["hit_tokens"] == 0
    assert r["loads"] == []
    assert sched.hybrid_ssm_loads == 0
    _assert_zero_refcounts_all_pools(engine, sched)


# ---------------------------------------------------------------------------
# Case 4: Eager Turn 1 -> evict GPU SSM -> Turn 2 hybrid SSM-only -> Turn 3
# ---------------------------------------------------------------------------
def test_eager_turn2_hybrid_load_stores_new_suffix_for_turn3(tmp_path: Path) -> None:
    """Turn 2 resumed via hybrid SSM-only load in eager mode must still register
    store tracking so Turn 3 sees Turn 2's newly computed suffix in CPU."""
    engine, sched = _make_dcp8_3group_engine(tmp_path, lazy_offload=False)
    turn1_tokens = [4000 + i for i in range(1025)]
    _run_request(engine, sched, _make_req("eager-t1", turn1_tokens))

    # Evict GPU SSM only; keep GPU MLA + DFlash.
    assert engine.kv_cache_manager.ssm_block_pool is not None
    assert engine.kv_cache_manager.ssm_block_pool.reset_prefix_cache() is True

    # Turn 2 extends to 1601 tokens (new checkpoint at 1600 = 3*512 + 64).
    turn2_tokens = turn1_tokens[:1024] + [45000 + i for i in range(577)]
    r2 = _run_request(engine, sched, _make_req("eager-t2", turn2_tokens))
    assert r2["hit_tokens"] == 1024
    assert len(r2["loads"]) == 1
    assert r2["loads"][0].gpu_blocks == []
    assert len(r2["loads"][0].ssm_gpu_blocks) == 1
    assert sched.hybrid_ssm_loads == 1

    # Evict ENTIRE GPU (primary + SSM); Turn 3 must hit full 1600 from CPU!
    assert engine.kv_cache_manager.reset_prefix_cache() is True
    turn3_tokens = turn2_tokens[:1600] + [49000 + i for i in range(64)]
    r3 = _run_request(engine, sched, _make_req("eager-t3", turn3_tokens))
    assert r3["hit_tokens"] == 1600
    assert len(r3["loads"]) == 1
    assert len(r3["loads"][0].gpu_blocks) > 0
    assert len(r3["loads"][0].ssm_gpu_blocks) == 1
    _assert_zero_refcounts_all_pools(engine, sched)


# ---------------------------------------------------------------------------
# Case 5: lazy_offload=True + decoupled SSM end-to-end + peek_num_cached_tokens
# ---------------------------------------------------------------------------
def test_lazy_offload_decoupled_ssm_zero_eager_primary_and_split_brain_free(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under lazy_offload=True + decouple_ssm_kv_pages=True:
    1. Primary MLA/DFlash does ZERO eager D2H while non-full and ZERO
       yield_req_data calls on prefill/decode steps;
    2. Decoupled SSM boundary checkpoints ARE stored to cpu_ssm_block_pool;
    3. Evicting GPU SSM recovers via hybrid SSM-only load (no split-brain);
    4. peek_num_cached_tokens() and _get_residual_sjf_tokens() are accurate and
       read-only;
    5. Tip-chain deprioritization (#360) stays active across turns."""
    engine, sched = _make_dcp8_3group_engine(
        tmp_path,
        num_primary_blocks=256,
        num_ssm_blocks=16,
        lazy_offload=True,
        decouple_ssm=True,
    )
    assert sched._lazy_mode is True
    assert sched._lazy_decoupled_ssm_boundary is True

    yield_calls = 0
    orig_yield = offload_manager_mod.yield_req_data

    def _counting_yield(*args, **kwargs):
        nonlocal yield_calls
        yield_calls += 1
        return orig_yield(*args, **kwargs)

    monkeypatch.setattr(offload_manager_mod, "yield_req_data", _counting_yield)

    # Turn 1: partial-tail boundary at 1216 + 4 decode steps.
    turn1_tokens = [6000 + i for i in range(1217)]
    r1 = _run_request(
        engine,
        sched,
        _make_req("lazy-t1", turn1_tokens, max_tokens=4),
        decode_tokens=[7001, 7002, 7003, 7004],
    )
    assert r1["hit_tokens"] == 0
    # Zero eager primary D2H and zero yield_req_data scans!
    assert r1["store_primary_blocks"] == []
    assert yield_calls == 0
    assert len(sched.cpu_block_pool.cached_block_hash_to_block) == 0
    # SSM boundary checkpoint WAS stored to cpu_ssm_block_pool!
    assert len(r1["store_ssm_blocks"]) >= 1
    assert sched.boundary_store_stats.stored >= 1
    assert sched.cpu_ssm_block_pool is not None
    assert len(sched.cpu_ssm_block_pool.cached_block_hash_to_block) >= 1
    _assert_zero_refcounts_all_pools(engine, sched)

    # Evict GPU SSM pool completely while keeping GPU Primary HBM intact.
    assert engine.kv_cache_manager.ssm_block_pool is not None
    assert engine.kv_cache_manager.ssm_block_pool.reset_prefix_cache() is True

    # Verify read-only peek_num_cached_tokens & residual_sjf scoring!
    turn2_tokens = turn1_tokens[:1216] + [61000 + i for i in range(256)]
    turn2 = _make_req("lazy-t2", turn2_tokens, max_tokens=3)
    assert engine.kv_cache_manager.get_num_cached_tokens(turn2) == 0
    assert engine.connector is not None
    assert engine.connector.peek_num_cached_tokens(turn2, 0) == 1216
    # Calling again hits memoization and stays strictly read-only.
    assert engine.connector.peek_num_cached_tokens(turn2, 0) == 1216
    assert engine._get_residual_sjf_tokens(turn2) == len(turn2_tokens) - 1216
    _assert_zero_refcounts_all_pools(engine, sched)

    # Run Turn 2: recovers 1216 via Hybrid SSM-only load (100% split-brain-free).
    r2 = _run_request(
        engine,
        sched,
        turn2,
        decode_tokens=[7101, 7102, 7103],
    )
    assert r2["hit_tokens"] == 1216
    assert sched.hybrid_ssm_loads == 1
    assert len(r2["loads"]) == 1
    assert r2["loads"][0].gpu_blocks == []
    assert len(r2["loads"][0].ssm_gpu_blocks) == 1
    assert r2["store_primary_blocks"] == []
    assert yield_calls == 0
    _assert_zero_refcounts_all_pools(engine, sched)

    # Turn 3 extends Turn 2 (checkpoint at 1408) -> exercises tip-chain tracking
    # in cpu_ssm_block_pool under lazy_offload=True!
    assert engine.kv_cache_manager.ssm_block_pool.reset_prefix_cache() is True
    turn3_tokens = turn2_tokens[:1408] + [62000 + i for i in range(128)]
    r3 = _run_request(engine, sched, _make_req("lazy-t3", turn3_tokens))
    assert r3["hit_tokens"] == 1408
    assert sched.hybrid_ssm_loads == 2
    assert r3["store_primary_blocks"] == []
    assert yield_calls == 0
    assert sched._ssm_tips.get(1)  # Tip chain active for Mamba group 1
    _assert_zero_refcounts_all_pools(engine, sched)


def test_lazy_offload_non_decoupled_unchanged(tmp_path: Path) -> None:
    """When lazy_offload=True and decouple_ssm_kv_pages=False, existing pure
    lazy behavior is preserved (_lazy_decoupled_ssm_boundary is False)."""
    engine, sched = _make_dcp8_3group_engine(
        tmp_path,
        num_primary_blocks=128,
        lazy_offload=True,
        decouple_ssm=False,
    )
    assert sched._lazy_mode is True
    assert sched._lazy_decoupled_ssm_boundary is False
    assert sched._tracks_request_stores is False
    r1 = _run_request(
        engine, sched, _make_req("coupled-lazy", [7000 + i for i in range(1025)])
    )
    assert r1["store_primary_blocks"] == []
    assert r1["store_ssm_blocks"] == []
    _assert_zero_refcounts_all_pools(engine, sched)


# ---------------------------------------------------------------------------
# Case 6: Abort while WAITING_FOR_REMOTE_KVS, failed allocate_slots retry,
#         preemption, and reset() — ZERO refcount leaks across all 4 pools
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("deferred", [False, True])
def test_abort_during_hybrid_ssm_async_load_zero_leaks(
    tmp_path: Path, deferred: bool
) -> None:
    """Aborting a request in WAITING_FOR_REMOTE_KVS (both normal in-flight DMA
    and deferred load in deferred_loads) must leave zero refcount leaks across
    all 4 pools."""
    engine, sched = _make_dcp8_3group_engine(tmp_path, lazy_offload=False)
    prompt = [8000 + i for i in range(1217)]  # partial tail at 1216
    _run_request(engine, sched, _make_req("seed-abort", prompt))
    assert engine.kv_cache_manager.ssm_block_pool is not None
    assert engine.kv_cache_manager.ssm_block_pool.reset_prefix_cache() is True

    if deferred:
        engine.defer_async_loads = True
        engine.sched_step_seq = 5
        engine.processed_step_seq = 4

    req = _make_req("abort-me", prompt[:1216] + [81000 + i for i in range(128)])
    engine.add_request(req)
    out = engine.schedule()
    assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    meta = out.kv_connector_metadata
    assert isinstance(meta, SimpleCPUOffloadMetadata)
    if deferred:
        assert req.request_id in engine.deferred_loads
        assert meta.loads == []
        assert req.request_id in sched._pending_ssm_state_hits
    else:
        assert len(meta.loads) == 1
        assert meta.loads[0].gpu_blocks == []
        assert len(meta.loads[0].ssm_gpu_blocks) == 1

    # Abort before load finishes.
    engine.finish_requests([req.request_id], RequestStatus.FINISHED_ABORTED)

    if not deferred:
        # Deliver worker recv completion so aborted load frees blocks & pins.
        engine.update_from_output(
            out,
            ModelRunnerOutput(
                req_ids=[],
                sampled_token_ids=[],
                kv_connector_output=KVConnectorOutput(
                    finished_recving={req.request_id}
                ),
            ),
        )
    _assert_zero_refcounts_all_pools(engine, sched)


def test_failed_allocate_slots_retry_preemption_and_reset_zero_leaks(
    tmp_path: Path,
) -> None:
    """Exercise failed allocate_slots retry, preemption after hybrid load
    promotion, and reset() with pending & in-flight SSM loads — asserting zero
    refcount leaks in all 4 pools."""
    engine, sched = _make_dcp8_3group_engine(
        tmp_path, num_primary_blocks=128, num_ssm_blocks=8, lazy_offload=False
    )
    prompt = [9000 + i for i in range(1217)]
    _run_request(engine, sched, _make_req("seed-lifecycle", prompt))
    ssm_pool = engine.kv_cache_manager.ssm_block_pool
    assert ssm_pool is not None
    assert ssm_pool.reset_prefix_cache() is True

    # --- Subtest A: failed allocate_slots retry ---
    # Temporarily exhaust GPU SSM pool so allocate_slots returns None after
    # match_divergent_hybrid_state pinned the CPU SSM block.
    hog = ssm_pool.get_new_blocks(ssm_pool.get_num_free_blocks())
    req_retry = _make_req(
        "retry-req", prompt[:1216] + [91000 + i for i in range(128)], max_tokens=2
    )
    engine.add_request(req_retry)
    out_fail = engine.schedule()
    assert req_retry.status == RequestStatus.WAITING
    assert isinstance(out_fail.kv_connector_metadata, SimpleCPUOffloadMetadata)
    assert out_fail.kv_connector_metadata.loads == []
    # CPU SSM pin exists for the failed attempt; retrying must replace, not leak.
    ssm_pool.free_blocks(hog)

    out_ok = engine.schedule()
    assert req_retry.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    meta_ok = out_ok.kv_connector_metadata
    assert isinstance(meta_ok, SimpleCPUOffloadMetadata)
    assert len(meta_ok.loads) == 1
    assert meta_ok.loads[0].gpu_blocks == []
    assert len(meta_ok.loads[0].ssm_gpu_blocks) == 1

    # Complete load -> promote to RUNNING.
    engine.update_from_output(
        out_ok,
        ModelRunnerOutput(
            req_ids=[],
            sampled_token_ids=[],
            kv_connector_output=KVConnectorOutput(
                finished_recving={req_retry.request_id}
            ),
        ),
    )
    out_run = engine.schedule()
    assert req_retry.status == RequestStatus.RUNNING
    assert req_retry.request_id in out_run.num_scheduled_tokens
    meta_run = out_run.kv_connector_metadata
    assert isinstance(meta_run, SimpleCPUOffloadMetadata)
    engine.update_from_output(
        out_run,
        ModelRunnerOutput(
            req_ids=[req_retry.request_id],
            sampled_token_ids=[[555]],
            kv_connector_output=KVConnectorOutput(
                kv_connector_worker_meta=(
                    SimpleCPUOffloadWorkerMetadata(
                        completed_store_events={meta_run.store_event: 1}
                    )
                    if meta_run.store_event >= 0
                    else None
                )
            ),
        ),
    )

    # --- Subtest B: Preemption after promotion ---
    engine.running.remove(req_retry)
    engine._preempt_request(req_retry, timestamp=0.0)
    assert req_retry.status == RequestStatus.PREEMPTED
    assert req_retry.num_computed_tokens == 0
    assert ssm_pool.reset_prefix_cache() is True

    # Re-schedule preempted request to completion (re-hits hybrid SSM assembly!).
    loaded: set[str] = set()
    while not req_retry.is_finished() or sched.has_pending_stores():
        step = engine.schedule()
        m = step.kv_connector_metadata
        assert isinstance(m, SimpleCPUOffloadMetadata)
        rids = list(step.num_scheduled_tokens)
        sampled = [[777] for _ in rids]
        next_loaded = {req_retry.request_id} if m.loads else set()
        engine.update_from_output(
            step,
            ModelRunnerOutput(
                req_ids=rids,
                sampled_token_ids=sampled,
                kv_connector_output=KVConnectorOutput(
                    finished_recving=loaded or None,
                    kv_connector_worker_meta=(
                        SimpleCPUOffloadWorkerMetadata(
                            completed_store_events={m.store_event: 1}
                        )
                        if m.store_event >= 0
                        else None
                    ),
                ),
            ),
        )
        loaded = next_loaded
    _assert_zero_refcounts_all_pools(engine, sched)

    # --- Subtest C: reset() with pending _pending_ssm_state_hits ---
    assert ssm_pool.reset_prefix_cache() is True
    req_reset = _make_req(
        "reset-pending", prompt[:1216] + [92000 + i for i in range(64)]
    )
    matched, is_async = sched.match_divergent_hybrid_state(
        req_reset, max_local_tokens=1216, min_local_tokens=0
    )
    assert matched == 1216 and is_async is True
    assert req_reset.request_id in sched._pending_ssm_state_hits
    assert sched.reset() is True
    assert sched.hybrid_ssm_loads == 0
    _assert_zero_refcounts_all_pools(engine, sched)


# ---------------------------------------------------------------------------
# Case 7: Backward compatibility (default False + MultiConnector delegation)
# ---------------------------------------------------------------------------
def test_backward_compat_base_and_multi_connector_delegation(tmp_path: Path) -> None:
    """KVConnectorBase_V1 defaults to supports_hybrid_state_assembly=False, and
    MultiConnector cleanly delegates when a child supports hybrid assembly
    without breaking non-hybrid sibling connectors."""
    engine, sched = _make_dcp8_3group_engine(tmp_path, lazy_offload=False)
    simple_conn = engine.connector
    assert isinstance(simple_conn, SimpleCPUOffloadConnector)

    # Prime CPU SSM at 1024 and evict GPU SSM.
    prompt = [9500 + i for i in range(1025)]
    _run_request(engine, sched, _make_req("mc-seed", prompt))
    assert engine.kv_cache_manager.ssm_block_pool is not None
    assert engine.kv_cache_manager.ssm_block_pool.reset_prefix_cache() is True

    # Sibling connector that does NOT support hybrid state assembly.
    sibling = MagicMock(spec_set=KVConnectorBase_V1)
    sibling.supports_hybrid_state_assembly = False
    sibling.supports_divergent_local_hybrid_hits = False
    sibling.get_num_new_matched_tokens.return_value = (0, False)

    # Non-hybrid MultiConnector stays False.
    non_hybrid_multi = MultiConnector.__new__(MultiConnector)
    non_hybrid_multi._connectors = [sibling]
    assert non_hybrid_multi.supports_hybrid_state_assembly is False

    # Mixed MultiConnector [sibling, simple_conn] delegates cleanly.
    multi = MultiConnector.__new__(MultiConnector)
    multi._connectors = [sibling, simple_conn]
    multi._requests_to_connector = {}
    multi._requests_to_hybrid_connector = {}
    multi._split_load_plans = {}
    multi._mooncake_direct_decode_load = False
    multi._nixl_connector_idx = None
    multi._mooncake_connector_idx = None
    multi._prefill_mooncake_hit_tokens = {}
    multi._kv_cache_config = engine.kv_cache_config
    multi._vllm_config = engine.vllm_config
    assert multi.supports_hybrid_state_assembly is True

    req = _make_req("mc-req", prompt[:1024] + [96000 + i for i in range(64)])
    matched, is_async = multi.match_divergent_hybrid_state(req, 1024, 0)
    assert matched == 1024 and is_async is True
    assert multi.get_loaded_kv_cache_group_ids(req) == (1,)

    non_mamba_blocks, non_mamba_len, _, _ = (
        engine.kv_cache_manager.get_computed_blocks_for_hybrid_assembly(req)
    )
    assert non_mamba_len == 1024
    assembled = engine.kv_cache_manager.slice_hybrid_assembly_blocks(
        non_mamba_blocks, 1024, req
    )
    assert assembled is not None
    alloc = engine.kv_cache_manager.allocate_slots(
        req,
        num_new_tokens=0,
        num_new_computed_tokens=1024,
        new_computed_blocks=assembled,
        num_external_computed_tokens=0,
        allocate_external_mamba_state=True,
        delay_cache_blocks=True,
    )
    assert alloc is not None
    req_blocks = engine.kv_cache_manager.get_blocks(req.request_id)
    multi.update_hybrid_state_after_alloc(req, req_blocks, 1024)

    # Sibling received update_state_after_alloc(..., 0); SimpleCPU queued SSM load.
    sibling.update_state_after_alloc.assert_called_once_with(req, req_blocks, 0)
    assert req.request_id in sched._reqs_to_load
    assert sched.hybrid_ssm_loads == 1
    assert sched._reqs_to_load[req.request_id].transfer_meta.gpu_block_ids == []
    assert len(sched._reqs_to_load[req.request_id].transfer_meta.ssm_gpu_block_ids) == 1

    # Clean up and verify zero leaks.
    sched.request_finished(req, [])
    engine.kv_cache_manager.free(req)
    _assert_zero_refcounts_all_pools(engine, sched)
