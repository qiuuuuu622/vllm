# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for SimpleCPUOffloadConnector-level behavior."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
import torch

import vllm.envs as envs
from tests.v1.kv_connector.unit.offloading_connector.utils import make_kv_cache_group
from tests.v1.kv_connector.unit.test_multi_connector import _lookahead_connector_config
from tests.v1.kv_connector.unit.utils import create_vllm_config
from tests.v1.simple_kv_offload.test_scheduler import (
    _BYTES_PER_BLOCK,
    BLOCK_SIZE,
    DTYPE,
    HEAD_SIZE,
    NUM_KV_HEADS,
    _make_lookahead_config,
    _make_vllm_config,
)
from vllm import SamplingParams
from vllm.config import KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.distributed.kv_transfer.kv_connector.utils import (
    kv_connector_may_load_foreign_kv,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorRole,
)
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import MultiConnector
from vllm.distributed.kv_transfer.kv_connector.v1.simple_cpu_offload_connector import (
    SimpleCPUOffloadConnector,
)
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_coordinator import HybridKVCacheCoordinator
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
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    MambaManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheTensor,
    MambaSpec,
)
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import Request
from vllm.v1.simple_kv_offload.metadata import SimpleCPUOffloadWorkerMetadata


def _make_kv_cache_config(num_blocks: int = 16) -> KVCacheConfig:
    fa_layers = ["layer0"]
    spec = AttentionSpec(
        block_size=BLOCK_SIZE,
        num_kv_heads=NUM_KV_HEADS,
        head_size=HEAD_SIZE,
        dtype=DTYPE,
    )
    groups = [make_kv_cache_group(fa_layers, spec)]
    size = _BYTES_PER_BLOCK * num_blocks
    tensors = [
        KVCacheTensor(
            size=size,
            layers=fa_layers,
            layer_stride=size,
            block_stride=_BYTES_PER_BLOCK,
        )
    ]
    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=tensors,
        kv_cache_groups=groups,
    )


def _make_connector(
    extra_config: dict | None = None,
    num_gpu_blocks: int = 16,
    cpu_bytes: int = _BYTES_PER_BLOCK * 8,
) -> SimpleCPUOffloadConnector:
    kv_cache_config = _make_kv_cache_config(num_gpu_blocks)
    config_dict = {
        "cpu_bytes_to_use": cpu_bytes,
    }
    if extra_config:
        config_dict.update(extra_config)
    vllm_config = create_vllm_config(
        kv_connector="SimpleCPUOffloadConnector",
        kv_role="kv_both",
        kv_connector_extra_config=config_dict,
    )
    connector = SimpleCPUOffloadConnector(
        vllm_config=vllm_config,
        role=KVConnectorRole.SCHEDULER,
        kv_cache_config=kv_cache_config,
    )
    return connector


@pytest.mark.cpu_test
@pytest.mark.parametrize("supported", [False, True])
def test_multi_cpu_coordinator_uses_parent_hash_protocol(supported):
    num_lookahead = 5
    config = _make_lookahead_config(num_lookahead)
    children = [
        {
            "kv_connector": "SimpleCPUOffloadConnector",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {"num_cpu_blocks": 8},
        },
        {
            "kv_connector": "SimpleCPUOffloadConnector",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {"num_cpu_blocks": 8},
        }
        if supported
        else _lookahead_connector_config(False),
    ]
    children[0] = {
        "kv_connector": "MultiConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {"connectors": [children[0]]},
    }
    config.kv_transfer_config = KVTransferConfig(
        kv_connector="MultiConnector",
        kv_role="kv_both",
        kv_connector_extra_config={"connectors": children},
    )
    config.scheduler_config.disable_hybrid_kv_cache_manager = True
    config.num_hash_lookahead_tokens = config._resolve_num_hash_lookahead_tokens()
    connector = KVConnectorFactory.create_connector(
        config, KVConnectorRole.SCHEDULER, _make_kv_cache_config()
    )
    assert isinstance(connector, MultiConnector)
    nested = connector.sub_connectors[0]
    assert isinstance(nested, MultiConnector)
    child = nested.sub_connectors[0]
    assert isinstance(child, SimpleCPUOffloadConnector)
    # An unsupported sibling only warns; the lookahead stays.
    assert config.num_hash_lookahead_tokens == num_lookahead
    assert child.scheduler_manager is not None
    coord = child.scheduler_manager.cpu_coordinator
    assert coord.block_pool.num_hash_lookahead_tokens == num_lookahead


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    ("extra_config", "may_load_foreign_kv"),
    [
        (None, True),
        ({"canonical_kv": True}, False),
        # Only a JSON true opts in; a string is not parsed.
        ({"canonical_kv": "true"}, True),
        # The disk backend is not claimed.
        ({"canonical_kv": True, "kv_offload_backend": "disk"}, True),
    ],
)
@pytest.mark.parametrize("multi", [False, True])
def test_canonical_kv_is_opt_in(extra_config, may_load_foreign_kv, multi):
    """Backends keep foreign-KV-unsafe fast paths only when the operator opts in,
    also as a MultiConnector child."""
    config = _make_vllm_config()
    child = {
        "kv_connector": "SimpleCPUOffloadConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": extra_config or {},
    }
    if multi:
        child = {
            "kv_connector": "MultiConnector",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {"connectors": [child]},
        }
    config.kv_transfer_config = KVTransferConfig(**child)
    assert kv_connector_may_load_foreign_kv(config) is may_load_foreign_kv


def test_disk_mode_rejects_non_positive_capacity() -> None:
    """Disk mode with disk_capacity_bytes <= 0 raises ValueError.

    Without this guard, the worker operates in disk mode but the scheduler
    classifies events as MEDIUM_CPU instead of MEDIUM_STORAGE, silently
    mislabeling events.
    """
    with pytest.raises(ValueError, match="disk_capacity_bytes > 0"):
        _make_connector(
            extra_config={
                "kv_offload_backend": "disk",
                "disk_path": "/tmp/fake",
                "disk_capacity_bytes": 0,
            }
        )


def _make_ring_kv_cache_config(num_blocks: int = 16) -> KVCacheConfig:
    """A paged full-attention group beside a per-request ring group."""
    full = AttentionSpec(
        block_size=BLOCK_SIZE,
        num_kv_heads=NUM_KV_HEADS,
        head_size=HEAD_SIZE,
        dtype=DTYPE,
    )
    ring = AttentionSpec(
        block_size=6, num_kv_heads=1, head_size=32, head_size_v=0, dtype=DTYPE
    )
    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[
            KVCacheTensor(
                size=_BYTES_PER_BLOCK * num_blocks,
                layers=["attn"],
                layer_stride=_BYTES_PER_BLOCK * num_blocks,
                block_stride=_BYTES_PER_BLOCK,
            ),
            KVCacheTensor(
                size=ring.page_size_bytes * num_blocks,
                layers=["ring"],
                layer_stride=ring.page_size_bytes * num_blocks,
                block_stride=ring.page_size_bytes,
            ),
        ],
        kv_cache_groups=[
            make_kv_cache_group(["attn"], full),
            make_kv_cache_group(["ring"], ring, CircularBufferManager),
        ],
    )


def test_ring_scratch_group_is_accepted_and_never_offloaded() -> None:
    """The ring group's capacity is not a token granularity, it holds no
    hashed blocks, and it never participates in CPU hits."""
    vllm_config = create_vllm_config(
        kv_connector="SimpleCPUOffloadConnector",
        kv_role="kv_both",
        kv_connector_extra_config={"cpu_bytes_to_use": _BYTES_PER_BLOCK * 8},
    )
    connector = SimpleCPUOffloadConnector(
        vllm_config=vllm_config,
        role=KVConnectorRole.SCHEDULER,
        kv_cache_config=_make_ring_kv_cache_config(),
    )
    scheduler = connector.scheduler_manager
    assert scheduler is not None
    assert scheduler.fa_gidx == 0
    cpu_groups = scheduler.cpu_kv_cache_config.kv_cache_groups
    assert [g.prefix_cacheable for g in cpu_groups] == [True, False]
    # Only the paged group takes part in CPU-side hit lookup.
    assert isinstance(scheduler.cpu_coordinator, HybridKVCacheCoordinator)
    attention_groups = scheduler.cpu_coordinator.attention_groups
    assert [g.group_ids for g in attention_groups] == [[0]]


@pytest.mark.cpu_test
@pytest.mark.parametrize("env_enabled", [True, False])
def test_settles_kv_load_steps_simple_cpu_offload_and_multi(monkeypatch, env_enabled):
    """SimpleCPUOffloadConnector settles async load steps despite kv_role=kv_both
    (gated by VLLM_SIMPLE_CPU_OFFLOAD_SETTLE_LOAD_STEPS), while base connectors
    retain pure-consumer semantics and MultiConnector propagates via any()."""
    monkeypatch.setattr(envs, "VLLM_SIMPLE_CPU_OFFLOAD_SETTLE_LOAD_STEPS", env_enabled)
    conn = _make_connector()
    assert conn.settles_kv_load_steps is env_enabled

    # Base connector role defaults remain unchanged for NIXL / Mooncake P/D.
    def _role_probe(role_str: str) -> MagicMock:
        probe = MagicMock(spec=KVConnectorBase_V1)
        probe._kv_transfer_config = KVTransferConfig(
            kv_connector="NixlConnector", kv_role=role_str
        )
        probe.settles_kv_load_steps = KVConnectorBase_V1.settles_kv_load_steps.__get__(
            probe, KVConnectorBase_V1
        )
        return probe

    assert _role_probe("kv_consumer").settles_kv_load_steps is True
    assert _role_probe("kv_producer").settles_kv_load_steps is False
    assert _role_probe("kv_both").settles_kv_load_steps is False

    # MultiConnector settles iff any child settles.
    multi_with_cpu = MultiConnector.__new__(MultiConnector)
    multi_with_cpu._connectors = [_role_probe("kv_producer"), conn]
    assert multi_with_cpu.settles_kv_load_steps is env_enabled

    multi_pd_both = MultiConnector.__new__(MultiConnector)
    multi_pd_both._connectors = [
        _role_probe("kv_producer"),
        _role_probe("kv_both"),
    ]
    assert multi_pd_both.settles_kv_load_steps is False


def _make_decoupled_ssm_setup(
    *,
    num_attn_blocks: int = 64,
    num_ssm_blocks: int = 32,
    cpu_bytes: int = 512 * 1024,
):
    init_none_hash(sha256)
    attn_bytes = BLOCK_SIZE * 2 * NUM_KV_HEADS * HEAD_SIZE * 2
    ssm_shape = (4, 16)
    ssm_bytes = 4 * 16 * 4
    attn_spec = AttentionSpec(
        block_size=BLOCK_SIZE,
        num_kv_heads=NUM_KV_HEADS,
        head_size=HEAD_SIZE,
        dtype=DTYPE,
    )
    ssm_spec = MambaSpec(
        shapes=(ssm_shape,),
        dtypes=(torch.float32,),
        block_size=BLOCK_SIZE,
    )
    attn_group = make_kv_cache_group(["attn_0"], attn_spec)
    ssm_group = make_kv_cache_group(
        ["mamba_0"],
        ssm_spec,
        manager_config=MambaManager.config(
            enable_prefix_caching=True,
            num_speculative_blocks=0,
            num_prefill_checkpoint_blocks=1,
        ),
    )
    ssm_group.ssm_state_pool = True
    gpu_cfg = KVCacheConfig(
        num_blocks=num_attn_blocks,
        ssm_num_blocks=num_ssm_blocks,
        kv_cache_tensors=[
            KVCacheTensor(
                size=num_attn_blocks * attn_bytes,
                layers=["attn_0"],
                layer_stride=num_attn_blocks * attn_bytes,
                block_stride=attn_bytes,
                offset=0,
                ssm_state_pool=False,
            ),
            KVCacheTensor(
                size=num_ssm_blocks * ssm_bytes,
                layers=["mamba_0"],
                layer_stride=num_ssm_blocks * ssm_bytes,
                block_stride=ssm_bytes,
                offset=0,
                ssm_state_pool=True,
            ),
        ],
        kv_cache_groups=[attn_group, ssm_group],
    )
    vllm_cfg = create_vllm_config(
        kv_connector="SimpleCPUOffloadConnector",
        kv_role="kv_both",
        kv_connector_extra_config={"cpu_bytes_to_use": cpu_bytes},
    )
    vllm_cfg.cache_config.decouple_ssm_kv_pages = True
    kv_mgr = KVCacheManager(
        kv_cache_config=gpu_cfg,
        max_model_len=1024,
        enable_caching=True,
        scheduler_block_size=BLOCK_SIZE,
        hash_block_size=BLOCK_SIZE,
    )
    connector = SimpleCPUOffloadConnector(vllm_cfg, KVConnectorRole.SCHEDULER, gpu_cfg)
    connector.bind_kv_cache_manager(kv_mgr)
    assert connector.scheduler_manager is not None
    return connector.scheduler_manager, kv_mgr


def _make_ssm_request(
    req_id: str, tokens: list[int], *, shared_prefix_boundary: int = 0
) -> Request:
    hasher = get_request_block_hasher(BLOCK_SIZE, sha256)
    req = Request(
        request_id=req_id,
        prompt_token_ids=tokens,
        sampling_params=SamplingParams(max_tokens=16),
        pooling_params=None,
        block_hasher=hasher,
    )
    req.shared_prefix_boundary = shared_prefix_boundary
    return req


def _store_ssm_boundary(
    sched,
    kv_mgr: KVCacheManager,
    req: Request,
    boundary_tokens: int,
    *,
    num_local_hit_tokens: int = 0,
    complete: bool = True,
) -> int:
    """Schedule (and optionally complete) a decoupled SSM boundary store for req."""
    assert boundary_tokens % BLOCK_SIZE == 0
    if num_local_hit_tokens > 0:
        sched.get_num_new_matched_tokens(req, num_local_hit_tokens)
    blocks = kv_mgr.allocate_slots(req, num_new_tokens=boundary_tokens)
    assert blocks is not None
    req.num_computed_tokens = boundary_tokens
    attn_ids, ssm_ids = blocks.get_block_ids()
    for i, bid in enumerate(attn_ids):
        blk = kv_mgr.block_pool.blocks[bid]
        if blk.block_hash is None:
            bhash = make_block_hash_with_group_id(req.block_hashes[i], 0)
            kv_mgr.block_pool._insert_block_hash(
                bhash, blk, num_tokens=(i + 1) * BLOCK_SIZE
            )
    ssm_pool = kv_mgr.coordinator.ssm_block_pool
    assert ssm_pool is not None
    ssm_bid = ssm_ids[-1]
    ssm_blk = ssm_pool.blocks[ssm_bid]
    hash_idx = boundary_tokens // BLOCK_SIZE - 1
    ssm_hash = make_block_hash_with_group_id(req.block_hashes[hash_idx], 1)
    if ssm_blk.block_hash is None:
        ssm_pool._insert_block_hash(ssm_hash, ssm_blk, num_tokens=boundary_tokens)

    sched.update_state_after_alloc(req, blocks, num_external_tokens=0)
    assert req.prompt_token_ids is not None
    out = SchedulerOutput(
        scheduled_new_reqs=[
            NewRequestData.from_request(
                req,
                block_ids=blocks.get_block_ids(),
                prefill_token_ids=req.prompt_token_ids,
            )
        ],
        scheduled_cached_reqs=CachedRequestData.make_empty(),
        num_scheduled_tokens={req.request_id: boundary_tokens},
        total_num_scheduled_tokens=boundary_tokens,
        scheduled_spec_decode_tokens={},
        scheduled_encoder_inputs={},
        finished_req_ids=set(),
        free_encoder_mm_hashes=[],
        kv_connector_block_state=KVConnectorBlockState(
            req_ids={req.request_id},
            resolve_block_ids=lambda _: blocks.get_block_ids(),
            boundary_state_offloads={req.request_id: [(1, ssm_bid, boundary_tokens)]},
        ),
    )
    meta = sched.build_connector_meta(out)
    assert meta.store_event >= 0
    if complete:
        sched.update_connector_output(
            KVConnectorOutput(
                kv_connector_worker_meta=SimpleCPUOffloadWorkerMetadata(
                    completed_store_events={meta.store_event: 1}
                )
            )
        )
    sched.request_finished(req, [])
    kv_mgr.free(req)
    return meta.store_event


@pytest.mark.cpu_test
@pytest.mark.parametrize("enabled", [True, False])
def test_cpu_ssm_deprioritize_superseded_multi_turn(monkeypatch, enabled):
    """Multi-turn linear chain deprioritizes 2+-turn-old CPU SSM blocks ahead
    of unrelated sessions' latest tails when enabled, even when intermediate
    turns hit GPU with decode tokens between checkpoints."""
    monkeypatch.setattr(envs, "VLLM_CPU_OFFLOAD_DEPRIORITIZE_SUPERSEDED_SSM", enabled)
    sched, kv_mgr = _make_decoupled_ssm_setup()
    pool = sched.cpu_ssm_block_pool
    assert pool is not None

    older = _make_ssm_request("older", [9] * 40)
    _store_ssm_boundary(sched, kv_mgr, older, 32)

    # Simulate multi-turn AgentX where Turn 1 stored @32, decoded 16 tokens
    # (so Turn 2 hits GPU @48 where CPU only holds @32!), then Turn 2 stores @80,
    # Turn 3 stores @128.
    t1 = _make_ssm_request("t1", [1] * 40)
    _store_ssm_boundary(sched, kv_mgr, t1, 32)
    t2 = _make_ssm_request("t2", [1] * 40 + [2] * 48)
    _store_ssm_boundary(sched, kv_mgr, t2, 80, num_local_hit_tokens=48)

    # After Turn 2, t1 is the 1-turn fallback and stays in normal LRU behind older.
    free_blocks = pool.free_block_queue.get_all_free_blocks()
    t1_blk = pool.get_cached_block(t1.block_hashes[1], [1])
    older_blk = pool.get_cached_block(older.block_hashes[1], [1])
    assert t1_blk is not None and older_blk is not None
    assert free_blocks.index(t1_blk[0]) > free_blocks.index(older_blk[0])

    # Turn 3 supersedes t1 -> t1 moves ahead of normal LRU cached blocks.
    t3 = _make_ssm_request("t3", [1] * 40 + [2] * 48 + [3] * 48)
    _store_ssm_boundary(sched, kv_mgr, t3, 128, num_local_hit_tokens=96)

    num_uncached = sum(
        b.block_hash is None for b in pool.free_block_queue.get_all_free_blocks()
    )
    assert num_uncached > 0
    # Uncached blocks are still taken before deprioritized t1.
    pool.get_new_blocks(num_uncached)
    assert pool.get_cached_block(t1.block_hashes[1], [1]) is not None

    # First cached eviction takes t1 if enabled (preserving older & t2),
    # or older if disabled.
    pool.get_new_blocks(1)
    if enabled:
        assert pool.get_cached_block(t1.block_hashes[1], [1]) is None
        assert pool.get_cached_block(older.block_hashes[1], [1]) is not None
        assert pool.get_cached_block(t2.block_hashes[4], [1]) is not None
        assert pool.get_cached_block(t3.block_hashes[7], [1]) is not None
    else:
        assert pool.get_cached_block(older.block_hashes[1], [1]) is None
        assert pool.get_cached_block(t1.block_hashes[1], [1]) is not None


@pytest.mark.cpu_test
def test_cpu_ssm_deprioritize_protects_shared_fork_and_readonly_reader(monkeypatch):
    """A shared prefix fork (A -> B and A -> C, or a second session hitting A
    without storing) stays in normal LRU while deeper linear descendants still
    deprioritize their own superseded states."""
    monkeypatch.setattr(envs, "VLLM_CPU_OFFLOAD_DEPRIORITIZE_SUPERSEDED_SSM", True)
    sched, kv_mgr = _make_decoupled_ssm_setup()
    pool = sched.cpu_ssm_block_pool
    assert pool is not None

    older = _make_ssm_request("older", [9] * 40)
    _store_ssm_boundary(sched, kv_mgr, older, 32)
    root_a = _make_ssm_request("a", [1] * 40)
    _store_ssm_boundary(sched, kv_mgr, root_a, 32)
    branch_b = _make_ssm_request("b", [1] * 40 + [2] * 40)
    _store_ssm_boundary(sched, kv_mgr, branch_b, 80, num_local_hit_tokens=32)
    branch_c = _make_ssm_request("c", [1] * 40 + [3] * 40)
    _store_ssm_boundary(sched, kv_mgr, branch_c, 80, num_local_hit_tokens=32)

    # Advance branch_b -> d -> f: root_a stays protected, branch_b is deprioritized.
    branch_d = _make_ssm_request("d", [1] * 40 + [2] * 40 + [4] * 40)
    _store_ssm_boundary(sched, kv_mgr, branch_d, 112, num_local_hit_tokens=80)
    branch_f = _make_ssm_request("f", [1] * 40 + [2] * 40 + [4] * 40 + [6] * 40)
    _store_ssm_boundary(sched, kv_mgr, branch_f, 160, num_local_hit_tokens=112)

    num_uncached = sum(
        b.block_hash is None for b in pool.free_block_queue.get_all_free_blocks()
    )
    pool.get_new_blocks(num_uncached + 1)
    assert pool.get_cached_block(branch_b.block_hashes[4], [1]) is None
    assert pool.get_cached_block(root_a.block_hashes[1], [1]) is not None

    # Second scenario: read-only hit on an already-extended tip also protects it.
    sched2, kv_mgr2 = _make_decoupled_ssm_setup()
    pool2 = sched2.cpu_ssm_block_pool
    assert pool2 is not None
    older2 = _make_ssm_request("o2", [9] * 40)
    _store_ssm_boundary(sched2, kv_mgr2, older2, 32)
    shared = _make_ssm_request("s", [5] * 40)
    _store_ssm_boundary(sched2, kv_mgr2, shared, 32)
    s_t2 = _make_ssm_request("s2", [5] * 40 + [6] * 40)
    _store_ssm_boundary(sched2, kv_mgr2, s_t2, 80, num_local_hit_tokens=32)

    # Another session hits `shared` on CPU without storing a new SSM boundary.
    reader = _make_ssm_request("reader", [5] * 40 + [7] * 8)
    hit_tokens, is_async = sched2.get_num_new_matched_tokens(reader, 0)
    assert hit_tokens == 32 and is_async is True
    r_blocks = kv_mgr2.allocate_slots(reader, num_new_tokens=32)
    assert r_blocks is not None
    sched2.update_state_after_alloc(reader, r_blocks, num_external_tokens=32)
    sched2.request_finished(reader, [])
    kv_mgr2.free(reader)

    # Advancing s2 -> s3 must NOT deprioritize `shared`.
    s_t3 = _make_ssm_request("s3", [5] * 40 + [6] * 40 + [8] * 40)
    _store_ssm_boundary(sched2, kv_mgr2, s_t3, 112, num_local_hit_tokens=80)
    num_uncached2 = sum(
        b.block_hash is None for b in pool2.free_block_queue.get_all_free_blocks()
    )
    pool2.get_new_blocks(num_uncached2 + 1)
    assert pool2.get_cached_block(shared.block_hashes[1], [1]) is not None


@pytest.mark.cpu_test
def test_cpu_ssm_deprioritize_protects_junction_pinned_and_inflight_chain(monkeypatch):
    """Shared-prefix junctions and pinned blocks are never deprioritized;
    in-flight stores still chain cleanly; reset() clears tracking state."""
    monkeypatch.setattr(envs, "VLLM_CPU_OFFLOAD_DEPRIORITIZE_SUPERSEDED_SSM", True)
    sched, kv_mgr = _make_decoupled_ssm_setup()
    pool = sched.cpu_ssm_block_pool
    assert pool is not None

    # 1. Shared-prefix junction protection.
    older = _make_ssm_request("older", [9] * 40)
    _store_ssm_boundary(sched, kv_mgr, older, 32)
    j1 = _make_ssm_request("j1", [7] * 40, shared_prefix_boundary=32)
    _store_ssm_boundary(sched, kv_mgr, j1, 32)
    j2 = _make_ssm_request("j2", [7] * 40 + [11] * 40)
    _store_ssm_boundary(sched, kv_mgr, j2, 80, num_local_hit_tokens=32)
    j3 = _make_ssm_request("j3", [7] * 40 + [11] * 40 + [12] * 40)
    _store_ssm_boundary(sched, kv_mgr, j3, 112, num_local_hit_tokens=80)

    num_uncached = sum(
        b.block_hash is None for b in pool.free_block_queue.get_all_free_blocks()
    )
    taken = pool.get_new_blocks(num_uncached + 1)
    assert pool.get_cached_block(j1.block_hashes[1], [1]) is not None
    pool.free_blocks(taken)
    assert sched.reset() is True
    assert not sched._ssm_tips
    assert not sched._in_flight_ssm_store_hashes

    # 2. Pinned (ref_cnt > 0) superseded block stays untouched and returns to LRU tail.
    p_older = _make_ssm_request("po", [9] * 40)
    _store_ssm_boundary(sched, kv_mgr, p_older, 32)
    p1 = _make_ssm_request("p1", [2] * 40)
    _store_ssm_boundary(sched, kv_mgr, p1, 32)
    p2 = _make_ssm_request("p2", [2] * 40 + [3] * 40)
    _store_ssm_boundary(sched, kv_mgr, p2, 80, num_local_hit_tokens=32)
    p1_blocks = pool.get_cached_block(p1.block_hashes[1], [1])
    assert p1_blocks is not None
    pool.touch(p1_blocks)
    p3 = _make_ssm_request("p3", [2] * 40 + [3] * 40 + [4] * 40)
    _store_ssm_boundary(sched, kv_mgr, p3, 112, num_local_hit_tokens=80)
    pool.free_blocks(p1_blocks)
    assert pool.free_block_queue.get_all_free_blocks()[-1] is p1_blocks[0]

    # 3. In-flight store chaining: q2 scheduled before q1 completes still
    # chains q1 -> q2 -> q3.
    assert sched.reset() is True
    q_older = _make_ssm_request("qo", [9] * 40)
    _store_ssm_boundary(sched, kv_mgr, q_older, 32)
    q1 = _make_ssm_request("q1", [3] * 40)
    ev1 = _store_ssm_boundary(sched, kv_mgr, q1, 32, complete=False)
    q2 = _make_ssm_request("q2", [3] * 40 + [4] * 40)
    ev2 = _store_ssm_boundary(
        sched, kv_mgr, q2, 80, num_local_hit_tokens=32, complete=False
    )
    for ev in (ev1, ev2):
        sched.update_connector_output(
            KVConnectorOutput(
                kv_connector_worker_meta=SimpleCPUOffloadWorkerMetadata(
                    completed_store_events={ev: 1}
                )
            )
        )
    q3 = _make_ssm_request("q3", [3] * 40 + [4] * 40 + [5] * 40)
    _store_ssm_boundary(sched, kv_mgr, q3, 112, num_local_hit_tokens=80)

    num_uncached = sum(
        b.block_hash is None for b in pool.free_block_queue.get_all_free_blocks()
    )
    pool.get_new_blocks(num_uncached + 1)
    assert pool.get_cached_block(q1.block_hashes[1], [1]) is None
    assert pool.get_cached_block(q_older.block_hashes[1], [1]) is not None
