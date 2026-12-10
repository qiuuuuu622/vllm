# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for Mooncake-to-Decode direct block bypass, contiguous
physical block coalescing, and non-blocking bounded async writeback (Refs #62).
"""

import threading
import time
from copy import copy
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

import vllm.v1.worker.gpu.kv_connector as kv_connector_module
from tests.v1.kv_connector.unit.offloading_connector.utils import (
    make_kv_cache_group,
    mamba_layer,
)
from vllm.config import (
    CacheConfig,
    KVTransferConfig,
    ParallelConfig,
    SchedulerConfig,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
    KVConnectorTransferResults,
    SupportsHMA,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_direct_bypass import (
    MOONCAKE_DIRECT_DECODE_CONFIG_KEY,
    MOONCAKE_DIRECT_DECODE_DESCRIPTOR_KEY,
    MOONCAKE_DIRECT_DECODE_REMOTE_COMPLETE_KEY,
    MOONCAKE_DIRECT_DECODE_SKIP_BLOCKS_KEY,
    MOONCAKE_DIRECT_DECODE_TOKENS_KEY,
    align_direct_decode_tokens,
    parse_direct_decode_tokens,
    slice_decode_blocks_for_nixl,
    slice_prefill_blocks_for_nixl,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.coalescing import (
    CoalesceConfig,
    coalesce_block_spans,
    coalesce_buffer_segments,
    pack_coalesced_batches,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.connector import (
    MooncakeStoreConnector,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.coordinator import (
    MooncakeStoreCoordinator,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.data import (
    ChunkedTokenDatabase,
    LoadSpec,
    MooncakeLookupResult,
    MooncakeStoreWorkerMetadata,
    ReqMeta,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.direct_read import (
    MooncakeStoreHandshakeMetadata,
    WorkerDirectStoreGroupMeta,
    build_worker_direct_read_state,
    compile_direct_read_descriptor,
    resolve_remote_direct_read,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.layout import (
    KeyMetadata,
    RankLocalStoreLayout,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.metrics import (
    MooncakeStoreConnectorStats,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.scheduler import (
    MooncakeStoreScheduler,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.selective_lease import (  # noqa: E501
    SelectiveLookupLease,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.store_service import (
    MooncakeStoreService,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.worker import (
    KVCacheStoreRecvingThread,
    KVCacheStoreSendingThread,
    LookupKeyClient,
    LookupKeyServer,
    MooncakeStoreWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
    MultiConnector,
    MultiKVConnectorMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl import (
    NixlBaseConnector,
    NixlBaseConnectorScheduler,
    NixlConnectorMetadata,
    NixlPullConnectorScheduler,
    NixlPushConnectorScheduler,
)
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.kv_cache_utils import BlockHash, KVCacheBlock
from vllm.v1.core.sched.output import KVConnectorBlockState
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig
from vllm.v1.metrics.cache_hit_source import CacheHitSource
from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT, KVConnectorOutput
from vllm.v1.request import RequestStatus
from vllm.v1.worker.gpu.kv_connector import ActiveKVConnector

pytestmark = pytest.mark.skip_global_cleanup


def _make_hybrid_kv_cache_config(block_size: int = 64) -> KVCacheConfig:
    """Hybrid FullAttention (group 0) + Mamba/KDA (group 1) KVCacheConfig."""
    fa_spec = AttentionSpec(
        block_size=block_size,
        num_kv_heads=2,
        head_size=64,
        dtype=torch.bfloat16,
    )
    ssm_spec = mamba_layer(
        block_size=block_size,
        shapes=((4, 64), (2, 64, 64)),
        dtypes=(torch.bfloat16, torch.float32),
        enable_prefix_caching=True,
    )
    return KVCacheConfig(
        num_blocks=64,
        kv_cache_tensors=[],
        kv_cache_groups=[
            make_kv_cache_group(["layers.0.attn"], fa_spec),
            make_kv_cache_group(["layers.1.mamba"], ssm_spec),
        ],
        hash_block_size=block_size,
    )


class _RequestStub(SimpleNamespace):
    @property
    def single_token_output(self) -> bool:
        return getattr(self, "max_tokens", None) == 1


def _make_request(
    req_id: str,
    num_tokens: int,
    block_size: int = 64,
    kv_transfer_params: dict | None = None,
    status: RequestStatus = RequestStatus.FINISHED_STOPPED,
    num_computed_tokens: int | None = None,
) -> SimpleNamespace:
    num_hashes = max(1, (num_tokens + block_size - 1) // block_size)
    tokens = list(range(num_tokens))
    req = _RequestStub(
        request_id=req_id,
        req_id=req_id,
        num_tokens=num_tokens,
        num_prompt_tokens=num_tokens,
        prompt_token_ids=list(tokens),
        all_token_ids=list(tokens),
        _all_token_ids=list(tokens),
        block_hashes=[BlockHash(f"h-{i}".encode()) for i in range(num_hashes)],
        kv_transfer_params=kv_transfer_params,
        skip_reading_external_kv=False,
        shared_prefix_boundary=0,
        status=status,
        num_computed_tokens=(
            num_tokens if num_computed_tokens is None else num_computed_tokens
        ),
        num_in_flight_tokens=0,
        num_stale_output_tokens=0,
    )

    def _truncate_block_hashes(hash_block_size: int, lookahead: int = 0) -> None:
        keep = len(req._all_token_ids) // hash_block_size
        del req.block_hashes[keep:]
        req.num_tokens = len(req._all_token_ids)
        req.all_token_ids = list(req._all_token_ids)

    req.truncate_block_hashes = _truncate_block_hashes
    return req


def _mooncake_connector(mc: MultiConnector) -> MooncakeStoreConnector:
    """The Mooncake Store child of a direct-decode MultiConnector."""
    assert mc._mooncake_connector_idx is not None
    child = mc.sub_connectors[mc._mooncake_connector_idx]
    assert isinstance(child, MooncakeStoreConnector)
    return child


def _mooncake_scheduler(mc: MultiConnector) -> MooncakeStoreScheduler:
    scheduler = _mooncake_connector(mc).connector_scheduler
    assert scheduler is not None
    return scheduler


def _nixl_index(mc: MultiConnector) -> int:
    assert mc._nixl_connector_idx is not None
    return mc._nixl_connector_idx


def _nixl_scheduler(mc: MultiConnector) -> NixlBaseConnectorScheduler:
    """The scheduler of the NIXL child of a direct-decode MultiConnector."""
    child = mc.sub_connectors[_nixl_index(mc)]
    assert isinstance(child, NixlBaseConnector)
    assert child.connector_scheduler is not None
    return child.connector_scheduler


def _make_multi_connector_scheduler(
    *,
    nixl_connector: str = "NixlConnector",
    nixl_role: str = "kv_both",
    mooncake_role: str = "kv_both",
    order: tuple[str, str] = ("nixl", "mooncake"),
    direct_decode: bool = True,
    enable_chunked_push: bool = False,
    block_size: int = 64,
    kv_cache_config: KVCacheConfig | None = None,
) -> tuple[MultiConnector, MagicMock]:
    kv_cache_config = kv_cache_config or _make_hybrid_kv_cache_config(block_size)
    nixl_extra: dict = {}
    if enable_chunked_push:
        nixl_extra["enable_chunked_push"] = True
    nixl_cfg = {
        "kv_connector": nixl_connector,
        "kv_role": nixl_role,
        "kv_connector_extra_config": nixl_extra,
    }
    mc_cfg = {
        "kv_connector": "MooncakeStoreConnector",
        "kv_role": mooncake_role,
        "kv_connector_extra_config": {
            "load_async": True,
            "lookup_async": True,
        },
    }
    children = (
        [nixl_cfg, mc_cfg] if order == ("nixl", "mooncake") else [mc_cfg, nixl_cfg]
    )

    vllm_config = SimpleNamespace(
        num_hash_lookahead_tokens=0,
        num_reprefillable_tokens=0,
        speculative_config=None,
        kv_events_config=None,
        cache_config=CacheConfig(
            block_size=block_size,
            enable_prefix_caching=True,
            prefix_match_unit=(
                kv_cache_config.hash_block_size
                if len(kv_cache_config.kv_cache_groups) > 1
                and kv_cache_config.hash_block_size != block_size
                else None
            ),
        ),
        parallel_config=ParallelConfig(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        ),
        scheduler_config=SchedulerConfig(
            is_encoder_decoder=False,
            max_model_len=2048,
            max_num_batched_tokens=2048,
            max_num_seqs=16,
            disable_hybrid_kv_cache_manager=False,
        ),
        kv_transfer_config=KVTransferConfig(
            kv_connector="MultiConnector",
            kv_role="kv_both",
            kv_connector_extra_config={
                "connectors": children,
                MOONCAKE_DIRECT_DECODE_CONFIG_KEY: direct_decode,
            },
        ),
    )

    lookup_client = MagicMock()
    lookup_client.lookup.return_value = MooncakeLookupResult(0)
    lookup_client.is_pending.return_value = False
    with patch(
        "vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store."
        "scheduler.LookupKeyClient",
        return_value=lookup_client,
    ):
        connector = MultiConnector(
            vllm_config=vllm_config,
            role=KVConnectorRole.SCHEDULER,
            kv_cache_config=kv_cache_config,
        )
    connector.bind_kv_cache_manager(_fake_kv_cache_manager())
    return connector, lookup_client


def _fake_kv_cache_manager() -> SimpleNamespace:
    """Stand-in for the scheduler's KVCacheManager. Nothing is cached on
    arrival, and no Mamba checkpoint: P backs off only the decoder's recompute
    window."""
    return SimpleNamespace(
        block_pool=BlockPool(
            num_gpu_blocks=64, enable_caching=True, hash_block_size=64
        ),
        ssm_block_pool=None,
        get_num_cached_tokens=lambda request: 0,
        get_state_checkpoint_tokens=lambda num_tokens: 0,
    )


def _make_kv_blocks(
    fa_ids: list[int],
    ssm_ids: list[int],
    *,
    num_hashed_fa: int = 0,
) -> KVCacheBlocks:
    fa_blocks = []
    for idx, bid in enumerate(fa_ids):
        blk = KVCacheBlock(block_id=bid)
        if idx < num_hashed_fa:
            blk.block_hash = BlockHash(f"cached-{idx}".encode())
        fa_blocks.append(blk)
    ssm_blocks = [KVCacheBlock(block_id=bid) for bid in ssm_ids]
    return KVCacheBlocks((fa_blocks, ssm_blocks))


# ============================================================
# 1. Mooncake-to-Decode Direct Block Bypass Tests
# ============================================================


class TestDirectBypassHelpers:
    def test_align_and_slice_prefill_preserves_ssm_and_trailing_delta(self):
        cfg = _make_hybrid_kv_cache_config(block_size=64)
        # Prompt = 640 tokens (10 FA blocks), Mooncake partial hit = 544 tokens
        # (8 full blocks = 512 + 32 inside block 8). Block 8 mixes cached and
        # delta tokens, so only 8 blocks (512 tokens) may be bypassed.
        assert align_direct_decode_tokens(544, 640, cfg, 64) == 512

        fa_blocks = list(range(100, 110))
        ssm_blocks = [200, 201]
        sliced, direct_tokens, skip_blocks = slice_prefill_blocks_for_nixl(
            (fa_blocks, ssm_blocks),
            hit_tokens=544,
            num_computed_tokens=640,
            kv_cache_config=cfg,
            fallback_block_size=64,
        )
        assert direct_tokens == 512
        assert skip_blocks == [8, 0]
        assert sliced == ([108, 109], [200, 201])

    def test_dcp_prefill_slices_whole_block_table_entries(self):
        # DCP2 over 64-token blocks: a block-table entry spans 128 tokens, and
        # the unsharded SSM group keeps its own block.
        cfg = _make_hybrid_kv_cache_config(block_size=64)
        assert align_direct_decode_tokens(544, 640, cfg, 64, dcp_world_size=2) == 512

        sliced, direct_tokens, skip_blocks = slice_prefill_blocks_for_nixl(
            (list(range(100, 105)), [200, 201]),
            hit_tokens=544,
            num_computed_tokens=640,
            kv_cache_config=cfg,
            fallback_block_size=64,
            dcp_world_size=2,
        )
        assert direct_tokens == 512
        assert skip_blocks == [4, 0]
        assert sliced == ([104], [200, 201])

    def test_slice_decode_blocks_for_nixl_leaves_ssm_untouched(self):
        blocks = _make_kv_blocks(
            fa_ids=list(range(10, 20)),
            ssm_ids=[50, 51],
            num_hashed_fa=2,
        )
        nixl_view = slice_decode_blocks_for_nixl(blocks, {0: 8})
        assert [b.block_id for b in nixl_view.blocks[0]] == [18, 19]
        assert [b.block_id for b in nixl_view.blocks[1]] == [50, 51]


class TestMultiConnectorDirectDecodeBypass:
    @pytest.mark.parametrize("direct_decode", [False, True])
    def test_gpu_hot_prefill_leg_looks_up_store_only_for_bypass(self, direct_decode):
        """A Prefill leg whose prefix HBM already holds needs a verified Store
        prefix only when Decode reads that prefix from the Store."""
        prefill_mc, prefill_lookup = _make_multi_connector_scheduler(
            nixl_role="kv_producer", direct_decode=direct_decode
        )
        request = _make_request(
            "req-hot", num_tokens=640, kv_transfer_params={"do_remote_decode": True}
        )
        prefill_mc.on_new_request(request)
        prefill_lookup.lookup.return_value = MooncakeLookupResult(hit_length=576)

        assert prefill_mc.get_num_new_matched_tokens(request, 576) == (0, False)
        assert prefill_lookup.lookup.called is direct_decode

    @pytest.mark.parametrize("order", [("nixl", "mooncake"), ("mooncake", "nixl")])
    def test_prefill_to_decode_hybrid_split(self, order):
        """End-to-end scheduler handoff across Prefill and Decode MultiConnectors
        with hybrid FullAttention + Mamba."""
        block_size = 64
        kv_cache_config = _make_hybrid_kv_cache_config(block_size)

        # ---- Prefill side ----
        prefill_mc, prefill_lookup = _make_multi_connector_scheduler(
            nixl_connector="NixlConnector",
            nixl_role="kv_producer",
            mooncake_role="kv_both",
            order=order,
            direct_decode=True,
            block_size=block_size,
            kv_cache_config=kv_cache_config,
        )
        assert prefill_mc._mooncake_direct_decode_load is True

        # Prompt has 640 tokens; NIXL Mamba backoff truncates P to 639 tokens
        # (10 FA blocks).
        prefill_req = _make_request(
            "req-1",
            num_tokens=640,
            block_size=block_size,
            kv_transfer_params={"do_remote_decode": True},
        )
        prefill_mc.on_new_request(prefill_req)
        assert prefill_req.num_prompt_tokens == 639

        # Mooncake hits first 8 blocks (512 tokens) on Prefill.
        prefill_lookup.lookup.return_value = MooncakeLookupResult(hit_length=512)
        matched, load_async = prefill_mc.get_num_new_matched_tokens(prefill_req, 0)
        assert (matched, load_async) == (512, True)

        # Prefill finishes computing delta [512..639); FA has 10 blocks, SSM has
        # running state block 43.
        prefill_req.num_computed_tokens = 639
        prefill_blocks = ([10, 11, 12, 13, 14, 15, 16, 17, 18, 19], [43])
        delay_free, transfer_params = prefill_mc.request_finished_all_groups(
            prefill_req, prefill_blocks
        )
        assert delay_free is True
        assert transfer_params is not None
        assert transfer_params["do_remote_prefill"] is True
        assert transfer_params[MOONCAKE_DIRECT_DECODE_TOKENS_KEY] == 512
        assert transfer_params[MOONCAKE_DIRECT_DECODE_REMOTE_COMPLETE_KEY] is True
        assert MOONCAKE_DIRECT_DECODE_SKIP_BLOCKS_KEY not in transfer_params
        # Pull mode retains full remote_block_ids so Decode can fall back
        # cleanly to NIXL if Mooncake keys are evicted or incompatible, while
        # Decode still slices local_block_ids so NIXL pulls only [18, 19] + SSM.
        assert transfer_params["remote_block_ids"] == (
            [10, 11, 12, 13, 14, 15, 16, 17, 18, 19],
            [43],
        )

        # ---- Decode side ----
        decode_mc, decode_lookup = _make_multi_connector_scheduler(
            nixl_connector="NixlConnector",
            nixl_role="kv_consumer",
            mooncake_role="kv_consumer",
            order=order,
            direct_decode=True,
            block_size=block_size,
            kv_cache_config=kv_cache_config,
        )

        decode_req = _make_request(
            "req-1-d",
            num_tokens=640,
            block_size=block_size,
            kv_transfer_params=dict(transfer_params),
            status=RequestStatus.WAITING,
            num_computed_tokens=0,
        )
        # Direct decode skips speculative Mooncake lookup prefetch/pending check.
        decode_lookup.is_pending.return_value = True
        decode_mc.on_new_request(decode_req)
        decode_lookup.prefetch.assert_not_called()
        assert decode_mc.is_lookup_pending(decode_req) is False

        # Decode matches full remote prefill count (639 tokens after Mamba backoff)
        # and splits into Mooncake [0..512) + NIXL [512..639) + SSM state.
        ext_tokens, is_async = decode_mc.get_num_new_matched_tokens(decode_req, 0)
        assert (ext_tokens, is_async) == (639, True)
        assert decode_mc.get_loaded_kv_cache_group_ids(decode_req) == (0, 1)

        # Allocate 10 FA blocks + the SSM running-state block.
        decode_blocks = _make_kv_blocks(
            fa_ids=[30, 31, 32, 33, 34, 35, 36, 37, 38, 39],
            ssm_ids=[51],
            num_hashed_fa=0,
        )
        decode_mc.update_state_after_alloc(decode_req, decode_blocks, 639)

        # Verify external cache hit sources split Mooncake vs P2P NIXL.
        sources = decode_mc.get_external_cache_hit_sources(decode_req, 639)
        assert sources[CacheHitSource.P2P] == 127
        assert sum(sources.values()) == 639

        # Verify MooncakeStoreScheduler staged FA-only LoadSpec for [0..512).
        load_spec = _mooncake_scheduler(decode_mc).load_specs["req-1-d"]
        assert load_spec.vllm_cached_tokens == 0
        assert load_spec.kvpool_cached_tokens == 512
        assert load_spec.can_load is True
        assert load_spec.group_ids == (0,)

        # Verify NixlPullConnectorScheduler staged ONLY suffix [38, 39] + SSM [51].
        nixl_sched = _nixl_scheduler(decode_mc)
        assert isinstance(nixl_sched, NixlPullConnectorScheduler)
        _, local_ids, _, awaiting_kvs = nixl_sched._reqs_need_recv["req-1-d"]
        assert local_ids == ([38, 39], [51])
        assert awaiting_kvs is True

        # Verify metadata carries extra_async_loads={req: 1} for worker join.
        empty_sched_out = SimpleNamespace(
            finished_req_ids=set(),
            preempted_req_ids=set(),
            scheduled_new_reqs=[],
            scheduled_cached_reqs=SimpleNamespace(
                req_ids=[], new_block_ids=[], num_computed_tokens=[]
            ),
            num_scheduled_tokens={},
            kv_connector_block_state=None,
        )
        meta = decode_mc.build_connector_meta(empty_sched_out)
        assert meta.extra_async_loads == {"req-1-d": 1}

    def test_decode_partial_and_full_prefix_local_hits(self):
        """Decode local HBM cache shrinks Mooncake range or skips Mooncake."""
        block_size = 64
        kv_cache_config = _make_hybrid_kv_cache_config(block_size)
        decode_mc, _ = _make_multi_connector_scheduler(
            nixl_role="kv_consumer",
            mooncake_role="kv_consumer",
            direct_decode=True,
            block_size=block_size,
            kv_cache_config=kv_cache_config,
        )
        base_params = {
            "do_remote_prefill": True,
            "remote_block_ids": ([18, 19], [43]),
            "remote_engine_id": "p-engine",
            "remote_request_id": "req-p",
            "remote_host": "127.0.0.1",
            "remote_port": 5555,
            "tp_size": 1,
            "remote_num_tokens": 639,
            MOONCAKE_DIRECT_DECODE_TOKENS_KEY: 512,
        }

        # Subcase A: Decode has 2 local FA blocks (128 tokens) -> Mooncake loads
        # [128..512) = 384 tokens, NIXL loads [512..639) = 127 tokens.
        req_a = _make_request(
            "req-a", 640, block_size=block_size, kv_transfer_params=dict(base_params)
        )
        assert decode_mc.get_num_new_matched_tokens(req_a, 128) == (511, True)
        blocks_a = _make_kv_blocks(
            fa_ids=list(range(30, 40)), ssm_ids=[51], num_hashed_fa=2
        )
        decode_mc.update_state_after_alloc(req_a, blocks_a, 511)
        mc_sched = _mooncake_scheduler(decode_mc)
        nixl_sched = _nixl_scheduler(decode_mc)
        spec_a = mc_sched.load_specs["req-a"]
        assert (spec_a.vllm_cached_tokens, spec_a.kvpool_cached_tokens) == (128, 512)
        assert nixl_sched._reqs_need_recv["req-a"][1] == (
            [38, 39],
            [51],
        )

        # Subcase B: Decode already has 512 tokens locally -> Mooncake skipped,
        # only NIXL loads [512..639).
        req_b = _make_request(
            "req-b", 640, block_size=block_size, kv_transfer_params=dict(base_params)
        )
        assert decode_mc.get_num_new_matched_tokens(req_b, 512) == (127, True)
        assert "req-b" not in decode_mc._split_load_plans
        blocks_b = _make_kv_blocks(
            fa_ids=list(range(40, 50)), ssm_ids=[52], num_hashed_fa=8
        )
        decode_mc.update_state_after_alloc(req_b, blocks_b, 127)
        assert "req-b" not in mc_sched.load_specs
        assert nixl_sched._reqs_need_recv["req-b"][1] == (
            [48, 49],
            [52],
        )

    @pytest.mark.parametrize("nixl", ["NixlConnector", "NixlPushConnector"])
    def test_refused_direct_load_recomputes_and_releases_prefill(self, nixl):
        decode, _ = _make_multi_connector_scheduler(
            nixl_connector=nixl,
            nixl_role="kv_consumer",
            mooncake_role="kv_consumer",
            direct_decode=True,
            block_size=64,
            kv_cache_config=_make_hybrid_kv_cache_config(64),
        )
        req = _make_request(
            "refused",
            640,
            kv_transfer_params={
                "do_remote_prefill": True,
                "remote_block_ids": ([18, 19], [43]),
                "remote_engine_id": "p-engine",
                "remote_request_id": "producer",
                "remote_host": "127.0.0.1",
                "remote_port": 5555,
                "tp_size": 1,
                "transfer_id": "xfer-refused",
                MOONCAKE_DIRECT_DECODE_TOKENS_KEY: 512,
            },
        )
        req.skip_reading_external_kv = True
        assert decode.get_num_new_matched_tokens(req, 0) == (0, False)
        blocks = _make_kv_blocks(fa_ids=list(range(10)), ssm_ids=[51])
        decode.update_state_after_alloc(req, blocks, 0)
        scheduler = _nixl_scheduler(decode)
        _, target_ids, _, waits = scheduler._reqs_need_recv[req.request_id]
        assert not target_ids and not waits
        assert not req.kv_transfer_params["do_remote_prefill"]

    def test_prefill_local_hit_plus_mooncake_hit_and_failure_fallback(self):
        """Prefill advertises Mooncake bypass even when local HBM already held
        the prefix, and clears bypass metadata if Mooncake load fails."""
        block_size = 64
        kv_cache_config = _make_hybrid_kv_cache_config(block_size)
        prefill_mc, prefill_lookup = _make_multi_connector_scheduler(
            nixl_role="kv_producer",
            mooncake_role="kv_both",
            direct_decode=True,
            block_size=block_size,
            kv_cache_config=kv_cache_config,
        )

        # Case 1: Prefill already had 512 tokens locally AND Mooncake has 512.
        req_local = _make_request(
            "req-local",
            num_tokens=640,
            block_size=block_size,
            kv_transfer_params={"do_remote_decode": True},
        )
        prefill_mc.on_new_request(req_local)
        prefill_lookup.lookup.return_value = MooncakeLookupResult(hit_length=512)
        assert prefill_mc.get_num_new_matched_tokens(req_local, 512) == (0, False)
        req_local.num_computed_tokens = 639
        _, params = prefill_mc.request_finished_all_groups(
            req_local, (list(range(10, 20)), [43])
        )
        assert params is not None
        assert params[MOONCAKE_DIRECT_DECODE_TOKENS_KEY] == 512
        assert params[MOONCAKE_DIRECT_DECODE_REMOTE_COMPLETE_KEY] is True
        assert params["remote_block_ids"] == (list(range(10, 20)), [43])

        # Case 2: Mooncake load fails on Prefill -> bypass cleared, full blocks sent.
        req_fail = _make_request(
            "req-fail",
            num_tokens=640,
            block_size=block_size,
            kv_transfer_params={"do_remote_decode": True},
        )
        prefill_mc.on_new_request(req_fail)
        assert prefill_mc.get_num_new_matched_tokens(req_fail, 0) == (512, True)
        prefill_mc.update_connector_output(
            KVConnectorOutput(failed_recving={"req-fail"})
        )
        req_fail.num_computed_tokens = 639
        _, params_fail = prefill_mc.request_finished_all_groups(
            req_fail, (list(range(20, 30)), [44])
        )
        assert params_fail is not None
        assert MOONCAKE_DIRECT_DECODE_TOKENS_KEY not in params_fail
        assert params_fail["remote_block_ids"] == (list(range(20, 30)), [44])

    def test_chunked_push_synergy_skips_mooncake_prefix_chunks(self):
        """Complements #34 / !128: NixlPushConnector chunked push starts past
        the Mooncake-bypassed prefix and Decode PUSH_REG registers only suffix."""
        block_size = 64
        kv_cache_config = _make_hybrid_kv_cache_config(block_size)
        prefill_mc, prefill_lookup = _make_multi_connector_scheduler(
            nixl_connector="NixlPushConnector",
            nixl_role="kv_producer",
            mooncake_role="kv_both",
            direct_decode=True,
            enable_chunked_push=True,
            block_size=block_size,
            kv_cache_config=kv_cache_config,
        )
        pool = BlockPool(num_gpu_blocks=64, enable_caching=True, hash_block_size=64)
        prefill_mc.bind_gpu_block_pool(pool)

        req_p = _make_request(
            "req-push",
            num_tokens=640,
            block_size=block_size,
            kv_transfer_params={"do_remote_decode": True, "transfer_id": "xfer-push"},
            num_computed_tokens=512,
        )
        prefill_mc.on_new_request(req_p)
        prefill_lookup.lookup.return_value = MooncakeLookupResult(hit_length=512)
        assert prefill_mc.get_num_new_matched_tokens(req_p, 0) == (512, True)

        blocks_p = _make_kv_blocks(fa_ids=list(range(10, 20)), ssm_ids=[45])
        prefill_mc.update_state_after_alloc(req_p, blocks_p, 512)
        # Promotion step after Mooncake load completes: tracker starts at 512.
        prefill_mc.update_state_after_alloc(req_p, blocks_p, 0)

        push_sched = _nixl_scheduler(prefill_mc)
        assert isinstance(push_sched, NixlPushConnectorScheduler)
        assert push_sched._chunk_trackers["req-push"].next_token == 512

        # Compute delta [512..639) -> chunk job emits suffix blocks [18, 19] + SSM [45].
        sched_out = SimpleNamespace(
            finished_req_ids=set(),
            preempted_req_ids=set(),
            scheduled_new_reqs=[],
            scheduled_cached_reqs=SimpleNamespace(
                req_ids=[], new_block_ids=[], num_computed_tokens=[]
            ),
            num_scheduled_tokens={"req-push": 127},
            kv_connector_block_state=KVConnectorBlockState(
                req_ids={"req-push"},
                resolve_block_ids={"req-push": (list(range(10, 20)), [45])}.__getitem__,
                boundary_state_offloads={},
            ),
        )
        meta = prefill_mc.build_connector_meta(sched_out)
        nixl_meta = meta.metadata[_nixl_index(prefill_mc)]
        assert isinstance(nixl_meta, NixlConnectorMetadata)
        assert len(nixl_meta.push_chunk_jobs) == 1
        job = nixl_meta.push_chunk_jobs[0]
        assert job.block_ids == ([18, 19], [45])
        assert job.block_ranges == ((8, 10), None)
        assert job.last is True

        # Decode push registration sends ONLY suffix [38, 39] + SSM [55].
        decode_mc, _ = _make_multi_connector_scheduler(
            nixl_connector="NixlPushConnector",
            nixl_role="kv_consumer",
            mooncake_role="kv_consumer",
            direct_decode=True,
            block_size=block_size,
            kv_cache_config=kv_cache_config,
        )
        req_d = _make_request(
            "req-push-d",
            num_tokens=640,
            block_size=block_size,
            kv_transfer_params={
                "do_remote_prefill": True,
                "remote_engine_id": "p-engine",
                "remote_request_id": "req-push",
                "remote_host": "127.0.0.1",
                "remote_port": 5556,
                "tp_size": 1,
                "transfer_id": "xfer-push",
                MOONCAKE_DIRECT_DECODE_TOKENS_KEY: 512,
            },
        )
        assert decode_mc.get_num_new_matched_tokens(req_d, 0) == (639, True)
        decode_blocks = _make_kv_blocks(fa_ids=list(range(30, 40)), ssm_ids=[55])
        decode_mc.update_state_after_alloc(req_d, decode_blocks, 639)
        push_sched_d = _nixl_scheduler(decode_mc)
        assert isinstance(push_sched_d, NixlPushConnectorScheduler)
        reg = push_sched_d._push_pending_registrations["req-push-d"]
        assert reg["local_block_ids"] == ([38, 39], [55])


class _StubWorkerConnector(KVConnectorBase_V1, SupportsHMA):
    def __init__(self):
        self._kv_transfer_config = KVTransferConfig(
            kv_connector="ExampleConnector", kv_role="kv_consumer"
        )
        self._results_queue: list[KVConnectorTransferResults] = []

    @property
    def supports_transfer_polling(self) -> bool:
        return True

    def bind_connector_metadata(self, connector_metadata: KVConnectorMetadata) -> None:
        pass

    def start_load_kv(self, forward_context, **kwargs) -> None:
        pass

    def wait_for_layer_load(self, layer_name: str) -> None:
        pass

    def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs) -> None:
        pass

    def wait_for_save(self) -> None:
        pass

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        return 0, False

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        pass

    def build_connector_meta(self, scheduler_output):
        return KVConnectorMetadata()

    def request_finished_all_groups(self, request, block_ids):
        return False, None

    def get_transfer_results(
        self, finished_req_ids: set[str]
    ) -> KVConnectorTransferResults:
        if self._results_queue:
            return self._results_queue.pop(0)
        return KVConnectorTransferResults()


def _make_worker_multi_connector() -> tuple[
    MultiConnector, _StubWorkerConnector, _StubWorkerConnector
]:
    mc = object.__new__(MultiConnector)
    c_nixl = _StubWorkerConnector()
    c_mooncake = _StubWorkerConnector()
    mc._connectors = [c_nixl, c_mooncake]
    mc._ktc_kv_transfer_config = [
        KVTransferConfig(kv_connector="ExampleConnector", kv_role="kv_consumer"),
        KVTransferConfig(kv_connector="ExampleConnector", kv_role="kv_consumer"),
    ]
    mc._extra_async_saves = {}
    mc._extra_async_loads = {}
    mc._pending_failed_recving = set()
    mc._nixl_connector_idx = 0
    mc._mooncake_connector_idx = 1
    mc._direct_load_fallbacks = set()
    mc._direct_load_failed = set()
    mc._direct_load_replaced = set()
    return mc, c_nixl, c_mooncake


def _split_load_metadata(**kwargs) -> MultiKVConnectorMetadata:
    return MultiKVConnectorMetadata(
        metadata=(KVConnectorMetadata(), KVConnectorMetadata()), **kwargs
    )


def _poll(mc: MultiConnector) -> tuple[set[str], set[str]]:
    """A transfer poll between steps: no metadata bound, no finished requests."""
    assert not mc.has_connector_metadata()
    results = mc.get_transfer_results(set())
    return results.finished_recving, results.failed_recving


class TestMultiConnectorWorkerLoadJoin:
    def test_joins_two_async_loaders_across_steps(self):
        mc, c_nixl, c_mooncake = _make_worker_multi_connector()
        mc.bind_connector_metadata(_split_load_metadata(extra_async_loads={"req-1": 1}))

        # Step 1: NIXL finishes delta first -> held back while Mooncake runs.
        c_nixl._results_queue.append(
            KVConnectorTransferResults(finished_recving={"req-1"})
        )
        res1 = mc.get_transfer_results(set())
        assert res1.finished_recving == set()
        assert res1.failed_recving == set()

        # Step 2: Mooncake finishes prefix -> emitted exactly once.
        c_mooncake._results_queue.append(
            KVConnectorTransferResults(finished_recving={"req-1"})
        )
        res2 = mc.get_transfer_results(set())
        assert res2.finished_recving == {"req-1"}
        assert res2.failed_recving == set()

    def test_withholds_failure_until_sibling_finishes(self):
        mc, c_nixl, c_mooncake = _make_worker_multi_connector()
        mc.bind_connector_metadata(
            _split_load_metadata(extra_async_loads={"req-err": 1})
        )

        # Step 1: Mooncake fails while NIXL is still writing GPU blocks.
        c_mooncake._results_queue.append(
            KVConnectorTransferResults(
                finished_recving={"req-err"}, failed_recving={"req-err"}
            )
        )
        res1 = mc.get_transfer_results(set())
        assert res1.finished_recving == set()
        assert res1.failed_recving == set()

        # Step 2: NIXL completes -> reported once with failed_recving set.
        c_nixl._results_queue.append(
            KVConnectorTransferResults(finished_recving={"req-err"})
        )
        res2 = mc.get_transfer_results(set())
        assert res2.finished_recving == {"req-err"}
        assert res2.failed_recving == {"req-err"}

    def test_polls_join_loads_once(self):
        mc, c_nixl, c_mooncake = _make_worker_multi_connector()
        mc.bind_connector_metadata(
            _split_load_metadata(extra_async_loads={"req-ok": 1, "req-fail": 1})
        )
        mc.clear_connector_metadata()
        assert _poll(mc) == (set(), set())

        c_nixl._results_queue.append(
            KVConnectorTransferResults(finished_recving={"req-ok"})
        )
        assert _poll(mc) == (set(), set())
        # A failure the Mooncake receive thread reports before its finish.
        c_mooncake._results_queue.append(
            KVConnectorTransferResults(failed_recving={"req-fail"})
        )
        assert _poll(mc) == (set(), set())
        c_mooncake._results_queue.append(
            KVConnectorTransferResults(finished_recving={"req-ok", "req-fail"})
        )
        assert _poll(mc) == ({"req-ok"}, set())
        assert _poll(mc) == (set(), set())

        c_nixl._results_queue.append(
            KVConnectorTransferResults(finished_recving={"req-fail"})
        )
        assert _poll(mc) == ({"req-fail"}, {"req-fail"})
        assert _poll(mc) == (set(), set())


class _StubFallbackNixl(_StubWorkerConnector):
    """NIXL stub that replaces failed Mooncake parts by whole-request pulls."""

    def __init__(self, can_fall_back: bool = True):
        super().__init__()
        self.can_fall_back = can_fall_back
        self.resolved: list[tuple[str, bool]] = []
        self.fallback_results: list[KVConnectorTransferResults] = []

    def resolve_direct_load(self, req_id: str, ok: bool) -> bool:
        self.resolved.append((req_id, ok))
        return not ok and self.can_fall_back

    def pop_direct_load_fallbacks(self) -> KVConnectorTransferResults:
        if self.fallback_results:
            return self.fallback_results.pop(0)
        return KVConnectorTransferResults()


def _fallback_multi_connector(
    can_fall_back: bool = True,
) -> tuple[MultiConnector, _StubFallbackNixl, _StubWorkerConnector]:
    mc, _, c_mooncake = _make_worker_multi_connector()
    c_nixl = _StubFallbackNixl(can_fall_back)
    mc._connectors = [c_nixl, c_mooncake]
    return mc, c_nixl, c_mooncake


def _armed_metadata() -> MultiKVConnectorMetadata:
    return _split_load_metadata(
        extra_async_loads={"req": 1}, direct_load_fallbacks={"req"}
    )


def _armed_multi_connector(can_fall_back: bool = True):
    mc, c_nixl, c_mooncake = _fallback_multi_connector(can_fall_back)
    mc.bind_connector_metadata(_armed_metadata())
    return mc, c_nixl, c_mooncake


class TestDirectLoadNixlFallback:
    def test_failed_mooncake_part_completes_through_nixl_pull(self):
        mc, c_nixl, c_mooncake = _armed_multi_connector()
        c_nixl._results_queue.append(
            KVConnectorTransferResults(finished_recving={"req"})
        )
        c_mooncake._results_queue.append(
            KVConnectorTransferResults(finished_recving={"req"}, failed_recving={"req"})
        )
        res = mc.get_transfer_results(set())
        assert res.finished_recving == set() and res.failed_recving == set()
        assert c_nixl.resolved == [("req", False)]

        c_nixl.fallback_results.append(
            KVConnectorTransferResults(finished_recving={"req"})
        )
        res = mc.get_transfer_results(set())
        assert res.finished_recving == {"req"}
        assert res.failed_recving == set()

    def test_failure_before_finish_is_held_for_the_fallback(self):
        mc, c_nixl, c_mooncake = _armed_multi_connector()
        c_mooncake._results_queue.append(
            KVConnectorTransferResults(failed_recving={"req"})
        )
        assert mc.get_transfer_results(set()).failed_recving == set()
        c_mooncake._results_queue.append(
            KVConnectorTransferResults(finished_recving={"req"})
        )
        mc.get_transfer_results(set())
        assert c_nixl.resolved == [("req", False)]

    def test_failed_fallback_fails_the_request(self):
        mc, c_nixl, c_mooncake = _armed_multi_connector()
        c_nixl._results_queue.append(
            KVConnectorTransferResults(finished_recving={"req"})
        )
        c_mooncake._results_queue.append(
            KVConnectorTransferResults(finished_recving={"req"}, failed_recving={"req"})
        )
        mc.get_transfer_results(set())
        c_nixl.fallback_results.append(
            KVConnectorTransferResults(finished_recving={"req"}, failed_recving={"req"})
        )
        res = mc.get_transfer_results(set())
        assert res.finished_recving == {"req"}
        assert res.failed_recving == {"req"}

    def test_failure_without_fallback_fails_the_request(self):
        mc, c_nixl, c_mooncake = _armed_multi_connector(can_fall_back=False)
        c_nixl._results_queue.append(
            KVConnectorTransferResults(finished_recving={"req"})
        )
        c_mooncake._results_queue.append(
            KVConnectorTransferResults(finished_recving={"req"}, failed_recving={"req"})
        )
        res = mc.get_transfer_results(set())
        assert res.finished_recving == {"req"}
        assert res.failed_recving == {"req"}

    def test_polls_release_successful_split_load_once(self):
        mc, c_nixl, c_mooncake = _armed_multi_connector()
        mc.clear_connector_metadata()
        c_mooncake._results_queue.append(
            KVConnectorTransferResults(finished_recving={"req"})
        )
        assert _poll(mc) == (set(), set())
        assert c_nixl.resolved == [("req", True)]
        assert _poll(mc) == (set(), set())
        c_nixl._results_queue.append(
            KVConnectorTransferResults(finished_recving={"req"})
        )
        assert _poll(mc) == ({"req"}, set())
        assert _poll(mc) == (set(), set())
        assert c_nixl.resolved == [("req", True)]

    def test_polls_complete_fallback_pull_once(self):
        mc, c_nixl, c_mooncake = _armed_multi_connector()
        mc.clear_connector_metadata()
        # The Mooncake part fails while the NIXL part is still in flight.
        c_mooncake._results_queue.append(
            KVConnectorTransferResults(finished_recving={"req"}, failed_recving={"req"})
        )
        assert _poll(mc) == (set(), set())
        assert c_nixl.resolved == [("req", False)]
        c_nixl._results_queue.append(
            KVConnectorTransferResults(finished_recving={"req"})
        )
        assert _poll(mc) == (set(), set())
        assert _poll(mc) == (set(), set())
        c_nixl.fallback_results.append(
            KVConnectorTransferResults(finished_recving={"req"})
        )
        assert _poll(mc) == ({"req"}, set())
        assert _poll(mc) == (set(), set())
        assert c_nixl.resolved == [("req", False)]

    def test_finished_request_drops_its_fallback(self):
        mc, c_nixl, c_mooncake = _armed_multi_connector()
        c_nixl._results_queue.append(
            KVConnectorTransferResults(finished_recving={"req"})
        )
        c_mooncake._results_queue.append(
            KVConnectorTransferResults(finished_recving={"req"}, failed_recving={"req"})
        )
        mc.get_transfer_results(set())
        c_nixl.fallback_results.append(
            KVConnectorTransferResults(finished_recving={"req"})
        )
        assert mc.get_transfer_results({"req"}).finished_recving == set()


def test_worker_polls_deliver_fallback_to_one_output(monkeypatch: pytest.MonkeyPatch):
    """The GPU worker polls the MultiConnector between steps and hands what it
    finds to the next output after its step's GPU work."""
    mc, c_nixl, c_mooncake = _fallback_multi_connector()
    monkeypatch.setattr(kv_connector_module, "get_kv_transfer_group", lambda: mc)
    monkeypatch.setattr(
        kv_connector_module, "is_forward_context_available", lambda: True
    )
    monkeypatch.setattr(kv_connector_module, "get_forward_context", object)
    worker_connector = ActiveKVConnector(
        SimpleNamespace(
            kv_transfer_config=KVTransferConfig(
                kv_connector="MultiConnector", kv_role="kv_consumer"
            ),
            parallel_config=SimpleNamespace(pipeline_parallel_size=1),
            model_config=SimpleNamespace(runner_type="generate"),
        ),
        {},
    )
    worker_connector.pre_forward(
        SimpleNamespace(
            kv_connector_metadata=_armed_metadata(),
            finished_req_ids=set(),
            has_sync_kv_loads=False,
            has_pending_kv_transfers=True,
        )
    )
    take = worker_connector.transfer_results_taker()
    assert take is not None
    step_output = worker_connector.post_forward(set())
    assert step_output is not None and not step_output.finished_recving

    c_nixl._results_queue.append(KVConnectorTransferResults(finished_recving={"req"}))
    worker_connector.poll()
    c_mooncake._results_queue.append(
        KVConnectorTransferResults(finished_recving={"req"}, failed_recving={"req"})
    )
    worker_connector.poll()
    c_nixl.fallback_results.append(KVConnectorTransferResults(finished_recving={"req"}))
    worker_connector.poll()
    worker_connector.poll()

    output = copy(EMPTY_MODEL_RUNNER_OUTPUT)
    output.kv_connector_output = step_output
    take(output)
    assert step_output.finished_recving == {"req"}
    assert not step_output.failed_recving

    take = worker_connector.transfer_results_taker()
    assert take is not None
    later = copy(EMPTY_MODEL_RUNNER_OUTPUT)
    later.kv_connector_output = KVConnectorOutput()
    take(later)
    assert later.kv_connector_output == KVConnectorOutput()


# ============================================================
# 2. Contiguous Physical KV Block Coalescing Tests
# ============================================================


class TestContiguousBlockCoalescing:
    def test_coalesce_buffer_segments_edges_and_caps(self):
        # Empty & single segment edge cases
        assert coalesce_buffer_segments([], [], 256 * 1024) == ([], [])
        assert coalesce_buffer_segments([0x1000], [4096], 256 * 1024) == (
            [0x1000],
            [4096],
        )

        # Adjacent segments merge up to max_coalesce_bytes, then split cleanly.
        unit = 64 * 1024
        addrs = [0x100000 + i * unit for i in range(6)]
        sizes = [unit] * 6
        m_addrs, m_sizes = coalesce_buffer_segments(
            addrs, sizes, max_coalesce_bytes=256 * 1024
        )
        assert m_addrs == [0x100000, 0x100000 + 4 * unit]
        assert m_sizes == [256 * 1024, 128 * 1024]

        # Non-adjacent segments stay separate.
        non_adj_addrs = [0x1000, 0x5000, 0x6000, 0x9000]
        non_adj_sizes = [0x1000, 0x1000, 0x1000, 0x1000]
        assert coalesce_buffer_segments(non_adj_addrs, non_adj_sizes, 64 * 1024) == (
            [0x1000, 0x5000, 0x9000],
            [0x1000, 0x2000, 0x1000],
        )

    def test_coalesce_block_spans_adjacent_non_adjacent_and_shuffled(self):
        assert coalesce_block_spans([], [], []) == []

        # Multi-layer (2 regions), 64 KiB per layer per block, max_coalesce=256 KiB
        # -> 4 adjacent blocks merge per span.
        stride = 64 * 1024
        base0, base1 = 0x1000_0000, 0x2000_0000
        # Shuffled blocks: contiguous run [10..14] (5 blocks -> 4 + 1) and
        # separate contiguous run [20, 21] (2 blocks).
        block_ids = [12, 21, 10, 14, 20, 11, 13]
        keys = [f"k-{b}" for b in block_ids]
        addrs = [[base0 + b * stride, base1 + b * stride] for b in block_ids]
        sizes = [[stride, stride] for _ in block_ids]

        spans = coalesce_block_spans(
            keys,
            addrs,
            sizes,
            block_ids=block_ids,
            max_coalesce_bytes=256 * 1024,
            sort_by_address=True,
        )
        assert len(spans) == 3
        assert spans[0].block_ids == [10, 11, 12, 13]
        assert spans[0].merged_addrs == [base0 + 10 * stride, base1 + 10 * stride]
        assert spans[0].merged_sizes == [256 * 1024, 256 * 1024]
        assert spans[1].block_ids == [14]
        assert spans[1].merged_sizes == [64 * 1024, 64 * 1024]
        assert spans[2].block_ids == [20, 21]
        assert spans[2].merged_sizes == [128 * 1024, 128 * 1024]

        # Single block edge case
        single = coalesce_block_spans(["k-0"], [[base0]], [[stride]], block_ids=[0])
        assert len(single) == 1
        assert single[0].keys == ["k-0"]
        assert single[0].merged_sizes == [stride]

    def test_store_service_coalescing_preserves_order_and_group_ids(self):
        unit = 64 * 1024
        base = 0x4000_0000
        # Each key has 2 adjacent intra-entry segments (32 KiB + 32 KiB -> 64 KiB)
        # across shuffled physical blocks [3, 1, 2, 0].
        block_ids = [3, 1, 2, 0]
        keys = [f"k-{b}" for b in block_ids]
        addrs = [[base + b * unit, base + b * unit + unit // 2] for b in block_ids]
        sizes = [[unit // 2, unit // 2] for _ in block_ids]

        recorded_puts: list[
            tuple[list[str], list[list[int]], list[list[int]], list[str]]
        ] = []

        class FakeStore:
            def batch_put_from_multi_buffers(self, ks, ads, szs, cfg):
                recorded_puts.append(
                    (list(ks), list(ads), list(szs), list(cfg.group_ids))
                )
                return [int(k.split("-")[1]) + 10 for k in ks]

            def batch_get_into_multi_buffers(self, ks, ads, szs):
                return [sum(s) for s in szs]

        cfg = CoalesceConfig(
            enabled=True,
            min_coalesce_bytes=64 * 1024,
            max_coalesce_bytes=128 * 1024,
            max_batch_bytes=128 * 1024,
        )
        service = MooncakeStoreService(FakeStore(), coalesce_config=cfg)
        rep_cfg = SimpleNamespace(group_ids=[f"g-{b}" for b in block_ids])

        put_res = service.put(keys, addrs, sizes, rep_cfg)
        # Results mapped back to original input order [3, 1, 2, 0].
        assert put_res == [13, 11, 12, 10]
        assert rep_cfg.group_ids == [f"g-{b}" for b in block_ids]
        # 4 blocks x 64 KiB packed into 2 batches of 128 KiB, with intra-entry
        # segments coalesced to 1 buffer per key ([64 KiB]).
        assert len(recorded_puts) == 2
        assert recorded_puts[0][0] == ["k-0", "k-1"]
        assert recorded_puts[0][2] == [[unit], [unit]]
        assert recorded_puts[0][3] == ["g-0", "g-1"]
        assert recorded_puts[1][0] == ["k-2", "k-3"]
        assert recorded_puts[1][3] == ["g-2", "g-3"]

        get_res = service.get(keys, addrs, sizes)
        assert get_res == [unit, unit, unit, unit]

    def test_coalesce_config_validation_and_batch_packing(self):
        cfg = CoalesceConfig.from_extra_config(
            {
                "enable_block_coalescing": True,
                "coalesce_min_bytes": 256 * 1024,
                "coalesce_max_bytes": 2 * 1024 * 1024,
                "coalesce_max_batch_bytes": 4 * 1024 * 1024,
            }
        )
        assert cfg.enabled is True
        assert cfg.min_coalesce_bytes == 256 * 1024
        assert cfg.max_coalesce_bytes == 2 * 1024 * 1024
        assert cfg.max_batch_bytes == 4 * 1024 * 1024

        with pytest.raises(ValueError, match="max_coalesce_bytes"):
            CoalesceConfig(min_coalesce_bytes=512 * 1024, max_coalesce_bytes=256 * 1024)
        with pytest.raises(ValueError, match="positive integer"):
            CoalesceConfig.from_extra_config({"coalesce_min_bytes": True})

        assert pack_coalesced_batches([]) == []

    def test_recving_thread_respects_group_ids_and_span_rotation(self):
        """RecvingThread filters to `load_spec.group_ids=(0,)` on direct decode
        and rotates intact contiguous spans across TP ranks."""
        block_size = 16
        cfg = _make_hybrid_kv_cache_config(block_size=block_size)
        coord = MooncakeStoreCoordinator(
            list(cfg.prefix_cacheable_groups), block_size, block_size
        )
        unit = 64 * 1024
        dbs = []
        for gid in range(2):
            meta = KeyMetadata(
                "m", tp_rank=0, pcp_rank=0, dcp_rank=0, layer_range=(0, 1), group_id=gid
            )
            layout = RankLocalStoreLayout(meta, block_size, block_size)
            layout.set_kv_caches_base_addr([0x5000_0000 + gid * 0x1000_0000])
            layout.set_block_len([unit])
            dbs.append(ChunkedTokenDatabase(meta, block_size, store_layout=layout))

        seen_gets: list[tuple[list[str], list[list[int]], list[list[int]]]] = []

        class FakeStore:
            def batch_get_into_multi_buffers(self, ks, ads, szs):
                seen_gets.append((list(ks), list(ads), list(szs)))
                return [sum(s) for s in szs]

        service = MooncakeStoreService(
            FakeStore(),
            coalesce_config=CoalesceConfig(
                enabled=True,
                min_coalesce_bytes=64 * 1024,
                max_coalesce_bytes=128 * 1024,
            ),
        )
        ready = threading.Event()
        recv_thread = KVCacheStoreRecvingThread(
            store_service=service,
            coord=coord,
            token_databases=dbs,
            block_size=block_size,
            tp_rank=1,
            ready_event=ready,
            is_hma_required=True,
        )

        # 4 FA blocks (physical runs [0, 1] and [10, 11]), 1 Mamba block [20].
        # With tp_rank=1, span rotation puts span [10, 11] before span [0, 1]
        # while keeping both runs intact, and skips Mamba group 1 completely.
        req_meta = ReqMeta(
            req_id="req-direct",
            token_len_chunk=0,
            block_ids=([0, 1, 10, 11], [20]),
            block_hashes=[BlockHash(f"bh-{i}".encode()) for i in range(4)],
            load_spec=LoadSpec(
                vllm_cached_tokens=0,
                kvpool_cached_tokens=64,
                can_load=True,
                token_len=64,
                group_ids=(0,),
            ),
        )
        recv_thread._load_request(req_meta)

        assert len(seen_gets) == 1
        got_keys, got_addrs, got_sizes = seen_gets[0]
        assert all("@group:0@" in k for k in got_keys)
        assert not any("@group:1@" in k for k in got_keys)
        # Span 1 ([10, 11]) rotated ahead of Span 0 ([0, 1]), intact!
        base0 = 0x5000_0000
        assert got_addrs == [
            [base0 + 10 * unit],
            [base0 + 11 * unit],
            [base0 + 0 * unit],
            [base0 + 1 * unit],
        ]
        assert got_sizes == [[unit]] * 4


# ============================================================
# 3. Async Non-Blocking Writeback Queue & Block-Pinning Safety
# ============================================================


class TestAsyncWritebackQueueAndPinning:
    def _make_sending_setup(
        self,
        *,
        save_queue_maxsize: int,
        block_put_event: threading.Event | None = None,
        put_started_event: threading.Event | None = None,
    ):
        block_size = 16
        fa_group = make_kv_cache_group(
            ["layers.0.attn"],
            AttentionSpec(
                block_size=block_size,
                num_kv_heads=1,
                head_size=64,
                dtype=torch.float32,
            ),
        )
        coord = MooncakeStoreCoordinator([fa_group], block_size, block_size)
        meta = KeyMetadata(
            "m", tp_rank=0, pcp_rank=0, dcp_rank=0, layer_range=(0, 1), group_id=0
        )
        layout = RankLocalStoreLayout(meta, block_size, block_size)
        layout.set_kv_caches_base_addr([0x6000_0000])
        layout.set_block_len([64 * 1024])
        db = ChunkedTokenDatabase(meta, block_size, store_layout=layout)

        put_calls: list[list[str]] = []

        class SlowStore:
            def batch_is_exist(self, keys):
                return [0] * len(keys)

            def batch_put_from_multi_buffers(self, keys, addrs, sizes, cfg):
                put_calls.append(list(keys))
                if put_started_event is not None:
                    put_started_event.set()
                if block_put_event is not None:
                    block_put_event.wait(timeout=5.0)
                return [0] * len(keys)

        ops: list[tuple[str, str]] = []
        service = MooncakeStoreService(
            SlowStore(),
            save_queue_maxsize=save_queue_maxsize,
        )
        ready = threading.Event()
        thread = KVCacheStoreSendingThread(
            store_service=service,
            coord=coord,
            token_databases=[db],
            block_size=block_size,
            tp_rank=0,
            group_put_steps=[1],
            kv_role="kv_producer",
            ready_event=ready,
            replicate_config=SimpleNamespace(),
            record_operation=lambda operation, **kw: ops.append(
                (operation, kw.get("status", "ok"))
            ),
        )
        return thread, service, coord, put_calls, ops, ready

    def _make_bare_store_scheduler(self, coord: MooncakeStoreCoordinator):
        sched = object.__new__(MooncakeStoreScheduler)
        sched.kv_role = "kv_producer"
        sched.save_decode_cache = False
        sched.enable_kv_events = False
        sched.lookup_async = False
        sched.enable_lookup = False
        sched._capacity_only = False
        sched._block_size = 16
        sched._hash_block_size = 16
        sched.enable_partial_hash_hits = False
        sched._store_group_ids = (0,)
        sched._store_group_id_by_kv_cache_group_id = {0: 0}
        sched._store_group_pool_ids = (0,)
        sched._boundary_state_group_ids = frozenset()
        sched._store_coord = coord
        sched._gpu_block_pools = {
            0: BlockPool(num_gpu_blocks=32, enable_caching=True, hash_block_size=16)
        }
        sched._num_workers = 1
        sched._next_store_job_id = 0
        sched._pinned_saves = {}
        sched.load_specs = {}
        sched._request_trackers = {}
        sched._unfinished_requests = {}
        sched._unfinished_request_ids = set()
        sched._load_failed_req_ids = set()
        sched._finished_partial_tail_metas = {}
        sched._finished_lookahead_metas = {}
        return sched

    def test_bounded_queue_backpressure_never_blocks_and_unpins_blocks(self):
        """When bounded save_queue is full, Prefill add_request returns
        immediately without blocking and releases the dropped job's pinned
        blocks on the very next scheduler update."""
        put_started = threading.Event()
        release_put = threading.Event()
        thread, _, coord, put_calls, ops, ready = self._make_sending_setup(
            save_queue_maxsize=1,
            block_put_event=release_put,
            put_started_event=put_started,
        )
        sched = self._make_bare_store_scheduler(coord)
        pool = sched._gpu_block_pools[0]

        thread.start()
        assert ready.wait(timeout=5.0)
        try:

            def _make_pinned_job(req_id: str, block_id: int) -> ReqMeta:
                req_meta = ReqMeta(
                    req_id=req_id,
                    token_len_chunk=16,
                    block_ids=([block_id],),
                    block_hashes=[BlockHash(f"h-{req_id}".encode())],
                    can_save=True,
                )
                sched._reference_save_blocks([req_meta])
                return req_meta

            # Job 0: picked up by background thread and stalls in slow PUT.
            job0 = _make_pinned_job("req-0", 1)
            assert pool.blocks[1].ref_cnt == 1
            assert thread.add_request(job0) is True
            assert put_started.wait(timeout=5.0)

            # Job 1: fills the bounded queue (maxsize=1).
            job1 = _make_pinned_job("req-1", 2)
            assert pool.blocks[2].ref_cnt == 1
            assert thread.add_request(job1) is True

            # Job 2: queue is full -> non-blocking drop + immediate completion report!
            job2 = _make_pinned_job("req-2", 3)
            assert pool.blocks[3].ref_cnt == 1
            t0 = time.perf_counter()
            accepted = thread.add_request(job2)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            assert accepted is False
            assert elapsed_ms < 50.0  # Off Prefill critical path!
            assert thread.dropped_backpressure_count == 1
            assert ("save_put", "dropped_backpressure") in ops

            # Scheduler immediately unpins job2's block while job0 & job1 stay pinned!
            completed_1 = thread.take_completed_saves()
            assert completed_1 == {job2.store_job_id: 1}
            sched.update_connector_output(
                KVConnectorOutput(
                    kv_connector_worker_meta=MooncakeStoreWorkerMetadata(
                        completed_saves=completed_1
                    )
                )
            )
            assert pool.blocks[3].ref_cnt == 0  # Dropped job unpinned immediately!
            assert pool.blocks[1].ref_cnt == 1  # In-flight PUT still pinned!
            assert pool.blocks[2].ref_cnt == 1  # Queued PUT still pinned!
            assert sched.has_pending_push_work() is True

            # Unblock background PUTs and drain cleanly.
            release_put.set()
            thread.request_queue.join()
            completed_2 = thread.take_completed_saves()
            assert completed_2 == {job0.store_job_id: 1, job1.store_job_id: 1}
            sched.update_connector_output(
                KVConnectorOutput(
                    kv_connector_worker_meta=MooncakeStoreWorkerMetadata(
                        completed_saves=completed_2
                    )
                )
            )
            assert pool.blocks[1].ref_cnt == 0
            assert pool.blocks[2].ref_cnt == 0
            assert sched.has_pending_push_work() is False
            assert len(put_calls) == 2
        finally:
            release_put.set()
            thread.stop(timeout=5.0)
            assert not thread.is_alive()

    def test_block_remains_pinned_across_request_finish_until_async_put_done(self):
        """Even after Prefill finishes and frees its request references,
        blocks stay pinned in BlockPool until async Mooncake PUT completes."""
        put_started = threading.Event()
        release_put = threading.Event()
        thread, _, coord, _, _, ready = self._make_sending_setup(
            save_queue_maxsize=4,
            block_put_event=release_put,
            put_started_event=put_started,
        )
        sched = self._make_bare_store_scheduler(coord)
        pool = sched._gpu_block_pools[0]

        # Allocate block 5 to request (ref_cnt=1), then pin for async store (ref_cnt=2).
        blk = pool.blocks[5]
        pool.touch([blk])
        assert blk.ref_cnt == 1
        req_meta = ReqMeta(
            req_id="req-evict-safe",
            token_len_chunk=16,
            block_ids=([5],),
            block_hashes=[BlockHash(b"h-safe")],
            can_save=True,
        )
        sched._reference_save_blocks([req_meta])
        assert blk.ref_cnt == 2

        thread.start()
        assert ready.wait(timeout=5.0)
        try:
            assert thread.add_request(req_meta) is True
            assert put_started.wait(timeout=5.0)

            # Request finishes and frees its ref while DMA PUT is still in flight.
            pool.free_blocks([blk])
            assert blk.ref_cnt == 1  # Still pinned by Mooncake store job!

            # Complete background PUT and apply worker metadata to scheduler.
            release_put.set()
            thread.request_queue.join()
            completed = thread.take_completed_saves()
            assert completed == {req_meta.store_job_id: 1}
            sched.update_connector_output(
                KVConnectorOutput(
                    kv_connector_worker_meta=MooncakeStoreWorkerMetadata(
                        completed_saves=completed
                    )
                )
            )
            assert blk.ref_cnt == 0  # Safely returned to free queue after DMA!
        finally:
            release_put.set()
            thread.stop(timeout=5.0)
            assert not thread.is_alive()


# ============================================================
# 4. Cross-Topology Direct Read, Probe, and Fallback Tests
# ============================================================


class _InMemoryMooncakeStore:
    """Byte-exact in-memory MooncakeDistributedStore double using ctypes."""

    def __init__(self) -> None:
        self.data: dict[str, bytes] = {}
        self.probe_calls: list[list[str]] = []
        self.exist_calls: list[list[str]] = []
        # Keys whose only replica is on the disk tier.
        self.disk_only: set[str] = set()

    def register_buffer(self, addr: int, length: int) -> int:
        return 0

    def unregister_buffer(self, addr: int) -> int:
        return 0

    def batch_is_exist(self, keys: list[str]) -> list[int]:
        self.exist_calls.append(list(keys))
        return [1 if k in self.data else 0 for k in keys]

    def batch_probe_key(self, keys: list[str]) -> list[int]:
        self.probe_calls.append(list(keys))
        return [1 if k in self.data else 0 for k in keys]

    def batch_get_replica_desc(self, keys: list[str]) -> dict[str, list]:
        return {
            k: [SimpleNamespace(is_memory_replica=lambda k=k: k not in self.disk_only)]
            for k in keys
            if k in self.data
        }

    def batch_put_from_multi_buffers(
        self,
        keys: list[str],
        addrs: list[list[int]],
        sizes: list[list[int]],
        cfg,
    ) -> list[int]:
        import ctypes

        out: list[int] = []
        for k, k_addrs, k_sizes in zip(keys, addrs, sizes, strict=True):
            buf = bytearray()
            for a, s in zip(k_addrs, k_sizes, strict=True):
                buf.extend(ctypes.string_at(a, s))
            self.data[k] = bytes(buf)
            out.append(0)
        return out

    def batch_get_into_multi_buffers(
        self,
        keys: list[str],
        addrs: list[list[int]],
        sizes: list[list[int]],
    ) -> list[int]:
        import ctypes

        out: list[int] = []
        for k, k_addrs, k_sizes in zip(keys, addrs, sizes, strict=True):
            payload = self.data.get(k)
            expected = sum(k_sizes)
            if payload is None or len(payload) != expected:
                out.append(-704)
                continue
            off = 0
            for a, s in zip(k_addrs, k_sizes, strict=True):
                chunk = payload[off : off + s]
                ctypes.memmove(a, chunk, s)
                off += s
            out.append(expected)
        return out


def _make_direct_read_worker_harness(
    *,
    store: _InMemoryMooncakeStore,
    kv_cache_config: KVCacheConfig,
    kv_caches: dict[str, torch.Tensor],
    tp_rank: int,
    tp_size: int,
    pp_rank: int,
    pp_size: int,
    hash_block_size: int,
    layout_name: str = "LBHNC",
    store_tp_size: int | None = None,
    store_chunk_size: int | None = None,
    num_kv_heads: int = 1,
):
    from vllm.v1.kv_cache_layout import KVCacheLayout

    w = object.__new__(MooncakeStoreWorker)
    w.tp_rank = tp_rank
    w.tp_size = tp_size
    w.pp_rank = pp_rank
    w.pp_size = pp_size
    w.pcp_rank = 0
    w.pcp_size = 1
    w.dcp_rank = 0
    w.dcp_size = 1
    w._dcp_block_owned = False
    w.kv_role = "kv_both"
    w.save_decode_cache = False
    w.can_put = True
    w.load_async = True
    w._capacity_only = False
    w.enable_kv_events = False
    w.enable_group_semantics = False
    w._supports_group_ids = False
    w._selective_lease = None
    w.num_kv_head = num_kv_heads
    w.store = store
    w.store_service = MooncakeStoreService(store)
    w.disk_offload_buffer_budget_bytes = None
    w.store_replicate_config = SimpleNamespace()
    w._kv_cache_config = kv_cache_config
    w.num_blocks = kv_cache_config.num_blocks
    w._is_hma_required = len(kv_cache_config.kv_cache_groups) > 1
    w.block_size = max(g.block_size for g in kv_cache_config.prefix_cacheable_groups)
    w.hash_block_size = hash_block_size
    w.cache_config = SimpleNamespace(
        prefix_match_unit=hash_block_size,
        get_resolved_kv_cache_layout=lambda: KVCacheLayout[layout_name],
    )
    w.coord = MooncakeStoreCoordinator(
        list(kv_cache_config.prefix_cacheable_groups),
        w.block_size,
        hash_block_size,
    )
    w._kv_cache_groups = w.coord.kv_cache_groups
    w._group_tp_replication_factors = w._compute_group_tp_replication_factors()

    extra: dict = {}
    if store_tp_size is not None:
        extra["store_tp_size"] = store_tp_size
    if store_chunk_size is not None:
        extra["store_chunk_size"] = store_chunk_size
    w.store_tp_size, store_namespace, store_group_plans = w._select_store_layout(extra)
    metadata = KeyMetadata(
        model_name="glm53-test",
        tp_rank=tp_rank,
        pcp_rank=0,
        dcp_rank=0,
        # A stand-in for the stage's layer range, unique per stage.
        layer_range=(pp_rank, pp_rank + 1),
        cache_prefix="test-prefix",
        store_namespace=store_namespace,
    )
    w.token_dbs = w._build_token_databases(metadata, store_group_plans)
    cache_by_layer = {name: [tensor] for name, tensor in kv_caches.items()}
    from vllm.v1.kv_cache_interface import group_kernel_blocks

    for group, db in zip(w._kv_cache_groups, w.token_dbs, strict=True):
        group_tensors = [kv_caches[name] for name in group.layer_names]
        if not isinstance(db.store_layout, RankLocalStoreLayout):
            group_tensors = [
                group_kernel_blocks(t, w.num_blocks) for t in group_tensors
            ]
        db.store_layout.register_kv_caches(group_tensors, w.num_blocks)

    (
        w._handshake_metadata,
        w._local_layer_regions,
        w._local_attention_tensors,
        w._local_attention_specs,
    ) = build_worker_direct_read_state(
        kv_cache_config=kv_cache_config,
        kv_cache_groups=w._kv_cache_groups,
        token_dbs=w.token_dbs,
        group_tp_replication_factors=w._group_tp_replication_factors,
        cache_by_layer=cache_by_layer,
        num_blocks=w.num_blocks,
        tp_rank=tp_rank,
        tp_size=tp_size,
        pp_rank=pp_rank,
        pp_size=pp_size,
        pcp_size=1,
        dcp_size=1,
        hash_block_size=hash_block_size,
        kv_cache_layout_name=layout_name,
    )
    w._kv_connector_stats_lock = threading.Lock()
    w.kv_connector_stats = MooncakeStoreConnectorStats()
    return w


class TestCrossTopologyDirectReadByteExact:
    @pytest.mark.parametrize("prefill_bs,decode_bs", [(128, 64), (64, 128)])
    @pytest.mark.parametrize("layout_mode", ["separate", "BLHNC"])
    def test_pp2_tp2_to_pp1_tp4_hybrid_mla_indexer_byte_exact(
        self, prefill_bs: int, decode_bs: int, layout_mode: str
    ):
        """6000D topology regression: Prefill PP2xTP2 (MLA + Indexer + KDA)
        writes Mooncake rank-local keys; Decode PP1xTP4 reads both PP stages
        directly via scatter-gather across differing block sizes byte-for-byte."""
        from vllm.v1.kv_cache_interface import MLAAttentionSpec

        hash_bs = 16
        num_blocks = 16
        head_dim = 32
        idx_dim = 16
        kpool = 4
        prefix_tokens = 256
        total_tokens = 320

        def _make_stage_cfg(
            mla_names: list[str], idx_names: list[str], kda_names: list[str], bs: int
        ) -> tuple[KVCacheConfig, dict[str, torch.Tensor]]:
            mla_spec = MLAAttentionSpec(
                block_size=bs, num_kv_heads=1, head_size=head_dim, dtype=torch.bfloat16
            )
            idx_spec = MLAAttentionSpec(
                block_size=bs,
                num_kv_heads=1,
                head_size=idx_dim,
                dtype=torch.uint8,
                tokens_per_state=kpool,
            )
            kda_spec = mamba_layer(
                block_size=bs,
                shapes=((4, 16), (2, 16, 16)),
                dtypes=(torch.bfloat16, torch.float32),
                enable_prefix_caching=True,
            )
            groups = [
                make_kv_cache_group(mla_names, mla_spec),
                make_kv_cache_group(idx_names, idx_spec),
                make_kv_cache_group(kda_names, kda_spec),
            ]
            cfg = KVCacheConfig(
                num_blocks=num_blocks,
                kv_cache_tensors=[],
                kv_cache_groups=groups,
                hash_block_size=hash_bs,
            )
            caches: dict[str, torch.Tensor] = {}
            if layout_mode == "BLHNC":
                mla_buf = torch.zeros(
                    (num_blocks, len(mla_names), 1, bs, head_dim), dtype=torch.bfloat16
                )
                for i, name in enumerate(mla_names):
                    caches[name] = mla_buf[:, i]
                idx_buf = torch.zeros(
                    (num_blocks, len(idx_names), 1, bs // kpool, idx_dim),
                    dtype=torch.uint8,
                )
                for i, name in enumerate(idx_names):
                    caches[name] = idx_buf[:, i]
            else:
                for name in mla_names:
                    caches[name] = torch.zeros(
                        (num_blocks, 1, bs, head_dim), dtype=torch.bfloat16
                    )
                for name in idx_names:
                    caches[name] = torch.zeros(
                        (num_blocks, 1, bs // kpool, idx_dim), dtype=torch.uint8
                    )
            for name in kda_names:
                caches[name] = torch.zeros((num_blocks, 1, 1, 256), dtype=torch.uint8)
            return cfg, caches

        store = _InMemoryMooncakeStore()

        # Prefill PP=2, TP=2: stage 0 has layers 0-1, stage 1 has layers 2-3.
        p_cfg0, p_caches0 = _make_stage_cfg(
            ["l0.mla", "l1.mla"], ["l0.idx", "l1.idx"], ["l0.kda"], prefill_bs
        )
        p_cfg1, p_caches1 = _make_stage_cfg(
            ["l2.mla", "l3.mla"], ["l2.idx", "l3.idx"], ["l2.kda"], prefill_bs
        )
        # Seed deterministic ground-truth patterns on Prefill blocks.
        gen = torch.Generator().manual_seed(2026)
        p_fa_blocks = [3, 1, 5, 2, 7][: (total_tokens + prefill_bs - 1) // prefill_bs]
        for caches in (p_caches0, p_caches1):
            for name, tensor in caches.items():
                if name.endswith(".mla"):
                    tensor.copy_(
                        torch.randint(
                            -100, 100, tensor.shape, generator=gen, dtype=torch.int16
                        ).to(torch.bfloat16)
                    )
                elif name.endswith(".idx"):
                    tensor.copy_(
                        torch.randint(
                            0, 255, tensor.shape, generator=gen, dtype=torch.uint8
                        )
                    )

        layout_name = "BLHNC" if layout_mode == "BLHNC" else "LBHNC"
        p_worker0 = _make_direct_read_worker_harness(
            store=store,
            kv_cache_config=p_cfg0,
            kv_caches=p_caches0,
            tp_rank=0,
            tp_size=2,
            pp_rank=0,
            pp_size=2,
            hash_block_size=hash_bs,
            layout_name=layout_name,
        )
        p_worker1 = _make_direct_read_worker_harness(
            store=store,
            kv_cache_config=p_cfg1,
            kv_caches=p_caches1,
            tp_rank=0,
            tp_size=2,
            pp_rank=1,
            pp_size=2,
            hash_block_size=hash_bs,
            layout_name=layout_name,
        )

        block_hashes = [
            BlockHash(f"hash-{i:04d}".encode()) for i in range(total_tokens // hash_bs)
        ]
        # Both Prefill PP stages write prefix_tokens into Mooncake Store.
        for pw in (p_worker0, p_worker1):
            ready = threading.Event()
            sender = KVCacheStoreSendingThread(
                store_service=pw.store_service,
                coord=pw.coord,
                token_databases=pw.token_dbs,
                block_size=pw.block_size,
                tp_rank=0,
                group_put_steps=[1] * len(pw.token_dbs),
                kv_role="kv_both",
                ready_event=ready,
                replicate_config=SimpleNamespace(),
            )
            req_meta = ReqMeta(
                req_id="p-req",
                token_len_chunk=prefix_tokens,
                block_ids=(list(p_fa_blocks), list(p_fa_blocks), [0]),
                block_hashes=block_hashes,
                can_save=True,
                store_job_id=0,
            )
            sender.stored_requests["p-req"] = {0}
            sender.request_queue.put(req_meta)
            sender._handle_request(sender.request_queue.get())

        assert len(store.data) > 0

        # Prefill scheduler compiles descriptor from PP=2 worker handshakes.
        p_sched_mc, p_lookup = _make_multi_connector_scheduler(
            nixl_role="kv_producer",
            mooncake_role="kv_both",
            direct_decode=True,
            block_size=prefill_bs,
            kv_cache_config=p_cfg0,
        )
        mc_p = _mooncake_connector(p_sched_mc)
        mc_p_sched = _mooncake_scheduler(p_sched_mc)
        mc_p_sched._pp_size = 2
        mc_p_sched._tp_size = 2
        mc_p.set_xfer_handshake_metadata_pp_aware(
            {
                (0, 0): p_worker0.get_handshake_metadata(),
                (1, 0): p_worker1.get_handshake_metadata(),
            }
        )
        descriptor = mc_p.get_direct_read_descriptor()
        assert descriptor is not None
        assert descriptor["pp_size"] == 2
        assert descriptor["tp_size"] == 2
        assert len(descriptor["stages"]) == 4  # 2 PP stages x 2 FA groups

        p_req = _make_request(
            "req-6000d",
            num_tokens=total_tokens,
            block_size=hash_bs,
            kv_transfer_params={"do_remote_decode": True},
        )
        p_req.block_hashes = block_hashes
        p_sched_mc.on_new_request(p_req)
        p_lookup.lookup.return_value = MooncakeLookupResult(hit_length=prefix_tokens)
        assert p_sched_mc.get_num_new_matched_tokens(p_req, 0) == (prefix_tokens, True)
        p_req.num_computed_tokens = total_tokens - 1
        _, xfer_params = p_sched_mc.request_finished_all_groups(
            p_req, (list(p_fa_blocks), list(p_fa_blocks), [0])
        )
        assert xfer_params is not None
        assert xfer_params[MOONCAKE_DIRECT_DECODE_TOKENS_KEY] == prefix_tokens
        assert xfer_params[MOONCAKE_DIRECT_DECODE_REMOTE_COMPLETE_KEY] is True
        assert xfer_params[MOONCAKE_DIRECT_DECODE_DESCRIPTOR_KEY] == descriptor

        # Decode PP=1, TP=4 has ALL 4 MLA + 4 Indexer layers with decode_bs!
        d_cfg, d_caches = _make_stage_cfg(
            ["l0.mla", "l1.mla", "l2.mla", "l3.mla"],
            ["l0.idx", "l1.idx", "l2.idx", "l3.idx"],
            ["l0.kda", "l2.kda"],
            decode_bs,
        )
        d_worker = _make_direct_read_worker_harness(
            store=store,
            kv_cache_config=d_cfg,
            kv_caches=d_caches,
            tp_rank=3,  # non-zero Decode TP rank!
            tp_size=4,
            pp_rank=0,
            pp_size=1,
            hash_block_size=hash_bs,
            layout_name=layout_name,
        )

        d_sched_mc, d_lookup = _make_multi_connector_scheduler(
            nixl_role="kv_consumer",
            mooncake_role="kv_consumer",
            direct_decode=True,
            block_size=decode_bs,
            kv_cache_config=d_cfg,
        )
        # Wire probe_direct_prefix to real d_worker.probe_direct_prefix.
        d_lookup.probe_direct_prefix.side_effect = (
            lambda req_id, start, target, hbs, align, groups, hashes, **kw: (
                d_worker.probe_direct_prefix(
                    start, target, hbs, align, groups, hashes, **kw
                )
            )
        )
        mc_d = _mooncake_connector(d_sched_mc)
        mc_sched = _mooncake_scheduler(d_sched_mc)
        mc_sched._pp_size = 1
        mc_sched._tp_size = 4
        mc_d.set_xfer_handshake_metadata_pp_aware(
            {(0, 0): d_worker.get_handshake_metadata()}
        )

        d_req = _make_request(
            "req-6000d-d",
            num_tokens=total_tokens,
            block_size=hash_bs,
            kv_transfer_params=dict(xfer_params),
            status=RequestStatus.WAITING,
            num_computed_tokens=0,
        )
        d_req.block_hashes = block_hashes
        matched, is_async = d_sched_mc.get_num_new_matched_tokens(d_req, 0)
        assert (matched, is_async) == (total_tokens - 1, True)

        # Allocate non-contiguous shuffled physical blocks on Decode!
        num_d_fa_blocks = (total_tokens + decode_bs - 1) // decode_bs
        d_fa_blocks = [9, 2, 11, 4, 13, 6][:num_d_fa_blocks]
        d_blocks = KVCacheBlocks(
            (
                [KVCacheBlock(block_id=b) for b in d_fa_blocks],
                [KVCacheBlock(block_id=b) for b in d_fa_blocks],
                [KVCacheBlock(block_id=0)],
            )
        )
        d_sched_mc.update_state_after_alloc(d_req, d_blocks, total_tokens - 1)

        # Verify NIXL only receives suffix FA blocks + KDA!
        skip_d = prefix_tokens // decode_bs
        assert _nixl_scheduler(d_sched_mc)._reqs_need_recv["req-6000d-d"][1] == (
            d_fa_blocks[skip_d:],
            d_fa_blocks[skip_d:],
            [0],
        )

        # Execute real KVCacheStoreRecvingThread._load_request into Decode tensors!
        load_spec = mc_sched.load_specs["req-6000d-d"]
        assert load_spec.remote_direct_read is not None
        load_spec.token_len = load_spec.kvpool_cached_tokens
        recv_thread = KVCacheStoreRecvingThread(
            store_service=d_worker.store_service,
            coord=d_worker.coord,
            token_databases=d_worker.token_dbs,
            block_size=d_worker.block_size,
            tp_rank=3,
            ready_event=threading.Event(),
            is_hma_required=True,
            pp_rank=0,
            tp_size=4,
            num_blocks=num_blocks,
            group_tp_replication_factors=d_worker._group_tp_replication_factors,
            local_layer_regions=d_worker._local_layer_regions,
            local_attention_tensors=d_worker._local_attention_tensors,
            local_attention_specs=d_worker._local_attention_specs,
        )
        recv_meta = ReqMeta(
            req_id="req-6000d-d",
            token_len_chunk=0,
            block_ids=(list(d_fa_blocks), list(d_fa_blocks), [0]),
            block_hashes=block_hashes,
            load_spec=load_spec,
        )
        recv_thread._load_request(recv_meta)
        assert recv_thread.get_and_clear_failed_requests() == set()

        # Verify 100% byte-for-byte equality across ALL 4 MLA + 4 Indexer layers!
        all_prefill_caches = {**p_caches0, **p_caches1}
        p_prefix_blks = p_fa_blocks[: prefix_tokens // prefill_bs]
        d_prefix_blks = d_fa_blocks[: prefix_tokens // decode_bs]
        for layer_name in (
            "l0.mla",
            "l1.mla",
            "l2.mla",
            "l3.mla",
            "l0.idx",
            "l1.idx",
            "l2.idx",
            "l3.idx",
        ):
            expected = all_prefill_caches[layer_name][p_prefix_blks].reshape(
                -1, all_prefill_caches[layer_name].shape[-1]
            )
            actual = d_caches[layer_name][d_prefix_blks].reshape(
                -1, d_caches[layer_name].shape[-1]
            )
            assert torch.equal(actual, expected), f"Mismatch in {layer_name}"
            # Suffix block was untouched (still zero).
            assert torch.all(d_caches[layer_name][d_fa_blocks[skip_d]] == 0)

    def test_cross_pp_cross_tp_attention_store_layout_gqa_byte_exact(self):
        """Prefill PP2xTP2 -> Decode PP1xTP4 with AttentionStoreLayout (GQA,
        store_tp_size=4, store_chunk_size=16) transfers exact KV head shards."""
        hash_bs = 16
        num_blocks = 8
        p_bs = 32
        d_bs = 64
        prefix_tokens = 64
        head_size = 8

        # Global 4 KV heads: Prefill TP=2 has 2 KV heads/rank; Decode TP=4 has 1.
        def _make_gqa_cfg(layer_names: list[str], num_kv_heads: int, bs: int):
            spec = AttentionSpec(
                block_size=bs,
                num_kv_heads=num_kv_heads,
                head_size=head_size,
                dtype=torch.bfloat16,
            )
            return KVCacheConfig(
                num_blocks=num_blocks,
                kv_cache_tensors=[],
                kv_cache_groups=[make_kv_cache_group(layer_names, spec)],
                hash_block_size=hash_bs,
            )

        store = _InMemoryMooncakeStore()
        block_hashes = [BlockHash(f"gqa-{i}".encode()) for i in range(4)]

        # Create global ground-truth tensor: (num_blocks_p, 4_heads, p_bs, 2*head_size)
        gen = torch.Generator().manual_seed(99)
        gt_layers: dict[str, torch.Tensor] = {
            name: torch.randint(
                -50, 50, (num_blocks, 4, p_bs, 2 * head_size), generator=gen
            ).to(torch.bfloat16)
            for name in ("l0", "l1", "l2", "l3")
        }

        p_blocks = [2, 5]
        p_handshakes = {}
        for pp_rank, stage_layers in ((0, ["l0", "l1"]), (1, ["l2", "l3"])):
            p_cfg = _make_gqa_cfg(stage_layers, num_kv_heads=2, bs=p_bs)
            for tp_rank in range(2):
                p_caches = {
                    name: gt_layers[name][
                        :, tp_rank * 2 : (tp_rank + 1) * 2
                    ].contiguous()
                    for name in stage_layers
                }
                pw = _make_direct_read_worker_harness(
                    store=store,
                    kv_cache_config=p_cfg,
                    kv_caches=p_caches,
                    tp_rank=tp_rank,
                    tp_size=2,
                    pp_rank=pp_rank,
                    pp_size=2,
                    hash_block_size=hash_bs,
                    layout_name="LBHNC",
                    store_tp_size=4,
                    store_chunk_size=16,
                    num_kv_heads=4,
                )
                p_handshakes[(pp_rank, tp_rank)] = pw.get_handshake_metadata()
                sender = KVCacheStoreSendingThread(
                    store_service=pw.store_service,
                    coord=pw.coord,
                    token_databases=pw.token_dbs,
                    block_size=pw.block_size,
                    tp_rank=tp_rank,
                    group_put_steps=[1],
                    kv_role="kv_both",
                    ready_event=threading.Event(),
                    replicate_config=SimpleNamespace(),
                )
                req_meta = ReqMeta(
                    req_id="gqa-p",
                    token_len_chunk=prefix_tokens,
                    block_ids=(list(p_blocks),),
                    block_hashes=block_hashes,
                    can_save=True,
                    store_job_id=0,
                )
                sender.stored_requests["gqa-p"] = {0}
                sender.request_queue.put(req_meta)
                sender._handle_request(sender.request_queue.get())

        descriptor = compile_direct_read_descriptor(
            {0: p_handshakes[(0, 0)], 1: p_handshakes[(1, 0)]}, expected_pp_size=2
        )
        assert descriptor is not None

        # Decode PP=1, TP=4: verify EVERY TP rank (0..3) reads its exact KV head!
        d_cfg = _make_gqa_cfg(["l0", "l1", "l2", "l3"], num_kv_heads=1, bs=d_bs)
        for d_tp_rank in range(4):
            d_caches = {
                name: torch.zeros(
                    (num_blocks, 1, d_bs, 2 * head_size), dtype=torch.bfloat16
                )
                for name in ("l0", "l1", "l2", "l3")
            }
            dw = _make_direct_read_worker_harness(
                store=store,
                kv_cache_config=d_cfg,
                kv_caches=d_caches,
                tp_rank=d_tp_rank,
                tp_size=4,
                pp_rank=0,
                pp_size=1,
                hash_block_size=hash_bs,
                layout_name="LBHNC",
                store_tp_size=4,
                store_chunk_size=16,
                num_kv_heads=4,
            )
            resolved = resolve_remote_direct_read(
                {0: dw.get_handshake_metadata()},
                d_cfg,
                descriptor,
                target_store_group_ids=(0,),
            )
            assert resolved is not None
            assert (
                dw.probe_direct_prefix(
                    0,
                    prefix_tokens,
                    hash_bs,
                    resolved.align_tokens,
                    [(g.chunk_size, g.key_prefixes) for g in resolved.probe_groups],
                    block_hashes,
                )
                == prefix_tokens
            )
            recv_thread = KVCacheStoreRecvingThread(
                store_service=dw.store_service,
                coord=dw.coord,
                token_databases=dw.token_dbs,
                block_size=dw.block_size,
                tp_rank=d_tp_rank,
                ready_event=threading.Event(),
                pp_rank=0,
                tp_size=4,
                num_blocks=num_blocks,
                group_tp_replication_factors=dw._group_tp_replication_factors,
                local_layer_regions=dw._local_layer_regions,
                local_attention_tensors=dw._local_attention_tensors,
                local_attention_specs=dw._local_attention_specs,
            )
            recv_thread._load_request(
                ReqMeta(
                    req_id="gqa-d",
                    token_len_chunk=0,
                    block_ids=([6],),
                    block_hashes=block_hashes,
                    load_spec=LoadSpec(
                        vllm_cached_tokens=0,
                        kvpool_cached_tokens=prefix_tokens,
                        can_load=True,
                        token_len=prefix_tokens,
                        group_ids=(0,),
                        remote_direct_read=resolved.remote_spec,
                    ),
                )
            )
            assert recv_thread.get_and_clear_failed_requests() == set()
            for name in ("l0", "l1", "l2", "l3"):
                expected = torch.cat(
                    [gt_layers[name][b, d_tp_rank : d_tp_rank + 1] for b in p_blocks],
                    dim=1,
                )
                assert torch.equal(d_caches[name][6], expected)


class TestDirectProbeFallbackAndEdgeCases:
    def test_lookup_server_client_probe_direct_ipc_and_selective_lease(self):
        """Real ZMQ LookupKeyServer <-> LookupKeyClient PROBE_DIRECT_MSG RPC
        handles full hit, partial eviction, total miss, and selective lease."""
        import tempfile

        store = _InMemoryMooncakeStore()
        hashes = [BlockHash(f"ipc-h-{i}".encode()) for i in range(6)]
        # Populate 3 chunks (chunk_size=32, hash_bs=16) for stage0 & stage1.
        for end_tok in (32, 64, 96):
            h_hex = hashes[end_tok // 16 - 1].hex()
            store.data[f"s0@{h_hex}"] = b"x"
            store.data[f"s1@{h_hex}"] = b"y"

        worker = object.__new__(MooncakeStoreWorker)
        worker._capacity_only = False
        worker._selective_lease = None
        worker.store = store
        worker.store_service = MooncakeStoreService(store)
        worker._kv_connector_stats_lock = threading.Lock()
        worker.kv_connector_stats = MooncakeStoreConnectorStats()

        ipc_vllm_cfg = SimpleNamespace(
            parallel_config=SimpleNamespace(data_parallel_index=0),
            kv_transfer_config=KVTransferConfig(
                kv_connector="MooncakeStoreConnector",
                kv_role="kv_consumer",
                kv_connector_extra_config={"lookup_rpc_port": 39123},
            ),
        )
        with (
            tempfile.TemporaryDirectory(dir="/tmp", prefix="mc_") as ipc_dir,
            patch(
                "vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.worker."
                "envs.VLLM_RPC_BASE_PATH",
                ipc_dir,
            ),
        ):
            server = LookupKeyServer(worker, ipc_vllm_cfg)
            client = LookupKeyClient(ipc_vllm_cfg)
            try:
                groups = [(32, ["s0", "s1"])]
                # Full hit: 96 tokens.
                assert (
                    client.probe_direct_prefix("r1", 0, 96, 16, 32, groups, hashes)
                    == 96
                )
                # Partial eviction of chunk 2 on stage 1 -> shrinks to 64 tokens!
                del store.data[f"s1@{hashes[96 // 16 - 1].hex()}"]
                assert (
                    client.probe_direct_prefix("r2", 0, 96, 16, 32, groups, hashes)
                    == 64
                )
                # Total miss (chunk 0 evicted on stage 0) -> returns start=0!
                del store.data[f"s0@{hashes[32 // 16 - 1].hex()}"]
                assert (
                    client.probe_direct_prefix("r3", 0, 96, 16, 32, groups, hashes) == 0
                )

                # Selective lease: probe via batch_probe_key, lease via batch_is_exist.
                store.data[f"s0@{hashes[32 // 16 - 1].hex()}"] = b"x"
                worker._selective_lease = SelectiveLookupLease(
                    store, [], [], [], lambda *a, **kw: None
                )
                store.probe_calls.clear()
                store.exist_calls.clear()
                assert (
                    client.probe_direct_prefix("r4", 0, 96, 16, 32, groups, hashes)
                    == 64
                )
                assert len(store.probe_calls) == 1
                assert len(store.exist_calls) == 1
                assert len(store.exist_calls[0]) == 4  # Only leased chunks 0..1!
            finally:
                client.close()
                server.close()

    def test_memory_only_probe_stops_at_disk_only_keys(self):
        """Over the probe RPC, `memory_only` ends the verified prefix at the
        first chunk with a disk-only key once the pool has a disk tier."""
        import tempfile

        store = _InMemoryMooncakeStore()
        hashes = [BlockHash(f"tier-h-{i}".encode()) for i in range(6)]
        for end_tok in (32, 64, 96):
            h_hex = hashes[end_tok // 16 - 1].hex()
            store.data[f"s0@{h_hex}"] = b"x"
            store.data[f"s1@{h_hex}"] = b"y"
        store.disk_only.add(f"s1@{hashes[64 // 16 - 1].hex()}")

        worker = object.__new__(MooncakeStoreWorker)
        worker._capacity_only = False
        worker._selective_lease = None
        worker.store = store
        worker.store_service = MooncakeStoreService(store)
        worker._kv_connector_stats_lock = threading.Lock()
        worker.kv_connector_stats = MooncakeStoreConnectorStats()
        worker.disk_offload_buffer_budget_bytes = 1 << 30

        ipc_vllm_cfg = SimpleNamespace(
            parallel_config=SimpleNamespace(data_parallel_index=0),
            kv_transfer_config=KVTransferConfig(
                kv_connector="MooncakeStoreConnector",
                kv_role="kv_consumer",
                kv_connector_extra_config={"lookup_rpc_port": 39124},
            ),
        )
        groups = [(32, ["s0", "s1"])]
        with (
            tempfile.TemporaryDirectory(dir="/tmp", prefix="mc_") as ipc_dir,
            patch(
                "vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.worker."
                "envs.VLLM_RPC_BASE_PATH",
                ipc_dir,
            ),
        ):
            server = LookupKeyServer(worker, ipc_vllm_cfg)
            client = LookupKeyClient(ipc_vllm_cfg)
            try:
                probe = client.probe_direct_prefix
                assert probe("r1", 0, 96, 16, 32, groups, hashes) == 96
                assert probe("r2", 0, 96, 16, 32, groups, hashes, True) == 32
                # Without a disk tier the replica lookup is skipped.
                worker.disk_offload_buffer_budget_bytes = None
                assert probe("r3", 0, 96, 16, 32, groups, hashes, True) == 96
            finally:
                client.close()
                server.close()

    def test_pull_fallback_on_eviction_incompatible_or_capacity_only(self):
        """With remote_complete=True (Pull mode), Mooncake miss/eviction/
        incompatibility/capacity-only falls back cleanly to full NIXL Pull
        without recompute or HTTP 500."""
        block_size = 64
        kv_cfg = _make_hybrid_kv_cache_config(block_size)
        decode_mc, decode_lookup = _make_multi_connector_scheduler(
            nixl_role="kv_consumer",
            mooncake_role="kv_consumer",
            direct_decode=True,
            block_size=block_size,
            kv_cache_config=kv_cfg,
        )
        mc_d = _mooncake_connector(decode_mc)
        mc_sched = _mooncake_scheduler(decode_mc)
        nixl_sched = _nixl_scheduler(decode_mc)

        base_params = {
            "do_remote_prefill": True,
            "remote_block_ids": (list(range(10, 20)), [43]),
            "remote_engine_id": "p-engine",
            "remote_request_id": "req-p",
            "remote_host": "127.0.0.1",
            "remote_port": 5555,
            "tp_size": 2,
            "pp_size": 2,
            "remote_num_tokens": 639,
            MOONCAKE_DIRECT_DECODE_TOKENS_KEY: 512,
            MOONCAKE_DIRECT_DECODE_REMOTE_COMPLETE_KEY: True,
        }

        # Case 1: Cross-PP/TP without descriptor -> Mooncake rejects, falls back
        # cleanly to FULL NIXL Pull (all 10 FA blocks + SSM)!
        req_incompat = _make_request(
            "req-incompat",
            640,
            block_size=block_size,
            kv_transfer_params=dict(base_params),
        )
        assert decode_mc.get_num_new_matched_tokens(req_incompat, 0) == (639, True)
        assert "req-incompat" not in decode_mc._split_load_plans
        blocks = _make_kv_blocks(fa_ids=list(range(30, 40)), ssm_ids=[51])
        decode_mc.update_state_after_alloc(req_incompat, blocks, 639)
        assert "req-incompat" not in mc_sched.load_specs
        assert nixl_sched._reqs_need_recv["req-incompat"][1] == (
            list(range(30, 40)),
            [51],
        )

        # Case 2: Partial eviction via probe -> Mooncake loads [0..256), NIXL
        # pulls [256..639) (blocks 34..39) + SSM with zero gap!
        local_meta = MooncakeStoreHandshakeMetadata(
            tp_rank=0,
            tp_size=1,
            pp_rank=0,
            pp_size=1,
            pcp_size=1,
            dcp_size=1,
            hash_block_size=64,
            kv_cache_layout_name="LBHNC",
            store_groups=(
                WorkerDirectStoreGroupMeta(
                    store_group_id=0,
                    kv_cache_group_id=0,
                    store_format="rank_local",
                    local_block_size=64,
                    chunk_size=64,
                    hash_block_size=64,
                    model_name="m",
                    cache_prefix="",
                    store_namespace="@ns",
                    layer_range=(0, 1),
                    tp_replicated=True,
                    logical_tp_size=1,
                    store_shard_count=1,
                    token_splittable=True,
                    rank_local_contiguous=True,
                    schema_fingerprint="",
                    layer_names=("layers.0.attn",),
                    layer_fingerprints=("fp0",),
                    layer_block_bytes=(4096,),
                ),
            ),
        )
        mc_d.set_xfer_handshake_metadata_pp_aware({(0, 0): local_meta})
        decode_lookup.probe_direct_prefix.return_value = 256
        same_topo_params = dict(base_params, tp_size=1, pp_size=1)
        req_evict = _make_request(
            "req-partial-evict",
            640,
            block_size=block_size,
            kv_transfer_params=dict(same_topo_params),
        )
        assert decode_mc.get_num_new_matched_tokens(req_evict, 0) == (639, True)
        # Pull keeps the whole prompt on Prefill, so the store read stays in DRAM.
        assert decode_lookup.probe_direct_prefix.call_args.kwargs["memory_only"]
        decode_mc.update_state_after_alloc(req_evict, blocks, 639)
        spec_ev = mc_sched.load_specs["req-partial-evict"]
        assert (spec_ev.vllm_cached_tokens, spec_ev.kvpool_cached_tokens) == (0, 256)
        assert nixl_sched._reqs_need_recv["req-partial-evict"][1] == (
            list(range(34, 40)),
            [51],
        )

        # Case 3: _capacity_only on Decode -> falls back cleanly to FULL NIXL Pull.
        mc_sched._capacity_only = True
        req_cap = _make_request(
            "req-cap",
            640,
            block_size=block_size,
            kv_transfer_params=dict(same_topo_params),
        )
        assert decode_mc.get_num_new_matched_tokens(req_cap, 0) == (639, True)
        assert "req-cap" not in decode_mc._split_load_plans

    def test_non_divisible_block_size_trimmed_rejects_gap_and_float_parsing(self):
        """P_bs=640 vs D_bs=384 with direct_tokens=1280 and trimmed blocks must
        not leave a silent [1152, 1280) gap; whole-number floats parse cleanly."""
        # Whole-number float parsing (protobuf Struct round-trip).
        assert (
            parse_direct_decode_tokens({MOONCAKE_DIRECT_DECODE_TOKENS_KEY: 512.0})
            == 512
        )
        assert (
            parse_direct_decode_tokens({MOONCAKE_DIRECT_DECODE_TOKENS_KEY: 512.5}) == 0
        )
        assert (
            parse_direct_decode_tokens({MOONCAKE_DIRECT_DECODE_TOKENS_KEY: True}) == 0
        )
        assert (
            parse_direct_decode_tokens({MOONCAKE_DIRECT_DECODE_TOKENS_KEY: -64.0}) == 0
        )
        assert (
            parse_direct_decode_tokens(
                {MOONCAKE_DIRECT_DECODE_TOKENS_KEY: float("inf")}
            )
            == 0
        )

        # Trimmed remote_block_ids (remote_complete=False) with P_bs=640, D_bs=384:
        # direct_tokens=1280 aligns down to 1152 on Decode -> gap [1152, 1280)!
        # Decode MUST reject (0, False) to recompute and release Prefill.
        d_cfg = _make_hybrid_kv_cache_config(block_size=384)
        decode_mc, _ = _make_multi_connector_scheduler(
            nixl_role="kv_consumer",
            mooncake_role="kv_consumer",
            direct_decode=True,
            block_size=384,
            kv_cache_config=d_cfg,
        )
        req_gap = _make_request(
            "req-gap",
            num_tokens=2048,
            block_size=384,
            kv_transfer_params={
                "do_remote_prefill": True,
                "remote_block_ids": ([12, 13], [43]),
                "remote_engine_id": "p",
                "remote_request_id": "p-gap",
                "remote_host": "127.0.0.1",
                "remote_port": 5555,
                "tp_size": 1,
                "pp_size": 1,
                "remote_num_tokens": 2047,
                MOONCAKE_DIRECT_DECODE_TOKENS_KEY: 1280.0,
            },
        )
        assert decode_mc.get_num_new_matched_tokens(req_gap, 0) == (0, False)
        assert "req-gap" not in decode_mc._split_load_plans

    def test_non_splittable_gqa_rank_local_and_unaligned_local_hit_rejected(self):
        """Non-splittable head-major GQA rank_local (P_bs != D_bs) and unaligned
        local HBM hit (vllm_cached_tokens % P_chunk != 0) are rejected cleanly."""
        # Head-major LBHNC with H=2 is NOT token-splittable across P_bs=128 vs D_bs=64.
        store = _InMemoryMooncakeStore()
        p_cfg = KVCacheConfig(
            num_blocks=4,
            kv_cache_tensors=[],
            kv_cache_groups=[
                make_kv_cache_group(
                    ["l0"],
                    AttentionSpec(
                        block_size=128,
                        num_kv_heads=2,
                        head_size=8,
                        dtype=torch.bfloat16,
                    ),
                )
            ],
            hash_block_size=16,
        )
        d_cfg = KVCacheConfig(
            num_blocks=4,
            kv_cache_tensors=[],
            kv_cache_groups=[
                make_kv_cache_group(
                    ["l0"],
                    AttentionSpec(
                        block_size=64, num_kv_heads=2, head_size=8, dtype=torch.bfloat16
                    ),
                )
            ],
            hash_block_size=16,
        )
        pw = _make_direct_read_worker_harness(
            store=store,
            kv_cache_config=p_cfg,
            kv_caches={"l0": torch.zeros((4, 2, 128, 16), dtype=torch.bfloat16)},
            tp_rank=0,
            tp_size=1,
            pp_rank=0,
            pp_size=1,
            hash_block_size=16,
            layout_name="LBHNC",
            num_kv_heads=2,
        )
        dw = _make_direct_read_worker_harness(
            store=store,
            kv_cache_config=d_cfg,
            kv_caches={"l0": torch.zeros((4, 2, 64, 16), dtype=torch.bfloat16)},
            tp_rank=0,
            tp_size=1,
            pp_rank=0,
            pp_size=1,
            hash_block_size=16,
            layout_name="LBHNC",
            num_kv_heads=2,
        )
        assert pw.get_handshake_metadata().store_groups[0].token_splittable is False
        desc = compile_direct_read_descriptor({0: pw.get_handshake_metadata()}, 1)
        assert desc is not None
        assert (
            resolve_remote_direct_read(
                {0: dw.get_handshake_metadata()}, d_cfg, desc, (0,)
            )
            is None
        )

        # Unaligned local HBM hit (vllm_cached_tokens=64, remote chunk_size=128)
        # must refuse direct read so shared cached block 0 is never overwritten.
        from vllm.v1.kv_cache_interface import MLAAttentionSpec

        p_mla_cfg = KVCacheConfig(
            num_blocks=4,
            kv_cache_tensors=[],
            kv_cache_groups=[
                make_kv_cache_group(
                    ["l0"],
                    MLAAttentionSpec(
                        block_size=128,
                        num_kv_heads=1,
                        head_size=16,
                        dtype=torch.bfloat16,
                    ),
                )
            ],
            hash_block_size=64,
        )
        d_mla_cfg = KVCacheConfig(
            num_blocks=4,
            kv_cache_tensors=[],
            kv_cache_groups=[
                make_kv_cache_group(
                    ["l0"],
                    MLAAttentionSpec(
                        block_size=64,
                        num_kv_heads=1,
                        head_size=16,
                        dtype=torch.bfloat16,
                    ),
                )
            ],
            hash_block_size=64,
        )
        pw_mla = _make_direct_read_worker_harness(
            store=store,
            kv_cache_config=p_mla_cfg,
            kv_caches={"l0": torch.zeros((4, 1, 128, 16), dtype=torch.bfloat16)},
            tp_rank=0,
            tp_size=1,
            pp_rank=0,
            pp_size=1,
            hash_block_size=64,
        )
        dw_mla = _make_direct_read_worker_harness(
            store=store,
            kv_cache_config=d_mla_cfg,
            kv_caches={"l0": torch.zeros((4, 1, 64, 16), dtype=torch.bfloat16)},
            tp_rank=0,
            tp_size=1,
            pp_rank=0,
            pp_size=1,
            hash_block_size=64,
        )
        mla_desc = compile_direct_read_descriptor(
            {0: pw_mla.get_handshake_metadata()}, 1
        )
        decode_mc, d_lookup = _make_multi_connector_scheduler(
            nixl_role="kv_consumer",
            mooncake_role="kv_consumer",
            direct_decode=True,
            block_size=64,
            kv_cache_config=d_mla_cfg,
        )
        mc_d = _mooncake_connector(decode_mc)
        mc_d.set_xfer_handshake_metadata_pp_aware(
            {(0, 0): dw_mla.get_handshake_metadata()}
        )
        req_unaligned = _make_request(
            "req-unaligned",
            num_tokens=320,
            block_size=16,
            kv_transfer_params={
                "do_remote_prefill": True,
                "remote_block_ids": ([0, 1, 2],),
                "remote_engine_id": "p",
                "remote_request_id": "p-u",
                "remote_host": "127.0.0.1",
                "remote_port": 5555,
                "tp_size": 1,
                "pp_size": 1,
                "remote_num_tokens": 319,
                MOONCAKE_DIRECT_DECODE_TOKENS_KEY: 256,
                MOONCAKE_DIRECT_DECODE_REMOTE_COMPLETE_KEY: True,
                MOONCAKE_DIRECT_DECODE_DESCRIPTOR_KEY: mla_desc,
            },
        )
        # vllm_cached_tokens=64 is not aligned to remote chunk_size=128 ->
        # falls back cleanly to NIXL without probing or staging a split plan!
        assert decode_mc.get_num_new_matched_tokens(req_unaligned, 64) == (255, True)
        assert "req-unaligned" not in decode_mc._split_load_plans
        d_lookup.probe_direct_prefix.assert_not_called()

    def test_capped_num_external_tokens_cancels_split_cleanly(self):
        """If scheduler caps num_external_tokens below the split boundary,
        update_state_after_alloc cancels Mooncake's load_spec cleanly."""
        block_size = 64
        kv_cfg = _make_hybrid_kv_cache_config(block_size)
        decode_mc, _ = _make_multi_connector_scheduler(
            nixl_role="kv_consumer",
            mooncake_role="kv_consumer",
            direct_decode=True,
            block_size=block_size,
            kv_cache_config=kv_cfg,
        )
        mc_sched = _mooncake_scheduler(decode_mc)
        nixl_sched = _nixl_scheduler(decode_mc)
        req = _make_request(
            "req-capped",
            640,
            block_size=block_size,
            kv_transfer_params={
                "do_remote_prefill": True,
                "remote_block_ids": (list(range(10, 20)), [43]),
                "remote_engine_id": "p",
                "remote_request_id": "p-cap",
                "remote_host": "127.0.0.1",
                "remote_port": 5555,
                "tp_size": 1,
                "pp_size": 1,
                "remote_num_tokens": 639,
                MOONCAKE_DIRECT_DECODE_TOKENS_KEY: 512,
                MOONCAKE_DIRECT_DECODE_REMOTE_COMPLETE_KEY: True,
            },
        )
        assert decode_mc.get_num_new_matched_tokens(req, 0) == (639, True)
        assert "req-capped" in decode_mc._split_load_plans
        blocks = _make_kv_blocks(fa_ids=list(range(30, 40)), ssm_ids=[51])
        # Scheduler caps num_external_tokens to 512 (leaving nixl_tokens == 0!).
        decode_mc.update_state_after_alloc(req, blocks, 512)
        assert "req-capped" not in decode_mc._split_load_plans
        assert "req-capped" not in mc_sched.load_specs
        assert nixl_sched._reqs_need_recv["req-capped"][1] == (
            list(range(30, 40)),
            [51],
        )
