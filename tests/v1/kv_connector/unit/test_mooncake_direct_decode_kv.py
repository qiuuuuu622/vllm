# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for Mooncake-to-Decode direct block bypass, contiguous
physical block coalescing, and non-blocking bounded async writeback (Refs #62).
"""

import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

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
    MOONCAKE_DIRECT_DECODE_SKIP_BLOCKS_KEY,
    MOONCAKE_DIRECT_DECODE_TOKENS_KEY,
    align_direct_decode_tokens,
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
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.layout import (
    KeyMetadata,
    RankLocalStoreLayout,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.scheduler import (
    MooncakeStoreScheduler,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.store_service import (
    MooncakeStoreService,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.worker import (
    KVCacheStoreRecvingThread,
    KVCacheStoreSendingThread,
)
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
    MultiConnector,
    MultiKVConnectorMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl import (
    NixlPullConnector,
    NixlPushConnector,
)
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.kv_cache_utils import BlockHash, KVCacheBlock
from vllm.v1.core.sched.output import KVConnectorBlockState
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig
from vllm.v1.metrics.cache_hit_source import CacheHitSource
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import RequestStatus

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
    req = SimpleNamespace(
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


def _make_multi_connector_scheduler(
    *,
    nixl_connector: str = "NixlConnector",
    nixl_role: str = "kv_both",
    mooncake_role: str = "kv_both",
    order: tuple[str, str] = ("nixl", "mooncake"),
    direct_decode: bool = True,
    ssm_boundary_state_xfer: bool = False,
    enable_chunked_push: bool = False,
    block_size: int = 64,
    kv_cache_config: KVCacheConfig | None = None,
) -> tuple[MultiConnector, MagicMock]:
    kv_cache_config = kv_cache_config or _make_hybrid_kv_cache_config(block_size)
    nixl_extra: dict = {}
    if ssm_boundary_state_xfer:
        nixl_extra["ssm_boundary_state_xfer"] = True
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
    return connector, lookup_client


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
    @pytest.mark.parametrize("order", [("nixl", "mooncake"), ("mooncake", "nixl")])
    def test_prefill_to_decode_hybrid_split_with_ssm_boundary(self, order):
        """End-to-end scheduler handoff across Prefill and Decode MultiConnectors
        with hybrid FullAttention + Mamba and `ssm_boundary_state_xfer=True`."""
        block_size = 64
        kv_cache_config = _make_hybrid_kv_cache_config(block_size)

        # ---- Prefill side ----
        prefill_mc, prefill_lookup = _make_multi_connector_scheduler(
            nixl_connector="NixlConnector",
            nixl_role="kv_producer",
            mooncake_role="kv_both",
            order=order,
            direct_decode=True,
            ssm_boundary_state_xfer=True,
            block_size=block_size,
            kv_cache_config=kv_cache_config,
        )
        assert prefill_mc._mooncake_direct_decode_load is True

        # Bind a real BlockPool for SSM boundary pinning on Prefill NIXL.
        pool = BlockPool(num_gpu_blocks=64, enable_caching=True, hash_block_size=64)
        fake_kv_mgr = SimpleNamespace(
            block_pool=pool,
            reserve_external_boundary_blocks=MagicMock(),
        )
        prefill_mc.bind_kv_cache_manager(fake_kv_mgr)

        # Prompt has 640 tokens; NIXL Mamba backoff truncates P to 639 tokens
        # (10 FA blocks, boundary target = 576).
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

        # Simulate Prefill pinning SSM boundary block 42 at token 576.
        nixl_p = prefill_mc.sub_connectors[prefill_mc._nixl_connector_idx]
        assert isinstance(nixl_p, NixlPullConnector)
        assert nixl_p.connector_scheduler is not None
        sched_out_pin = SimpleNamespace(
            finished_req_ids=set(),
            preempted_req_ids=set(),
            scheduled_new_reqs=[],
            scheduled_cached_reqs=SimpleNamespace(
                req_ids=[], new_block_ids=[], num_computed_tokens=[]
            ),
            num_scheduled_tokens={},
            kv_connector_block_state=KVConnectorBlockState(
                req_ids=set(),
                resolve_block_ids={}.__getitem__,
                boundary_state_offloads={"req-1": [(1, 42, 576)]},
            ),
        )
        nixl_p.connector_scheduler._pin_boundary_states(sched_out_pin)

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
        assert transfer_params[MOONCAKE_DIRECT_DECODE_SKIP_BLOCKS_KEY] == [8, 0]
        # NIXL remote_block_ids skips the 8 Mooncake prefix FA blocks,
        # transferring ONLY delta suffix [18, 19] + SSM [boundary=42, running=43].
        assert transfer_params["remote_block_ids"] == ([18, 19], [42, 43])
        assert transfer_params["remote_ssm_boundary_tokens"] == 576

        # ---- Decode side ----
        decode_mc, decode_lookup = _make_multi_connector_scheduler(
            nixl_connector="NixlConnector",
            nixl_role="kv_consumer",
            mooncake_role="kv_consumer",
            order=order,
            direct_decode=True,
            ssm_boundary_state_xfer=True,
            block_size=block_size,
            kv_cache_config=kv_cache_config,
        )
        decode_kv_mgr = SimpleNamespace(
            block_pool=BlockPool(
                num_gpu_blocks=64, enable_caching=True, hash_block_size=64
            ),
            reserve_external_boundary_blocks=MagicMock(),
        )
        decode_mc.bind_kv_cache_manager(decode_kv_mgr)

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
        # and splits into Mooncake [0..512) + NIXL [512..639) + SSM boundary.
        ext_tokens, is_async = decode_mc.get_num_new_matched_tokens(decode_req, 0)
        assert (ext_tokens, is_async) == (639, True)
        decode_kv_mgr.reserve_external_boundary_blocks.assert_called_once_with(
            "req-1-d", 576
        )
        assert decode_mc.get_loaded_kv_cache_group_ids(decode_req) == (0, 1)

        # Allocate 10 FA blocks + 2 SSM blocks (boundary=50, running=51).
        decode_blocks = _make_kv_blocks(
            fa_ids=[30, 31, 32, 33, 34, 35, 36, 37, 38, 39],
            ssm_ids=[50, 51],
            num_hashed_fa=0,
        )
        decode_mc.update_state_after_alloc(decode_req, decode_blocks, 639)

        # Verify external cache hit sources split Mooncake vs P2P NIXL.
        sources = decode_mc.get_external_cache_hit_sources(decode_req, 639)
        assert sources[CacheHitSource.P2P] == 127
        assert sum(sources.values()) == 639

        # Verify MooncakeStoreScheduler staged FA-only LoadSpec for [0..512).
        mc_d = decode_mc.sub_connectors[decode_mc._mooncake_connector_idx]
        assert isinstance(mc_d, MooncakeStoreConnector)
        assert mc_d.connector_scheduler is not None
        load_spec = mc_d.connector_scheduler.load_specs["req-1-d"]
        assert load_spec.vllm_cached_tokens == 0
        assert load_spec.kvpool_cached_tokens == 512
        assert load_spec.can_load is True
        assert load_spec.group_ids == (0,)

        # Verify NixlPullConnectorScheduler staged ONLY suffix [38, 39] + SSM [50, 51].
        nixl_d = decode_mc.sub_connectors[decode_mc._nixl_connector_idx]
        assert isinstance(nixl_d, NixlPullConnector)
        assert nixl_d.connector_scheduler is not None
        _, local_ids, _, awaiting_kvs = nixl_d.connector_scheduler._reqs_need_recv[
            "req-1-d"
        ]
        assert local_ids == ([38, 39], [50, 51])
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
        mc_d = decode_mc.sub_connectors[decode_mc._mooncake_connector_idx]
        nixl_d = decode_mc.sub_connectors[decode_mc._nixl_connector_idx]
        spec_a = mc_d.connector_scheduler.load_specs["req-a"]
        assert (spec_a.vllm_cached_tokens, spec_a.kvpool_cached_tokens) == (128, 512)
        assert nixl_d.connector_scheduler._reqs_need_recv["req-a"][1] == (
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
        assert "req-b" not in mc_d.connector_scheduler.load_specs
        assert nixl_d.connector_scheduler._reqs_need_recv["req-b"][1] == (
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
                MOONCAKE_DIRECT_DECODE_TOKENS_KEY: 512,
            },
        )
        req.skip_reading_external_kv = True
        assert decode.get_num_new_matched_tokens(req, 0) == (0, False)
        blocks = _make_kv_blocks(fa_ids=list(range(10)), ssm_ids=[51])
        decode.update_state_after_alloc(req, blocks, 0)
        scheduler = decode.sub_connectors[
            decode._nixl_connector_idx
        ].connector_scheduler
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
        assert params["remote_block_ids"] == ([18, 19], [43])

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
            kv_transfer_params={"do_remote_decode": True},
            num_computed_tokens=512,
        )
        prefill_mc.on_new_request(req_p)
        prefill_lookup.lookup.return_value = MooncakeLookupResult(hit_length=512)
        assert prefill_mc.get_num_new_matched_tokens(req_p, 0) == (512, True)

        blocks_p = _make_kv_blocks(fa_ids=list(range(10, 20)), ssm_ids=[45])
        prefill_mc.update_state_after_alloc(req_p, blocks_p, 512)
        # Promotion step after Mooncake load completes: tracker starts at 512.
        prefill_mc.update_state_after_alloc(req_p, blocks_p, 0)

        nixl_push = prefill_mc.sub_connectors[prefill_mc._nixl_connector_idx]
        assert isinstance(nixl_push, NixlPushConnector)
        assert nixl_push.connector_scheduler is not None
        assert (
            nixl_push.connector_scheduler._chunk_trackers["req-push"].next_token == 512
        )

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
        nixl_meta = meta.metadata[prefill_mc._nixl_connector_idx]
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
                MOONCAKE_DIRECT_DECODE_TOKENS_KEY: 512,
            },
        )
        assert decode_mc.get_num_new_matched_tokens(req_d, 0) == (639, True)
        decode_blocks = _make_kv_blocks(fa_ids=list(range(30, 40)), ssm_ids=[55])
        decode_mc.update_state_after_alloc(req_d, decode_blocks, 639)
        nixl_push_d = decode_mc.sub_connectors[decode_mc._nixl_connector_idx]
        reg = nixl_push_d.connector_scheduler._push_pending_registrations["req-push-d"]
        assert reg["local_block_ids"] == ([38, 39], [55])


class _StubWorkerConnector(KVConnectorBase_V1, SupportsHMA):
    def __init__(self, early_recv: bool = False):
        self._results_queue: list[KVConnectorTransferResults] = []
        self._early_queue: list[set[str]] = []
        self._early_recv = early_recv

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

    def has_pending_recving(self) -> bool:
        return bool(self._early_queue)

    def poll_finished_recving(self) -> set[str]:
        if self._early_queue:
            return self._early_queue.pop(0)
        return set()


def _make_worker_multi_connector(
    early_recv: bool = False,
) -> tuple[MultiConnector, _StubWorkerConnector, _StubWorkerConnector]:
    mc = object.__new__(MultiConnector)
    c_nixl = _StubWorkerConnector(early_recv=early_recv)
    c_mooncake = _StubWorkerConnector(early_recv=early_recv)
    mc._connectors = [c_nixl, c_mooncake]
    mc._ktc_kv_transfer_config = [
        KVTransferConfig(
            kv_connector="ExampleConnector",
            kv_role="kv_consumer",
            enable_early_recv=early_recv,
        ),
        KVTransferConfig(
            kv_connector="ExampleConnector",
            kv_role="kv_consumer",
            enable_early_recv=early_recv,
        ),
    ]
    mc._extra_async_saves = {}
    mc._extra_async_loads = {}
    mc._pending_failed_recving = set()
    mc._deferred_failed_recving = set()
    return mc, c_nixl, c_mooncake


class TestMultiConnectorWorkerLoadJoin:
    def test_joins_two_async_loaders_across_steps(self):
        mc, c_nixl, c_mooncake = _make_worker_multi_connector()
        mc.bind_connector_metadata(
            MultiKVConnectorMetadata(
                metadata=(KVConnectorMetadata(), KVConnectorMetadata()),
                extra_async_loads={"req-1": 1},
            )
        )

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
            MultiKVConnectorMetadata(
                metadata=(KVConnectorMetadata(), KVConnectorMetadata()),
                extra_async_loads={"req-err": 1},
            )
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

    def test_early_recv_join_and_deferred_failure(self):
        mc, c_nixl, c_mooncake = _make_worker_multi_connector(early_recv=True)
        mc.bind_connector_metadata(
            MultiKVConnectorMetadata(
                metadata=(KVConnectorMetadata(), KVConnectorMetadata()),
                extra_async_loads={"req-ok": 1, "req-fail": 1},
            )
        )

        # Both succeed via poll_finished_recving across two polls.
        c_nixl._early_queue.append({"req-ok"})
        assert mc.poll_finished_recving() == set()
        c_mooncake._early_queue.append({"req-ok"})
        assert mc.poll_finished_recving() == {"req-ok"}

        # Mooncake fails on step output, then NIXL completes via early poll ->
        # withheld from early recv and emitted with failed_recving on step output.
        c_mooncake._results_queue.append(
            KVConnectorTransferResults(
                finished_recving={"req-fail"}, failed_recving={"req-fail"}
            )
        )
        assert mc.get_transfer_results(set()).finished_recving == set()

        c_nixl._early_queue.append({"req-fail"})
        assert mc.poll_finished_recving() == set()
        assert mc.has_pending_recving() is True

        res = mc.get_transfer_results(set())
        assert res.finished_recving == {"req-fail"}
        assert res.failed_recving == {"req-fail"}
        assert mc.has_pending_recving() is False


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
                "m", tp_rank=0, pcp_rank=0, dcp_rank=0, pp_rank=0, group_id=gid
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
            "m", tp_rank=0, pcp_rank=0, dcp_rank=0, pp_rank=0, group_id=0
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
        sched._boundary_state_group_ids = frozenset()
        sched._store_coord = coord
        sched._gpu_block_pool = BlockPool(
            num_gpu_blocks=32, enable_caching=True, hash_block_size=16
        )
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
        pool = sched._gpu_block_pool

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
        pool = sched._gpu_block_pool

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
