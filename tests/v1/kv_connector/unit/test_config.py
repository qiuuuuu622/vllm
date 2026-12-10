# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Tests for KV cache offloading configuration."""

import sys
from types import SimpleNamespace
from typing import Any, cast

import pytest

from vllm.config import (
    CacheConfig,
    KVTransferConfig,
    ParallelConfig,
    VllmConfig,
)
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory

pytestmark = pytest.mark.cpu_test


def _dsv41_handoff_config(**overrides) -> VllmConfig:
    values = {
        "connector": "NixlConnector",
        "role": "kv_producer",
        "extra_config": {},
        "architecture": "DeepseekV41ForCausalLM",
        "pp": 1,
        "pcp": 1,
        "dcp": 1,
        "dp": 1,
        "ubatching": False,
        "async_scheduling": False,
        "bounded_replay": True,
        "num_layers": 40,
        "kv_sources": (2, 8, 14, 20),
        "index_sources": (2, 8, 14, 20, 24, 28, 32, 36),
        "engram_layers": (1, 14),
        "speculative_config": None,
    }
    values.update(overrides)
    return cast(
        VllmConfig,
        SimpleNamespace(
            uses_dsv41_encoder_only_handoff=True,
            kv_transfer_config=KVTransferConfig(
                kv_connector=values["connector"],
                kv_role=values["role"],
                kv_connector_extra_config=values["extra_config"],
                dsv41_encoder_only_prefill=True,
            ),
            model_config=SimpleNamespace(
                architecture=values["architecture"],
                hf_text_config=SimpleNamespace(
                    sliding_window=128,
                    num_hidden_layers=values["num_layers"],
                    kv_source_layer_ids=values["kv_sources"],
                    index_source_layer_ids=values["index_sources"],
                    engram_layer_ids=values["engram_layers"],
                ),
            ),
            parallel_config=SimpleNamespace(
                pipeline_parallel_size=values["pp"],
                prefill_context_parallel_size=values["pcp"],
                decode_context_parallel_size=values["dcp"],
                data_parallel_size=values["dp"],
                use_ubatching=values["ubatching"],
            ),
            cache_config=SimpleNamespace(swa_bounded_replay=values["bounded_replay"]),
            scheduler_config=SimpleNamespace(
                async_scheduling=values["async_scheduling"]
            ),
            speculative_config=values["speculative_config"],
        ),
    )


def _dspark_spec(
    sliding_window: int = 128,
    *,
    prefill_context_kv_only: bool = False,
    target_layer_ids: tuple[int, ...] | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        use_dspark=lambda: True,
        prefill_context_kv_only=prefill_context_kv_only,
        draft_model_config=SimpleNamespace(
            hf_config=SimpleNamespace(
                sliding_window=sliding_window,
                layer_types=("sliding_attention",),
                dspark_target_layer_ids=target_layer_ids,
            )
        ),
    )


@pytest.mark.parametrize("role", ["kv_producer", "kv_consumer"])
@pytest.mark.skip_global_cleanup
def test_dsv41_encoder_only_handoff_accepts_initial_boundary(role):
    VllmConfig._verify_dsv41_encoder_only_handoff(_dsv41_handoff_config(role=role))


@pytest.mark.skip_global_cleanup
def test_dsv41_encoder_only_handoff_accepts_multi_connector_dbo_and_dspark_consumer():
    # Prod Pro 6000 P: MultiConnector[Nixl + MooncakeStore] + DBO (DP=1) + async
    p_cfg = _dsv41_handoff_config(
        connector="MultiConnector",
        role="kv_both",
        extra_config={
            "connectors": [
                {"kv_connector": "NixlConnector", "kv_role": "kv_producer"},
                {"kv_connector": "MooncakeStoreConnector", "kv_role": "kv_both"},
            ]
        },
        ubatching=True,
        async_scheduling=True,
        dp=1,
    )
    VllmConfig._verify_dsv41_encoder_only_handoff(p_cfg)
    assert p_cfg.kv_transfer_config is not None
    assert p_cfg.kv_transfer_config.dsv41_encoder_only_nixl_role() == "kv_producer"

    # Dedicated NixlConnector producer also accepts async scheduling.
    VllmConfig._verify_dsv41_encoder_only_handoff(
        _dsv41_handoff_config(role="kv_producer", async_scheduling=True)
    )

    # Production Pro 6000 D: NixlConnector(kv_consumer) + DSpark drafter (window=128)
    d_cfg = _dsv41_handoff_config(
        role="kv_consumer",
        speculative_config=_dspark_spec(
            sliding_window=128, target_layer_ids=(20, 28, 38)
        ),
    )
    VllmConfig._verify_dsv41_encoder_only_handoff(d_cfg)

    # Heterogeneous P(EP=4, DP=2xCP=2, TP=1) and P/D(DP>1, DBO) are supported.
    VllmConfig._verify_dsv41_encoder_only_handoff(
        _dsv41_handoff_config(role="kv_producer", dp=2, pcp=2, ubatching=False)
    )
    VllmConfig._verify_dsv41_encoder_only_handoff(
        _dsv41_handoff_config(role="kv_producer", dp=2, pcp=1, ubatching=True)
    )
    VllmConfig._verify_dsv41_encoder_only_handoff(
        _dsv41_handoff_config(role="kv_consumer", dp=2, pcp=1, ubatching=True)
    )

    # MultiConnector[Nixl + SimpleCPUOffload(kv_both)] is also supported.
    cpu_offload_cfg = _dsv41_handoff_config(
        connector="MultiConnector",
        role="kv_both",
        extra_config={
            "connectors": [
                {"kv_connector": "NixlConnector", "kv_role": "kv_producer"},
                {"kv_connector": "SimpleCPUOffloadConnector", "kv_role": "kv_both"},
            ]
        },
        dp=4,
    )
    VllmConfig._verify_dsv41_encoder_only_handoff(cpu_offload_cfg)

    # Producer carrying prefill_context_kv_only=True DSpark config drops it
    # cleanly so zero draft weights are loaded on P.
    p_dspark_ctx_cfg = _dsv41_handoff_config(
        role="kv_producer",
        speculative_config=_dspark_spec(prefill_context_kv_only=True),
    )
    VllmConfig._verify_dsv41_encoder_only_handoff(p_dspark_ctx_cfg)
    assert p_dspark_ctx_cfg.speculative_config is None


@pytest.mark.skip_global_cleanup
def test_dsv41_encoder_only_handoff_separates_producer_compile_factors():
    producer = KVTransferConfig(
        kv_connector="NixlConnector",
        kv_role="kv_producer",
        dsv41_encoder_only_prefill=True,
    )
    multi_producer = KVTransferConfig(
        kv_connector="MultiConnector",
        kv_role="kv_both",
        dsv41_encoder_only_prefill=True,
        kv_connector_extra_config={
            "connectors": [
                {"kv_connector": "NixlConnector", "kv_role": "kv_producer"},
                {"kv_connector": "MooncakeStoreConnector", "kv_role": "kv_both"},
            ]
        },
    )
    consumer = KVTransferConfig(
        kv_connector="NixlConnector",
        kv_role="kv_consumer",
        dsv41_encoder_only_prefill=True,
    )

    assert producer.compile_factors() == multi_producer.compile_factors()
    assert producer.compile_factors() != consumer.compile_factors()


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        ({"connector": "ExampleConnector"}, "NixlConnector"),
        (
            {
                "connector": "MultiConnector",
                "role": "kv_both",
                "extra_config": {
                    "connectors": [
                        {"kv_connector": "NixlConnector", "kv_role": "kv_producer"},
                        {"kv_connector": "ExampleConnector", "kv_role": "kv_both"},
                    ]
                },
            },
            "MooncakeStoreConnector or SimpleCPUOffloadConnector only",
        ),
        (
            {
                "connector": "MultiConnector",
                "role": "kv_both",
                "extra_config": {
                    "connectors": [
                        {"kv_connector": "NixlConnector", "kv_role": "kv_producer"},
                        {
                            "kv_connector": "SimpleCPUOffloadConnector",
                            "kv_role": "kv_producer",
                        },
                    ]
                },
            },
            "SimpleCPUOffloadConnector to use kv_role='kv_both'",
        ),
        ({"role": "kv_both"}, "dedicated kv_producer or kv_consumer"),
        ({"architecture": "LlamaForCausalLM"}, "DeepseekV41ForCausalLM only"),
        ({"pp": 2}, "requires PP=1"),
        (
            {"role": "kv_consumer", "pcp": 2},
            "does not support prefill context parallelism",
        ),
        (
            {"role": "kv_producer", "pcp": 2, "ubatching": True},
            "does not support prefill context parallelism with DBO",
        ),
        ({"dcp": 2}, "does not support decode context parallelism"),
        ({"bounded_replay": False}, "requires SWA bounded replay"),
        ({"num_layers": 39}, "requires the 40-layer"),
        ({"index_sources": (2, 8, 14)}, "complete Main-KV/Indexer-K sources"),
        ({"engram_layers": (20,)}, "boundary cannot be an Engram layer"),
        (
            {"role": "kv_producer", "speculative_config": _dspark_spec()},
            "producer does not run a speculative drafter",
        ),
        (
            {"role": "kv_consumer", "speculative_config": SimpleNamespace()},
            "supports DSpark with sliding_window <= 128 only",
        ),
        (
            {
                "role": "kv_consumer",
                "speculative_config": _dspark_spec(sliding_window=256),
            },
            "supports DSpark with sliding_window <= 128 only",
        ),
        (
            {
                "role": "kv_consumer",
                "speculative_config": _dspark_spec(
                    sliding_window=128, target_layer_ids=(14, 24, 38)
                ),
            },
            "must all be >= boundary layer 20",
        ),
    ],
)
@pytest.mark.skip_global_cleanup
def test_dsv41_encoder_only_handoff_rejects_unsupported_config(overrides, error):
    with pytest.raises(ValueError, match=error):
        VllmConfig._verify_dsv41_encoder_only_handoff(
            _dsv41_handoff_config(**overrides)
        )


@pytest.mark.skip_global_cleanup
def test_dsv41_max_replay_tokens_per_step_parsing():
    cfg_none = KVTransferConfig(kv_connector="NixlConnector", kv_role="kv_consumer")
    assert cfg_none.get_dsv41_max_replay_tokens_per_step() is None

    cfg_direct = KVTransferConfig(
        kv_connector="NixlConnector",
        kv_role="kv_consumer",
        kv_connector_extra_config={"dsv41_max_replay_tokens_per_step": 32},
    )
    assert cfg_direct.get_dsv41_max_replay_tokens_per_step() == 32

    cfg_multi = KVTransferConfig(
        kv_connector="MultiConnector",
        kv_role="kv_both",
        kv_connector_extra_config={
            "connectors": [
                {"kv_connector": "MooncakeStoreConnector", "kv_role": "kv_both"},
                {
                    "kv_connector": "NixlConnector",
                    "kv_role": "kv_consumer",
                    "kv_connector_extra_config": {
                        "dsv41_max_replay_tokens_per_step": 64
                    },
                },
            ]
        },
    )
    assert cfg_multi.get_dsv41_max_replay_tokens_per_step() == 64

    for bad in (0, -8, True, "32"):
        bad_cfg = KVTransferConfig(
            kv_connector="NixlConnector",
            kv_role="kv_consumer",
            kv_connector_extra_config={"dsv41_max_replay_tokens_per_step": bad},
        )
        with pytest.raises(ValueError, match="positive integer"):
            bad_cfg.get_dsv41_max_replay_tokens_per_step()


@pytest.mark.skip_global_cleanup
def test_dsv41_adaptive_replay_budget_and_boundary_cg_sizes_parsing():
    cfg_none = KVTransferConfig(kv_connector="NixlConnector", kv_role="kv_consumer")
    assert cfg_none.get_dsv41_replay_budget() is None
    assert cfg_none.get_dsv41_boundary_decoder_cudagraph_sizes() is None

    # Adaptive budget with ceiling, target total, and min floor.
    cfg_adaptive = KVTransferConfig(
        kv_connector="NixlConnector",
        kv_role="kv_consumer",
        kv_connector_extra_config={
            "dsv41_max_replay_tokens_per_step": 128,
            "dsv41_replay_target_total_tokens": 160,
            "dsv41_min_replay_tokens_per_step": 64,
        },
    )
    budget = cfg_adaptive.get_dsv41_replay_budget()
    assert budget is not None
    assert budget.step_budget(0) is None
    assert budget.step_budget(16) == 128  # min(128, max(64, 144))
    assert budget.step_budget(48) == 112  # min(128, max(64, 112)) -> total 160
    assert budget.step_budget(96) == 64  # min(128, max(64, 64)) -> total 160
    assert budget.step_budget(192) == 64  # floor prevents starvation at high C

    # Adaptive without static ceiling or min floor (defaults floor to 1).
    cfg_target_only = KVTransferConfig(
        kv_connector="MultiConnector",
        kv_role="kv_both",
        kv_connector_extra_config={
            "connectors": [
                {"kv_connector": "MooncakeStoreConnector", "kv_role": "kv_both"},
                {
                    "kv_connector": "NixlConnector",
                    "kv_role": "kv_consumer",
                    "kv_connector_extra_config": {
                        "dsv41_replay_target_total_tokens": 160,
                        "dsv41_boundary_decoder_cudagraph_sizes": [
                            256,
                            160,
                            192,
                            160,
                        ],
                    },
                },
            ]
        },
    )
    budget2 = cfg_target_only.get_dsv41_replay_budget()
    assert budget2 is not None
    assert budget2.step_budget(16) == 144
    assert budget2.step_budget(200) == 1
    assert cfg_target_only.get_dsv41_boundary_decoder_cudagraph_sizes() == (
        160,
        192,
        256,
    )

    # Invalid adaptive combinations.
    with pytest.raises(ValueError, match="requires dsv41_replay_target_total_tokens"):
        KVTransferConfig(
            kv_connector="NixlConnector",
            kv_role="kv_consumer",
            kv_connector_extra_config={"dsv41_min_replay_tokens_per_step": 64},
        ).get_dsv41_replay_budget()

    with pytest.raises(ValueError, match="must not exceed"):
        KVTransferConfig(
            kv_connector="NixlConnector",
            kv_role="kv_consumer",
            kv_connector_extra_config={
                "dsv41_max_replay_tokens_per_step": 32,
                "dsv41_replay_target_total_tokens": 160,
                "dsv41_min_replay_tokens_per_step": 64,
            },
        ).get_dsv41_replay_budget()

    for bad_sizes in ([], "160", [0, 160], [True, 160], [-16]):
        with pytest.raises(ValueError, match="dsv41_boundary_decoder_cudagraph_sizes"):
            KVTransferConfig(
                kv_connector="NixlConnector",
                kv_role="kv_consumer",
                kv_connector_extra_config={
                    "dsv41_boundary_decoder_cudagraph_sizes": bad_sizes
                },
            ).get_dsv41_boundary_decoder_cudagraph_sizes()


@pytest.mark.skip_global_cleanup
def test_dsv41_replay_budget_redundant_max_and_min_validation(caplog):
    from vllm.config.kv_transfer import Dsv41ReplayBudget

    # Redundant max >= target - 1 is a no-op for all co-running steps (D >= 1):
    # warn and normalize max_tokens_per_step to None.
    for max_tok, target_tok, min_tok in (
        (512, 512, 128),
        (1024, 768, 128),
        (159, 160, 64),
    ):
        caplog.clear()
        with caplog.at_level("WARNING"):
            budget = Dsv41ReplayBudget(
                max_tokens_per_step=max_tok,
                target_total_tokens=target_tok,
                min_tokens_per_step=min_tok,
            )
        assert budget.max_tokens_per_step is None
        assert budget == Dsv41ReplayBudget(
            target_total_tokens=target_tok,
            min_tokens_per_step=min_tok,
        )
        assert "has no effect" in caplog.text

    # Active max <= target - 2 binds at D=1 and is preserved without warning.
    caplog.clear()
    with caplog.at_level("WARNING"):
        active = Dsv41ReplayBudget(
            max_tokens_per_step=158,
            target_total_tokens=160,
            min_tokens_per_step=64,
        )
    assert active.max_tokens_per_step == 158
    assert active.step_budget(1) == 158
    assert active.step_budget(3) == 157
    assert caplog.text == ""

    # Production max=128, target=256, min=128 stays active without warning.
    caplog.clear()
    with caplog.at_level("WARNING"):
        prod = Dsv41ReplayBudget(
            max_tokens_per_step=128,
            target_total_tokens=256,
            min_tokens_per_step=128,
        )
    assert prod.max_tokens_per_step == 128
    assert prod.step_budget(16) == 128
    assert caplog.text == ""

    # min > target is rejected.
    with pytest.raises(ValueError, match="must not exceed"):
        Dsv41ReplayBudget(target_total_tokens=128, min_tokens_per_step=160)


@pytest.mark.skip_global_cleanup
def test_dsv41_boundary_subgraph_plan_aligns_768_budget_and_cg_sizes():
    from vllm.config.compilation import CUDAGraphMode
    from vllm.config.kv_transfer import (
        resolve_dsv41_boundary_subgraph_plan,
        resolve_dsv41_replay_budget,
    )

    def _make_decode_cfg(
        extra_config: dict[str, Any],
        *,
        max_num_seqs: int = 96,
        num_spec: int = 4,
        max_num_batched_tokens: int = 1024,
        enforce_eager: bool = False,
        cudagraph_mode: CUDAGraphMode = CUDAGraphMode.FULL_DECODE_ONLY,
        is_producer: bool = False,
    ) -> VllmConfig:
        return cast(
            VllmConfig,
            SimpleNamespace(
                uses_dsv41_encoder_only_handoff=True,
                is_dsv41_encoder_only_prefill=is_producer,
                num_scheduled_spec_tokens=num_spec,
                scheduler_config=SimpleNamespace(
                    max_num_seqs=max_num_seqs,
                    max_num_batched_tokens=max_num_batched_tokens,
                ),
                model_config=SimpleNamespace(
                    enforce_eager=enforce_eager,
                    hf_text_config=SimpleNamespace(sliding_window=128),
                    hf_config=SimpleNamespace(sliding_window=128),
                ),
                compilation_config=SimpleNamespace(
                    cudagraph_mode=cudagraph_mode,
                    use_breakable_cudagraph=True,
                ),
                kv_transfer_config=KVTransferConfig(
                    kv_connector="NixlConnector",
                    kv_role="kv_producer" if is_producer else "kv_consumer",
                    dsv41_encoder_only_prefill=True,
                    kv_connector_extra_config=extra_config,
                ),
            ),
        )

    # Default PRO 6000 geometry (96 * 5 = 480 decode + 2 * 128 = 736):
    # no explicit replay config still binds idle & mixed replay to <= 736.
    plan_default = resolve_dsv41_boundary_subgraph_plan(_make_decode_cfg({}))
    assert plan_default.max_decode_tokens == 480
    assert plan_default.max_decoder_tokens == 736
    assert plan_default.decoder_sizes[-1] == 736
    assert plan_default.replay_budget is not None
    assert plan_default.replay_budget.step_budget(0) == 736
    for d in range(0, 481, 16):
        b = plan_default.replay_budget.step_budget(d)
        assert b is not None
        assert d + b <= plan_default.max_decoder_tokens

    # Target=768 (including KB adapt1024 with redundant max=1024):
    # decoder CG cap expands from 736 -> 768 (NOT 1504!) so 768 never falls
    # back to eager.
    for extra in (
        {
            "dsv41_replay_target_total_tokens": 768,
            "dsv41_min_replay_tokens_per_step": 128,
        },
        {
            "dsv41_max_replay_tokens_per_step": 1024,
            "dsv41_replay_target_total_tokens": 768,
            "dsv41_min_replay_tokens_per_step": 128,
        },
    ):
        plan_768 = resolve_dsv41_boundary_subgraph_plan(_make_decode_cfg(extra))
        assert plan_768.max_decoder_tokens == 768
        assert 768 in plan_768.decoder_sizes
        assert plan_768.decoder_sizes[-1] == 768
        assert plan_768.replay_budget is not None
        assert plan_768.replay_budget.max_tokens_per_step is None
        assert plan_768.replay_budget.step_budget(0) == 768
        for d in (0, 1, 16, 128, 320, 480):
            b = plan_768.replay_budget.step_budget(d)
            assert b is not None
            assert d + b <= plan_768.decoder_sizes[-1]

    # Non-grid target (600) is included directly in decoder_sizes (zero pad).
    plan_600 = resolve_dsv41_boundary_subgraph_plan(
        _make_decode_cfg(
            {
                "dsv41_replay_target_total_tokens": 600,
                "dsv41_min_replay_tokens_per_step": 128,
            }
        )
    )
    assert 600 in plan_600.decoder_sizes
    assert plan_600.max_decoder_tokens == 736

    # Static max=512 (no target): max_decode(480) + 512 = 992 is covered!
    plan_static = resolve_dsv41_boundary_subgraph_plan(
        _make_decode_cfg({"dsv41_max_replay_tokens_per_step": 512})
    )
    assert plan_static.max_decoder_tokens == 992
    assert plan_static.decoder_sizes[-1] == 992

    # Target > max_num_batched_tokens clamps cleanly to max_num_batched_tokens.
    plan_clamped = resolve_dsv41_boundary_subgraph_plan(
        _make_decode_cfg(
            {
                "dsv41_replay_target_total_tokens": 1536,
                "dsv41_min_replay_tokens_per_step": 128,
            },
            max_num_batched_tokens=1024,
        )
    )
    assert plan_clamped.max_decoder_tokens == 1024
    assert plan_clamped.replay_budget is not None
    assert plan_clamped.replay_budget.target_total_tokens == 1024

    # Explicit custom decoder CG sizes: target <= max passes, target > max fails.
    plan_custom_ok = resolve_dsv41_boundary_subgraph_plan(
        _make_decode_cfg(
            {
                "dsv41_max_replay_tokens_per_step": 128,
                "dsv41_replay_target_total_tokens": 256,
                "dsv41_boundary_decoder_cudagraph_sizes": [160, 256, 384, 512],
            }
        )
    )
    assert plan_custom_ok.decoder_sizes == (160, 256, 384, 512)
    assert plan_custom_ok.replay_budget is not None
    assert plan_custom_ok.replay_budget.step_budget(0) == 512

    with pytest.raises(ValueError, match="exceeds boundary decoder CUDA graph max"):
        resolve_dsv41_boundary_subgraph_plan(
            _make_decode_cfg(
                {
                    "dsv41_replay_target_total_tokens": 768,
                    "dsv41_boundary_decoder_cudagraph_sizes": [160, 256, 512],
                }
            )
        )

    # Eager, CUDAGraphMode.NONE, and Producer do NOT impose a CG max_step_tokens.
    for cfg in (
        _make_decode_cfg({}, enforce_eager=True),
        _make_decode_cfg({}, cudagraph_mode=CUDAGraphMode.NONE),
        _make_decode_cfg({}, is_producer=True),
    ):
        assert resolve_dsv41_replay_budget(cfg) is None
    eager_with_target = resolve_dsv41_replay_budget(
        _make_decode_cfg({"dsv41_replay_target_total_tokens": 768}, enforce_eager=True)
    )
    assert eager_with_target is not None
    assert eager_with_target.max_step_tokens is None
    assert eager_with_target.step_budget(0) is None


class _StubLMCacheMPConnector:
    """Stand-in for LMCacheMPConnector used in config-translation tests.

    The real connector module hard-imports the optional `lmcache` package
    at module load time, which is not installed in the cpu_test image. This
    test only asserts on the connector *name* and the `extra_config` dict
    produced by `VllmConfig`, never instantiates the connector, so a bare
    placeholder class is sufficient. Not subclassing `SupportsHMA` mirrors
    the real connector's HMA support (it does not support HMA either)."""


@pytest.fixture
def stub_lmcache_mp_connector(monkeypatch):
    """Replace the lazy loader so VllmConfig.__post_init__ does not import
    `lmcache_mp_connector` (and thus `lmcache`) during config tests."""
    monkeypatch.setitem(
        KVConnectorFactory._registry,
        "LMCacheMPConnector",
        lambda: _StubLMCacheMPConnector,
    )


@pytest.mark.parametrize(
    "kv_offloading_backend,kv_offloading_size,tp,pp,expected_backend,expected_bytes",
    [
        ("native", 4.0, 1, 1, "OffloadingConnector", 4.0 * (1 << 30)),
        # bytes per rank: 8.0 GiB / (2 * 2) = 2.0 GiB
        ("native", 8.0, 2, 2, "OffloadingConnector", 8.0 * (1 << 30)),
        # ``lmcache`` backend now defaults to LMCacheMPConnector. The KV
        # storage capacity is owned by the standalone LMCache server, so
        # ``kv_offloading_size`` is intentionally not propagated.
        ("lmcache", 4.0, 1, 1, "LMCacheMPConnector", None),
        ("lmcache", 8.0, 2, 2, "LMCacheMPConnector", None),
        # When kv_offloading_size is None, offloading is disabled (backend is ignored)
        ("native", None, 1, 1, None, None),
    ],
)
def test_kv_connector(
    stub_lmcache_mp_connector,
    kv_offloading_backend,
    kv_offloading_size,
    tp,
    pp,
    expected_backend,
    expected_bytes,
):
    kv_transfer_config = (
        KVTransferConfig(kv_connector_extra_config={"existing_key": "existing_value"})
        if expected_backend is not None
        else None
    )

    vllm_config = VllmConfig(
        cache_config=CacheConfig(
            kv_offloading_backend=kv_offloading_backend,
            kv_offloading_size=kv_offloading_size,
        ),
        kv_transfer_config=kv_transfer_config,
        parallel_config=ParallelConfig(
            tensor_parallel_size=tp, pipeline_parallel_size=pp
        ),
    )

    # No KV transfer config expected
    if expected_backend is None:
        assert vllm_config.kv_transfer_config is expected_backend
        return

    kv_transfer_config = vllm_config.kv_transfer_config
    assert kv_transfer_config is not None
    kv_connector_extra_config = kv_transfer_config.kv_connector_extra_config

    assert kv_transfer_config.kv_connector == expected_backend
    assert kv_transfer_config.kv_role == "kv_both"

    if kv_offloading_backend == "native":
        assert kv_connector_extra_config["cpu_bytes_to_use"] == expected_bytes
        # Existing config should be preserved
        assert kv_connector_extra_config["existing_key"] == "existing_value"
    elif kv_offloading_backend == "lmcache":
        # MP mode does not push lmcache.local_cpu / max_local_cpu_size into
        # extra config (the LMCache server owns capacity). Pre-existing
        # extra config entries are preserved as-is.
        assert "lmcache.local_cpu" not in kv_connector_extra_config
        assert "lmcache.max_local_cpu_size" not in kv_connector_extra_config
        assert kv_connector_extra_config["existing_key"] == "existing_value"


def _build_config(
    *,
    kv_connector: str | None,
    kv_connector_extra_config: dict | None = None,
    enable_sleep_mode: bool = False,
    enable_cumem_allocator: bool = False,
    checkpoint_prepare_on_startup: bool = False,
) -> VllmConfig:
    """Build a VllmConfig that exercises _verify_kv_transfer_compat without
    requiring a real model (avoids HF downloads in CI)."""
    from types import SimpleNamespace

    kv_transfer_config = (
        KVTransferConfig(
            kv_connector=kv_connector,
            kv_role="kv_both",
            kv_connector_extra_config=kv_connector_extra_config or {},
        )
        if kv_connector is not None
        else None
    )
    cfg = VllmConfig.__new__(VllmConfig)
    cfg.kv_transfer_config = kv_transfer_config
    cfg.model_config = SimpleNamespace(
        enable_sleep_mode=enable_sleep_mode,
        enable_cumem_allocator=(enable_cumem_allocator or enable_sleep_mode),
        checkpoint_prepare_on_startup=checkpoint_prepare_on_startup,
    )
    cfg._verify_kv_transfer_compat()
    return cfg


@pytest.mark.parametrize(
    "kv_connector", ["NixlConnector", "MooncakeConnectorV1", "SomeOOTConnector"]
)
@pytest.mark.parametrize("env", ["PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF"])
def test_kv_connector_rejects_expandable_segments(monkeypatch, kv_connector, env):
    """KV connectors that pin KV cache memory (e.g. via ibv_reg_mr) are
    invalidated when expandable_segments lets the CUDA VMM allocator remap
    the underlying physical pages. We can't enumerate every connector that
    does this (especially OOT ones), so reject the combination whenever any
    connector is configured, under either variable torch reads."""
    monkeypatch.delenv("PYTORCH_ALLOC_CONF", raising=False)
    monkeypatch.setenv(env, "max_split_size_mb:512,expandable_segments:True")
    with pytest.raises(ValueError, match="expandable_segments"):
        _build_config(kv_connector=kv_connector)


def test_kv_connector_allows_expandable_segments_with_sleep_mode(monkeypatch):
    """Sleep mode routes KV allocations through CuMemAllocator's pool, which
    auto-disables expandable_segments (see #40812)."""
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    _build_config(kv_connector="MooncakeConnector", enable_sleep_mode=True)


def test_kv_connector_allows_expandable_segments_with_cumem_allocator(
    monkeypatch,
):
    """Manual CuMem allocation must also bypass expandable_segments."""
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    _build_config(kv_connector="NixlConnector", enable_cumem_allocator=True)


@pytest.mark.parametrize(
    ("kv_connector", "extra_config", "env"),
    [
        ("NixlConnector", {"backends": ["LIBFABRIC"]}, None),
        ("NixlPushConnector", {}, None),
        # Push mode, so process checkpoints, which need sleep mode, too.
        ("NixlConnector", {"transfer_mode": "push"}, None),
        ("MooncakeConnector", {"mooncake_protocol": "tcp"}, None),
        ("MooncakeConnector", {}, "MC_USE_TENT"),
    ],
)
def test_sleep_mode_refuses_unsupported_kv_connector(
    monkeypatch, kv_connector, extra_config, env
):
    if env:
        monkeypatch.setenv(env, "1")
    with pytest.raises(ValueError, match=f"^{kv_connector} does not support sleep"):
        _build_config(
            kv_connector=kv_connector,
            kv_connector_extra_config=extra_config,
            enable_sleep_mode=True,
        )


@pytest.mark.parametrize(
    "kv_connector,extra_config,prepare_on_startup,supported",
    [
        ("NixlConnector", None, True, True),
        # UCX state from an agent created before capture breaks the restore.
        ("NixlConnector", None, False, False),
        ("MooncakeConnector", None, True, False),
        (
            "MultiConnector",
            {"connectors": [{"kv_connector": "NixlConnector", "kv_role": "kv_both"}]},
            True,
            False,
        ),
    ],
)
def test_kv_connectors_opt_in_to_process_checkpoints(
    kv_connector, extra_config, prepare_on_startup, supported
):
    """The engine prepares only with connectors whose checkpoint restores."""
    config = _build_config(
        kv_connector=kv_connector,
        kv_connector_extra_config=extra_config,
        enable_sleep_mode=True,
        checkpoint_prepare_on_startup=prepare_on_startup,
    )
    connector_cls = KVConnectorFactory.get_connector_class(config.kv_transfer_config)
    assert connector_cls.supports_checkpoint(config) == supported


def test_mooncake_store_supports_sleep_with_explicit_rdma(monkeypatch, tmp_path):
    """Disabling auto-discovery keeps explicit RDMA despite NVLink overrides."""
    monkeypatch.setitem(sys.modules, "mooncake", None)
    config_path = tmp_path / "mooncake.json"
    config_path.write_text('{"protocol": "rdma", "device_name": "mlx5_0"}')
    monkeypatch.setenv("MOONCAKE_CONFIG_PATH", str(config_path))
    monkeypatch.setenv("MC_MS_AUTO_DISC", "0")
    monkeypatch.delenv("MC_USE_TENT", raising=False)
    monkeypatch.delenv("MC_USE_TEV1", raising=False)
    monkeypatch.setenv("MC_FORCE_MNNVL", "1")
    monkeypatch.setenv("MC_INTRANODE_NVLINK", "1")
    config = KVTransferConfig(kv_connector="MooncakeStoreConnector", kv_role="kv_both")
    connector_cls = KVConnectorFactory.get_connector_class(config)
    assert connector_cls.supports_sleep_mode(config)


def test_kv_connector_allows_other_alloc_conf(monkeypatch):
    """Other PYTORCH_CUDA_ALLOC_CONF values must not be rejected."""
    monkeypatch.setenv(
        "PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:512,expandable_segments:False"
    )
    _build_config(kv_connector="NixlConnector")


def test_no_kv_connector_ignores_expandable_segments(monkeypatch):
    """The expandable_segments check only applies when a KV connector is
    configured."""
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    _build_config(kv_connector=None)


def test_kv_offloading_size_only_uses_native_default():
    """Test that setting only kv_offloading_size enables native offloading."""
    vllm_config = VllmConfig(
        cache_config=CacheConfig(
            kv_offloading_size=4.0,
            # kv_offloading_backend not set, should default to "native"
        ),
    )

    kv_transfer_config = vllm_config.kv_transfer_config
    assert kv_transfer_config is not None
    kv_connector_extra_config = kv_transfer_config.kv_connector_extra_config
    assert kv_transfer_config.kv_connector == "OffloadingConnector"
    assert kv_transfer_config.kv_role == "kv_both"
    assert kv_connector_extra_config["cpu_bytes_to_use"] == 4.0 * (1 << 30)


@pytest.mark.parametrize(
    "mode,expected",
    [(None, "NixlPullConnector"), ("push", "NixlPushConnector"), ("Push", None)],
)
def test_nixl_connector_transfer_mode(mode, expected):
    """Frameworks that only accept "NixlConnector" select push via extra config."""
    ktc = KVTransferConfig(
        kv_connector="NixlConnector",
        kv_role="kv_both",
        kv_connector_extra_config={} if mode is None else {"transfer_mode": mode},
    )
    if expected is None:
        with pytest.raises(ValueError, match="transfer_mode"):
            KVConnectorFactory.get_connector_class(ktc)
    else:
        assert KVConnectorFactory.get_connector_class(ktc).__name__ == expected
