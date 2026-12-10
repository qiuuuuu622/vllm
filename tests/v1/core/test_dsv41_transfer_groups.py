# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch

from tests.v1.core.utils import new_kv_cache_group, new_kv_cache_spec
from vllm.v1.core.dsv41_transfer_groups import (
    apply_dsv41_encoder_only_transfer_profile,
    apply_dsv41_exact_yoco_transfer_profile,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    HiddenStateCacheSpec,
    KVCacheConfig,
)


@pytest.mark.skip_global_cleanup
def test_dsv41_encoder_only_profile_transfers_global_encoder_swa_and_boundary():

    global_group = new_kv_cache_group(
        [
            "language_model.model.layers.2.attn",
            "language_model.model.layers.2.attn.indexer.k_cache",
            "language_model.model.layers.20.attn",
            "language_model.model.layers.20.attn.indexer.k_cache",
        ],
        new_kv_cache_spec(),
    )
    encoder_swa_group = new_kv_cache_group(
        [f"language_model.model.layers.{i}.attn.swa_cache" for i in range(20)],
        SlidingWindowManager.layer_config(
            AttentionSpec(
                block_size=32,
                num_kv_heads=1,
                head_size=64,
                dtype=torch.float32,
            ),
            sliding_window=128,
            extra_retained_tokens=1,
            bounded_replay=True,
            transfer_partition="encoder_swa",
        ),
    )
    decoder_swa_group = new_kv_cache_group(
        [f"language_model.model.layers.{i}.attn.swa_cache" for i in range(20, 40)],
        SlidingWindowManager.layer_config(
            AttentionSpec(
                block_size=32,
                num_kv_heads=1,
                head_size=64,
                dtype=torch.float32,
            ),
            sliding_window=128,
            extra_retained_tokens=1,
            bounded_replay=True,
            transfer_partition="decoder_swa",
        ),
    )
    boundary_group = new_kv_cache_group(
        ["language_model.model.layers.20.boundary_cache"],
        SlidingWindowManager.layer_config(
            HiddenStateCacheSpec(
                block_size=8,
                num_kv_heads=1,
                max_tp_shards=8,
                head_size=5136,
                dtype=torch.uint8,
            ),
            sliding_window=128,
            extra_retained_tokens=1,
            rebuilt_by_replay=True,
            transfer_partition="encoder_boundary",
        ),
    )
    continuation_group = new_kv_cache_group(
        ["language_model.model.layers.2.attn.compressor.state_cache"],
        CircularBufferManager.layer_config(
            AttentionSpec(
                block_size=8,
                num_kv_heads=1,
                head_size=64,
                head_size_v=0,
                dtype=torch.float32,
            )
        ),
    )
    draft_group = new_kv_cache_group(
        ["language_model.speculator.layers.0.attn"], new_kv_cache_spec()
    )
    groups = [
        global_group,
        encoder_swa_group,
        decoder_swa_group,
        boundary_group,
        continuation_group,
        draft_group,
    ]

    apply_dsv41_encoder_only_transfer_profile(groups, (2, 20), (2, 20))

    assert [group.enable_kv_transfer for group in groups] == [
        True,  # Global Main-KV + Indexer-K
        True,  # L0..19 SWA
        False,  # L20..39 D-local SWA
        True,  # L20 boundary h_20
        True,  # L2 encoder compressor continuation ring
        False,  # DSpark draft
    ]
    # MooncakeStoreConnector selects prefix_cacheable_group_ids, which contains
    # ONLY the global Main-KV/Indexer-K group (zero L2 pollution from L0..19 SWA,
    # compressor continuation rings, or boundary h_20!).
    config = KVCacheConfig(num_blocks=4, kv_cache_tensors=[], kv_cache_groups=groups)
    assert config.transfer_group_ids == (0, 1, 3, 4)
    assert config.prefix_cacheable_group_ids == (0,)


@pytest.mark.skip_global_cleanup
def test_dsv41_encoder_only_profile_rejects_missing_or_mixed_global_state():

    global_name = "model.layers.20.attn"
    index_name = "model.layers.20.attn.indexer.k_cache"
    with pytest.raises(ValueError, match="missing required global cache groups"):
        apply_dsv41_encoder_only_transfer_profile(
            [new_kv_cache_group([global_name], new_kv_cache_spec())], (20,), (20,)
        )

    with pytest.raises(ValueError, match="do not mix with local state"):
        apply_dsv41_encoder_only_transfer_profile(
            [
                new_kv_cache_group(
                    [global_name, index_name, "draft.layers.0.attn"],
                    new_kv_cache_spec(),
                )
            ],
            (20,),
            (20,),
        )

    # Mixing L0..19 SWA with L20..39 SWA in one group must fail closed.
    with pytest.raises(ValueError, match="separate from decoder-local SWA"):
        apply_dsv41_encoder_only_transfer_profile(
            [
                new_kv_cache_group([global_name, index_name], new_kv_cache_spec()),
                new_kv_cache_group(
                    [
                        "model.layers.0.attn.swa_cache",
                        "model.layers.20.attn.swa_cache",
                    ],
                    SlidingWindowManager.layer_config(
                        AttentionSpec(
                            block_size=32,
                            num_kv_heads=1,
                            head_size=64,
                            dtype=torch.float32,
                        ),
                        sliding_window=128,
                        bounded_replay=True,
                    ),
                ),
            ],
            (20,),
            (20,),
        )

    # Missing boundary cache group must fail closed.
    with pytest.raises(ValueError, match="missing required boundary cache"):
        apply_dsv41_encoder_only_transfer_profile(
            [
                new_kv_cache_group([global_name, index_name], new_kv_cache_spec()),
                new_kv_cache_group(
                    [f"model.layers.{i}.attn.swa_cache" for i in range(20)],
                    SlidingWindowManager.layer_config(
                        AttentionSpec(
                            block_size=32,
                            num_kv_heads=1,
                            head_size=64,
                            dtype=torch.float32,
                        ),
                        sliding_window=128,
                        bounded_replay=True,
                        transfer_partition="encoder_swa",
                    ),
                ),
            ],
            (20,),
            (20,),
        )

    # Boundary cache must be non-prefix-cacheable HiddenStateCacheSpec.
    with pytest.raises(ValueError, match="HiddenStateCacheSpec"):
        apply_dsv41_encoder_only_transfer_profile(
            [
                new_kv_cache_group([global_name, index_name], new_kv_cache_spec()),
                new_kv_cache_group(
                    [f"model.layers.{i}.attn.swa_cache" for i in range(20)],
                    SlidingWindowManager.layer_config(
                        AttentionSpec(
                            block_size=32,
                            num_kv_heads=1,
                            head_size=64,
                            dtype=torch.float32,
                        ),
                        sliding_window=128,
                        bounded_replay=True,
                        transfer_partition="encoder_swa",
                    ),
                ),
                new_kv_cache_group(
                    ["model.layers.20.boundary_cache"],
                    SlidingWindowManager.layer_config(
                        AttentionSpec(
                            block_size=8,
                            num_kv_heads=1,
                            head_size=64,
                            dtype=torch.uint8,
                        ),
                        sliding_window=128,
                        rebuilt_by_replay=True,
                    ),
                ),
            ],
            (20,),
            (20,),
        )
    # Sanity: valid HiddenStateCacheSpec passes.
    valid_boundary = new_kv_cache_group(
        ["model.layers.20.boundary_cache"],
        SlidingWindowManager.layer_config(
            HiddenStateCacheSpec(
                block_size=8,
                num_kv_heads=1,
                max_tp_shards=8,
                head_size=5136,
                dtype=torch.uint8,
            ),
            sliding_window=128,
            extra_retained_tokens=1,
            rebuilt_by_replay=True,
            transfer_partition="encoder_boundary",
        ),
    )
    apply_dsv41_encoder_only_transfer_profile(
        [
            new_kv_cache_group([global_name, index_name], new_kv_cache_spec()),
            new_kv_cache_group(
                [f"model.layers.{i}.attn.swa_cache" for i in range(20)],
                SlidingWindowManager.layer_config(
                    AttentionSpec(
                        block_size=32,
                        num_kv_heads=1,
                        head_size=64,
                        dtype=torch.float32,
                    ),
                    sliding_window=128,
                    extra_retained_tokens=1,
                    bounded_replay=True,
                    transfer_partition="encoder_swa",
                ),
            ),
            valid_boundary,
        ],
        (20,),
        (20,),
    )
    assert valid_boundary.enable_kv_transfer is True
    assert valid_boundary.prefix_cacheable is False

    # When compress_ratios declares ratio>1 encoder-side kv sources, missing
    # compressor continuation rings must fail closed.
    compress_ratios = [0, 0] + [2] * 18 + [1] * 20
    with pytest.raises(
        ValueError, match="missing required encoder compressor continuation rings"
    ):
        apply_dsv41_encoder_only_transfer_profile(
            [
                new_kv_cache_group(
                    [
                        "model.layers.2.attn",
                        "model.layers.2.attn.indexer.k_cache",
                        global_name,
                        index_name,
                    ],
                    new_kv_cache_spec(),
                ),
                new_kv_cache_group(
                    [f"model.layers.{i}.attn.swa_cache" for i in range(20)],
                    SlidingWindowManager.layer_config(
                        AttentionSpec(
                            block_size=32,
                            num_kv_heads=1,
                            head_size=64,
                            dtype=torch.float32,
                        ),
                        sliding_window=128,
                        extra_retained_tokens=1,
                        bounded_replay=True,
                        transfer_partition="encoder_swa",
                    ),
                ),
                valid_boundary,
            ],
            (2, 20),
            (2, 20),
            compress_ratios,
        )


def _swa_group(names: list[str]):
    return new_kv_cache_group(
        names,
        SlidingWindowManager.layer_config(
            AttentionSpec(
                block_size=32, num_kv_heads=1, head_size=64, dtype=torch.float32
            ),
            sliding_window=128,
            bounded_replay=True,
        ),
    )


@pytest.mark.skip_global_cleanup
def test_dsv41_exact_yoco_profile_transfers_global_target_and_draft_swa():
    prefix = "language_model.model.layers"
    global_group = new_kv_cache_group(
        [f"{prefix}.{i}.attn{s}" for i in (2, 20) for s in ("", ".indexer.k_cache")],
        new_kv_cache_spec(),
    )
    target_swa = _swa_group([f"{prefix}.{i}.attn.swa_cache" for i in range(40)])
    draft_swa = _swa_group([f"{prefix}.{i}.attn.swa_cache" for i in range(40, 43)])
    ring = new_kv_cache_group(
        [f"{prefix}.2.attn.compressor.state_cache"],
        CircularBufferManager.layer_config(
            AttentionSpec(
                block_size=8,
                num_kv_heads=1,
                head_size=64,
                head_size_v=0,
                dtype=torch.float32,
            )
        ),
    )
    draft_attn = new_kv_cache_group(
        ["language_model.speculator.layers.0.attn"], new_kv_cache_spec()
    )
    groups = [global_group, target_swa, draft_swa, ring, draft_attn]
    compress_ratios = [4] * 40

    apply_dsv41_exact_yoco_transfer_profile(
        groups, (2, 20), (2, 20), 40, compress_ratios, expect_draft_swa=True
    )

    assert [group.enable_kv_transfer for group in groups] == [
        True,
        True,
        True,
        True,
        False,
    ]
    config = KVCacheConfig(num_blocks=4, kv_cache_tensors=[], kv_cache_groups=groups)
    assert config.prefix_cacheable_group_ids == (0,)

    with pytest.raises(ValueError, match="missing required draft SWA"):
        apply_dsv41_exact_yoco_transfer_profile(
            [global_group, target_swa, ring, draft_attn],
            (2, 20),
            (2, 20),
            40,
            compress_ratios,
            expect_draft_swa=True,
        )
    mixed = _swa_group([f"{prefix}.{i}.attn.swa_cache" for i in range(43)])
    with pytest.raises(ValueError, match="stay in separate KV cache groups"):
        apply_dsv41_exact_yoco_transfer_profile(
            [global_group, mixed, ring], (2, 20), (2, 20), 40, compress_ratios
        )
    boundary = new_kv_cache_group(
        [f"{prefix}.20.boundary_cache"],
        SlidingWindowManager.layer_config(
            HiddenStateCacheSpec(
                block_size=8,
                num_kv_heads=1,
                max_tp_shards=8,
                head_size=5136,
                dtype=torch.uint8,
            ),
            sliding_window=128,
        ),
    )
    with pytest.raises(ValueError, match="does not use HiddenStateCacheSpec"):
        apply_dsv41_exact_yoco_transfer_profile(
            [global_group, target_swa, boundary], (2, 20), (2, 20), 40
        )
