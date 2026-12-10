# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Block pairing of DeepSeek-V4.1 encoder-only and exact-YOCO NIXL pulls."""

import pytest

from tests.v1.kv_connector.unit.test_nixl_desc_geometry import (
    _PP_DRAFT_LAYER,
    _PP_TARGET_LAYERS,
    _expected_page_pairs,
    _make_pp_attn_worker,
    _pull_page_pairs,
)
from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    NixlConnectorMetadata,
)

# The target layers' full-attention group, then the draft's sliding window.
LAYERS = [*_PP_TARGET_LAYERS, _PP_DRAFT_LAYER]
HANDOFFS = ["uses_dsv41_encoder_only_handoff", "uses_dsv41_exact_yoco_handoff"]


def _pull(monkeypatch, handoff, local_block_ids, remote_block_ids, num_computed):
    decode = _make_pp_attn_worker("decode", LAYERS)
    stages = [_make_pp_attn_worker("prefill", LAYERS)]
    monkeypatch.setattr(VllmConfig, handoff, property(lambda _: True))
    add = NixlConnectorMetadata.add_new_req_to_recv
    monkeypatch.setattr(
        NixlConnectorMetadata,
        "add_new_req_to_recv",
        lambda self, *args, **kwargs: add(
            self, *args, local_num_computed_blocks=num_computed, **kwargs
        ),
    )
    pairs = _pull_page_pairs(
        decode, stages, local_block_ids, remote_block_ids, remote_num_tokens=13
    )
    return decode, stages, pairs


@pytest.mark.cpu_test
@pytest.mark.parametrize("handoff", HANDOFFS)
def test_handoff_pairs_from_the_prefix_hit_and_the_window_tail(monkeypatch, handoff):
    """D holds P's first target block in its prefix cache and dropped P's
    partial last one: its two uncached target blocks read P's second and
    third, and its window block reads P's last."""
    local = ([2, 3], [3])
    decode, stages, pairs = _pull(
        monkeypatch, handoff, local, ([6, 5, 7, 1], [4, 6]), num_computed=(1, 0)
    )
    assert pairs == _expected_page_pairs(decode, stages, local, ([5, 7], [6]))


@pytest.mark.cpu_test
def test_handoff_rejects_a_producer_short_of_the_uncached_blocks(monkeypatch):
    with pytest.raises(ValueError, match="do not cover"):
        _pull(monkeypatch, HANDOFFS[0], ([2, 3], [3]), ([6, 5], [4, 6]), (1, 0))
