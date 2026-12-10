# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for DP>1 dynamic speculative token sync and wider DSpark K."""

from types import SimpleNamespace

import pytest
import torch

import vllm.v1.worker.gpu.dp_utils as dp_utils
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.spec_decode.dspark.config import DSparkSpeculatorConfig


def _run_dp_sync_ranks(
    monkeypatch: pytest.MonkeyPatch,
    per_rank_inputs: list[dict[str, object]],
    *,
    parallel_config: object | None = None,
    sync_num_spec_tokens_max: bool = False,
) -> list[tuple[BatchExecutionDescriptor, dp_utils.DPSyncState | None]]:
    dp_size = len(per_rank_inputs)
    reduced = torch.zeros(8, dp_size, dtype=torch.int32)
    for rank, inp in enumerate(per_rank_inputs):
        num_tokens = int(inp["num_tokens"])  # type: ignore[call-overload]
        allow_skip = bool(inp.get("allow_skip_drafts", False))
        spec_k = inp.get("num_spec_tokens")
        reduced[0, rank] = num_tokens
        reduced[1, rank] = int(CUDAGraphMode.NONE.value)
        reduced[2, rank] = int(inp.get("uniform_token_count") or 0)  # type: ignore[call-overload]
        reduced[3, rank] = int(inp.get("max_query_len") or -1)  # type: ignore[call-overload]
        reduced[4, rank] = int(bool(inp.get("allow_ubatching", False)))
        reduced[5, rank] = int(inp["num_reqs"])  # type: ignore[call-overload]
        reduced[6, rank] = int(allow_skip)
        reduced[7, rank] = (
            int(spec_k)  # type: ignore[call-overload]
            if num_tokens > 0 and spec_k is not None and not allow_skip
            else -1
        )

    fake_dp_group = SimpleNamespace(
        cpu_all_reduce_=lambda t: t.copy_(reduced),
        dead_dp_ranks=set(),
    )
    monkeypatch.setattr(dp_utils, "get_dp_group", lambda: fake_dp_group)
    monkeypatch.setattr(dp_utils, "should_skip_dp_coordination", lambda: False)

    results: list[tuple[BatchExecutionDescriptor, dp_utils.DPSyncState | None]] = []
    for rank, inp in enumerate(per_rank_inputs):
        num_tokens = int(inp["num_tokens"])  # type: ignore[call-overload]
        num_reqs = int(inp["num_reqs"])  # type: ignore[call-overload]
        desired = BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.NONE,
            num_tokens=num_tokens,
            num_reqs=num_reqs,
        )
        desc, sync = dp_utils.sync_cudagraph_and_dp_padding(
            cudagraph_manager=None,
            desired_batch_desc=desired,
            num_tokens=num_tokens,
            num_reqs=num_reqs,
            uniform_token_count=inp.get("uniform_token_count"),  # type: ignore[arg-type]
            dp_size=dp_size,
            dp_rank=rank,
            max_query_len=inp.get("max_query_len"),  # type: ignore[arg-type]
            parallel_config=parallel_config,  # type: ignore[arg-type]
            allow_ubatching=bool(inp.get("allow_ubatching", False)),
            uniform_decode=bool(inp.get("uniform_decode", False)),
            allow_skip_drafts=bool(inp.get("allow_skip_drafts", False)),
            num_spec_tokens=inp.get("num_spec_tokens"),  # type: ignore[arg-type]
            sync_num_spec_tokens_max=sync_num_spec_tokens_max,
        )
        results.append((desc, sync))
    return results


@pytest.mark.parametrize(
    ("sync_max", "expected_k"),
    [
        (False, 3),  # sync scheduling takes min across active ranks
        (True, 8),  # async scheduling takes max so all placeholders get filled
    ],
)
def test_dp_sync_num_spec_tokens_agrees_and_idle_ranks_abstain(
    monkeypatch: pytest.MonkeyPatch, sync_max: bool, expected_k: int
) -> None:
    per_rank: list[dict[str, object]] = [
        {"num_tokens": 18, "num_reqs": 2, "num_spec_tokens": 8},
        {"num_tokens": 36, "num_reqs": 6, "num_spec_tokens": 5},
        {"num_tokens": 64, "num_reqs": 16, "num_spec_tokens": 3},
        # Idle rank (dummy_run): abstains instead of pulling K down or up.
        {"num_tokens": 0, "num_reqs": 0, "num_spec_tokens": None},
    ]
    results = _run_dp_sync_ranks(
        monkeypatch, per_rank, sync_num_spec_tokens_max=sync_max
    )
    for _, sync in results:
        assert sync is not None
        assert not sync.skip_drafts
        assert sync.num_spec_tokens == expected_k
        assert sync.num_reqs == 16


def test_dp_sync_num_spec_tokens_handles_skip_drafts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    all_skip: list[dict[str, object]] = [
        {
            "num_tokens": 16,
            "num_reqs": 1,
            "allow_skip_drafts": True,
            "num_spec_tokens": 6,
        },
        {
            "num_tokens": 0,
            "num_reqs": 0,
            "allow_skip_drafts": True,
            "num_spec_tokens": None,
        },
    ]
    for _, sync in _run_dp_sync_ranks(monkeypatch, all_skip):
        assert sync is not None
        assert sync.skip_drafts is True
        assert sync.num_spec_tokens == 0

    partial_skip: list[dict[str, object]] = [
        {
            "num_tokens": 16,
            "num_reqs": 1,
            "allow_skip_drafts": True,
            "num_spec_tokens": 3,
        },
        {
            "num_tokens": 14,
            "num_reqs": 2,
            "allow_skip_drafts": False,
            "num_spec_tokens": 6,
        },
    ]
    for _, sync in _run_dp_sync_ranks(monkeypatch, partial_skip):
        assert sync is not None
        assert sync.skip_drafts is False
        assert sync.num_spec_tokens == 6


def test_dp_sync_dbo_uniform_decode_threshold_with_narrowed_k(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Narrowed dynamic K=3 yields uniform_token_count=4 (< full decode_query_len=7).
    # With uniform_decode=True, DBO uses dbo_decode_token_threshold (32) rather than
    # dbo_prefill_token_threshold (256).
    pconf = SimpleNamespace(
        enable_fault_tolerance=False,
        use_ubatching=True,
        num_ubatches=2,
        dbo_prefill_token_threshold=256,
        dbo_decode_token_threshold=32,
    )
    per_rank: list[dict[str, object]] = [
        {
            "num_tokens": 40,
            "num_reqs": 10,
            "uniform_token_count": 4,
            "allow_ubatching": True,
            "uniform_decode": True,
            "num_spec_tokens": 3,
        },
        {
            "num_tokens": 48,
            "num_reqs": 12,
            "uniform_token_count": 4,
            "allow_ubatching": True,
            "uniform_decode": True,
            "num_spec_tokens": 3,
        },
    ]
    results = _run_dp_sync_ranks(monkeypatch, per_rank, parallel_config=pconf)
    for desc, sync in results:
        assert desc.num_ubatches == 2
        assert desc.num_tokens == 48
        assert sync is not None
        assert sync.uniform_token_count == 4
        assert sync.num_spec_tokens == 3


@pytest.mark.parametrize("explicit_k", [6, 7, 8])
def test_dspark_resolve_num_speculative_tokens_allows_wider_k_with_warning(
    caplog: pytest.LogCaptureFixture, explicit_k: int
) -> None:
    spec = SimpleNamespace(
        num_speculative_tokens=explicit_k,
        draft_model_config=SimpleNamespace(
            hf_config=SimpleNamespace(dspark_block_size=5)
        ),
    )
    with caplog.at_level("WARNING"):
        DSparkSpeculatorConfig.resolve_num_speculative_tokens(spec)  # type: ignore[arg-type]
    assert spec.num_speculative_tokens == explicit_k
