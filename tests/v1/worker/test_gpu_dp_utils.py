# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the DP batch-descriptor sync, in particular the AND-reduced
allow_skip_drafts flag that lets speculators skip their draft phase
uniformly across DP ranks."""

from unittest import mock

from vllm.config import ParallelConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu import dp_utils
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor


def _run_sync(local_allow_skip: bool, other_allow_skip: bool) -> bool:
    """Run sync_cudagraph_and_dp_padding as dp rank 0 of 2, with rank 1's
    all_reduce contribution simulated."""

    def fake_all_reduce(tensor):
        tensor[0][1] = 8  # rank 1 num_tokens
        tensor[1][1] = CUDAGraphMode.NONE.value
        tensor[2][1] = 0  # uniform_token_count (0 means None)
        tensor[3][1] = -1  # max_query_len (-1 means None)
        tensor[4][1] = 0  # allow_ubatching
        tensor[5][1] = 2  # rank 1 num_reqs
        tensor[6][1] = int(other_allow_skip)

    desc = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.NONE, num_tokens=4, num_reqs=2
    )
    with mock.patch.object(dp_utils, "get_dp_group") as mock_group:
        mock_group.return_value.cpu_all_reduce_ = fake_all_reduce
        _, sync = dp_utils.sync_cudagraph_and_dp_padding(
            cudagraph_manager=None,
            desired_batch_desc=desc,
            num_tokens=4,
            num_reqs=2,
            uniform_token_count=None,
            dp_size=2,
            dp_rank=0,
            allow_skip_drafts=local_allow_skip,
        )
    assert sync is not None
    return sync.skip_drafts


def test_skip_drafts_requires_all_ranks():
    assert _run_sync(True, True)
    assert not _run_sync(True, False)
    assert not _run_sync(False, True)
    assert not _run_sync(False, False)


def test_dispatch_dp1_returns_no_sync():
    # With a single rank there is no agreement to make; callers fall back to
    # their local allow_skip_drafts value.
    _, sync = dp_utils.dispatch_cg_and_sync_dp(
        cudagraph_manager=None,
        num_reqs=2,
        num_tokens=4,
        uniform_token_count=None,
        dp_size=1,
        dp_rank=0,
        need_eager=True,
        allow_skip_drafts=True,
    )
    assert sync is None


def _dispatch_dp1(num_reqs: int, num_tokens: int, uniform_decode: bool = False):
    desc, sync = dp_utils.dispatch_cg_and_sync_dp(
        cudagraph_manager=None,
        num_reqs=num_reqs,
        num_tokens=num_tokens,
        uniform_token_count=None,
        dp_size=1,
        dp_rank=0,
        need_eager=True,
        parallel_config=ParallelConfig(enable_dbo=True, tensor_parallel_size=2),
        allow_ubatching=True,
        uniform_decode=uniform_decode,
    )
    assert sync is None
    return desc.num_ubatches


def test_dispatch_dp1_microbatches_eager_prefill_batches():
    # A single rank decides alone: no DP handshake.
    assert _dispatch_dp1(num_reqs=2, num_tokens=32768) == 2
    assert _dispatch_dp1(num_reqs=1, num_tokens=32768) == 2
    assert _dispatch_dp1(num_reqs=2, num_tokens=100) == 1
    assert _dispatch_dp1(num_reqs=8, num_tokens=4096, uniform_decode=True) == 1


class _FakeFullAndPiecewiseManager:
    """Minimal stand-in for CudaGraphManager under FULL_AND_PIECEWISE."""

    def __init__(
        self,
        *,
        full_sizes: tuple[int, ...] = (1, 2, 4, 8, 16, 32),
        piecewise_sizes: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512),
        force_full: bool = False,
    ) -> None:
        self.full_sizes = full_sizes
        self.piecewise_sizes = piecewise_sizes
        self.force_full = force_full
        self.calls: list[dict[str, object]] = []

    def dispatch(
        self,
        num_reqs: int,
        num_tokens: int,
        uniform_token_count: int | None = None,
        num_active_loras: int = 0,
        max_query_len: int | None = None,
        num_ubatches: int = 1,
    ) -> BatchExecutionDescriptor:
        self.calls.append(
            {
                "num_reqs": num_reqs,
                "num_tokens": num_tokens,
                "uniform_token_count": uniform_token_count,
                "max_query_len": max_query_len,
                "num_ubatches": num_ubatches,
            }
        )
        if self.force_full:
            return BatchExecutionDescriptor(
                cg_mode=CUDAGraphMode.FULL,
                num_tokens=num_tokens,
                num_reqs=num_reqs,
                uniform_token_count=uniform_token_count,
                max_query_len=max_query_len,
                num_ubatches=num_ubatches,
            )
        if uniform_token_count is not None or max_query_len is not None:
            for s in self.full_sizes:
                if s >= num_tokens:
                    return BatchExecutionDescriptor(
                        cg_mode=CUDAGraphMode.FULL,
                        num_tokens=s,
                        num_reqs=num_reqs,
                        uniform_token_count=uniform_token_count,
                        max_query_len=max_query_len,
                        num_ubatches=num_ubatches,
                    )
        for s in self.piecewise_sizes:
            if s >= num_tokens:
                return BatchExecutionDescriptor(
                    cg_mode=CUDAGraphMode.PIECEWISE,
                    num_tokens=s,
                    num_reqs=num_reqs,
                    num_ubatches=num_ubatches,
                )
        return BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.NONE,
            num_tokens=num_tokens,
            num_reqs=num_reqs,
            num_ubatches=num_ubatches,
        )


def test_dp_sync_piecewise_micro_chunk_does_not_upgrade_and_clears_decode_hints():
    """When one DP rank runs a micro-chunk prefill (PIECEWISE) and another runs
    pure decode (FULL), all ranks agree on PIECEWISE with decode-only hints
    cleared so idle ranks and speculators stay on PIECEWISE."""
    manager = _FakeFullAndPiecewiseManager()

    # Rank 0: micro-chunk prefill (256 tokens, PIECEWISE); Rank 1: pure decode
    # (4 tokens, FULL, uniform_token_count=1, max_query_len=1).
    def fake_all_reduce(tensor):
        tensor[0][1] = 4
        tensor[1][1] = CUDAGraphMode.FULL.value
        tensor[2][1] = 1
        tensor[3][1] = 1
        tensor[4][1] = 0
        tensor[5][1] = 4
        tensor[6][1] = 0

    local_desc = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.PIECEWISE, num_tokens=256, num_reqs=2
    )
    with mock.patch.object(dp_utils, "get_dp_group") as mock_group:
        mock_group.return_value.cpu_all_reduce_ = fake_all_reduce
        synced_desc, sync = dp_utils.sync_cudagraph_and_dp_padding(
            cudagraph_manager=manager,  # type: ignore[arg-type]
            desired_batch_desc=local_desc,
            num_tokens=256,
            num_reqs=2,
            uniform_token_count=None,
            max_query_len=None,
            dp_size=2,
            dp_rank=0,
        )

    assert synced_desc.cg_mode == CUDAGraphMode.PIECEWISE
    assert synced_desc.num_tokens == 256
    assert sync is not None
    assert not sync.eager
    assert sync.uniform_token_count is None
    assert sync.max_query_len is None
    assert manager.calls[-1]["uniform_token_count"] is None
    assert manager.calls[-1]["max_query_len"] is None


def test_dp_sync_piecewise_vote_with_residual_uniform_never_upgrades_to_full():
    """Even when both ranks carry decode hints, a PIECEWISE vote (e.g. from a
    rank-local mode cap) strips decode hints before dispatch and refuses FULL."""
    manager = _FakeFullAndPiecewiseManager()

    def fake_all_reduce(tensor):
        tensor[0][1] = 4
        tensor[1][1] = CUDAGraphMode.FULL.value
        tensor[2][1] = 1
        tensor[3][1] = 1
        tensor[4][1] = 0
        tensor[5][1] = 4
        tensor[6][1] = 0

    local_desc = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.PIECEWISE, num_tokens=4, num_reqs=4
    )
    with mock.patch.object(dp_utils, "get_dp_group") as mock_group:
        mock_group.return_value.cpu_all_reduce_ = fake_all_reduce
        synced_desc, sync = dp_utils.sync_cudagraph_and_dp_padding(
            cudagraph_manager=manager,  # type: ignore[arg-type]
            desired_batch_desc=local_desc,
            num_tokens=4,
            num_reqs=4,
            uniform_token_count=1,
            max_query_len=1,
            dp_size=2,
            dp_rank=0,
        )

    assert synced_desc.cg_mode == CUDAGraphMode.PIECEWISE
    assert manager.calls[-1]["uniform_token_count"] is None
    assert manager.calls[-1]["max_query_len"] is None
    assert sync is not None
    assert sync.uniform_token_count is None
    assert sync.max_query_len is None

    # Defensive guard: if dispatch unexpectedly returns FULL for a PIECEWISE
    # vote, fall back to eager NONE rather than diverging across ranks.
    buggy_manager = _FakeFullAndPiecewiseManager(force_full=True)
    with mock.patch.object(dp_utils, "get_dp_group") as mock_group:
        mock_group.return_value.cpu_all_reduce_ = fake_all_reduce
        fallback_desc, fallback_sync = dp_utils.sync_cudagraph_and_dp_padding(
            cudagraph_manager=buggy_manager,  # type: ignore[arg-type]
            desired_batch_desc=local_desc,
            num_tokens=4,
            num_reqs=4,
            uniform_token_count=1,
            max_query_len=1,
            dp_size=2,
            dp_rank=0,
        )
    assert fallback_desc.cg_mode == CUDAGraphMode.NONE
    assert fallback_sync is not None and fallback_sync.eager


def test_dp_sync_full_overflow_to_piecewise_clears_decode_hints():
    """When all ranks vote FULL but max(num_tokens) exceeds FULL decode capture
    sizes and falls through to PIECEWISE, DPSyncState clears decode hints while
    pure in-range FULL decode keeps them intact."""
    manager = _FakeFullAndPiecewiseManager(
        full_sizes=(4, 8, 16), piecewise_sizes=(4, 8, 16, 64)
    )

    def all_reduce_overflow(tensor):
        tensor[0][1] = 48  # exceeds FULL max=16 -> PIECEWISE(64)
        tensor[1][1] = CUDAGraphMode.FULL.value
        tensor[2][1] = 1
        tensor[3][1] = 1
        tensor[4][1] = 0
        tensor[5][1] = 48
        tensor[6][1] = 0

    local_full = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.FULL,
        num_tokens=4,
        num_reqs=4,
        uniform_token_count=1,
        max_query_len=1,
    )
    with mock.patch.object(dp_utils, "get_dp_group") as mock_group:
        mock_group.return_value.cpu_all_reduce_ = all_reduce_overflow
        desc, sync = dp_utils.sync_cudagraph_and_dp_padding(
            cudagraph_manager=manager,  # type: ignore[arg-type]
            desired_batch_desc=local_full,
            num_tokens=4,
            num_reqs=4,
            uniform_token_count=1,
            max_query_len=1,
            dp_size=2,
            dp_rank=0,
        )
    assert desc.cg_mode == CUDAGraphMode.PIECEWISE
    assert desc.num_tokens == 64
    assert sync is not None
    assert sync.uniform_token_count is None
    assert sync.max_query_len is None

    # Pure decode within FULL capture range stays FULL with decode hints intact.
    def all_reduce_full(tensor):
        tensor[0][1] = 8
        tensor[1][1] = CUDAGraphMode.FULL.value
        tensor[2][1] = 1
        tensor[3][1] = 1
        tensor[4][1] = 0
        tensor[5][1] = 8
        tensor[6][1] = 0

    with mock.patch.object(dp_utils, "get_dp_group") as mock_group:
        mock_group.return_value.cpu_all_reduce_ = all_reduce_full
        full_desc, full_sync = dp_utils.sync_cudagraph_and_dp_padding(
            cudagraph_manager=manager,  # type: ignore[arg-type]
            desired_batch_desc=local_full,
            num_tokens=4,
            num_reqs=4,
            uniform_token_count=1,
            max_query_len=1,
            dp_size=2,
            dp_rank=0,
        )
    assert full_desc.cg_mode == CUDAGraphMode.FULL
    assert full_desc.num_tokens == 8
    assert full_sync is not None
    assert full_sync.uniform_token_count == 1
    assert full_sync.max_query_len == 1


def test_sync_cudagraph_extra_dp_sync_values() -> None:
    """Piggybacked `extra_dp_sync_values` ride inside the single DP
    `cpu_all_reduce_` collective and are returned full-width on `DPSyncState`."""
    manager = _FakeFullAndPiecewiseManager(
        full_sizes=(4, 8), piecewise_sizes=(4, 8, 64)
    )
    seen_shapes: list[tuple[int, ...]] = []

    def fake_all_reduce(tensor) -> None:
        seen_shapes.append(tuple(tensor.shape))
        tensor[0][1] = 12
        tensor[1][1] = CUDAGraphMode.NONE.value
        tensor[2][1] = 0
        tensor[3][1] = 12
        tensor[4][1] = 0
        tensor[5][1] = 1
        tensor[6][1] = 0
        tensor[7][1] = -1
        # Peer rank 1 votes boundary-skip rows 8..16.
        peer_extra = [1, 0, 1, 12, 0, 1, 0, 0, 0]
        for idx, val in enumerate(peer_extra):
            tensor[8 + idx][1] = val

    local_extra = [0, 1, 4, 4, 0, 4, 1, 1, 0]
    local_full = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.FULL,
        num_tokens=4,
        num_reqs=4,
        uniform_token_count=1,
        max_query_len=1,
    )
    with mock.patch.object(dp_utils, "get_dp_group") as mock_group:
        mock_group.return_value.cpu_all_reduce_ = fake_all_reduce
        desc, sync = dp_utils.sync_cudagraph_and_dp_padding(
            cudagraph_manager=manager,  # type: ignore[arg-type]
            desired_batch_desc=local_full,
            num_tokens=4,
            num_reqs=4,
            uniform_token_count=1,
            max_query_len=1,
            dp_size=2,
            dp_rank=0,
            extra_dp_sync_values=local_extra,
        )
    assert seen_shapes == [(17, 2)]
    assert desc.cg_mode == CUDAGraphMode.NONE
    assert sync is not None
    assert sync.extra_dp_sync is not None
    assert sync.extra_dp_sync.shape == (9, 2)
    assert sync.extra_dp_sync[:, 0].tolist() == local_extra
    assert sync.extra_dp_sync[:, 1].tolist() == [1, 0, 1, 12, 0, 1, 0, 0, 0]


def test_dp_piecewise_skew_gate_downgrades_deterministically(monkeypatch) -> None:
    """Skewed DP PIECEWISE steps with max_tokens > skew_min and excessive
    padded/real ratio downgrade to eager NONE identically across all DP ranks
    with zero extra collectives, while balanced/small/FULL/disabled steps stay
    on CUDA graphs."""
    from vllm import envs
    from vllm.envs_compile_factors import NOT_COMPILE_FACTORS

    assert "VLLM_DP_PIECEWISE_SKEW_MIN_TOKENS" in NOT_COMPILE_FACTORS
    assert "VLLM_DP_PIECEWISE_MAX_PAD_RATIO" in NOT_COMPILE_FACTORS
    monkeypatch.delenv("VLLM_DP_PIECEWISE_SKEW_MIN_TOKENS", raising=False)
    monkeypatch.delenv("VLLM_DP_PIECEWISE_MAX_PAD_RATIO", raising=False)
    assert envs.VLLM_DP_PIECEWISE_SKEW_MIN_TOKENS == 512
    assert envs.VLLM_DP_PIECEWISE_MAX_PAD_RATIO == 1.5

    manager = _FakeFullAndPiecewiseManager(
        full_sizes=(1, 4, 8, 16),
        piecewise_sizes=(16, 64, 256, 512, 1024, 2048),
    )

    def _run_all_ranks(
        per_rank_tokens: list[int],
        per_rank_modes: list[CUDAGraphMode],
        *,
        full_hints: bool = False,
    ) -> list[tuple[BatchExecutionDescriptor, dp_utils.DPSyncState, int]]:
        dp_size = len(per_rank_tokens)
        results = []
        for rank in range(dp_size):
            collectives = 0

            def _fake_ar(tensor, _rank=rank):
                nonlocal collectives
                collectives += 1
                for r in range(dp_size):
                    if r == _rank:
                        continue
                    tensor[0][r] = per_rank_tokens[r]
                    tensor[1][r] = per_rank_modes[r].value
                    tensor[2][r] = 1 if full_hints else 0
                    tensor[3][r] = 1 if full_hints else -1
                    tensor[4][r] = 0
                    tensor[5][r] = max(1, per_rank_tokens[r] // 16)
                    tensor[6][r] = 0
                    tensor[7][r] = -1

            local_reqs = max(1, per_rank_tokens[rank] // 16)
            desired = BatchExecutionDescriptor(
                cg_mode=per_rank_modes[rank],
                num_tokens=per_rank_tokens[rank],
                num_reqs=local_reqs,
                uniform_token_count=1 if full_hints else None,
                max_query_len=1 if full_hints else None,
            )
            with mock.patch.object(dp_utils, "get_dp_group") as mock_group:
                mock_group.return_value.cpu_all_reduce_ = _fake_ar
                desc, sync = dp_utils.sync_cudagraph_and_dp_padding(
                    cudagraph_manager=manager,  # type: ignore[arg-type]
                    desired_batch_desc=desired,
                    num_tokens=per_rank_tokens[rank],
                    num_reqs=local_reqs,
                    uniform_token_count=1 if full_hints else None,
                    max_query_len=1 if full_hints else None,
                    dp_size=dp_size,
                    dp_rank=rank,
                )
            assert sync is not None
            results.append((desc, sync, collectives))
        return results

    # 1. Skewed PIECEWISE: [1024, 16, 16, 16] -> max=1024 > 512,
    #    1024*4=4096 > 1072*1.5=1608 -> all 4 ranks downgrade to NONE with local counts.
    skewed_tokens = [1024, 16, 16, 16]
    skewed_modes = [
        CUDAGraphMode.PIECEWISE,
        CUDAGraphMode.FULL,
        CUDAGraphMode.FULL,
        CUDAGraphMode.FULL,
    ]
    out = _run_all_ranks(skewed_tokens, skewed_modes)
    for r, (desc, sync, n_coll) in enumerate(out):
        assert n_coll == 1
        assert desc.cg_mode == CUDAGraphMode.NONE
        assert desc.num_tokens == skewed_tokens[r]
        assert desc.num_reqs == max(1, skewed_tokens[r] // 16)
        assert sync.eager is True
        assert sync.num_tokens_across_dp.tolist() == skewed_tokens

    # 2. Balanced PIECEWISE: [1024, 1024, 1024, 1024] -> ratio 1.0 <= 1.5 -> PIECEWISE.
    bal_out = _run_all_ranks([1024, 1024, 1024, 1024], [CUDAGraphMode.PIECEWISE] * 4)
    for desc, sync, _ in bal_out:
        assert desc.cg_mode == CUDAGraphMode.PIECEWISE
        assert desc.num_tokens == 1024
        assert sync.eager is False

    # 3. At/below skew_min=512: [512, 16, 16, 16] -> stays PIECEWISE.
    small_out = _run_all_ranks([512, 16, 16, 16], skewed_modes)
    for desc, sync, _ in small_out:
        assert desc.cg_mode == CUDAGraphMode.PIECEWISE
        assert desc.num_tokens == 512
        assert sync.eager is False

    # 4. Disabled via skew_min=0 or max_pad_ratio<=0 -> stays PIECEWISE.
    monkeypatch.setenv("VLLM_DP_PIECEWISE_SKEW_MIN_TOKENS", "0")
    for desc, _, _ in _run_all_ranks(skewed_tokens, skewed_modes):
        assert desc.cg_mode == CUDAGraphMode.PIECEWISE
    monkeypatch.setenv("VLLM_DP_PIECEWISE_SKEW_MIN_TOKENS", "512")
    monkeypatch.setenv("VLLM_DP_PIECEWISE_MAX_PAD_RATIO", "0")
    for desc, _, _ in _run_all_ranks(skewed_tokens, skewed_modes):
        assert desc.cg_mode == CUDAGraphMode.PIECEWISE
    monkeypatch.setenv("VLLM_DP_PIECEWISE_MAX_PAD_RATIO", "1.5")

    # 5. FULL mode is never downgraded by the PIECEWISE skew gate.
    full_out = _run_all_ranks([16, 1, 1, 1], [CUDAGraphMode.FULL] * 4, full_hints=True)
    for desc, sync, _ in full_out:
        assert desc.cg_mode == CUDAGraphMode.FULL
        assert desc.num_tokens == 16
        assert sync.eager is False
