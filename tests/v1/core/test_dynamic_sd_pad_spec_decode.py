# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for `pad_spec_decode` compatibility with `dynamic_sd_lookup` ladders."""

from types import SimpleNamespace

import pytest

from vllm.v1.core.sched.scheduler import Scheduler


def _make_stub_scheduler(
    *,
    num_spec_tokens: int = 4,
    dynamic_sd_lookup: list[int] | None = None,
    dynamic_spec_controller: object | None = None,
) -> Scheduler:
    sched = object.__new__(Scheduler)
    sched.num_spec_tokens = num_spec_tokens
    sched.dynamic_sd_lookup = dynamic_sd_lookup
    sched.dynamic_spec_controller = dynamic_spec_controller
    return sched


def _req(req_id: str) -> SimpleNamespace:
    return SimpleNamespace(request_id=req_id)


@pytest.mark.parametrize("k", [4, 3, 2])
def test_dynamic_sd_lookup_pads_to_uniform_running_k(k: int):
    """Under a dynamic ladder, a 1-token NIXL handoff matches the step's
    uniform running draft count `K` (4 / 3 / 2)."""
    sched = _make_stub_scheduler(
        num_spec_tokens=4,
        dynamic_sd_lookup=[4] * 13 + [3] * 20 + [2] * 128,
    )
    running = [_req("r0"), _req("r1")]
    num_scheduled = {"r0": 1 + k, "r1": 1 + k}
    spec_tokens = {"r0": [10] * k, "r1": [20] * k}

    assert (
        sched._resolve_pad_spec_tokens(running, [], num_scheduled, spec_tokens) == k
    )

    # A second waiting 1-token handoff in the same step sees the first padded
    # waiting request and still receives the same uniform `k`.
    first_new = _req("w0")
    num_scheduled["w0"] = 1 + k
    spec_tokens["w0"] = [-1] * k
    assert (
        sched._resolve_pad_spec_tokens(
            running, [first_new], num_scheduled, spec_tokens
        )
        == k
    )


def test_dynamic_sd_lookup_empty_running_does_not_pad():
    """When no running requests are scheduled, a lone waiting 1-token handoff
    runs `q=1` directly without placeholder draft padding."""
    sched = _make_stub_scheduler(
        num_spec_tokens=4,
        dynamic_sd_lookup=[4] * 13 + [3] * 20,
    )
    assert sched._resolve_pad_spec_tokens([], [], {}, {}) == 0


def test_dynamic_sd_lookup_mixed_or_zero_running_does_not_pad():
    """Mixed draft counts, zero-draft running decodes, non-uniform running
    requests, or an earlier unpadded waiting prefill safely disable padding."""
    sched = _make_stub_scheduler(
        num_spec_tokens=4,
        dynamic_sd_lookup=[4] * 13 + [3] * 20 + [2] * 128,
    )

    # Mixed K across running requests (K=4 and K=3).
    assert (
        sched._resolve_pad_spec_tokens(
            [_req("r0"), _req("r1")],
            [],
            {"r0": 5, "r1": 4},
            {"r0": [1, 2, 3, 4], "r1": [5, 6, 7]},
        )
        == 0
    )

    # Running decode with 0 draft tokens.
    assert (
        sched._resolve_pad_spec_tokens(
            [_req("r0")],
            [],
            {"r0": 1},
            {},
        )
        == 0
    )

    # Running request whose scheduled token count doesn't equal 1 + k.
    assert (
        sched._resolve_pad_spec_tokens(
            [_req("r0")],
            [],
            {"r0": 6},
            {"r0": [1, 2, 3]},
        )
        == 0
    )

    # Earlier waiting request in the same step was a multi-token prefill.
    assert (
        sched._resolve_pad_spec_tokens(
            [_req("r0")],
            [_req("w_prefill")],
            {"r0": 4, "w_prefill": 128},
            {"r0": [1, 2, 3]},
        )
        == 0
    )


def test_static_spec_decode_preserves_original_behavior():
    """With `dynamic_sd_lookup is None`, static spec decode keeps returning
    `self.num_spec_tokens` regardless of running batch state."""
    sched = _make_stub_scheduler(num_spec_tokens=4, dynamic_sd_lookup=None)

    # Empty running batch (e.g. cached/handoff 1-token prompt with num_computed > 0).
    assert sched._resolve_pad_spec_tokens([], [], {}, {}) == 4
    # Running batch with arbitrary state.
    assert sched._resolve_pad_spec_tokens([_req("r0")], [], {"r0": 1}, {}) == 4
    # Spec decode disabled.
    sched_off = _make_stub_scheduler(num_spec_tokens=0, dynamic_sd_lookup=None)
    assert sched_off._resolve_pad_spec_tokens([], [], {}, {}) == 0
    # Dynamic spec controller active -> still disabled.
    sched_ctrl = _make_stub_scheduler(
        num_spec_tokens=4, dynamic_spec_controller=object()
    )
    assert (
        sched_ctrl._resolve_pad_spec_tokens(
            [_req("r0")], [], {"r0": 5}, {"r0": [1, 2, 3, 4]}
        )
        == 0
    )


def test_schedule_end_to_end_dynamic_sd_lookup_pad_spec_decode():
    """End-to-end `Scheduler.schedule()` test with `dynamic_sd_lookup` and a
    1-token cached/handoff waiting request across K=4/3/2 and Mamba split."""
    from tests.v1.core.utils import create_requests, create_scheduler
    from vllm.v1.outputs import ModelRunnerOutput

    def _run_case(
        num_running: int,
        expected_k: int,
        ladder: list[tuple[int, int, int]] | None,
        *,
        mamba_aligned: bool = False,
    ) -> None:
        scheduler = create_scheduler(
            max_num_seqs=64,
            max_num_batched_tokens=1024,
            enable_prefix_caching=True,
            block_size=16,
            num_speculative_tokens=4,
            num_speculative_tokens_per_batch_size=ladder,
        )
        if mamba_aligned:
            # Exercise the `need_mamba_block_aligned_split` path (L2270) with
            # `pad_spec_tokens != self.num_spec_tokens`.
            scheduler.need_mamba_block_aligned_split = True
            scheduler._mamba_block_aligned_split = (  # type: ignore[method-assign]
                lambda _req, num_new_tokens, *_args, **_kwargs: num_new_tokens
            )

        # Warm prefix cache with 32 identical prompt tokens so the incoming
        # 33-token waiting request hits 32 cached tokens and has 1 new token
        # (matching a 1-token NIXL handoff with num_computed_tokens > 0).
        seed_req = create_requests(
            num_requests=1, num_tokens=32, same_prompt=True, max_tokens=10
        )[0]
        seed_req.request_id = "seed"
        scheduler.add_request(seed_req)
        out = scheduler.schedule()
        scheduler.update_from_output(
            out,
            ModelRunnerOutput(
                req_ids=["seed"],
                sampled_token_ids=[[1]],
                logprobs=None,
                prompt_logprobs_dict={},
                pooler_output=[None],
            ),
        )
        scheduler.finish_requests(["seed"], seed_req.status.FINISHED_STOPPED)

        # Admit `num_running` distinct decode requests and advance them into
        # uniform decode with `expected_k` draft tokens each.
        running_reqs = create_requests(
            num_requests=num_running, num_tokens=16, same_prompt=False, max_tokens=20
        )
        for i, req in enumerate(running_reqs):
            req.request_id = f"run_{i}"
            scheduler.add_request(req)

        if num_running > 0:
            prefill_out = scheduler.schedule()
            req_ids = list(prefill_out.num_scheduled_tokens.keys())
            scheduler.update_from_output(
                prefill_out,
                ModelRunnerOutput(
                    req_ids=req_ids,
                    sampled_token_ids=[[42] for _ in req_ids],
                    logprobs=None,
                    prompt_logprobs_dict={},
                    pooler_output=[None for _ in req_ids],
                ),
            )
            for req in running_reqs:
                req.spec_token_ids = [99] * expected_k

        # Add a waiting request with 32 cached prefix tokens + 1 new token.
        handoff = create_requests(
            num_requests=1, num_tokens=33, same_prompt=True, max_tokens=10
        )[0]
        handoff.request_id = "handoff"
        scheduler.add_request(handoff)

        step_out = scheduler.schedule()
        if expected_k > 0 and (num_running > 0 or ladder is None):
            assert step_out.num_scheduled_tokens["handoff"] == 1 + expected_k
            assert step_out.scheduled_spec_decode_tokens["handoff"] == (
                [-1] * expected_k
            )
            for req in running_reqs:
                assert step_out.num_scheduled_tokens[req.request_id] == 1 + expected_k
        else:
            assert step_out.num_scheduled_tokens["handoff"] == 1
            assert "handoff" not in step_out.scheduled_spec_decode_tokens

    ladder = [(1, 2, 4), (3, 4, 3), (5, 16, 2)]
    # (a) dynamic_sd_lookup with running K=4, K=3, K=2 (+ Mamba alignment on K=3/K=2)
    _run_case(num_running=2, expected_k=4, ladder=ladder)
    _run_case(num_running=3, expected_k=3, ladder=ladder, mamba_aligned=True)
    _run_case(num_running=5, expected_k=2, ladder=ladder, mamba_aligned=True)
    # (b) dynamic_sd_lookup with empty running -> unpadded q=1
    _run_case(num_running=0, expected_k=0, ladder=ladder)
    # (d) static spec decode (dynamic_sd_lookup is None) -> empty running still pads K=4
    _run_case(num_running=0, expected_k=4, ladder=None)
