# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Warmup launches widen to every alignment and integer class a live batch can
move a kernel's arguments to."""

import pytest
import torch

from vllm.model_executor.warmup.triton_specialization_warmup import (
    _MAX_COMBINATIONS,
    TritonLaunchRecorder,
    _combinations,
    merge_varying,
    specialization_jobs,
)
from vllm.triton_utils import HAS_TRITON, tl, triton

pytestmark = pytest.mark.skipif(not HAS_TRITON, reason="needs Triton")

if HAS_TRITON:

    @triton.jit(do_not_specialize=["rows"])
    def _kernel(view_ptr, base_ptr, num_tokens, rows, BLOCK: tl.constexpr):
        pass


def _jobs(*launches: tuple[tuple, dict]) -> list[dict]:
    recorder = TritonLaunchRecorder()
    for args, kwargs in launches:
        recorder._record(_kernel, args, kwargs)
    return [kwargs for _, kwargs in specialization_jobs(recorder._launches)]


def test_varying_views_and_sizes_compile_every_class():
    buffer = torch.zeros(64, dtype=torch.int64)
    jobs = _jobs(
        ((buffer[1:], buffer, 5, 3), {"BLOCK": 32}),
        ((buffer[2:], buffer, 7, 4), {"BLOCK": 32}),
    )
    assert {(job["view_ptr"].aligned, job["num_tokens"]) for job in jobs} == {
        (aligned, rep) for aligned in (True, False) for rep in (1, 16, 2)
    }
    # Pointers seen aligned only, constexprs and unspecialized ints stay put.
    assert all(job["base_ptr"].aligned for job in jobs)
    assert {(job["BLOCK"], job["rows"]) for job in jobs} == {(32, 3), (32, 4)}


def test_jobs_keep_the_launch_option_order():
    """Triton's kernel cache key holds the launch options in call order."""
    buffer = torch.zeros(64, dtype=torch.int64)
    jobs = _jobs(
        ((buffer[1:], buffer, 5, 3), {"BLOCK": 32, "num_warps": 4, "launch_pdl": False})
    )
    assert jobs
    for job in jobs:
        names = list(job)
        assert names.index("num_warps") < names.index("launch_pdl")


def test_classes_other_ranks_saw_compile_here():
    """The first token shard starts at offset 0: its rank never sees the views
    move that the other ranks' shards do."""
    buffer = torch.zeros(64, dtype=torch.int64)
    first, other = TritonLaunchRecorder(), TritonLaunchRecorder()
    first._record(_kernel, (buffer, buffer, 5, 3), {"BLOCK": 32})
    other._record(_kernel, (buffer[1:], buffer, 5, 3), {"BLOCK": 32})
    assert not specialization_jobs(first._launches, first.varying())
    varying = merge_varying([first.varying(), other.varying()])
    jobs = specialization_jobs(first._launches, varying)
    assert {job["view_ptr"].aligned for _, job in jobs} == {True, False}
    assert all(job["base_ptr"].aligned for _, job in jobs)


def test_steady_launches_compile_nothing():
    buffer = torch.zeros(64, dtype=torch.int64)
    assert not _jobs(
        ((buffer, buffer, 5, 3), {"BLOCK": 32}),
        ((buffer, buffer, 5, 4), {"BLOCK": 64}),
    )


def test_aligned_views_still_vary():
    """A view at an aligned offset moves with the batch all the same."""
    buffer = torch.zeros(64, dtype=torch.int64)
    jobs = _jobs(((buffer[2:], buffer, 5, 3), {"BLOCK": 32}))
    assert {job["view_ptr"].aligned for job in jobs} == {True, False}


def test_combinations_stay_bounded():
    varying = {f"ptr{i}": (True, False) for i in range(9)}
    combinations = list(_combinations(varying))
    assert 2**9 > _MAX_COMBINATIONS >= len(combinations)
    assert all(not value for value in combinations[-1].values())
    assert {name for c in combinations[1:-1] for name, v in c.items() if not v} == set(
        varying
    )
