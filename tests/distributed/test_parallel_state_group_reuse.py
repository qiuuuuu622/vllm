# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for GroupCoordinator full-world reuse and singleton split_group bypass."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

import vllm.distributed.parallel_state as ps


def _make_fake_dist(
    monkeypatch: pytest.MonkeyPatch, world_size: int = 4, rank: int = 0
):
    default_pg = MagicMock(name="default_pg")
    split_calls: list[dict] = []
    new_group_calls: list[dict] = []
    destroyed_pgs: list[object] = []

    def fake_split_group(*, split_ranks, group_desc, backend, timeout):
        split_calls.append(
            {
                "split_ranks": split_ranks,
                "group_desc": group_desc,
                "backend": backend,
            }
        )
        return MagicMock(name=f"split:{group_desc}")

    def fake_new_group(ranks, backend=None, timeout=None):
        new_group_calls.append({"ranks": ranks, "backend": backend})
        return MagicMock(name=f"new:{backend}:{ranks}")

    def fake_destroy_pg(pg):
        destroyed_pgs.append(pg)

    monkeypatch.setattr(ps.torch.distributed, "get_rank", lambda: rank)
    monkeypatch.setattr(ps.torch.distributed, "get_world_size", lambda: world_size)
    monkeypatch.setattr(
        ps.torch.distributed.distributed_c10d,
        "_get_default_group",
        lambda: default_pg,
    )
    monkeypatch.setattr(
        ps.torch.distributed, "split_group", fake_split_group, raising=False
    )
    monkeypatch.setattr(ps.torch.distributed, "new_group", fake_new_group)
    monkeypatch.setattr(
        ps.torch.distributed, "destroy_process_group", fake_destroy_pg
    )
    monkeypatch.setattr(ps, "_register_group", lambda _g: None)
    monkeypatch.setattr(ps, "release_shm_cpu_all_reduce", lambda _g: None)
    return default_pg, split_calls, new_group_calls, destroyed_pgs


def test_split_group_world_and_tp_reuse_default_pg_and_singleton_skips_split(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    default_pg, split_calls, new_group_calls, destroyed_pgs = _make_fake_dist(
        monkeypatch, world_size=4, rank=0
    )
    monkeypatch.setattr(ps.envs, "VLLM_DISTRIBUTED_USE_SPLIT_GROUP", True)
    monkeypatch.setattr(ps, "_WORLD", None)

    world = ps.GroupCoordinator(
        group_ranks=[[0, 1, 2, 3]],
        local_rank=0,
        torch_distributed_backend="nccl",
        use_device_communicator=False,
        group_name="world",
    )
    assert split_calls == []
    assert new_group_calls == []
    assert world.device_group is default_pg
    assert world.cpu_group is default_pg
    assert world._owns_process_groups is False

    monkeypatch.setattr(ps, "_WORLD", world)

    tp = ps.GroupCoordinator(
        group_ranks=[[0, 1, 2, 3]],
        local_rank=0,
        torch_distributed_backend="nccl",
        use_device_communicator=False,
        group_name="tp",
    )
    assert split_calls == []
    assert new_group_calls == []
    assert tp.device_group is default_pg
    assert tp.cpu_group is default_pg
    assert tp._owns_process_groups is False

    # Singleton layout [[0], [1], [2], [3]] must bypass eager split_group.
    pcp = ps.GroupCoordinator(
        group_ranks=[[0], [1], [2], [3]],
        local_rank=0,
        torch_distributed_backend="nccl",
        use_device_communicator=False,
        group_name="pcp",
    )
    assert split_calls == []
    assert len(new_group_calls) == 8
    assert pcp.world_size == 1
    assert pcp._owns_process_groups is True

    # Non-singleton, non-full-world subgroups still use split_group (2 calls).
    sub = ps.GroupCoordinator(
        group_ranks=[[0, 1], [2, 3]],
        local_rank=0,
        torch_distributed_backend="nccl",
        use_device_communicator=False,
        group_name="tp",
    )
    assert len(split_calls) == 2
    assert sub._owns_process_groups is True

    # Destroying borrowed groups must NOT destroy default_pg; owned groups do.
    tp.destroy()
    world.destroy()
    assert destroyed_pgs == []
    sub.destroy()
    assert len(destroyed_pgs) == 2


def test_device_backend_str_normalizes_hybrid_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ps, "_platform_device_type", lambda: "cuda")
    assert ps._device_backend_str("nccl") == "cuda:nccl"
    assert ps._device_backend_str("cuda:nccl") == "cuda:nccl"
    assert ps._device_backend_str("cpu:gloo,cuda:nccl") == "cuda:nccl"
