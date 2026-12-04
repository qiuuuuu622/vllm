# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Checkpoint prefetch: split among the ranks of each node, and bounded to a
budget of bytes past what the loader has read."""

import threading
import time
from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.model_loader import weight_utils


def _files(tmp_path, count: int, size: int) -> list[str]:
    paths = []
    for i in range(count):
        path = tmp_path / f"model-{i:05d}-of-{count:05d}.safetensors"
        path.write_bytes(b"\0" * size)
        paths.append(str(path))
    return paths


def _recorder(monkeypatch) -> list[str]:
    prefetched: list[str] = []
    lock = threading.Lock()

    def record(path, _block_size):
        with lock:
            prefetched.append(path)

    monkeypatch.setattr(weight_utils, "_prefetch_checkpoint", record)
    return prefetched


@pytest.mark.parametrize("num_nodes,ranks_per_node", [(1, 1), (1, 4), (2, 4), (4, 2)])
def test_each_node_prefetches_all_files(
    monkeypatch, tmp_path, num_nodes, ranks_per_node
):
    files = _files(tmp_path, 11, 8)
    world_size = num_nodes * ranks_per_node
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: world_size > 1)
    monkeypatch.setattr(weight_utils, "get_node_count", lambda: num_nodes)
    prefetched = _recorder(monkeypatch)
    for node in range(num_nodes):
        prefetched.clear()
        for local_rank in range(ranks_per_node):
            world = SimpleNamespace(world_size=world_size, local_rank=local_rank)
            monkeypatch.setattr(weight_utils, "get_world_group", lambda w=world: w)
            weight_utils.CheckpointPrefetch(files, 2, 4, budget=None)._run()
        # The page cache is per node: each node must read the whole checkpoint.
        assert sorted(prefetched) == files, f"node {node}"


def _wait_for(prefetched: list[str], count: int) -> None:
    deadline = time.monotonic() + 10
    while len(prefetched) < count and time.monotonic() < deadline:
        time.sleep(0.01)


def test_the_budget_bounds_the_read_ahead(monkeypatch, tmp_path):
    """Without a read report only the files ending within the budget are
    prefetched; reports of the loader's progress admit the rest in order."""
    files = _files(tmp_path, 8, 10)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    prefetched = _recorder(monkeypatch)
    prefetch = weight_utils.prefetch_checkpoint_files(
        files, num_prefetch_threads=3, block_size=4, budget=30
    )
    _wait_for(prefetched, 3)
    time.sleep(0.1)
    assert prefetched == files[:3]
    prefetch.advance(50)
    _wait_for(prefetched, 8)
    assert sorted(prefetched) == files
