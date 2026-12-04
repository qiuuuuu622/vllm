# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for Engram compressed token-map disk cache and broadcast."""

import errno
import os
import tempfile
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import vllm.envs as envs
from vllm.distributed import utils as dist_utils
from vllm.models.deepseek_v41.common import engram as engram_ops
from vllm.models.deepseek_v41.common.engram import EngramLayout, NgramHashState


def _make_engram_hash_layout(compressed_vocab_size: int = 5) -> EngramLayout:
    cfg = SimpleNamespace(
        engram_layer_ids=(1, 14),
        engram_num_embeddings=(128, 128),
        engram_max_ngram_size=4,
        engram_n_heads=2,
        engram_head_dim=64,
        engram_compressed_vocab_size=compressed_vocab_size,
        engram_pad_token_id=0,
        engram_vocab_size=11,
        quantization_config={},
    )
    return EngramLayout(cfg)


def _make_fake_tokenizer_dir(tmp_path: Path) -> Path:
    tok_dir = tmp_path / "tokenizer"
    tok_dir.mkdir()
    (tok_dir / "tokenizer.json").write_text('{"version": "1.0"}')
    (tok_dir / "tokenizer_config.json").write_text('{"model_max_length": 4096}')
    return tok_dir


def test_engram_token_map_disk_cache_hit_miss_invalidation_and_readonly(
    tmp_path, monkeypatch
):
    """NgramHashState caches the compressed token map on disk, invalidates on
    tokenizer file stat changes, recovers from corruption, and handles
    read-only cache directories without failing."""
    import transformers

    tok_dir = _make_fake_tokenizer_dir(tmp_path)
    cache_root = tmp_path / "vllm_cache"
    monkeypatch.setattr(envs, "VLLM_CACHE_ROOT", str(cache_root))
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)

    build_calls: list[tuple[str, bool, str | None]] = []
    current_map = ([0, 1, 2, 1, 3, 4], 5)

    def fake_from_pretrained(path, *, trust_remote_code=False, revision=None):
        build_calls.append((str(path), bool(trust_remote_code), revision))
        return SimpleNamespace(tag=len(build_calls))

    monkeypatch.setattr(
        transformers.AutoTokenizer, "from_pretrained", fake_from_pretrained
    )
    monkeypatch.setattr(
        engram_ops, "build_compressed_token_map", lambda tok: current_map
    )

    layout = _make_engram_hash_layout(compressed_vocab_size=5)
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            tokenizer=str(tok_dir),
            trust_remote_code=False,
            revision=None,
        )
    )
    swa = torch.nn.Module()
    swa.kv_cache = torch.empty(0)

    # 1. Cold miss: builds once and writes atomic .bin cache.
    state1 = NgramHashState(vllm_config, layout, swa)  # type: ignore[arg-type]
    assert len(build_calls) == 1
    assert state1.pad_id == 0
    assert torch.equal(
        state1.token_map, torch.tensor([0, 1, 2, 1, 3, 4], dtype=torch.int32)
    )
    cache_files = list((cache_root / "engram_token_map").glob("*.bin"))
    assert len(cache_files) == 1
    assert list((cache_root / "engram_token_map").glob("*.tmp")) == []

    # 2. Warm hit: does NOT call AutoTokenizer.from_pretrained; works on meta too.
    state2 = NgramHashState(vllm_config, layout, swa)  # type: ignore[arg-type]
    assert len(build_calls) == 1
    assert torch.equal(state2.token_map, state1.token_map)
    assert state2.pad_id == state1.pad_id
    assert torch.equal(state2.multipliers, state1.multipliers)
    with torch.device("meta"):
        state_meta = NgramHashState(vllm_config, layout, swa)  # type: ignore[arg-type]
    assert len(build_calls) == 1
    assert state_meta.token_map.is_meta
    assert state_meta.token_map.shape == state1.token_map.shape

    # 3. Corrupted cache file: falls back cleanly and atomically repairs it.
    cache_files[0].write_bytes(b"corrupt")
    state_repaired = NgramHashState(vllm_config, layout, swa)  # type: ignore[arg-type]
    assert len(build_calls) == 2
    assert torch.equal(state_repaired.token_map, state1.token_map)
    # Subsequent call hits the repaired cache.
    NgramHashState(vllm_config, layout, swa)  # type: ignore[arg-type]
    assert len(build_calls) == 2

    # 4. Invalidation on tokenizer file mtime_ns change.
    tok_json = tok_dir / "tokenizer.json"
    st = tok_json.stat()
    os.utime(tok_json, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
    current_map = ([4, 3, 2, 1, 0, 1], 5)
    state_mtime = NgramHashState(vllm_config, layout, swa)  # type: ignore[arg-type]
    assert len(build_calls) == 3
    assert state_mtime.pad_id == 4
    assert torch.equal(
        state_mtime.token_map, torch.tensor([4, 3, 2, 1, 0, 1], dtype=torch.int32)
    )

    # 5. Invalidation on tokenizer file size change.
    (tok_dir / "tokenizer_config.json").write_text(
        '{"model_max_length": 4096, "extra": true}'
    )
    current_map = ([2, 2, 0, 1, 3, 4], 5)
    state_size = NgramHashState(vllm_config, layout, swa)  # type: ignore[arg-type]
    assert len(build_calls) == 4
    assert torch.equal(
        state_size.token_map, torch.tensor([2, 2, 0, 1, 3, 4], dtype=torch.int32)
    )

    # 6. Read-only cache dir fallback: succeeds without error.
    ro_cache = tmp_path / "ro_cache"
    monkeypatch.setattr(envs, "VLLM_CACHE_ROOT", str(ro_cache))
    monkeypatch.setattr(
        tempfile,
        "mkstemp",
        lambda *a, **kw: (_ for _ in ()).throw(
            PermissionError(errno.EROFS, "Read-only file system")
        ),
    )
    state_ro = NgramHashState(vllm_config, layout, swa)  # type: ignore[arg-type]
    assert len(build_calls) == 5
    assert torch.equal(state_ro.token_map, state_size.token_map)


def test_engram_token_map_distributed_rank0_only_build(tmp_path, monkeypatch):
    """Under torch.distributed, only rank 0 builds on a cache miss and
    broadcasts the map; warm cache skips both tokenizer loading and broadcast;
    partial warm cache reuses rank 0's cache without reloading tokenizer."""
    import transformers

    tok_dir = _make_fake_tokenizer_dir(tmp_path)
    cache_root = tmp_path / "dist_cache"
    monkeypatch.setattr(envs, "VLLM_CACHE_ROOT", str(cache_root))
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)

    world_size = 4
    build_lock = threading.Lock()
    build_ranks: list[int] = []
    broadcast_calls = 0

    def make_distributed_harness(rank_local_ranks: list[int]):
        barrier_reduce = threading.Barrier(world_size, timeout=5.0)
        barrier_bcast = threading.Barrier(world_size, timeout=5.0)
        reduce_vals = [0] * world_size
        bcast_box: list[object] = [None]

        class _FakeCpuGroup:
            def __init__(self, rank: int) -> None:
                self.rank = rank

        class _FakeGroup:
            def __init__(self, rank: int) -> None:
                self.rank_in_group = rank
                self.local_rank = rank_local_ranks[rank]
                self.world_size = world_size
                self.cpu_group = _FakeCpuGroup(rank)

            def broadcast_object(self, obj=None, src: int = 0):
                nonlocal broadcast_calls
                assert src == 0
                if self.rank_in_group == src:
                    bcast_box[0] = obj
                    with build_lock:
                        broadcast_calls += 1
                barrier_bcast.wait()
                return bcast_box[0]

        def fake_all_reduce_int(cpu_group, value, *args, **kwargs):
            reduce_vals[cpu_group.rank] = value
            barrier_reduce.wait()
            return min(reduce_vals)

        return [_FakeGroup(r) for r in range(world_size)], fake_all_reduce_int

    tls = threading.local()

    def fake_from_pretrained(path, *, trust_remote_code=False, revision=None):
        with build_lock:
            build_ranks.append(tls.rank)
        return SimpleNamespace()

    monkeypatch.setattr(
        transformers.AutoTokenizer, "from_pretrained", fake_from_pretrained
    )
    monkeypatch.setattr(
        engram_ops,
        "build_compressed_token_map",
        lambda tok: ([0, 1, 2, 3, 4], 5),
    )

    model_config = SimpleNamespace(
        tokenizer=str(tok_dir),
        trust_remote_code=False,
        revision=None,
    )

    def run_all(groups):
        results: list[tuple[np.ndarray, int, bool] | None] = [None] * world_size
        errors: list[BaseException] = []

        def run_rank(r: int) -> None:
            tls.rank = r
            tls.group = groups[r]
            try:
                results[r] = engram_ops._load_or_build_engram_token_map(model_config)
            except BaseException as exc:
                errors.append(exc)

        threads = [
            threading.Thread(target=run_rank, args=(r,)) for r in range(world_size)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        return results, errors

    # 1. Cold boot across 4 ranks: only rank 0 loads tokenizer and broadcasts.
    groups, fake_reduce = make_distributed_harness([0, 1, 2, 3])
    monkeypatch.setattr(dist_utils, "all_reduce_int", fake_reduce)
    monkeypatch.setattr(
        engram_ops, "_get_engram_token_map_broadcast_group", lambda: tls.group
    )

    results, errors = run_all(groups)
    assert errors == []
    assert build_ranks == [0]
    assert broadcast_calls == 1
    for res in results:
        assert res is not None
        assert res[0].tolist() == [0, 1, 2, 3, 4]
        assert res[1] == 5

    # 2. Warm boot across 4 ranks: zero tokenizer loads AND zero broadcasts.
    groups, fake_reduce = make_distributed_harness([0, 1, 2, 3])
    monkeypatch.setattr(dist_utils, "all_reduce_int", fake_reduce)
    build_ranks.clear()
    broadcast_calls = 0
    results, errors = run_all(groups)
    assert errors == []
    assert build_ranks == []
    assert broadcast_calls == 0
    for res in results:
        assert res is not None
        assert res[0].tolist() == [0, 1, 2, 3, 4]
        assert res[1] == 5
        assert res[2] is True

    # 3. Partial warm boot (node 0 warm, node 1 cold): rank 0 reuses its disk
    # cache without calling AutoTokenizer and populates node 1's local cache.
    node1_cache = tmp_path / "node1_cache"
    node0_path = engram_ops._engram_token_map_cache_path(model_config)
    assert node0_path is not None and node0_path.is_file()
    node1_path = node1_cache / "engram_token_map" / node0_path.name

    monkeypatch.setattr(
        engram_ops,
        "_engram_token_map_cache_path",
        lambda cfg: node0_path if tls.rank < 2 else node1_path,
    )
    groups, fake_reduce = make_distributed_harness([0, 1, 0, 1])
    monkeypatch.setattr(dist_utils, "all_reduce_int", fake_reduce)
    build_ranks.clear()
    broadcast_calls = 0
    results, errors = run_all(groups)
    assert errors == []
    assert build_ranks == []
    assert broadcast_calls == 1
    assert node1_path.is_file()
    for res in results:
        assert res is not None
        assert res[0].tolist() == [0, 1, 2, 3, 4]
        assert res[1] == 5

    # 4. Rank-0 build error propagates to all ranks without hanging peers.
    monkeypatch.setattr(
        engram_ops,
        "_engram_token_map_cache_path",
        lambda cfg: None,
    )
    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        lambda *a, **kw: (_ for _ in ()).throw(ValueError("bad tokenizer")),
    )
    groups, fake_reduce = make_distributed_harness([0, 1, 2, 3])
    monkeypatch.setattr(dist_utils, "all_reduce_int", fake_reduce)
    _, errors = run_all(groups)
    assert len(errors) == world_size
    assert any(isinstance(e, ValueError) and "bad tokenizer" in str(e) for e in errors)
    assert sum(isinstance(e, RuntimeError) for e in errors) == world_size - 1


def test_engram_token_map_broadcast_group_respects_pp(monkeypatch):
    """Under PP > 1, broadcast group narrows to TP group so PP stages without
    engram layers never deadlock."""
    tp_sentinel = SimpleNamespace(world_size=4)
    world_sentinel = SimpleNamespace(world_size=8)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(
        engram_ops, "get_pp_group", lambda: SimpleNamespace(world_size=2)
    )
    monkeypatch.setattr(engram_ops, "in_single_pp_stage", lambda: False)
    monkeypatch.setattr(engram_ops, "get_tp_group", lambda: tp_sentinel)
    monkeypatch.setattr(engram_ops, "get_world_group", lambda: world_sentinel)
    assert engram_ops._get_engram_token_map_broadcast_group() is tp_sentinel

    monkeypatch.setattr(
        engram_ops, "get_pp_group", lambda: SimpleNamespace(world_size=1)
    )
    assert engram_ops._get_engram_token_map_broadcast_group() is world_sentinel
