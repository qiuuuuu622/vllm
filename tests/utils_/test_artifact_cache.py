# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for `vllm.utils.artifact_cache`."""

import errno
import hashlib
import json
import os
import tempfile
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from vllm.distributed import utils as dist_utils
from vllm.utils.artifact_cache import (
    DEFAULT_RACY_WINDOW_NS,
    DistributedArtifactCache,
    atomic_write_bytes,
    atomic_write_json,
    file_sha256,
    read_json,
    scan_package_files,
    stat_merkle_digest,
)


def _raise_erofs(*_args: Any, **_kwargs: Any) -> Any:
    raise PermissionError(errno.EROFS, "Read-only file system")


def _encode_json(obj: Any) -> bytes:
    return json.dumps(obj).encode()


def _decode_dict(raw: bytes) -> dict[str, int] | None:
    val = json.loads(raw)
    return val if isinstance(val, dict) else None


def test_atomic_write_bytes_and_json_roundtrip_and_readonly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "nested" / "item.bin"
    assert atomic_write_bytes(target, b"hello") is True
    assert target.read_bytes() == b"hello" and list(target.parent.glob("*.tmp")) == []

    json_path = tmp_path / "nested" / "meta.json"
    assert atomic_write_json(json_path, {"a": 1, "b": [2, 3]}) is True
    assert read_json(json_path) == {"a": 1, "b": [2, 3]}
    assert read_json(tmp_path / "missing.json", warn_on_error=True) is None
    json_path.write_text("{corrupt", encoding="utf-8")
    assert read_json(json_path, warn_on_error=True) is None

    blocker = tmp_path / "not_a_dir"
    blocker.write_text("file")
    assert atomic_write_bytes(blocker / "x.bin", b"data") is False

    for name, mod, attr, writer in (
        ("r", os, "replace", lambda d: atomic_write_bytes(d / "x", b"1")),
        ("ro", tempfile, "mkstemp", lambda d: atomic_write_json(d / "x", {"k": 1})),
    ):
        d = tmp_path / name
        d.mkdir()
        with monkeypatch.context() as mp:
            mp.setattr(mod, attr, _raise_erofs)
            assert writer(d) is False and list(d.iterdir()) == []


def test_scan_package_files_filters_sources_binaries_and_pycache(
    tmp_path: Path,
) -> None:
    root = tmp_path / "pkg"
    (root / "sub").mkdir(parents=True)
    (root / "__pycache__").mkdir()
    for rel in (
        "__init__.py",
        "sub/mod.py",
        "sub/a.txt",
        "__pycache__/m.pyc",
        "a.so",
        "b.so.1",
    ):
        (root / rel).write_bytes(b"data")
    assert sorted(lb for lb, *_ in scan_package_files("pkg", [str(root)])) == [
        "pkg/__init__.py",
        "pkg/sub/mod.py",
    ]
    bins = scan_package_files("pkg", [str(root)], binaries=True)
    want = ["pkg/__init__.py", "pkg/a.so", "pkg/b.so.1", "pkg/sub/mod.py"]
    assert sorted(lb for lb, *_ in bins) == want
    assert all(
        (mt, sz) == (os.stat(p).st_mtime_ns, os.stat(p).st_size)
        for _, p, mt, sz in bins
    )


def test_stat_merkle_digest_incremental_racy_guard_and_extra_tokens(
    tmp_path: Path,
) -> None:
    f1, f2 = tmp_path / "a.py", tmp_path / "b.py"
    f1.write_text("a = 1\n")
    f2.write_text("b = 2\n")
    past_ns, stable_now = 1_000_000_000, 1_000_000_000 + 10 * DEFAULT_RACY_WINDOW_NS
    for f in (f1, f2):
        os.utime(f, ns=(past_ns, past_ns))

    def entries() -> list[tuple[str, str, int, int]]:
        return [
            (lb, str(f), f.stat().st_mtime_ns, f.stat().st_size)
            for lb, f in (("pkg/b.py", f2), ("pkg/a.py", f1))
        ]

    def naive() -> str:
        items = sorted(entries(), key=lambda x: (x[0], x[1]))
        raw = b"".join(f"{lb}\0{file_sha256(p)}\n".encode() for lb, p, _, _ in items)
        return hashlib.sha256(raw).hexdigest()

    manifest, hashed = tmp_path / "cache" / "merkle.json", []

    def count_hash(path: str) -> str:
        hashed.append(os.path.abspath(path))
        return file_sha256(path)

    def run(
        mpath: Path | None = manifest, tok: str | None = None, now: int = stable_now
    ) -> str:
        hashed.clear()
        return stat_merkle_digest(
            entries(),
            manifest_path=mpath,
            extra_tokens=(tok,) if tok else (),
            stat_time_ns=now,
            file_digest_fn=count_hash,
        )

    d1 = run()
    assert d1 == naive() and len(hashed) == 2
    ino = manifest.stat().st_ino
    assert run() == d1 and hashed == [] and manifest.stat().st_ino == ino
    assert run(tok="torch==2.6") != d1 and hashed == []

    f2_mtime = past_ns + 2 * DEFAULT_RACY_WINDOW_NS
    f2.write_text("b = 99\n")
    os.utime(f2, ns=(f2_mtime, f2_mtime))
    d3 = run()
    assert d3 == naive() and hashed == [os.path.abspath(str(f2))]
    run(now=f2_mtime + DEFAULT_RACY_WINDOW_NS // 2)
    assert hashed == [os.path.abspath(str(f2))]

    key = f"pkg/a.py\0{os.path.abspath(str(f1))}"
    manifest.write_text(json.dumps({"version": 1, "files": {key: [True, 6, "x"]}}))
    assert run() == d3 and len(hashed) == 2
    assert run(mpath=None) == d3 and len(hashed) == 2


def test_distributed_artifact_cache_local_paths(tmp_path: Path) -> None:
    cache = DistributedArtifactCache(tmp_path / "store", suffix=".dat")
    builds = 0

    def build() -> dict[str, int]:
        nonlocal builds
        builds += 1
        return {"v": builds}

    def get(key: str | None) -> tuple[dict[str, int], bool]:
        return cache.get_or_build(key, build, _decode_dict, _encode_json)

    assert get("k1") == ({"v": 1}, False) and get("k1") == ({"v": 1}, True)
    entry = cache.entry_path("k1")
    assert entry is not None
    entry.write_bytes(b"not-json")
    assert get("k1") == ({"v": 2}, False) and get("k1") == ({"v": 2}, True)
    assert get(None) == ({"v": 3}, False) and builds == 3


def test_distributed_artifact_cache_rank0_broadcast_consensus_and_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    world_size, lock, build_ranks = 4, threading.Lock(), []
    counts = {"encode": 0, "bcast": 0}

    def run_all(
        local_ranks: list[int],
        caches: list[DistributedArtifactCache],
        key: str | None,
        *,
        fail: bool = False,
        corrupt: bool = False,
    ) -> tuple[list[tuple[list[int], bool] | None], list[BaseException]]:
        b_red = threading.Barrier(world_size, timeout=5.0)
        b_bc = threading.Barrier(world_size, timeout=5.0)
        vals, box = [0] * world_size, [None]

        class _Group:
            def __init__(self, r: int) -> None:
                self.rank_in_group, self.local_rank = r, local_ranks[r]
                self.world_size, self.cpu_group = world_size, SimpleNamespace(rank=r)

            def broadcast_object(self, obj: Any = None, src: int = 0) -> Any:
                assert src == 0
                if self.rank_in_group == 0:
                    box[0] = obj
                    with lock:
                        counts["bcast"] += 1
                b_bc.wait()
                return box[0]

        def fake_reduce(cpu_group: Any, value: int, *_a: Any, **_kw: Any) -> int:
            vals[cpu_group.rank] = value
            b_red.wait()
            return min(vals)

        monkeypatch.setattr(dist_utils, "all_reduce_int", fake_reduce)
        groups = [_Group(r) for r in range(world_size)]
        results: list[tuple[list[int], bool] | None] = [None] * world_size
        errors: list[BaseException] = []

        def worker(rank: int) -> None:
            def build() -> list[int]:
                with lock:
                    build_ranks.append(rank)
                if fail:
                    raise ValueError("boom on rank 0")
                return [1, 2, 3]

            def encode(val: list[int]) -> bytes:
                with lock:
                    counts["encode"] += 1
                return _encode_json(val)

            def decode(raw: bytes) -> list[int] | None:
                val = None if corrupt else json.loads(raw)
                return val if isinstance(val, list) else None

            try:
                results[rank] = caches[rank].get_or_build(
                    key, build, decode, encode, dist_group=groups[rank]
                )
            except BaseException as exc:
                errors.append(exc)

        ts = [threading.Thread(target=worker, args=(r,)) for r in range(world_size)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        return results, errors

    n0 = DistributedArtifactCache(tmp_path / "n0")
    n1 = DistributedArtifactCache(tmp_path / "n1")
    res, errs = run_all([0, 1, 2, 3], [n0] * 4, "art1")
    assert errs == [] and build_ranks == [0] and counts["bcast"] == 1
    assert all(r == ([1, 2, 3], False) for r in res)

    build_ranks.clear()
    counts["encode"] = counts["bcast"] = 0
    res, errs = run_all([0, 1, 2, 3], [n0] * 4, "art1")
    assert errs == [] and build_ranks == [] and counts == {"encode": 0, "bcast": 0}
    assert all(r == ([1, 2, 3], True) for r in res)

    n1_entry = n1.entry_path("art1")
    assert n1_entry is not None
    n1_entry.parent.mkdir(parents=True, exist_ok=True)
    n1_entry.write_bytes(b"corrupt")
    res, errs = run_all([0, 1, 0, 1], [n0, n0, n1, n1], "art1")
    assert errs == [] and build_ranks == [] and counts == {"encode": 0, "bcast": 1}
    assert json.loads(n1_entry.read_bytes()) == [1, 2, 3]
    assert [r[1] for r in res if r is not None] == [True, True, False, False]

    _, errs = run_all([0, 1, 2, 3], [n0] * 4, None, fail=True)
    assert len(errs) == world_size
    assert any(isinstance(e, ValueError) and "boom" in str(e) for e in errs)
    assert sum(isinstance(e, RuntimeError) for e in errs) == world_size - 1
    _, errs = run_all([0, 1, 2, 3], [n0] * 4, None, corrupt=True)
    assert len(errs) == world_size and all(isinstance(e, RuntimeError) for e in errs)
