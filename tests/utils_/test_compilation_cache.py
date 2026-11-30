# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
from collections import Counter
from multiprocessing import get_context
from pathlib import Path

import pytest
from filelock import FileLock

from vllm.utils.compilation_cache import load_or_compile

_WAIT = 20


def _read(path: Path) -> bytes | None:
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None


def _request(path, messages, release, publish):
    def compile_and_publish():
        messages.put(("compile", path.name))
        assert release.wait(_WAIT)
        if publish:
            tmp = path.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_bytes(b"kernel")
            tmp.replace(path)
        return b"kernel"

    def record(name, value):
        if name in ("lock_waits", "waited_hits"):
            messages.put((name, value))

    kernel = load_or_compile(
        str(path),
        lambda: _read(path),
        compile_and_publish,
        writable=True,
        record=record,
    )
    messages.put(("done", kernel))


@pytest.fixture
def cache_workers():
    ctx = get_context("spawn")
    workers = []

    def start(path, *, publish=True):
        messages = ctx.Queue()
        release = ctx.Event()
        worker = ctx.Process(target=_request, args=(path, messages, release, publish))
        worker.start()
        workers.append((worker, release, messages))
        return messages, release

    yield start

    for _, release, _ in workers:
        release.set()
    for worker, _, messages in workers:
        worker.join(timeout=_WAIT)
        if worker.is_alive():
            worker.terminate()
            worker.join()
        messages.close()


def test_same_cold_key_compiles_once_and_other_keys_can_build(tmp_path, cache_workers):
    key = tmp_path / "a.cuteaot"
    first, finish_first = cache_workers(key)
    assert first.get(timeout=_WAIT) == ("compile", key.name)

    second, _ = cache_workers(key)
    assert second.get(timeout=_WAIT) == ("lock_waits", 1)

    other_key = tmp_path / "b.cuteaot"
    other, finish_other = cache_workers(other_key)
    assert other.get(timeout=_WAIT) == ("compile", other_key.name)
    finish_other.set()
    assert other.get(timeout=_WAIT) == ("done", b"kernel")

    finish_first.set()
    assert first.get(timeout=_WAIT) == ("done", b"kernel")
    assert second.get(timeout=_WAIT) == ("waited_hits", 1)
    assert second.get(timeout=_WAIT) == ("done", b"kernel")
    assert key.read_bytes() == b"kernel"


def test_waiter_builds_without_lock_when_writer_cannot_export(tmp_path, cache_workers):
    key = tmp_path / "a.cuteaot"
    first, finish_first = cache_workers(key, publish=False)
    assert first.get(timeout=_WAIT) == ("compile", key.name)
    second, finish_second = cache_workers(key)
    assert second.get(timeout=_WAIT) == ("lock_waits", 1)

    finish_first.set()
    assert first.get(timeout=_WAIT) == ("done", b"kernel")
    assert second.get(timeout=_WAIT) == ("compile", key.name)
    with FileLock(str(key) + ".lock", timeout=0):
        finish_second.set()
        assert second.get(timeout=_WAIT) == ("done", b"kernel")
    assert key.read_bytes() == b"kernel"


def test_warm_hit_bypasses_writer_lock(tmp_path):
    key = tmp_path / "a.cuteaot"
    key.write_bytes(b"cached")
    counters: Counter[str] = Counter()
    with FileLock(str(key) + ".lock", timeout=0):
        kernel = load_or_compile(
            str(key),
            lambda: _read(key),
            lambda: b"recompiled",
            writable=True,
            record=lambda name, amount: counters.update({name: amount}),
        )
    assert kernel == b"cached"
    assert not counters


def test_nested_compile_does_not_wait_for_another_writer(tmp_path):
    outer = tmp_path / "outer.cuteaot"
    inner = tmp_path / "inner.cuteaot"
    counters: Counter[str] = Counter()

    def record(name, amount):
        assert name != "lock_waits"
        counters.update({name: amount})

    def compile_outer():
        return load_or_compile(
            str(inner),
            lambda: _read(inner),
            lambda: b"nested",
            writable=True,
            record=record,
        )

    with FileLock(str(inner) + ".lock", timeout=0):
        assert (
            load_or_compile(
                str(outer),
                lambda: _read(outer),
                compile_outer,
                writable=True,
                record=record,
            )
            == b"nested"
        )
    assert not counters
