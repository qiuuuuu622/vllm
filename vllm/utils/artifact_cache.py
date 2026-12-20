# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Content-addressed disk artifact cache with stat-Merkle hashing and broadcast."""

import hashlib
import json
import os
import stat
import tempfile
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from pathlib import Path
from typing import Any, TypeVar

from vllm.logger import init_logger

logger = init_logger(__name__)
DEFAULT_RACY_WINDOW_NS = 100_000_000
_T = TypeVar("_T")
_PathLike = str | os.PathLike[str]


def file_sha256(path: _PathLike) -> str:
    """Return the hex SHA-256 digest of a file's contents."""
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_json(path: _PathLike, *, warn_on_error: bool = False) -> Any | None:
    """Read JSON from `path`, returning `None` if absent or corrupt."""
    try:
        return json.loads(Path(path).read_bytes())
    except (OSError, ValueError, TypeError) as exc:
        if warn_on_error and not isinstance(exc, FileNotFoundError):
            logger.warning("Ignoring unreadable artifact %s: %s", path, exc)
        return None


def atomic_write_bytes(path: _PathLike, data: bytes, *, mode: int = 0o644) -> bool:
    """Atomically write `data` to `path`; returns `False` on `OSError`."""
    target, tmp = Path(path), None
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=".", suffix=".tmp")
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        with suppress(OSError):
            os.chmod(tmp, mode)
        os.replace(tmp, target)
        tmp = None
        return True
    except OSError as exc:
        logger.debug("Could not write artifact %s: %s", target, exc)
        return False
    finally:
        if tmp is not None:
            with suppress(OSError):
                os.unlink(tmp)


def atomic_write_json(path: _PathLike, obj: Any, *, mode: int = 0o644) -> bool:
    """Atomically serialize `obj` as compact UTF-8 JSON to `path`."""
    raw = json.dumps(obj, separators=(",", ":")).encode()
    return atomic_write_bytes(path, raw, mode=mode)


def scan_package_files(
    package: str,
    roots: Iterable[str],
    *,
    binaries: bool = False,
    path_filter: Callable[[str], bool] | None = None,
) -> list[tuple[str, str, int, int]]:
    """Scan roots with `os.scandir` into `(label, path, mtime_ns, size)`."""
    files: list[tuple[str, str, int, int]] = []
    stack = [(r, "") for r in reversed(list(roots))]
    while stack:
        dirpath, rel = stack.pop()
        try:
            it = os.scandir(dirpath)
        except OSError:
            continue
        subdirs: list[tuple[str, str]] = []
        with it:
            for e in it:
                name = e.name
                if e.is_dir(follow_symlinks=False):
                    if name != "__pycache__":
                        subdirs.append((e.path, f"{rel}{name}/"))
                elif name.endswith(".py") or (
                    binaries and (name.endswith(".so") or ".so." in name)
                ):
                    rel_path = f"{rel}{name}"
                    if path_filter is not None and not path_filter(rel_path):
                        continue
                    st = e.stat(follow_symlinks=True)
                    if not stat.S_ISDIR(st.st_mode):
                        lbl = f"{package}/{rel_path}"
                        files.append((lbl, e.path, st.st_mtime_ns, st.st_size))
        stack.extend(sorted(subdirs, reverse=True))
    return files


def stat_merkle_digest(
    entries: Iterable[tuple[str, str, int, int]],
    *,
    manifest_path: _PathLike | None = None,
    extra_tokens: Iterable[str] = (),
    racy_window_ns: int = DEFAULT_RACY_WINDOW_NS,
    stat_time_ns: int | None = None,
    file_digest_fn: Callable[[str], str] | None = None,
) -> str:
    """Compute incremental stat-validated Merkle SHA-256 over file entries."""
    now = time.time_ns() if stat_time_ns is None else stat_time_ns
    cutoff_ns = now - racy_window_ns
    hash_file = file_sha256 if file_digest_fn is None else file_digest_fn
    extra_b = b"".join(f"extra\0{tok}\n".encode() for tok in extra_tokens)
    norm = [
        (lb, p, os.path.abspath(p), mt, sz)
        for lb, p, mt, sz in sorted(entries, key=lambda x: (x[0], x[1]))
    ]
    all_ok = all(mt < cutoff_ns for _, _, _, mt, _ in norm)
    agg_fp = hashlib.sha256(
        b"".join(f"{lb}\0{ap}\0{mt}\0{sz}\n".encode() for lb, _, ap, mt, sz in norm)
        + extra_b
    ).hexdigest()

    raw = read_json(manifest_path) if manifest_path is not None else None
    raw = raw if isinstance(raw, dict) and raw.get("version") == 1 else None
    raw_agg = raw.get("aggregate") if raw else None
    agg = raw_agg if all_ok and isinstance(raw_agg, dict) else {}
    if agg.get("fingerprint") == agg_fp and isinstance(agg.get("digest"), str):
        return agg["digest"]

    raw_files = raw.get("files") if raw else None
    cached = raw_files if isinstance(raw_files, dict) else {}
    digests = [""] * len(norm)
    misses: list[tuple[int, str]] = []
    for idx, (lb, path, ap, mt, sz) in enumerate(norm):
        match cached.get(f"{lb}\0{ap}") if mt < cutoff_ns else None:
            case [m, s, str(d)] if (
                type(m) is int and type(s) is int and (m, s) == (mt, sz)
            ):
                digests[idx] = d
            case _:
                misses.append((idx, path))

    if len(misses) == 1:
        digests[misses[0][0]] = hash_file(misses[0][1])
    elif misses:
        workers = min(32, len(misses), os.cpu_count() or 1)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for (idx, _), d in zip(misses, pool.map(hash_file, (p for _, p in misses))):
                digests[idx] = d

    body = b"".join(f"{lb}\0{d}\n".encode() for (lb, *_), d in zip(norm, digests))
    result = hashlib.sha256(body + extra_b).hexdigest()

    if manifest_path is not None:
        new_files = {
            f"{lb}\0{ap}": [mt, sz, d]
            for (lb, _, ap, mt, sz), d in zip(norm, digests)
            if mt < cutoff_ns
        }
        new_agg = {"fingerprint": agg_fp, "digest": result} if all_ok else None
        if new_files and (raw is None or raw_agg != new_agg or raw_files != new_files):
            extra = {"aggregate": new_agg} if new_agg is not None else {}
            atomic_write_json(manifest_path, {"version": 1, "files": new_files} | extra)
    return result


class DistributedArtifactCache:
    """Content-addressed disk store with optional distributed rank-0 build."""

    def __init__(
        self, cache_dir: _PathLike | None, *, suffix: str = ".bin", mode: int = 0o644
    ) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.suffix, self.mode = suffix, mode

    def entry_path(self, key: str | None) -> Path | None:
        if self.cache_dir is None or key is None:
            return None
        return self.cache_dir / f"{key}{self.suffix}"

    def read_bytes(self, key: str | None) -> bytes | None:
        with suppress(OSError):
            return p.read_bytes() if (p := self.entry_path(key)) is not None else None
        return None

    def write_bytes(self, key: str | None, data: bytes) -> bool:
        p = self.entry_path(key)
        return False if p is None else atomic_write_bytes(p, data, mode=self.mode)

    def _read_decoded(
        self, key: str | None, decode_fn: Callable[[bytes], _T | None]
    ) -> tuple[bytes, _T] | None:
        if (raw := self.read_bytes(key)) is None:
            return None
        try:
            decoded = decode_fn(raw)
        except Exception as exc:
            logger.warning("Ignoring corrupt cache %s: %s", key, exc)
            return None
        return None if decoded is None else (raw, decoded)

    def get_or_build(
        self,
        key: str | None,
        build_fn: Callable[[], _T],
        decode_fn: Callable[[bytes], _T | None],
        encode_fn: Callable[[_T], bytes],
        dist_group: Any | None = None,
    ) -> tuple[_T, bool]:
        """Load cached artifact or build and broadcast across `dist_group`."""
        local = self._read_decoded(key, decode_fn)
        if dist_group is None or getattr(dist_group, "world_size", 1) <= 1:
            if local is not None:
                return local[1], True
            val = build_fn()
            if self.entry_path(key) is not None:
                self.write_bytes(key, encode_fn(val))
            return val, False

        if (cpu_group := getattr(dist_group, "cpu_group", None)) is not None:
            from vllm.distributed.utils import all_reduce_int

            if all_reduce_int(cpu_group, int(local is not None)) == 1:
                assert local is not None
                return local[1], True

        is_src = dist_group.rank_in_group == 0
        src_err: BaseException | None = None
        payload: tuple[bool, bytes | str] | None = None
        if is_src:
            try:
                raw = local[0] if local is not None else encode_fn(build_fn())
                if local is None:
                    self.write_bytes(key, raw)
                payload = (True, raw)
            except Exception as exc:
                src_err, payload = exc, (False, f"{type(exc).__name__}: {exc}")

        ok, data = dist_group.broadcast_object(payload, src=0)
        if not ok:
            raise src_err or RuntimeError(f"Failed to build artifact on rank 0: {data}")
        try:
            decoded = decode_fn(data) if isinstance(data, bytes) else None
            if decoded is None:
                raise ValueError("empty decode")
        except Exception as exc:
            raise RuntimeError("Corrupted artifact received from rank 0") from exc

        path = self.entry_path(key)
        if (
            not is_src
            and local is None
            and path is not None
            and getattr(dist_group, "local_rank", -1) == 0
            and (not path.is_file() or self._read_decoded(key, decode_fn) is None)
        ):
            self.write_bytes(key, data)
        return decoded, local is not None
