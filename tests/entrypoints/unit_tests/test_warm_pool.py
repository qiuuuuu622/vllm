# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit and process-level E2E tests for `vllm warm-pool`."""

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from vllm.entrypoints.cli.warm_pool import WarmPoolSubcommand
from vllm.entrypoints.warm_pool import PRELOAD_DEPS, PRELOAD_VLLM, WarmPoolDaemon
from vllm.entrypoints.warm_pool_protocol import (
    ENV_WARM_POOL_SOCKET,
    ENV_WARM_POOL_STRICT,
    try_exec_via_warm_pool,
)

_DAEMON_SCRIPT = """
import json, os, signal, sys, time
from vllm.entrypoints.warm_pool import WarmPoolDaemon

sock_path, mode = sys.argv[1], sys.argv[2]
pool_size, preload_mode = int(sys.argv[3]), sys.argv[4]
health_port = None if sys.argv[5] == "none" else int(sys.argv[5])

def echo_entry():
    print(json.dumps({
        "pid": os.getpid(),
        "argv": sys.argv,
        "cwd": os.getcwd(),
        "marker": os.environ.get("WARM_POOL_TEST_MARKER"),
        "has_sock_env": "VLLM_WARM_POOL_SOCKET" in os.environ,
        "has_strict_env": "VLLM_WARM_POOL_STRICT" in os.environ,
    }), flush=True)
    print("err-stream-check", file=sys.stderr, flush=True)
    return int(sys.argv[sys.argv.index("--rc") + 1]) if "--rc" in sys.argv else 0

def signal_entry():
    def _on_term(signum, _frame):
        print(f"caught-signal:{signum}", flush=True)
        sys.exit(128 + signum)
    signal.signal(signal.SIGTERM, _on_term)
    print(f"ready:{os.getpid()}", flush=True)
    time.sleep(30.0)
    return 0

entry = None if mode == "cli" else (signal_entry if mode == "signal" else echo_entry)
WarmPoolDaemon(
    socket_path=sock_path,
    pool_size=pool_size,
    preload_mode=preload_mode,
    health_port=health_port,
    health_host="127.0.0.1",
    preload_modules=(),
    child_entrypoint=entry,
).serve_forever()
"""


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_for_socket(sock_path: str, timeout_s: float = 10.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if os.path.exists(sock_path):
            probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                probe.connect(sock_path)
                return
            except OSError:
                pass
            finally:
                probe.close()
        time.sleep(0.02)
    raise TimeoutError(f"Warm pool socket did not become ready: {sock_path}")


def _fetch_health(port: int) -> dict[str, Any]:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2.0) as resp:
        assert resp.status == 200
        return dict(json.loads(resp.read().decode("utf-8")))


@contextmanager
def _running_daemon(
    *,
    mode: str = "echo",
    pool_size: int = 1,
    preload_mode: str = "deps-only",
    with_health: bool = False,
) -> Iterator[tuple[str, int | None]]:
    health_port = _find_free_port() if with_health else None
    with tempfile.TemporaryDirectory(prefix="vwp-") as tmpdir:
        sock_path = os.path.join(tmpdir, "pool.sock")
        proc = subprocess.Popen(
            [
                sys.executable,
                "-c",
                _DAEMON_SCRIPT,
                sock_path,
                mode,
                str(pool_size),
                preload_mode,
                "none" if health_port is None else str(health_port),
            ],
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            _wait_for_socket(sock_path)
            yield sock_path, health_port
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5.0)


def test_e2e_handoff_stdio_env_cwd_rc_and_replenishment(tmp_path: Path) -> None:
    work_dir = tmp_path / "subdir"
    work_dir.mkdir()
    with _running_daemon(mode="echo", pool_size=1, with_health=True) as (
        sock_path,
        health_port,
    ):
        assert health_port is not None
        env = dict(
            os.environ,
            VLLM_WARM_POOL_SOCKET=sock_path,
            VLLM_WARM_POOL_STRICT="1",
            WARM_POOL_TEST_MARKER="hello-warm-pool",
        )
        res1 = subprocess.run(
            [sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", "m1"],
            cwd=str(work_dir),
            env=env,
            capture_output=True,
            text=True,
            timeout=15.0,
        )
        assert res1.returncode == 0
        assert "err-stream-check" in res1.stderr
        info1 = json.loads(res1.stdout.strip())
        assert info1["argv"][1:] == ["serve", "m1"]
        assert os.path.realpath(info1["cwd"]) == os.path.realpath(str(work_dir))
        assert info1["marker"] == "hello-warm-pool"
        assert info1["has_sock_env"] is False
        assert info1["has_strict_env"] is False

        health = _fetch_health(health_port)
        assert health["status"] == "ok"
        assert health["preload_mode"] == "deps-only"
        assert health["ready_standby"] >= 1

        res2 = subprocess.run(
            [sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", "--rc", "42"],
            cwd=str(work_dir),
            env=env,
            capture_output=True,
            text=True,
            timeout=15.0,
        )
        assert res2.returncode == 42
        assert json.loads(res2.stdout.strip())["pid"] != info1["pid"]


def test_signal_forwarding_sigterm() -> None:
    with _running_daemon(mode="signal", pool_size=1) as (sock_path, _):
        env = dict(os.environ, VLLM_WARM_POOL_SOCKET=sock_path)
        client = subprocess.Popen(
            [sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", "sig-test"],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            assert client.stdout is not None
            ready = client.stdout.readline().strip()
            assert ready.startswith("ready:")
            assert int(ready.split(":", 1)[1]) != client.pid
            client.send_signal(signal.SIGTERM)
            out, _ = client.communicate(timeout=10.0)
            assert client.returncode == 128 + signal.SIGTERM
            assert f"caught-signal:{int(signal.SIGTERM)}" in out
        finally:
            if client.poll() is None:
                client.kill()
                client.wait(timeout=5.0)


def test_fallback_and_strict_mode(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = "/tmp/nonexistent-vllm-warm-pool-251.sock"
    monkeypatch.setenv(ENV_WARM_POOL_SOCKET, missing)
    monkeypatch.delenv(ENV_WARM_POOL_STRICT, raising=False)

    assert try_exec_via_warm_pool(["vllm", "serve", "m1"]) is None
    assert "falling back" in capsys.readouterr().err

    assert try_exec_via_warm_pool(["vllm", "warm-pool", "--socket", missing]) is None
    assert capsys.readouterr().err == ""

    monkeypatch.setenv(ENV_WARM_POOL_STRICT, "1")
    assert try_exec_via_warm_pool(["vllm", "serve", "m1"]) == 1
    assert "Strict mode error" in capsys.readouterr().err


def test_health_endpoint_ok_and_404() -> None:
    with _running_daemon(
        mode="echo", pool_size=2, preload_mode="full", with_health=True
    ) as (_, health_port):
        assert health_port is not None
        data = _fetch_health(health_port)
        assert data["status"] == "ok"
        assert data["preload_mode"] == "full"
        assert data["pool_size"] == 2
        assert data["ready_standby"] == 2
        assert data["active_jobs"] == 0
        assert isinstance(data["preload_s"], float)
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(
                f"http://127.0.0.1:{health_port}/missing", timeout=2.0
            )
        assert exc_info.value.code == 404


def test_thin_client_zero_heavy_imports_and_warm_pool_cli_help(tmp_path: Path) -> None:
    dump_path = tmp_path / "client_modules.json"
    site_dir = tmp_path / "site"
    site_dir.mkdir()
    (site_dir / "sitecustomize.py").write_text(
        "import atexit, json, os, sys\n"
        "def _dump():\n"
        "    p = os.environ.get('WARM_POOL_DUMP_MODULES')\n"
        "    if p:\n"
        "        with open(p, 'w') as f:\n"
        "            json.dump(sorted(sys.modules), f)\n"
        "atexit.register(_dump)\n",
        encoding="utf-8",
    )
    existing_pp = os.environ.get("PYTHONPATH", "")
    py_path = f"{site_dir}{os.pathsep}{existing_pp}" if existing_pp else str(site_dir)

    # 1. Thin client delegation imports zero torch / vllm.v1 / vllm.envs / vllm.logger.
    with _running_daemon(mode="echo", pool_size=1) as (sock_path, _):
        env = dict(
            os.environ,
            PYTHONPATH=py_path,
            VLLM_WARM_POOL_SOCKET=sock_path,
            WARM_POOL_DUMP_MODULES=str(dump_path),
        )
        res = subprocess.run(
            [sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", "tiny"],
            env=env,
            capture_output=True,
            text=True,
            timeout=15.0,
        )
        assert res.returncode == 0
        assert json.loads(res.stdout.strip())["argv"][1:] == ["serve", "tiny"]
        loaded = set(json.loads(dump_path.read_text(encoding="utf-8")))
        assert "torch" not in loaded
        assert "vllm.envs" not in loaded
        assert "vllm.logger" not in loaded
        assert not any(m == "vllm.v1" or m.startswith("vllm.v1.") for m in loaded)

    # 2. `vllm warm-pool --help` fast-path avoids eager vllm.v1/config imports
    # so `deps-only` mode never caches stale vllm modules before fork.
    help_dump = tmp_path / "daemon_help_modules.json"
    help_env = dict(
        os.environ,
        PYTHONPATH=py_path,
        WARM_POOL_DUMP_MODULES=str(help_dump),
    )
    help_env.pop(ENV_WARM_POOL_SOCKET, None)
    help_res = subprocess.run(
        [sys.executable, "-m", "vllm.entrypoints.cli.main", "warm-pool", "--help"],
        env=help_env,
        capture_output=True,
        text=True,
        timeout=15.0,
    )
    assert help_res.returncode == 0
    for flag in (
        "--socket",
        "--pool-size",
        "--preload-mode",
        "--health-port",
        "--extra-import",
    ):
        assert flag in help_res.stdout
    help_loaded = set(json.loads(help_dump.read_text(encoding="utf-8")))
    assert "torch" not in help_loaded
    assert "vllm.config" not in help_loaded
    assert not any(m == "vllm.v1" or m.startswith("vllm.v1.") for m in help_loaded)


def test_preload_mode_selection_and_cli_validation() -> None:
    deps_mods = WarmPoolDaemon(
        preload_mode="deps-only", extra_imports=("json",)
    )._modules_to_preload()
    for mod in PRELOAD_DEPS:
        assert mod in deps_mods
    for mod in PRELOAD_VLLM:
        assert mod not in deps_mods
    assert "json" in deps_mods

    full_mods = WarmPoolDaemon(preload_mode="full")._modules_to_preload()
    assert "vllm.env_override" in full_mods
    for mod in (*PRELOAD_DEPS, *PRELOAD_VLLM):
        assert mod in full_mods

    subcmd = WarmPoolSubcommand()
    with pytest.raises(ValueError, match="--pool-size"):
        subcmd.validate(argparse.Namespace(pool_size=0, health_port=None))
    with pytest.raises(ValueError, match="--health-port"):
        subcmd.validate(argparse.Namespace(pool_size=1, health_port=70000))


def test_preload_module_list_prewarms_cute_dsl_identity_in_full_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch

    import vllm.utils.cute_dsl_aot_cache as aot
    from vllm.entrypoints.warm_pool_runtime import preload_module_list

    calls: list[str] = []

    def _record_prewarm() -> bool:
        calls.append("prewarm")
        return True

    monkeypatch.setattr(aot, "prewarm_code_identity", _record_prewarm)

    # deps-only / non-vLLM preload must not invoke CuTe DSL identity prewarm.
    loaded, _ = preload_module_list(("json",))
    assert loaded == ["json"]
    assert calls == []

    # full-mode module preload invokes prewarm_code_identity without CUDA init.
    loaded_full, _ = preload_module_list(("vllm.utils.cute_dsl_aot_cache",))
    assert loaded_full == ["vllm.utils.cute_dsl_aot_cache"]
    assert calls == ["prewarm"]
    assert not torch.cuda.is_initialized()

    # Best-effort: errors in prewarm_code_identity must not break warm-pool startup.
    def _boom() -> bool:
        calls.append("boom")
        raise RuntimeError("missing optional cutlass")

    monkeypatch.setattr(aot, "prewarm_code_identity", _boom)
    loaded_err, _ = preload_module_list(("vllm.utils.cute_dsl_aot_cache",))
    assert loaded_err == ["vllm.utils.cute_dsl_aot_cache"]
    assert calls == ["prewarm", "boom"]
    assert not torch.cuda.is_initialized()


def test_warm_pool_fork_inherits_prewarmed_cute_dsl_identity() -> None:
    """Forked workers inherit `_identity['code']` and `_identity['host']` without
    recomputing or initializing CUDA."""
    script = (
        "import json, os, sys, torch\n"
        "import vllm.utils.cute_dsl_aot_cache as aot\n"
        "from vllm.entrypoints.warm_pool_runtime import preload_module_list\n"
        "counts = {'code': 0, 'host': 0}\n"
        "def fake_code():\n"
        "    counts['code'] += 1\n"
        "    return 'prewarmed-code-digest'\n"
        "def fake_host():\n"
        "    counts['host'] += 1\n"
        "    return 'prewarmed-host-id'\n"
        "aot._identity.clear()\n"
        "aot._code_identity = fake_code\n"
        "aot._host_identity = fake_host\n"
        "preload_module_list(('vllm.utils.cute_dsl_aot_cache',))\n"
        "assert not torch.cuda.is_initialized()\n"
        "r_fd, w_fd = os.pipe()\n"
        "pid = os.fork()\n"
        "if pid == 0:\n"
        "    os.close(r_fd)\n"
        "    payload = {\n"
        "        'code': aot._memoized('code', fake_code),\n"
        "        'host': aot._memoized('host', fake_host),\n"
        "        'counts': counts,\n"
        "        'cuda_init': torch.cuda.is_initialized(),\n"
        "    }\n"
        "    with os.fdopen(w_fd, 'w', encoding='utf-8') as f:\n"
        "        json.dump(payload, f)\n"
        "    os._exit(0)\n"
        "os.close(w_fd)\n"
        "with os.fdopen(r_fd, 'r', encoding='utf-8') as f:\n"
        "    data = f.read()\n"
        "_, status = os.waitpid(pid, 0)\n"
        "assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0\n"
        "print(data)\n"
    )
    res = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=30.0,
    )
    assert res.returncode == 0, res.stderr
    info = json.loads(res.stdout.strip().splitlines()[-1])
    assert info["code"] == "prewarmed-code-digest"
    assert info["host"] == "prewarmed-host-id"
    assert info["counts"] == {"code": 1, "host": 1}
    assert info["cuda_init"] is False


def test_default_preload_modules_exclude_flashinfer():
    """Importing flashinfer initializes CUDA on GPU hosts and must never be
    included in the pre-fork warm-pool preload module lists."""
    from vllm.entrypoints.warm_pool import WarmPoolDaemon

    for mode in ("deps-only", "full"):
        mods = WarmPoolDaemon(
            socket_path="/tmp/unused", preload_mode=mode
        )._modules_to_preload()
        assert "flashinfer" not in mods
