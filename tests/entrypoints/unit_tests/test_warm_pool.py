# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit and process-level E2E tests for `vllm warm-pool`."""

import argparse
import json
import os
import signal
import socket
import stat
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any

import pytest

from vllm.entrypoints.cli.warm_pool import WarmPoolSubcommand
from vllm.entrypoints.warm_pool import PRELOAD_DEPS, PRELOAD_VLLM, WarmPoolDaemon
from vllm.entrypoints.warm_pool_protocol import (
    ENV_WARM_POOL_SOCKET,
    ENV_WARM_POOL_STRICT,
    check_peer_is_self,
    peer_uid,
    recv_frame,
    send_frame,
    try_exec_via_warm_pool,
)
from vllm.entrypoints.warm_pool_runtime import bind_unix_socket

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

def ignore_term_tree_entry():
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    child_pid = os.fork()
    if child_pid == 0:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        time.sleep(30.0)
        os._exit(0)
    print(f"ready:{os.getpid()}:{child_pid}:{os.getpgrp()}", flush=True)
    time.sleep(30.0)
    return 0

entry = (
    None
    if mode == "cli"
    else (
        signal_entry
        if mode == "signal"
        else (ignore_term_tree_entry if mode == "ignore_term_tree" else echo_entry)
    )
)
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


def test_abrupt_client_kill_sigkills_job_process_group_and_closes_stdio() -> None:
    """When a client container vanishes via SIGKILL (`docker rm -f`), the daemon
    must SIGKILL the adopted job's entire process group (including forked GPU
    workers that ignore/slow-handle SIGTERM) so stdio pipes hit EOF immediately."""
    with _running_daemon(mode="ignore_term_tree", pool_size=1, with_health=True) as (
        sock_path,
        health_port,
    ):
        assert health_port is not None
        env = dict(os.environ, VLLM_WARM_POOL_SOCKET=sock_path)
        client = subprocess.Popen(
            [sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", "kill-test"],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        job_pid = child_pid = -1
        try:
            assert client.stdout is not None
            ready = client.stdout.readline().strip()
            assert ready.startswith("ready:")
            _, job_s, child_s, pgrp_s = ready.split(":")
            job_pid, child_pid, pgrp = int(job_s), int(child_s), int(pgrp_s)
            assert pgrp == job_pid

            t0 = time.monotonic()
            client.kill()
            client.wait(timeout=5.0)
            # Stdio pipe EOF only arrives once both job_pid and child_pid die.
            rest = client.stdout.read()
            elapsed = time.monotonic() - t0
            assert rest == ""
            assert elapsed < 3.0, f"stdio EOF stalled for {elapsed:.2f}s"

            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                health = _fetch_health(health_port)
                if health["active_jobs"] == 0 and health["ready_standby"] >= 1:
                    break
                time.sleep(0.05)
            health = _fetch_health(health_port)
            assert health["active_jobs"] == 0
            assert health["ready_standby"] >= 1
            for pid in (job_pid, child_pid):
                with pytest.raises(ProcessLookupError):
                    os.kill(pid, 0)
        finally:
            if client.poll() is None:
                client.kill()
                client.wait(timeout=5.0)
            for pid in (job_pid, child_pid):
                if pid > 0:
                    with suppress(ProcessLookupError):
                        os.kill(pid, signal.SIGKILL)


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
    from vllm.entrypoints.warm_pool_preload import preload_module_list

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
        "from vllm.entrypoints.warm_pool_preload import preload_module_list\n"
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


def test_preload_isolates_nvml_probe_and_restores_torch_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Preload probes NVML out-of-process, intercepts `torch.cuda._device_count_nvml`,
    restores the original function, and clears device caches before `os.fork()`."""
    import functools
    import types

    import vllm.entrypoints.warm_pool_preload as wpp

    assert wpp.get_prefork_nvml_probe() is None

    probe_calls: list[str] = []

    def _fake_probe() -> tuple[bool, int]:
        probe_calls.append("probe")
        return (True, 8)

    monkeypatch.setattr(wpp, "_probe_nvml_in_subprocess", _fake_probe)

    real_calls: list[str] = []

    def _real_device_count_nvml() -> int:
        real_calls.append("real")
        return 99

    @functools.cache
    def _fake_device_count() -> int:
        return fake_cuda._device_count_nvml()

    fake_cuda = types.SimpleNamespace(
        _device_count_nvml=_real_device_count_nvml,
        device_count=_fake_device_count,
        is_initialized=lambda: False,
    )
    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = fake_cuda  # type: ignore[attr-defined]

    observed: dict[str, Any] = {}

    class _ProbeLoader:
        def exec_module(self, mod: types.ModuleType) -> None:
            observed["probe_during"] = wpp.get_prefork_nvml_probe()
            observed["count_all"] = fake_cuda.device_count()
            monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,2,5")
            fake_cuda.device_count.cache_clear()
            observed["count_subset"] = fake_cuda.device_count()
            monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
            fake_cuda.device_count.cache_clear()
            observed["count_empty"] = fake_cuda.device_count()

    fake_mod_name = "_vllm_warm_pool_nvml_probe_test_mod"
    orig_import = wpp.importlib.import_module

    def _fake_import(name: str):
        if name == fake_mod_name:
            mod = types.ModuleType(fake_mod_name)
            _ProbeLoader().exec_module(mod)
            return mod
        return orig_import(name)

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(wpp.importlib, "import_module", _fake_import)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    loaded, _ = wpp.preload_module_list((fake_mod_name,))
    assert loaded == [fake_mod_name]
    assert observed == {
        "probe_during": (True, 8),
        "count_all": 8,
        "count_subset": 3,
        "count_empty": 0,
    }
    assert probe_calls == ["probe"]
    assert real_calls == []
    # Post-preload teardown restores real `_device_count_nvml`, disables the
    # pre-fork probe hook, and clears cached device_count before `os.fork()`.
    assert wpp.get_prefork_nvml_probe() is None
    assert fake_cuda._device_count_nvml is _real_device_count_nvml
    assert fake_cuda.device_count.cache_info().currsize == 0


def test_cuda_platform_plugin_uses_prefork_nvml_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`cuda_platform_plugin()` must use the fork-isolated NVML probe during
    warm-pool preload without invoking `pynvml.nvmlInit()` in-process."""
    import vllm.entrypoints.warm_pool_preload as wpp
    import vllm.platforms as platforms

    def _forbid_pynvml():
        raise AssertionError("pynvml must not be imported/initialized during preload")

    monkeypatch.setattr("vllm.utils.import_utils.import_pynvml", _forbid_pynvml)
    monkeypatch.setattr(platforms, "vllm_version_matches_substr", lambda _s: False)

    monkeypatch.setattr(wpp, "get_prefork_nvml_probe", lambda: (True, 8))
    assert platforms.cuda_platform_plugin() == "vllm.platforms.cuda.CudaPlatform"

    monkeypatch.setattr(wpp, "get_prefork_nvml_probe", lambda: (False, 0))
    monkeypatch.setattr(platforms, "_cuda_is_jetson", lambda: False)
    assert platforms.cuda_platform_plugin() is None


def test_cuda_platform_detect_nvml_uses_prefork_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`vllm.platforms.cuda._detect_nvml_available()` must reuse the
    fork-isolated probe during preload without calling `pynvml.nvmlInit()`."""
    cuda_plat = pytest.importorskip("vllm.platforms.cuda")
    import vllm.entrypoints.warm_pool_preload as wpp

    def _forbid_init() -> None:
        raise AssertionError("pynvml.nvmlInit must not run during preload")

    monkeypatch.setattr(cuda_plat.pynvml, "nvmlInit", _forbid_init)
    monkeypatch.setattr(wpp, "get_prefork_nvml_probe", lambda: (True, 8))
    assert cuda_plat._detect_nvml_available() is True

    monkeypatch.setattr(wpp, "get_prefork_nvml_probe", lambda: (False, 0))
    assert cuda_plat._detect_nvml_available() is False


def test_preload_enforces_fork_safety_invariant_for_nvml(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`preload_module_list()` refuses to fork if a preloaded module opens
    `/dev/nvidia*` or initializes `vllm.third_party.pynvml` in-process."""
    import types

    import vllm.entrypoints.warm_pool_preload as wpp

    fake_pynvml = types.ModuleType("vllm.third_party.pynvml")
    fake_pynvml.nvmlLib = None  # type: ignore[attr-defined]
    fake_pynvml._nvmlLib_refcount = 0  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm.third_party.pynvml", fake_pynvml)

    # Case 1: new /dev/nvidia* FD opened during preload.
    fd_snapshots = iter([[], [(99, "/dev/nvidiactl")]])
    monkeypatch.setattr(wpp, "_open_accelerator_device_fds", lambda: next(fd_snapshots))
    with pytest.raises(RuntimeError, match="Accelerator driver/management state"):
        wpp.preload_module_list(("json",))

    # Case 2: pynvml initialized in-process during preload.
    monkeypatch.setattr(wpp, "_open_accelerator_device_fds", lambda: [])

    orig_import = wpp.importlib.import_module

    def _dirty_import(name: str):
        if name == "_dirty_nvml_mod":
            fake_pynvml.nvmlLib = object()  # type: ignore[attr-defined]
            return types.ModuleType(name)
        return orig_import(name)

    monkeypatch.setattr(wpp.importlib, "import_module", _dirty_import)
    with pytest.raises(RuntimeError, match="Accelerator driver/management state"):
        wpp.preload_module_list(("_dirty_nvml_mod",))


@pytest.mark.parametrize(
    "dev_path",
    ["/dev/kfd", "/dev/dri/renderD128", "/dev/davinci0", "/dev/hisi_hdc"],
)
def test_preload_enforces_fork_safety_for_multi_accelerator_fds(
    monkeypatch: pytest.MonkeyPatch, dev_path: str
) -> None:
    import vllm.entrypoints.warm_pool_preload as wpp

    fd_snapshots = iter([[], [(88, dev_path)]])
    monkeypatch.setattr(wpp, "_open_accelerator_device_fds", lambda: next(fd_snapshots))
    with pytest.raises(RuntimeError, match="Accelerator driver/management state"):
        wpp.preload_module_list(("json",))


def test_rocm_platform_plugin_uses_prefork_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import types

    import vllm.entrypoints.warm_pool_preload as wpp
    from vllm.platforms import rocm_platform_plugin

    fake_amdsmi = types.ModuleType("amdsmi")

    def _forbid_init() -> None:
        raise AssertionError("amdsmi_init must not run in parent during preload")

    fake_amdsmi.amdsmi_init = _forbid_init  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "amdsmi", fake_amdsmi)

    monkeypatch.setattr(wpp, "get_prefork_probe", lambda b: (True, 8, 0, 0))
    assert rocm_platform_plugin() == "vllm.platforms.rocm.RocmPlatform"

    monkeypatch.setattr(wpp, "get_prefork_probe", lambda b: (False, 0, 0, 0))
    assert rocm_platform_plugin() is None


def test_close_inherited_fds_closes_only_daemon_fds() -> None:
    """`close_inherited_fds()` closes explicitly tracked daemon FDs while
    leaving unrelated runtime FDs intact."""
    import errno

    from vllm.entrypoints.warm_pool_runtime import close_inherited_fds

    daemon_r, daemon_w = os.pipe()
    runtime_r, runtime_w = os.pipe()
    try:
        close_inherited_fds({0, 1, 2, daemon_w}, [daemon_r, daemon_w])
        with pytest.raises(OSError) as exc_info:
            os.fstat(daemon_r)
        assert exc_info.value.errno == errno.EBADF
        # Both kept FD (`daemon_w`) and unrelated runtime FDs remain open.
        os.fstat(daemon_w)
        os.fstat(runtime_r)
        os.fstat(runtime_w)
    finally:
        for fd in (daemon_w, runtime_r, runtime_w):
            with suppress(OSError):
                os.close(fd)


def test_accept_client_closes_stdio_fds_before_replenish(tmp_path: Path) -> None:
    """Replenished standby workers must not inherit the previous client's
    stdio pipe FDs (otherwise the client hangs waiting for EOF)."""
    with _running_daemon(mode="echo", pool_size=1) as (sock_path, _):
        env = dict(os.environ, VLLM_WARM_POOL_SOCKET=sock_path)
        for idx in range(3):
            res = subprocess.run(
                [sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", f"m{idx}"],
                cwd=str(tmp_path),
                env=env,
                capture_output=True,
                text=True,
                timeout=10.0,
            )
            assert res.returncode == 0
            assert json.loads(res.stdout.strip())["argv"][1:] == ["serve", f"m{idx}"]


def test_prefork_device_capability_reuses_subprocess_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`get_prefork_device_capability()` reuses the single cached subprocess
    NVML probe during preload so full-mode imports (`oink_ops`, `w8a8_utils`)
    never call `pynvml.nvmlInit()` in the zygote parent."""
    import types

    import vllm.entrypoints.warm_pool_preload as wpp

    assert wpp.get_prefork_device_capability() is None
    probe_calls: list[int] = []

    def _fake_probe() -> tuple[bool, int, int, int]:
        probe_calls.append(1)
        return (True, 8, 12, 0)

    monkeypatch.setattr(wpp, "_probe_nvml_in_subprocess", _fake_probe)
    observed: dict[str, Any] = {}

    orig_import = wpp.importlib.import_module

    def _cap_import(name: str):
        if name == "_fake_cap_probe_mod":
            observed["probe"] = wpp.get_prefork_nvml_probe()
            observed["cap"] = wpp.get_prefork_device_capability()
            return types.ModuleType(name)
        return orig_import(name)

    monkeypatch.setattr(wpp.importlib, "import_module", _cap_import)
    monkeypatch.setattr(wpp, "_open_accelerator_device_fds", lambda: [])
    wpp.preload_module_list(("_fake_cap_probe_mod",))

    assert probe_calls == [1]
    assert observed == {"probe": (True, 8), "cap": (12, 0)}
    assert wpp.get_prefork_device_capability() is None


needs_peercred = pytest.mark.skipif(
    not hasattr(socket, "SO_PEERCRED"), reason="needs SO_PEERCRED (Linux)"
)


def _peer_runs_as(uid: int) -> Callable[..., Any]:
    """`socket.getsockopt` reporting every peer as running under `uid`."""
    getsockopt = socket.socket.getsockopt

    def fake(self: socket.socket, level: int, option: int, *args: Any) -> Any:
        if level == socket.SOL_SOCKET and option == socket.SO_PEERCRED:
            return struct.pack("iII", 1, uid, uid)
        return getsockopt(self, level, option, *args)

    return fake


def test_daemon_socket_is_private_to_its_owner(tmp_path: Path) -> None:
    sock_path = tmp_path / "pool.sock"
    umask = os.umask(0)
    try:
        srv = bind_unix_socket(str(sock_path))
    finally:
        os.umask(umask)
    with srv:
        assert stat.S_IMODE(sock_path.stat().st_mode) == 0o600


@needs_peercred
@pytest.mark.parametrize("other_user", [False, True])
def test_daemon_only_hands_off_requests_of_its_own_user(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, other_user: bool
) -> None:
    daemon = WarmPoolDaemon(socket_path=str(tmp_path / "pool.sock"))
    handoffs: list[list[str]] = []

    def handoff(req: dict[str, Any], fds: list[int]) -> int:
        handoffs.append(req["argv"])
        return 4242

    monkeypatch.setattr(daemon._pool, "handoff", handoff)
    monkeypatch.setattr(daemon, "_replenish", lambda: None)
    daemon._server_sock = bind_unix_socket(daemon.socket_path)
    client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    read_fd, write_fd = os.pipe()
    try:
        client.connect(daemon.socket_path)
        request = {"type": "exec", "argv": ["vllm", "serve", "m"], "env": {}}
        send_frame(client, request, fds=[read_fd, write_fd, write_fd])
        if other_user:
            monkeypatch.setattr(
                socket.socket, "getsockopt", _peer_runs_as(os.geteuid() + 1)
            )
        daemon._accept_client()
        client.settimeout(5.0)
        if other_user:
            with pytest.raises((EOFError, ConnectionError)):
                recv_frame(client)
            assert handoffs == []
        else:
            assert recv_frame(client)[0] == {"type": "started", "pid": 4242}
            assert handoffs == [["vllm", "serve", "m"]]
    finally:
        for job in daemon._active_jobs.values():
            if job.client_sock is not None:
                job.client_sock.close()
        daemon._server_sock.close()
        client.close()
        os.close(read_fd)
        os.close(write_fd)


@needs_peercred
@pytest.mark.parametrize("strict", [False, True])
def test_client_only_hands_off_to_a_daemon_of_its_own_user(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    strict: bool,
) -> None:
    """The request carries the client's whole environment, so a daemon of
    another user gets nothing."""
    sock_path = str(tmp_path / "pool.sock")
    monkeypatch.setenv(ENV_WARM_POOL_SOCKET, sock_path)
    if strict:
        monkeypatch.setenv(ENV_WARM_POOL_STRICT, "1")
    else:
        monkeypatch.delenv(ENV_WARM_POOL_STRICT, raising=False)
    with bind_unix_socket(sock_path) as srv:
        monkeypatch.setattr(
            socket.socket, "getsockopt", _peer_runs_as(os.geteuid() + 1)
        )
        assert try_exec_via_warm_pool(["vllm", "serve", "m1"]) == (
            1 if strict else None
        )
        assert f"uid {os.geteuid() + 1}" in capsys.readouterr().err
        conn, _ = srv.accept()
        with conn:
            assert conn.recv(1) == b""


def test_peer_check_without_peer_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    """Platforms without SO_PEERCRED rely on the socket file's permissions."""
    monkeypatch.delattr(socket, "SO_PEERCRED", raising=False)
    left, right = socket.socketpair()
    with left, right:
        assert peer_uid(left) is None
        check_peer_is_self(left)


def test_preload_module_list_redirects_torch_cuda_get_device_capability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Modules querying `torch.cuda.get_device_capability()` at import time
    (e.g. `quack.cute_dsl_utils` / `flash_attn.cute`) must receive the
    fork-isolated NVML capability without initializing CUDA runtime."""
    import sys
    import types
    import torch

    import vllm.entrypoints.warm_pool_preload as wpp

    orig_cap = torch.cuda.get_device_capability
    monkeypatch.setattr(
        wpp, "_probe_nvml_in_subprocess", lambda: (True, 8, 12, 0)
    )
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    mod_name = "_vllm_test_prefork_cap_probe"
    observed: list[tuple[int, int]] = []
    fake_mod = types.ModuleType(mod_name)

    class _Loader:
        def create_module(self, spec):  # type: ignore[no-untyped-def]
            return fake_mod

        def exec_module(self, module):  # type: ignore[no-untyped-def]
            observed.append(torch.cuda.get_device_capability())

    import importlib.abc
    import importlib.machinery

    class _Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):  # type: ignore[no-untyped-def]
            if fullname == mod_name:
                return importlib.machinery.ModuleSpec(mod_name, _Loader())
            return None

    finder = _Finder()
    sys.meta_path.insert(0, finder)
    try:
        loaded, _ = wpp.preload_module_list(("torch", mod_name))
        assert mod_name in loaded
        assert observed == [(12, 0)]
        assert torch.cuda.get_device_capability is orig_cap
        assert not torch.cuda.is_initialized()
    finally:
        sys.meta_path.remove(finder)
        sys.modules.pop(mod_name, None)

