# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""POSIX process, stdio, socket, and HTTP health helpers for `vllm warm-pool`."""

import contextlib
import http.server
import importlib
import json
import os
import signal
import socket
import sys
import threading
import time
from collections.abc import Callable, Sequence
from typing import Any


def close_inherited_fds(keep_fds: set[int], fallback_fds: Sequence[int]) -> None:
    """Close all open FDs except `keep_fds` right after `os.fork()`."""
    try:
        open_fds = [int(name) for name in os.listdir("/proc/self/fd")]
    except OSError:
        open_fds = list(fallback_fds)
    for fd in open_fds:
        if fd not in keep_fds:
            with contextlib.suppress(OSError):
                os.close(fd)


def _refresh_stdio_stream(target_fd: int, mode: str) -> None:
    attr = ("stdin", "stdout", "stderr")[target_fd]
    stream = getattr(sys, attr, None)
    try:
        backed = stream is not None and stream.fileno() == target_fd
    except Exception:
        backed = False
    if stream is not None and backed:
        if target_fd > 0 and hasattr(stream, "reconfigure"):
            stream.reconfigure(line_buffering=(target_fd == 2 or os.isatty(target_fd)))
        return
    buffering = -1 if target_fd == 0 else (1 if target_fd == 2 or os.isatty(1) else -1)
    setattr(
        sys,
        attr,
        open(target_fd, mode, buffering=buffering, closefd=False),  # noqa: SIM115
    )


def redirect_stdio(fds: Sequence[int]) -> None:
    """Duplicate received `[stdin, stdout, stderr]` FDs onto `0, 1, 2`."""
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(Exception):
            stream.flush()
    src_fds = [int(fds[0]), int(fds[1]), int(fds[2])]
    safe_fds = [os.dup(fd) if fd in (0, 1, 2) else fd for fd in src_fds]
    for target_fd, src_fd in enumerate(safe_fds):
        os.dup2(src_fd, target_fd)
    for fd in set(src_fds + safe_fds):
        if fd not in (0, 1, 2):
            with contextlib.suppress(OSError):
                os.close(fd)
    for target_fd, mode in ((0, "r"), (1, "w"), (2, "w")):
        _refresh_stdio_stream(target_fd, mode)


def start_health_server(
    host: str,
    port: int,
    get_state: Callable[[], dict[str, Any]],
) -> tuple[http.server.HTTPServer, threading.Thread]:
    """Start a silent daemon-thread HTTP server exposing `GET /health`."""

    class _HealthHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path.split("?", 1)[0] != "/health":
                self.send_response(404)
                self.end_headers()
                return
            body = json.dumps(get_state()).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            return

    class _ReusableHTTPServer(http.server.HTTPServer):
        allow_reuse_address = True

    server = _ReusableHTTPServer((host, port), _HealthHandler)
    thread = threading.Thread(
        target=server.serve_forever, name="vllm-warm-pool-health", daemon=True
    )
    thread.start()
    return server, thread


def status_to_returncode(status: int) -> int:
    """Convert a POSIX `waitpid` status word to a standard exit code."""
    if os.WIFEXITED(status):
        return os.WEXITSTATUS(status)
    if os.WIFSIGNALED(status):
        return 128 + os.WTERMSIG(status)
    return 1


def bind_unix_socket(socket_path: str) -> socket.socket:
    """Bind a listening AF_UNIX socket, removing stale files safely."""
    parent_dir = os.path.dirname(os.path.abspath(socket_path))
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)
    if os.path.exists(socket_path):
        probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            probe.settimeout(1.0)
            probe.connect(socket_path)
        except OSError:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(socket_path)
        else:
            raise RuntimeError(f"Warm pool daemon already listening on {socket_path}")
        finally:
            probe.close()
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(socket_path)
    srv.listen(64)
    return srv


_FULL_PRELOAD_AOT_TRIGGERS: frozenset[str] = frozenset(
    {"vllm.v1.worker.gpu_worker", "vllm.utils.cute_dsl_aot_cache"}
)


def _maybe_prewarm_cute_dsl_identity(loaded: Sequence[str]) -> None:
    """Pre-populate CPU-only CuTe DSL AOT code/host identity before fork."""
    if not any(mod_name in _FULL_PRELOAD_AOT_TRIGGERS for mod_name in loaded):
        return
    with contextlib.suppress(Exception):
        aot_mod = sys.modules.get("vllm.utils.cute_dsl_aot_cache")
        if aot_mod is None:
            aot_mod = importlib.import_module("vllm.utils.cute_dsl_aot_cache")
        aot_mod.prewarm_code_identity()


def _shutdown_nvml_before_fork() -> None:
    """Release any NVML handles opened during module preload before forking."""
    import ctypes

    with contextlib.suppress(Exception):
        nvml = ctypes.CDLL("libnvidia-ml.so.1")
        nvml.nvmlShutdown()


def preload_module_list(modules: Sequence[str]) -> tuple[list[str], float]:
    """Import `modules` best-effort before any CUDA init; return `(loaded, s)`."""
    os.environ.setdefault("PYTORCH_NVML_BASED_CUDA_CHECK", "1")
    t0 = time.monotonic()
    loaded: list[str] = []
    for mod_name in modules:
        with contextlib.suppress(ImportError):
            importlib.import_module(mod_name)
            loaded.append(mod_name)
    _maybe_prewarm_cute_dsl_identity(loaded)
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and torch_mod.cuda.is_initialized():
        raise RuntimeError(
            "CUDA was initialized during warm-pool preload; refusing to fork"
        )
    _shutdown_nvml_before_fork()
    return loaded, time.monotonic() - t0


def close_fds_quietly(fds: Sequence[int]) -> None:
    """Close non-negative FDs, ignoring `OSError`."""
    for fd in fds:
        if fd >= 0:
            with contextlib.suppress(OSError):
                os.close(fd)


def teardown_daemon_resources(
    socket_path: str,
    server_sock: socket.socket | None,
    health_server: http.server.HTTPServer | None,
    standby_pids: Sequence[int],
    active_jobs: Sequence[tuple[int, socket.socket | None]],
    wakeup_fds: tuple[int, int],
    prev_handlers: dict[signal.Signals, Any],
) -> None:
    """Shut down sockets, terminate/reap children, and restore signal handlers."""
    if health_server is not None:
        health_server.shutdown()
        health_server.server_close()
    if server_sock is not None:
        server_sock.close()
    with contextlib.suppress(OSError):
        os.unlink(socket_path)
    pids = list(standby_pids)
    for pid, client_sock in active_jobs:
        if client_sock is not None:
            with contextlib.suppress(OSError):
                client_sock.close()
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, signal.SIGTERM)
        pids.append(pid)
    reap_pids(pids, timeout_s=2.0)
    close_fds_quietly(wakeup_fds)
    for sig, prev in prev_handlers.items():
        with contextlib.suppress(ValueError):
            signal.signal(sig, prev)


def reap_pids(pids: Sequence[int], timeout_s: float = 2.0) -> None:
    """Wait for children to exit, escalating to `SIGKILL` after `timeout_s`."""
    deadline = time.monotonic() + timeout_s
    for pid in pids:
        while time.monotonic() < deadline:
            try:
                done, _ = os.waitpid(pid, os.WNOHANG)
            except ChildProcessError:
                break
            if done == pid:
                break
            time.sleep(0.02)
        else:
            with contextlib.suppress(ProcessLookupError, ChildProcessError):
                os.kill(pid, signal.SIGKILL)
                os.waitpid(pid, 0)
