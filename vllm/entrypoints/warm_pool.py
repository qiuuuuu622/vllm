# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zero-VRAM warm-standby fork Zygote process pool daemon (`vllm warm-pool`)."""

import contextlib
import errno
import http.server
import os
import select
import signal
import socket
import sys
from collections.abc import Callable, Sequence
from typing import Any, Literal

from vllm.entrypoints.warm_pool_preload import preload_module_list
from vllm.entrypoints.warm_pool_protocol import (
    DEFAULT_SOCKET_PATH,
    check_peer_is_self,
    drain_pipe,
    recv_frame,
    send_frame,
)
from vllm.entrypoints.warm_pool_runtime import (
    bind_unix_socket,
    close_fds_quietly,
    start_health_server,
    status_to_returncode,
    teardown_daemon_resources,
)
from vllm.entrypoints.warm_pool_worker import (
    ActiveJob,
    StandbyPool,
    handle_client_event,
    notify_job_exit,
    run_vllm_cli_main,
)

PRELOAD_DEPS: tuple[str, ...] = (
    "numpy",
    "pydantic",
    "zmq",
    "torch",
    "triton",
    "transformers",
    "humming",
    "cutlass",
)
PRELOAD_VLLM: tuple[str, ...] = (
    "vllm.config",
    "vllm.v1.engine.core",
    "vllm.v1.worker.gpu_worker",
    "vllm.entrypoints.cli.serve",
)
PreloadMode = Literal["deps-only", "full"]
VALID_PRELOAD_MODES: tuple[PreloadMode, ...] = ("deps-only", "full")


def _log(msg: str) -> None:
    sys.stderr.write(f"[vllm-warm-pool pid={os.getpid()}] {msg}\n")
    sys.stderr.flush()


class WarmPoolDaemon:
    """Persistent zero-VRAM fork Zygote daemon serving `vllm warm-pool`."""

    def __init__(
        self,
        socket_path: str = DEFAULT_SOCKET_PATH,
        pool_size: int = 1,
        preload_mode: PreloadMode = "deps-only",
        health_port: int | None = None,
        extra_imports: Sequence[str] = (),
        *,
        health_host: str = "0.0.0.0",
        preload_modules: Sequence[str] | None = None,
        child_entrypoint: Callable[[], int | None] | None = None,
    ) -> None:
        if pool_size < 1:
            raise ValueError(f"pool_size must be >= 1, got {pool_size}")
        if preload_mode not in VALID_PRELOAD_MODES:
            raise ValueError(f"Invalid preload_mode: {preload_mode!r}")
        self.socket_path = socket_path
        self.pool_size = pool_size
        self.preload_mode: PreloadMode = preload_mode
        self.health_port = health_port
        self.health_host = health_host
        self.extra_imports = tuple(extra_imports)
        self._preload_modules = (
            None if preload_modules is None else tuple(preload_modules)
        )
        self._preloaded = False
        self._preload_s = 0.0
        self._stop_requested = False
        self._active_jobs: dict[int, ActiveJob] = {}
        self._server_sock: socket.socket | None = None
        self._health_server: http.server.HTTPServer | None = None
        self._wakeup_r = self._wakeup_w = -1
        self._pool = StandbyPool(
            pool_size, child_entrypoint or run_vllm_cli_main, self._known_daemon_fds
        )
        self._health_state: dict[str, Any] = {}
        self._refresh_health_state()

    def _modules_to_preload(self) -> tuple[str, ...]:
        if self._preload_modules is not None:
            return self._preload_modules
        mods = ["vllm.env_override"] if self.preload_mode == "full" else []
        mods.extend(PRELOAD_DEPS)
        if self.preload_mode == "full":
            mods.extend(PRELOAD_VLLM)
        mods.extend(self.extra_imports)
        return tuple(dict.fromkeys(mods))

    def _refresh_health_state(self) -> None:
        self._health_state = {
            "status": "ok",
            "preload_mode": self.preload_mode,
            "pool_size": self.pool_size,
            "ready_standby": len(self._pool),
            "active_jobs": len(self._active_jobs),
            "preload_s": round(self._preload_s, 3),
        }

    def preload(self) -> list[str]:
        """Pre-import configured modules once in the parent before forking."""
        if self._preloaded:
            return []
        loaded, self._preload_s = preload_module_list(self._modules_to_preload())
        self._preloaded = True
        self._refresh_health_state()
        _log(
            f"Preloaded {len(loaded)} modules (mode={self.preload_mode}) "
            f"in {self._preload_s:.2f}s"
        )
        return loaded

    def _notify_wakeup(self) -> None:
        if self._wakeup_w >= 0:
            with contextlib.suppress(OSError):
                os.write(self._wakeup_w, b"\x01")

    def request_stop(self) -> None:
        self._stop_requested = True
        self._notify_wakeup()

    def _known_daemon_fds(self) -> list[int]:
        fds = [fd for fd in (self._wakeup_r, self._wakeup_w) if fd >= 0]
        for srv in (self._server_sock, self._health_server):
            if srv is not None:
                fds.append(srv.fileno())
        active_http_fds = getattr(self._health_server, "active_request_fds", None)
        if callable(active_http_fds):
            fds.extend(active_http_fds())
        fds.extend(
            j.client_sock.fileno()
            for j in self._active_jobs.values()
            if j.client_sock is not None
        )
        return fds

    def _replenish(self) -> None:
        if not self._stop_requested:
            self._pool.replenish()
        self._refresh_health_state()

    def _accept_client(self) -> None:
        assert self._server_sock is not None
        client_sock, _ = self._server_sock.accept()
        try:
            check_peer_is_self(client_sock)
        except OSError as exc:
            _log(f"Rejected warm pool client: {exc}")
            client_sock.close()
            return
        fds: list[int] = []
        try:
            client_sock.settimeout(5.0)
            req, fds = recv_frame(client_sock, max_fds=3)
            if req.get("type") != "exec" or len(fds) != 3:
                raise ValueError("Invalid warm pool exec request")
            child_pid = self._pool.handoff(req, fds)
            close_fds_quietly(fds)
            fds.clear()
            client_sock.settimeout(None)
            self._active_jobs[child_pid] = ActiveJob(child_pid, client_sock)
            send_frame(client_sock, {"type": "started", "pid": child_pid})
            _log(
                f"Accepted client handoff -> child pid={child_pid} "
                f"(active_jobs={len(self._active_jobs)})"
            )
            self._replenish()
        except (OSError, EOFError, ValueError, RuntimeError):
            with contextlib.suppress(OSError):
                client_sock.close()
        finally:
            close_fds_quietly(fds)

    def _reap_children(self) -> None:
        standby_died = False
        while True:
            try:
                pid, status = os.waitpid(-1, os.WNOHANG)
            except ChildProcessError:
                break
            if pid <= 0:
                break
            job = self._active_jobs.pop(pid, None)
            if job is not None:
                notify_job_exit(job, status_to_returncode(status))
            elif self._pool.remove_pid(pid):
                standby_died = True
        self._replenish() if standby_died else self._refresh_health_state()

    def _cleanup(self, prev_handlers: dict[signal.Signals, Any]) -> None:
        active = [(j.pid, j.client_sock) for j in self._active_jobs.values()]
        self._active_jobs.clear()
        teardown_daemon_resources(
            self.socket_path,
            self._server_sock,
            self._health_server,
            self._pool.drain_all(),
            active,
            (self._wakeup_r, self._wakeup_w),
            prev_handlers,
        )
        self._server_sock = None
        self._health_server = None
        self._wakeup_r = self._wakeup_w = -1

    def serve_forever(self) -> None:
        """Preload modules, pre-fork standby workers, and serve handoffs."""
        self.preload()
        self._wakeup_r, self._wakeup_w = os.pipe()
        os.set_blocking(self._wakeup_r, False)
        os.set_blocking(self._wakeup_w, False)
        prev_handlers = {
            sig: signal.signal(sig, fn)
            for sig, fn in (
                (signal.SIGCHLD, lambda _s, _f: self._notify_wakeup()),
                (signal.SIGINT, lambda _s, _f: self.request_stop()),
                (signal.SIGTERM, lambda _s, _f: self.request_stop()),
            )
        }
        try:
            self._replenish()
            self._server_sock = bind_unix_socket(self.socket_path)
            if self.health_port is not None:
                self._health_server, _ = start_health_server(
                    self.health_host, self.health_port, lambda: self._health_state
                )
            self._refresh_health_state()
            _log(
                f"Listening on {self.socket_path} (pool_size={self.pool_size}, "
                f"preload_mode={self.preload_mode})"
            )
            self._event_loop()
        finally:
            self._cleanup(prev_handlers)

    def _event_loop(self) -> None:
        assert self._server_sock is not None
        while not self._stop_requested:
            sock_to_job = {
                j.client_sock: j
                for j in self._active_jobs.values()
                if j.client_sock is not None
            }
            watch: list[Any] = [self._wakeup_r, self._server_sock, *sock_to_job]
            try:
                readable, _, _ = select.select(watch, [], [], 1.0)
            except OSError as exc:
                if exc.errno == errno.EINTR:
                    continue
                raise
            if self._wakeup_r in readable:
                drain_pipe(self._wakeup_r)
                self._reap_children()
            if self._stop_requested:
                break
            if self._server_sock in readable:
                self._accept_client()
            for sock in readable:
                if (job := sock_to_job.get(sock)) is not None:
                    handle_client_event(job)
