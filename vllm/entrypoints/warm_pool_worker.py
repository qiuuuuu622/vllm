# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Standby child runner and pre-forked standby pool for `vllm warm-pool`."""

import contextlib
import logging
import os
import signal
import socket
import sys
import traceback
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from vllm.entrypoints.warm_pool_protocol import (
    STRIPPED_CLIENT_ENV_VARS,
    recv_frame,
    send_frame,
)
from vllm.entrypoints.warm_pool_runtime import (
    close_inherited_fds,
    kill_process_or_group,
    redirect_stdio,
)


def run_vllm_cli_main() -> int:
    """Default standby entrypoint invoking the vLLM CLI directly."""
    from vllm.entrypoints.cli.main import main

    main(bypass_warm_pool=True)
    return 0


def standby_worker_main(
    child_sock: socket.socket,
    fallback_close_fds: Sequence[int],
    entrypoint: Callable[[], int | None],
) -> None:
    """Block on `child_sock` until handed an exec payload, then run and exit."""
    for sig in (signal.SIGCHLD, signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, signal.SIG_DFL)
    close_inherited_fds({0, 1, 2, child_sock.fileno()}, fallback_close_fds)
    try:
        req, fds = recv_frame(child_sock, max_fds=3)
    except (EOFError, OSError):
        os._exit(0)
    if len(fds) != 3:
        os._exit(1)

    redirect_stdio(fds)
    # Isolate each adopted job and its forked GPU workers in a dedicated process
    # group so abrupt client death (e.g. `docker rm -f`) can tear down the whole
    # worker tree and close inherited stdio pipes immediately.
    with contextlib.suppress(OSError):
        os.setpgrp()
    os.environ.clear()
    for key, val in dict(req.get("env", {})).items():
        if key not in STRIPPED_CLIENT_ENV_VARS:
            os.environ[str(key)] = str(val)
    if "vllm.env_override" in sys.modules:
        from vllm.utils.aot_cache_bundle import compute_per_process_compile_jobs

        _jobs = str(compute_per_process_compile_jobs())
        os.environ["PYTORCH_NVML_BASED_CUDA_CHECK"] = "1"
        os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", _jobs)
        os.environ.setdefault("MAX_JOBS", _jobs)
        os.environ.setdefault("CMAKE_BUILD_PARALLEL_LEVEL", _jobs)
        os.environ.setdefault("TRITON_CACHE_AUTOTUNING", "1")
        os.environ.setdefault("TILELANG_CLEANUP_TEMP_FILES", "1")
    sys.argv = [str(arg) for arg in req.get("argv", sys.argv)]

    try:
        send_frame(child_sock, {"type": "ack"})
    finally:
        child_sock.close()

    rc = 0
    try:
        os.chdir(str(req.get("cwd", os.getcwd())))
        res = entrypoint()
        rc = int(res) if res is not None else 0
    except SystemExit as exc:
        if exc.code is None:
            rc = 0
        elif isinstance(exc.code, int):
            rc = exc.code
        else:
            sys.stderr.write(f"{exc.code}\n")
            rc = 1
    except BaseException:
        traceback.print_exc(file=sys.stderr)
        rc = 1
    finally:
        for stream in (sys.stdout, sys.stderr):
            with contextlib.suppress(Exception):
                stream.flush()
        with contextlib.suppress(Exception):
            logging.shutdown()
        os._exit(rc)


@dataclass(slots=True)
class ActiveJob:
    pid: int
    client_sock: socket.socket | None


def handle_client_event(job: ActiveJob) -> None:
    """Forward client signal frames, or SIGKILL the job group on abrupt EOF."""
    sock = job.client_sock
    if sock is None:
        return
    try:
        msg, _ = recv_frame(sock)
        if msg.get("type") == "signal":
            signum = int(msg.get("signum", 0))
            if 0 < signum < signal.NSIG:
                with contextlib.suppress(ProcessLookupError):
                    os.kill(job.pid, signum)
    except (EOFError, OSError, ValueError):
        job.client_sock = None
        with contextlib.suppress(OSError):
            sock.close()
        kill_process_or_group(job.pid, signal.SIGKILL)


def notify_job_exit(job: ActiveJob, returncode: int) -> None:
    """Relay child exit status to client and close its socket."""
    if job.client_sock is None:
        return
    with contextlib.suppress(OSError):
        send_frame(job.client_sock, {"type": "exit", "returncode": returncode})
    with contextlib.suppress(OSError):
        job.client_sock.close()


@dataclass(slots=True)
class StandbyProc:
    pid: int
    parent_sock: socket.socket


class StandbyPool:
    """Queue of pre-forked idle standby processes ready for instant handoff."""

    def __init__(
        self,
        pool_size: int,
        entrypoint: Callable[[], int | None],
        extra_close_fds_fn: Callable[[], list[int]],
    ) -> None:
        self.pool_size = pool_size
        self._entrypoint = entrypoint
        self._extra_close_fds_fn = extra_close_fds_fn
        self._procs: deque[StandbyProc] = deque()

    def __len__(self) -> int:
        return len(self._procs)

    def fds(self) -> list[int]:
        return [proc.parent_sock.fileno() for proc in self._procs]

    def _spawn(self) -> StandbyProc:
        parent_sock, child_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        fallback_fds = self._extra_close_fds_fn() + self.fds() + [parent_sock.fileno()]
        for stream in (sys.stdout, sys.stderr):
            with contextlib.suppress(Exception):
                stream.flush()
        pid = os.fork()
        if pid == 0:
            standby_worker_main(child_sock, fallback_fds, self._entrypoint)
        child_sock.close()
        return StandbyProc(pid=pid, parent_sock=parent_sock)

    def replenish(self) -> None:
        while len(self._procs) < self.pool_size:
            self._procs.append(self._spawn())

    def _pop_live(self) -> StandbyProc:
        while self._procs:
            proc = self._procs.popleft()
            try:
                done_pid, _ = os.waitpid(proc.pid, os.WNOHANG)
            except ChildProcessError:
                done_pid = proc.pid
            if done_pid == 0:
                return proc
            proc.parent_sock.close()
        return self._spawn()

    def handoff(self, req: dict[str, Any], fds: list[int]) -> int:
        payload = {
            "argv": req.get("argv", []),
            "env": req.get("env", {}),
            "cwd": req.get("cwd", "/"),
        }
        last_err: Exception | None = None
        for _ in range(2):
            proc = self._pop_live()
            try:
                proc.parent_sock.settimeout(10.0)
                send_frame(proc.parent_sock, payload, fds=fds)
                ack, _ = recv_frame(proc.parent_sock)
                if ack.get("type") != "ack":
                    raise RuntimeError(f"Bad standby ack: {ack!r}")
                return proc.pid
            except (OSError, EOFError, ValueError, RuntimeError) as exc:
                last_err = exc
                with contextlib.suppress(ProcessLookupError):
                    os.kill(proc.pid, signal.SIGKILL)
            finally:
                proc.parent_sock.close()
        raise RuntimeError(f"Failed standby handoff: {last_err}")

    def remove_pid(self, pid: int) -> bool:
        for proc in list(self._procs):
            if proc.pid == pid:
                self._procs.remove(proc)
                proc.parent_sock.close()
                return True
        return False

    def drain_all(self) -> list[int]:
        pids: list[int] = []
        while self._procs:
            proc = self._procs.popleft()
            proc.parent_sock.close()
            pids.append(proc.pid)
        return pids
