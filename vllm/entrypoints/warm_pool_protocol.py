# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Stdlib-only wire protocol and thin client for `vllm warm-pool`.

This module imports only Python standard library modules so the CLI thin-client
path (`VLLM_WARM_POOL_SOCKET`) adds minimal overhead with zero `torch` or
`vllm` imports.
"""

import array
import contextlib
import json
import os
import select
import signal
import socket
import struct
import sys
from collections.abc import Sequence
from typing import Any

ENV_WARM_POOL_SOCKET = "VLLM_WARM_POOL_SOCKET"
ENV_WARM_POOL_STRICT = "VLLM_WARM_POOL_STRICT"
DEFAULT_SOCKET_PATH = "/run/vllm-warm-pool.sock"
STRIPPED_CLIENT_ENV_VARS = frozenset({ENV_WARM_POOL_SOCKET, ENV_WARM_POOL_STRICT})

_HEADER_STRUCT = struct.Struct("!I")
_MAX_FRAME_BYTES = 16 * 1024 * 1024
_CONNECT_TIMEOUT_S = 5.0
_HANDOFF_ACK_TIMEOUT_S = 30.0
_MSG_CMSG_CLOEXEC = getattr(socket, "MSG_CMSG_CLOEXEC", 0)
_INT_SIZE = array.array("i").itemsize
# struct ucred returned by SO_PEERCRED: pid, uid, gid.
_UCRED = struct.Struct("iII")


def send_frame(
    sock: socket.socket,
    payload: dict[str, Any],
    fds: Sequence[int] | None = None,
) -> None:
    """Send a length-prefixed JSON frame, optionally attaching file descriptors."""
    data = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    if len(data) > _MAX_FRAME_BYTES:
        raise ValueError(f"Warm pool frame too large: {len(data)} bytes")
    frame = _HEADER_STRUCT.pack(len(data)) + data
    if fds:
        ancdata = [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", fds))]
        sent = sock.sendmsg([frame], ancdata)
        if sent <= 0:
            raise ConnectionError("Warm pool socket closed during sendmsg")
        if sent < len(frame):
            sock.sendall(frame[sent:])
    else:
        sock.sendall(frame)


def peer_uid(sock: socket.socket) -> int | None:
    """Effective uid of the process at the other end of a Unix socket, or
    None where the platform has no `SO_PEERCRED` (it is Linux-only)."""
    so_peercred = getattr(socket, "SO_PEERCRED", None)
    if so_peercred is None:
        return None
    creds = sock.getsockopt(socket.SOL_SOCKET, so_peercred, _UCRED.size)
    return _UCRED.unpack(creds)[1]


def check_peer_is_self(sock: socket.socket) -> None:
    """Refuse a peer running as another user.

    Exec requests carry argv, the full environment and stdio descriptors, so
    the daemon and its clients only talk to processes of their own user.

    Raises:
        PermissionError: The peer runs as another user.
        OSError: The peer's credentials cannot be read.

    """
    uid = peer_uid(sock)
    if uid is not None and uid != os.geteuid():
        raise PermissionError(
            f"Warm pool peer runs as uid {uid}, not uid {os.geteuid()}"
        )


def _recv_exact(sock: socket.socket, size: int) -> bytes:
    chunks: list[bytes] = []
    remaining = size
    while remaining > 0:
        chunk = sock.recv(remaining)
        if not chunk:
            raise EOFError("Warm pool socket closed before frame completed")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def recv_frame(
    sock: socket.socket,
    max_fds: int = 0,
) -> tuple[dict[str, Any], list[int]]:
    """Receive a length-prefixed JSON frame and any attached `SCM_RIGHTS` FDs."""
    received_fds: list[int] = []
    header_parts: list[bytes] = []
    remaining = _HEADER_STRUCT.size
    cmsg_space = socket.CMSG_SPACE(max_fds * _INT_SIZE) if max_fds > 0 else 0

    try:
        while remaining > 0:
            if cmsg_space > 0:
                chunk, ancdata, flags, _ = sock.recvmsg(
                    remaining, cmsg_space, _MSG_CMSG_CLOEXEC
                )
                for level, ctype, cdata in ancdata:
                    if level == socket.SOL_SOCKET and ctype == socket.SCM_RIGHTS:
                        arr = array.array("i")
                        arr.frombytes(cdata[: len(cdata) - (len(cdata) % _INT_SIZE)])
                        received_fds.extend(arr)
                if flags & getattr(socket, "MSG_CTRUNC", 0):
                    raise OSError("SCM_RIGHTS control message truncated")
            else:
                chunk = sock.recv(remaining)
            if not chunk:
                raise EOFError("Warm pool socket closed")
            header_parts.append(chunk)
            remaining -= len(chunk)

        (body_len,) = _HEADER_STRUCT.unpack(b"".join(header_parts))
        if body_len > _MAX_FRAME_BYTES:
            raise ValueError(f"Warm pool frame too large: {body_len} bytes")
        body = _recv_exact(sock, body_len) if body_len > 0 else b"{}"
        payload = json.loads(body.decode("utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("Warm pool frame payload must be a JSON object")
        return payload, received_fds
    except BaseException:
        for fd in received_fds:
            with contextlib.suppress(OSError):
                os.close(fd)
        raise


def _is_strict_mode() -> bool:
    return os.environ.get(ENV_WARM_POOL_STRICT, "").strip().lower() in (
        "1",
        "true",
        "yes",
    )


def _prepare_stdio_fds(stdio_fds: tuple[int, int, int]) -> tuple[list[int], list[int]]:
    resolved: list[int] = []
    temp_fds: list[int] = []
    for fd in stdio_fds:
        try:
            os.fstat(fd)
            resolved.append(fd)
        except OSError:
            null_fd = os.open(os.devnull, os.O_RDWR)
            resolved.append(null_fd)
            temp_fds.append(null_fd)
    return resolved, temp_fds


def drain_pipe(fd: int) -> None:
    with contextlib.suppress(BlockingIOError, OSError):
        while os.read(fd, 64):
            pass


def _flush_pending_signals(sock: socket.socket, pending: list[int]) -> None:
    while pending:
        sig = pending.pop(0)
        with contextlib.suppress(OSError):
            send_frame(sock, {"type": "signal", "signum": sig})


def try_exec_via_warm_pool(
    argv: list[str] | None = None,
    *,
    stdio_fds: tuple[int, int, int] = (0, 1, 2),
) -> int | None:
    """Delegate CLI execution to a running `vllm warm-pool` daemon if configured.

    Returns the adopted process's integer exit code if delegated (or `1` on
    failure when `VLLM_WARM_POOL_STRICT=1`), or `None` to fall back locally.
    """
    sock_path = os.environ.get(ENV_WARM_POOL_SOCKET, "").strip()
    if not sock_path:
        return None

    cmd_argv = list(sys.argv if argv is None else argv)
    if len(cmd_argv) > 1 and cmd_argv[1] == "warm-pool":
        return None

    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(Exception):
            stream.flush()

    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sig_r, sig_w = os.pipe()
    os.set_blocking(sig_r, False)
    os.set_blocking(sig_w, False)
    pending_signals: list[int] = []
    prev_handlers: dict[signal.Signals, Any] = {}
    temp_fds: list[int] = []
    started = False

    def _on_signal(signum: int, _frame: Any) -> None:
        pending_signals.append(signum)
        with contextlib.suppress(OSError):
            os.write(sig_w, b"\x01")

    try:
        sock.settimeout(_CONNECT_TIMEOUT_S)
        sock.connect(sock_path)
        check_peer_is_self(sock)
        for sig in (signal.SIGINT, signal.SIGTERM):
            with contextlib.suppress(ValueError):
                prev_handlers[sig] = signal.signal(sig, _on_signal)

        clean_env = {
            k: v for k, v in os.environ.items() if k not in STRIPPED_CLIENT_ENV_VARS
        }
        send_fds, temp_fds = _prepare_stdio_fds(stdio_fds)
        sock.settimeout(_HANDOFF_ACK_TIMEOUT_S)
        send_frame(
            sock,
            {
                "type": "exec",
                "argv": cmd_argv,
                "env": clean_env,
                "cwd": os.getcwd(),
            },
            fds=send_fds,
        )

        msg, _ = recv_frame(sock)
        if msg.get("type") != "started":
            raise RuntimeError(f"Unexpected warm pool response: {msg!r}")
        started = True
        sock.settimeout(None)

        if pending_signals:
            drain_pipe(sig_r)
            _flush_pending_signals(sock, pending_signals)

        while True:
            readable, _, _ = select.select([sock, sig_r], [], [])
            if sig_r in readable:
                drain_pipe(sig_r)
                _flush_pending_signals(sock, pending_signals)
            if sock in readable:
                msg, _ = recv_frame(sock)
                if msg.get("type") == "exit":
                    return int(msg.get("returncode", 1))
    except (OSError, EOFError, ValueError, RuntimeError) as exc:
        if started:
            sys.stderr.write(
                f"[vllm-warm-pool] Lost connection to daemon after handoff: {exc}\n"
            )
            sys.stderr.flush()
            return 1
        if _is_strict_mode():
            sys.stderr.write(
                f"[vllm-warm-pool] Strict mode error ({sock_path}): {exc}\n"
            )
            sys.stderr.flush()
            return 1
        sys.stderr.write(
            f"[vllm-warm-pool] Warning: warm pool unavailable ({sock_path}: {exc}); "
            "falling back to local execution.\n"
        )
        sys.stderr.flush()
        return None
    finally:
        for sig, prev in prev_handlers.items():
            with contextlib.suppress(ValueError):
                signal.signal(sig, prev)
        for fd in (*temp_fds, sig_r, sig_w):
            with contextlib.suppress(OSError):
                os.close(fd)
        with contextlib.suppress(OSError):
            sock.close()
