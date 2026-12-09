"""Call the separately installed host watchdog from the executor runtime."""

from __future__ import annotations

import json
import socket
import time
from pathlib import Path
from typing import Any

Json = dict[str, Any]


class WatchdogError(RuntimeError):
    """An authenticated watchdog operation was rejected."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(message)


def request(
    path: str | Path, operation: str, *, fds: tuple[int, ...] = (), **params: object
) -> Json:
    """Send one versioned request using the caller's Unix peer identity.

    Parameters
    ----------
    path
        Host-private Unix socket accessible by the trusted executor.
    operation, params
        Watchdog protocol operation and its named inputs.
    fds
        Open lease descriptors required for operations that prove GPU ownership.

    Returns
    -------
    dict
        The host's reply payload.
    """
    message = {"version": 1, "operation": operation, "params": params}
    encoded = json.dumps(message, allow_nan=False).encode() + b"\n"
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        # Coordinated start may verify the grant across an arbiter restart and
        # wait for the previous GPU scope to finish before arming the guard.
        connection.settimeout(35 if operation == "start" and "canhazgpu_grant" in params else 15)
        connection.connect(str(path))
        sent = socket.send_fds(connection, [encoded], fds) if fds else 0
        if sent < len(encoded):
            connection.sendall(encoded[sent:])
        with connection.makefile("rb") as stream:
            reply = json.loads(stream.readline(4 * 1024 * 1024))
    if reply.get("version") != 1:
        raise WatchdogError("version", "Incompatible host watchdog protocol")
    if reply.get("ok") is not True:
        error = reply.get("error", {})
        raise WatchdogError(
            str(error.get("code", "request")), str(error.get("message", "Watchdog request failed"))
        )
    result = reply.get("result")
    if not isinstance(result, dict):
        raise WatchdogError("protocol", "Invalid host watchdog response")
    return result


def boot_time_ns() -> int:
    """Return a host-wide elapsed timestamp including time spent suspended."""
    return time.clock_gettime_ns(time.CLOCK_BOOTTIME)


def process_start_ticks(pid: int) -> int:
    """Return the Linux start-time identity associated with a current PID.

    Parameters
    ----------
    pid
        Process identifier in the current host PID namespace.

    Returns
    -------
    int
        The kernel's process start time in clock ticks since boot.
    """
    # The comm field can contain spaces and parentheses.
    fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    return int(fields[19])
