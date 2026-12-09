"""Hold observable VRAM on a booked physical GPU until the executor reclaims it."""

from __future__ import annotations

import contextlib
import ctypes
import errno
import os
import re
import select
import signal
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Literal, NotRequired, TypedDict, cast
from uuid import UUID

from libkernelbot.watchdog import process_start_ticks

_PHYSICAL_UUID = re.compile(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}")
_BOOT_ID = Path("/proc/sys/kernel/random/boot_id")
_MIB = 1024**2
_IDLE_BASELINE_MIB = 4
_AUTHORIZE = b"1"
_STARTUP_S = 10
_STOP_MS = 2000
_PULSE_STOP_MS = 10000
_TELEMETRY_S = 3
_TEARDOWN_TELEMETRY_S = 10
_CU_MEM_ALLOCATION_TYPE_PINNED = 1
_CU_MEM_LOCATION_TYPE_DEVICE = 1
_CU_MEM_ALLOC_GRANULARITY_MINIMUM = 0
_PULSE_INTERVAL_S = 0.4
# One warp spins for a bounded number of GPU clock cycles. Unsigned subtraction
# keeps the bound when the 32-bit clock wraps while the kernel is running.
_PULSE_PTX = b"""
.version 6.0
.target sm_52
.address_size 64
.visible .entry idle_pulse() {
    .reg .pred %continue_pulse;
    .reg .u32 %start, %elapsed;
    mov.u32 %start, %clock;
pulse:
    mov.u32 %elapsed, %clock;
    sub.u32 %elapsed, %elapsed, %start;
    setp.lt.u32 %continue_pulse, %elapsed, 1000000;
    @%continue_pulse bra pulse;
    ret;
}
"""

IdleSignalMode = Literal["vram", "vram_and_sm_pulse"]
IdleSignalState = Literal["ready", "absent", "external", "uncertain"]


class IdleVramError(RuntimeError):
    """An idle VRAM process could not establish a verified allocation."""


class IdleVramOwner(TypedDict):
    """Durable process identity for a booking's GPU allocation.

    Attributes
    ----------
    uuid
        Full physical UUID assigned to this process.
    boot_id, pid, start_ticks
        Host boot and kernel process identity in the executor's PID namespace.
    mib
        Requested allocation size in MiB.
    allocated_bytes
        Actual allocation rounded up to the driver granularity, or zero pending.
    confirmed
        Whether the worker acknowledged allocation and telemetry confirmed it.
    mode
        Active signal mode. Older receipts without this field use VRAM alone.
    signal_memory_mib
        Observed total memory on startup with only the verified pulse owner
        visible, including the worker's CUDA context overhead.
    """

    uuid: str
    boot_id: str
    pid: int
    start_ticks: int
    mib: int
    allocated_bytes: int
    confirmed: bool
    mode: NotRequired[IdleSignalMode]
    signal_memory_mib: NotRequired[int]


def _pidfd_syscall(number: int, *args: int) -> int:
    # The Pixi Python build lacks pidfd APIs. The supported Linux architectures
    # share these system call numbers, as in the host watchdog.
    if os.uname().machine not in {"x86_64", "aarch64"}:
        raise OSError(errno.ENOSYS, "PID file descriptors are unavailable")
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    result = int(libc.syscall(ctypes.c_long(number), *(ctypes.c_long(arg) for arg in args)))
    if result == -1:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))
    return result


@contextlib.contextmanager
def _owned_pidfd(owner: IdleVramOwner) -> Iterator[int | None]:
    fd = None
    try:
        fd = _pidfd_syscall(434, owner["pid"], 0)
        ticks = process_start_ticks(owner["pid"])
    except (FileNotFoundError, ProcessLookupError):
        ticks = None
    except BaseException:
        if fd is not None:
            os.close(fd)
        raise
    try:
        yield fd if ticks == owner["start_ticks"] else None
    finally:
        if fd is not None:
            os.close(fd)


def _exited(pidfd: int, timeout_ms: int = 0) -> bool:
    poller = select.poll()
    poller.register(pidfd, select.POLLIN)
    return any(events & (select.POLLIN | select.POLLHUP) for _, events in poller.poll(timeout_ms))


def _stop_process(pidfd: int, *, graceful_ms: int) -> bool:
    for sig in (signal.SIGTERM, signal.SIGKILL):
        if _exited(pidfd):
            return True
        with contextlib.suppress(ProcessLookupError):
            _pidfd_syscall(424, pidfd, sig, 0, 0)
        if _exited(pidfd, graceful_ms if sig == signal.SIGTERM else _STOP_MS):
            return True
    return False


def _device_usage(device: str) -> tuple[int, int, tuple[int, ...]]:
    command = ["nvidia-smi", "--id", device, "--format=csv,noheader,nounits"]
    row = subprocess.check_output(
        [*command, "--query-gpu=uuid,utilization.gpu,memory.used"],
        text=True,
        timeout=_TELEMETRY_S,
    ).strip()
    uuid, utilization, memory = (column.strip() for column in row.split(","))
    if uuid != device or not utilization.isdecimal() or not memory.isdecimal():
        raise ValueError("Invalid telemetry for the booked GPU")
    output = subprocess.check_output(
        [*command, "--query-compute-apps=pid"],
        text=True,
        timeout=_TELEMETRY_S,
    ).strip()
    processes = (
        ()
        if output == "No running processes found"
        else tuple(int(pid) for pid in output.splitlines())
    )
    return int(utilization), int(memory), processes


def _observe(device: str, owner: IdleVramOwner) -> tuple[IdleSignalState, int | None]:
    if owner["uuid"] != device:
        return "uncertain", None
    try:
        if owner["boot_id"] != _BOOT_ID.read_text().strip():
            return "absent", None
        with _owned_pidfd(owner) as pidfd:
            utilization, used_mib, processes = _device_usage(device)
            live_owner = pidfd is not None and not _exited(pidfd)
            pulse_mode = owner.get("mode", "vram") == "vram_and_sm_pulse"
            own_pid = owner["pid"] if live_owner and pulse_mode else None
            if any(pid != own_pid for pid in processes):
                return "external", used_mib
            if not live_owner:
                clean = utilization == 0 and used_mib <= _IDLE_BASELINE_MIB
                return ("absent" if clean else "uncertain"), used_mib
            if not pulse_mode and utilization:
                return "external", used_mib
            allocated_mib = (owner["allocated_bytes"] + _MIB - 1) // _MIB
            if not owner["confirmed"] or allocated_mib < owner["mib"] or used_mib < allocated_mib:
                return "uncertain", used_mib
            if pulse_mode and own_pid not in processes:
                return "uncertain", used_mib
            expected_mib = owner.get("signal_memory_mib") if pulse_mode else allocated_mib
            if expected_mib is not None and used_mib > expected_mib + _IDLE_BASELINE_MIB:
                return "external", used_mib
            return "ready", used_mib
    except (OSError, ValueError, subprocess.SubprocessError):
        return "uncertain", None


def inspect(device: str, owner: IdleVramOwner) -> IdleSignalState:
    """Check a persisted allocation against current process and device evidence.

    Parameters
    ----------
    device
        Booked physical GPU UUID.
    owner
        Durable process receipt for this booking.

    Returns
    -------
    IdleSignalState
        A confirmed live signal, verified absence, external use, or
        inconclusive evidence about the owned worker.
    """
    return _observe(device, owner)[0]


def stop_owned_worker(device: str, owner: IdleVramOwner) -> bool:
    """Confirm the verified booking process has exited, even on a busy GPU.

    Parameters
    ----------
    device
        Booked physical GPU UUID. Hold its project flock during the operation.
    owner
        Durable process receipt, including one for a pending allocation.

    Returns
    -------
    bool
        Whether the recorded worker is verified gone. Foreign processes and
        their GPU usage are unaffected.
    """
    if owner["uuid"] != device:
        return False
    try:
        if owner["boot_id"] != _BOOT_ID.read_text().strip():
            return True
        with _owned_pidfd(owner) as pidfd:
            # Unlike a contextless signal, the pulse must destroy a CUDA context.
            pulse = owner.get("mode") == "vram_and_sm_pulse"
            return pidfd is None or _stop_process(pidfd, graceful_ms=_PULSE_STOP_MS if pulse else _STOP_MS)
    except (OSError, ValueError):
        return False


def stop(device: str, owner: IdleVramOwner) -> bool:
    """Stop the verified worker and confirm strict idle telemetry.

    Parameters
    ----------
    device
        Booked physical GPU UUID. Hold its project flock during this operation.
    owner
        Durable identity for the booking worker.

    Returns
    -------
    bool
        Whether the worker exited and telemetry shows zero compute PIDs,
        zero percent utilization, and at most four MiB of memory in use.
    """
    if not stop_owned_worker(device, owner):
        return False
    try:
        deadline = time.monotonic() + _TEARDOWN_TELEMETRY_S
        while True:
            try:
                utilization, used_mib, processes = _device_usage(device)
            except subprocess.TimeoutExpired:
                # Context teardown can temporarily delay queries to the driver.
                pass
            else:
                if any(pid != owner["pid"] for pid in processes):
                    return False
                if not processes and utilization == 0 and used_mib <= _IDLE_BASELINE_MIB:
                    return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.05)
    except (OSError, ValueError, subprocess.SubprocessError):
        return False


def _confirmed_owner(channel: socket.socket, pending: IdleVramOwner) -> IdleVramOwner:
    with channel.makefile("rb") as reply:
        response = reply.readline(1024)
    if response.startswith(b"error ") and response.endswith(b"\n"):
        raise IdleVramError(response[6:-1].decode(errors="replace"))
    if not response.endswith(b"\n") or not response[:-1].isdigit():
        raise IdleVramError("Idle VRAM worker exited before acknowledging allocation")
    allocated = pending.copy()
    allocated["allocated_bytes"] = int(response)
    allocated["confirmed"] = True
    deadline = time.monotonic() + _TELEMETRY_S
    while True:
        state, used_mib = _observe(pending["uuid"], allocated)
        if state == "ready":
            if allocated.get("mode") == "vram_and_sm_pulse" and used_mib is not None:
                allocated["signal_memory_mib"] = used_mib
            return allocated
        if state in {"absent", "external"} or time.monotonic() >= deadline:
            raise IdleVramError("Cannot verify idle VRAM in GPU telemetry")
        time.sleep(0.05)


def start(
    device: str,
    mib: int,
    record_owner: Callable[[IdleVramOwner], None],
    *,
    mode: IdleSignalMode = "vram",
) -> IdleVramOwner:
    """Allocate VRAM after writing the worker's identity to durable storage.

    Parameters
    ----------
    device, mib
        Booked physical GPU UUID and requested positive allocation size in MiB.
        Hold the UUID flock while starting or reconciling its allocation.
    record_owner
        Persists the pending process receipt before it gets permission to
        allocate. After success, persist the returned confirmed receipt.
    mode
        Whether to hold VRAM alone or also run a bounded periodic CUDA pulse.

    Returns
    -------
    IdleVramOwner
        Confirmed process identity and allocation evidence.

    Raises
    ------
    IdleVramError
        The worker failed to start, allocate, or appear in device telemetry.
    """
    if not _PHYSICAL_UUID.fullmatch(device):
        raise IdleVramError("Idle VRAM requires a full physical GPU UUID")
    if type(mib) is not int or mib <= 0 or ctypes.c_size_t(mib * _MIB).value != mib * _MIB:
        raise IdleVramError("Invalid idle VRAM size")
    if mode not in ("vram", "vram_and_sm_pulse"):
        raise IdleVramError(f"Unsupported idle signal mode: {mode}")
    pending: IdleVramOwner | None = None
    authorized = False
    confirmed = False
    try:
        parent, child = socket.socketpair()
        with parent, child:
            process = subprocess.Popen(
                [sys.executable, "-m", __name__, device, str(mib), str(child.fileno()), mode],
                env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
                pass_fds=(child.fileno(),),
                start_new_session=True,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
            )
            child.close()
            threading.Thread(target=process.wait, daemon=True).start()
            pending = IdleVramOwner(
                uuid=device,
                boot_id=_BOOT_ID.read_text().strip(),
                pid=process.pid,
                start_ticks=process_start_ticks(process.pid),
                mib=mib,
                allocated_bytes=0,
                confirmed=False,
                mode=mode,
            )
            record_owner(pending)
            parent.settimeout(_STARTUP_S)
            authorized = True
            parent.sendall(_AUTHORIZE)
            owner = _confirmed_owner(parent, pending)
            confirmed = True
            return owner
    except (OSError, subprocess.SubprocessError) as exc:
        raise IdleVramError("Idle VRAM worker could not establish its allocation") from exc
    finally:
        if authorized and not confirmed and pending is not None:
            stop(device, pending)


class _MemoryLocation(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]


class _AllocationProperties(ctypes.Structure):
    # CUDA Driver API CUmemAllocationProp_v1. Keep optional flags zero.
    _fields_ = [
        ("type", ctypes.c_int),
        ("requested_handle_types", ctypes.c_int),
        ("location", _MemoryLocation),
        ("win32_handle_metadata", ctypes.c_void_p),
        ("flags", ctypes.c_ubyte * 8),
    ]


@contextlib.contextmanager
def _sm_pulse(call: Callable[..., None], cuda_device: ctypes.c_int) -> Iterator[Callable[[], None]]:
    context = ctypes.c_void_p()
    call("cuCtxCreate_v2", ctypes.byref(context), 0, cuda_device)
    try:
        module = ctypes.c_void_p()
        function = ctypes.c_void_p()
        call("cuModuleLoadData", ctypes.byref(module), ctypes.c_char_p(_PULSE_PTX))
        call("cuModuleGetFunction", ctypes.byref(function), module, b"idle_pulse")

        def pulse() -> None:
            call("cuLaunchKernel", function, 1, 1, 1, 32, 1, 1, 0, None, None, None)
            call("cuCtxSynchronize")

        yield pulse
    finally:
        call("cuCtxDestroy_v2", context)


def _hold(device: str, mib: int, gate: socket.socket, mode: IdleSignalMode = "vram") -> None:
    # Full UUID filtering and a driver-side identity check prevent an accidental
    # allocation on another device if numbering or CUDA visibility changes.
    os.environ["CUDA_VISIBLE_DEVICES"] = device
    signals = {signal.SIGTERM}
    # Any threads created by the driver must inherit the mask.
    signal.pthread_sigmask(signal.SIG_BLOCK, signals)
    driver = ctypes.CDLL("libcuda.so.1")
    cuda_device = ctypes.c_int()
    driver_uuid = (ctypes.c_ubyte * 16)()
    granularity = ctypes.c_size_t()
    handle = ctypes.c_uint64()

    def call(name: str, *args: object) -> None:
        try:
            function = getattr(driver, name)
        except AttributeError as exc:
            raise IdleVramError(f"CUDA driver does not provide {name} for {mode}") from exc
        result = function(*args)
        if result:
            raise IdleVramError(f"{name} failed with CUDA error {result}")

    call("cuInit", 0)
    call("cuDeviceGet", ctypes.byref(cuda_device), 0)
    call("cuDeviceGetUuid_v2", ctypes.byref(driver_uuid), cuda_device)
    if UUID(bytes=bytes(driver_uuid)) != UUID(device.removeprefix("GPU-")):
        raise IdleVramError("CUDA resolved a different physical UUID")
    properties = _AllocationProperties(
        type=_CU_MEM_ALLOCATION_TYPE_PINNED,
        location=_MemoryLocation(_CU_MEM_LOCATION_TYPE_DEVICE, cuda_device.value),
    )
    call(
        "cuMemGetAllocationGranularity",
        ctypes.byref(granularity),
        ctypes.byref(properties),
        _CU_MEM_ALLOC_GRANULARITY_MINIMUM,
    )
    if not granularity.value:
        raise IdleVramError("CUDA reported zero allocation granularity")
    size = ((mib * _MIB + granularity.value - 1) // granularity.value) * granularity.value
    if ctypes.c_size_t(size).value != size:
        raise IdleVramError("Rounded idle allocation size cannot be represented")
    call("cuMemCreate", ctypes.byref(handle), ctypes.c_size_t(size), ctypes.byref(properties), 0)
    try:
        pulse_scope = (
            _sm_pulse(call, cuda_device)
            if mode == "vram_and_sm_pulse"
            else contextlib.nullcontext()
        )
        with pulse_scope as pulse:
            if pulse is not None:
                # A successful first launch confirms JIT and driver support before
                # this worker can be published as an available booking.
                pulse()
            with contextlib.suppress(BrokenPipeError, ConnectionResetError):
                gate.sendall(f"{size}\n".encode("ascii"))
            gate.close()
            if pulse is None:
                signal.sigwait(signals)
            else:
                while signal.sigtimedwait(signals, _PULSE_INTERVAL_S) is None:
                    pulse()
    finally:
        call("cuMemRelease", handle)


if __name__ == "__main__":
    uuid, size, descriptor, signal_mode = sys.argv[1:]
    with socket.socket(fileno=int(descriptor)) as channel:
        if channel.recv(1) == _AUTHORIZE:
            try:
                if signal_mode not in ("vram", "vram_and_sm_pulse"):
                    raise IdleVramError(f"Unsupported idle signal mode: {signal_mode}")
                _hold(uuid, int(size), channel, cast(IdleSignalMode, signal_mode))
            except (IdleVramError, OSError) as exc:
                message = str(exc).replace("\n", " ").encode()[:1000]
                with contextlib.suppress(OSError):
                    channel.sendall(b"error " + message + b"\n")
                raise SystemExit(1) from exc
