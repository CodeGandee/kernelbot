"""Exercise GPU allocation identity and process recovery without a CUDA device."""

from __future__ import annotations

import ctypes
import json
import os
import socket
import subprocess
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import cast
from uuid import UUID

import pytest
from libkernelbot import gpu_idle_vram as idle
from libkernelbot.watchdog import process_start_ticks

DEVICE = "GPU-a427d464-edfc-c78f-cd74-dd76387efab6"
OTHER = "GPU-a427d464-edfc-c78f-cd74-dd76387efab7"
OWNER_GATED_WORKER = r"""
import json
import os
import signal
import socket
import sys
from pathlib import Path

device, mib, descriptor, mode, receipt, ready = sys.argv[1:]
with socket.socket(fileno=int(descriptor)) as channel:
    if channel.recv(1) != b"1":
        sys.exit(0)
    owner = json.loads(Path(receipt).read_text())
    assert owner["pid"] == os.getpid()
    assert owner["uuid"] == device
    assert owner["mib"] == int(mib)
    assert owner["mode"] == mode
    assert owner["allocated_bytes"] == 0
    assert not owner["confirmed"]
    if ready == "True":
        channel.sendall(f"{int(mib) * 1024**2}\n".encode())
signal.pause()
"""


@pytest.fixture
def gated_worker(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Iterator[tuple[Path, list[subprocess.Popen[bytes]], Callable[[], None]]]:
    receipt = tmp_path / "owner.json"
    processes: list[subprocess.Popen[bytes]] = []
    real_popen = subprocess.Popen
    ready = True

    def suppress_reply() -> None:
        nonlocal ready
        ready = False

    def spawn(
        command: list[str],
        *,
        env: dict[str, str],
        pass_fds: tuple[int, ...],
        start_new_session: bool,
        stdin: int,
        stdout: int,
    ) -> subprocess.Popen[bytes]:
        assert command[1:3] == ["-m", idle.__name__]
        process = real_popen(
            [sys.executable, "-c", OWNER_GATED_WORKER, *command[3:], str(receipt), str(ready)],
            env=env,
            pass_fds=pass_fds,
            start_new_session=start_new_session,
            stdin=stdin,
            stdout=stdout,
        )
        processes.append(process)
        return process

    monkeypatch.setattr(idle.subprocess, "Popen", spawn)
    try:
        yield receipt, processes, suppress_reply
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
            process.wait(timeout=3)


@pytest.mark.parametrize("mib", [512, 128])
def test_start_confirms_allocation_and_accepts_persisted_owner(
    monkeypatch: pytest.MonkeyPatch,
    gated_worker: tuple[Path, list[subprocess.Popen[bytes]], Callable[[], None]],
    mib: int,
) -> None:
    receipt, processes, _ = gated_worker
    pending: list[idle.IdleVramOwner] = []

    def observed(device: str) -> tuple[int, int, tuple[int, ...]]:
        assert device == DEVICE
        process = processes[0]
        return 0, mib + 4 if process.poll() is None else 0, ()

    def persist(owner: idle.IdleVramOwner) -> None:
        pending.append(owner.copy())
        receipt.write_text(json.dumps(owner))

    monkeypatch.setattr(idle, "_device_usage", observed)
    owner = idle.start(DEVICE, mib, persist)
    assert pending == [{**owner, "allocated_bytes": 0, "confirmed": False}]
    assert owner["confirmed"] is True
    assert idle.inspect(DEVICE, owner) == "ready"
    assert idle.inspect(DEVICE, pending[0]) == "uncertain"
    assert idle.stop(OTHER, owner) is False
    assert processes[0].poll() is None
    assert idle.stop(DEVICE, owner)
    assert idle.inspect(DEVICE, owner) == "absent"


def test_start_leaves_cuda_unauthorized_when_receipt_fails(
    gated_worker: tuple[Path, list[subprocess.Popen[bytes]], Callable[[], None]],
) -> None:
    receipt, processes, _ = gated_worker

    def reject(owner: idle.IdleVramOwner) -> None:
        raise RuntimeError("Cannot persist the owner")

    with pytest.raises(RuntimeError, match="Cannot persist the owner"):
        idle.start(DEVICE, 512, reject)
    assert not receipt.exists()
    assert processes[0].wait(timeout=3) == 0


def test_lost_worker_reply_reconciles_pending_owner(
    monkeypatch: pytest.MonkeyPatch,
    gated_worker: tuple[Path, list[subprocess.Popen[bytes]], Callable[[], None]],
) -> None:
    receipt, processes, suppress_reply = gated_worker
    suppress_reply()
    monkeypatch.setattr(idle, "_device_usage", lambda _: (0, 0, ()))

    def persist(owner: idle.IdleVramOwner) -> None:
        receipt.write_text(json.dumps(owner))

    with pytest.raises(idle.IdleVramError, match="before acknowledging"):
        idle.start(DEVICE, 512, persist)
    recorded: idle.IdleVramOwner = json.loads(receipt.read_text())
    assert not recorded["confirmed"]
    assert processes[0].wait(timeout=3) < 0
    assert idle.inspect(DEVICE, recorded) == "absent"


def test_pulse_worker_only_excludes_its_verified_pid_and_stops_on_takeover(
    monkeypatch: pytest.MonkeyPatch,
    gated_worker: tuple[Path, list[subprocess.Popen[bytes]], Callable[[], None]],
) -> None:
    receipt, processes, _ = gated_worker
    foreign: tuple[int, ...] = ()

    def observed(_: str) -> tuple[int, int, tuple[int, ...]]:
        process = processes[0]
        if process.poll() is None:
            return 2, 600, (process.pid, *foreign)
        return (1, 700, foreign) if foreign else (0, 0, ())

    monkeypatch.setattr(idle, "_device_usage", observed)
    owner = idle.start(
        DEVICE,
        512,
        lambda pending: receipt.write_text(json.dumps(pending)),
        mode="vram_and_sm_pulse",
    )
    assert owner["mode"] == "vram_and_sm_pulse"
    assert owner["signal_memory_mib"] == 600
    assert idle.inspect(DEVICE, owner) == "ready"
    assert idle.inspect(DEVICE, {**owner, "start_ticks": owner["start_ticks"] - 1}) == "external"
    foreign = (processes[0].pid + 1,)
    assert idle.inspect(DEVICE, owner) == "external"
    assert idle.stop_owned_worker(DEVICE, owner)
    assert processes[0].wait(timeout=3) < 0
    assert not idle.stop(DEVICE, owner)
    foreign = ()
    samples = 0

    def delayed_telemetry(device: str) -> tuple[int, int, tuple[int, ...]]:
        nonlocal samples
        samples += 1
        if samples == 1:
            raise subprocess.TimeoutExpired("nvidia-smi", 3)
        return observed(device)

    monkeypatch.setattr(idle, "_device_usage", delayed_telemetry)
    assert idle.stop(DEVICE, owner)
    assert samples == 2


def test_stop_preserves_foreign_process_with_reused_pid(monkeypatch: pytest.MonkeyPatch) -> None:
    with subprocess.Popen(["sleep", "30"]) as foreign:
        try:
            owner: idle.IdleVramOwner = {
                "uuid": DEVICE,
                "boot_id": idle._BOOT_ID.read_text().strip(),
                "pid": foreign.pid,
                "start_ticks": process_start_ticks(foreign.pid) - 1,
                "mib": 512,
                "allocated_bytes": 512 * 1024**2,
                "confirmed": True,
            }
            monkeypatch.setattr(idle, "_device_usage", lambda _: (0, 512, (foreign.pid,)))
            monkeypatch.setattr(idle, "_TEARDOWN_TELEMETRY_S", 0)
            assert idle.inspect(DEVICE, owner) == "external"
            assert not idle.stop(DEVICE, owner)
            assert foreign.poll() is None
        finally:
            foreign.terminate()


@pytest.mark.parametrize("mib,allocated_mib", [(512, 512), (127, 128)])
def test_worker_checks_physical_uuid_and_allocates_requested_bytes(
    monkeypatch: pytest.MonkeyPatch, mib: int, allocated_mib: int
) -> None:
    driver_calls: list[tuple[str, tuple[object, ...]]] = []

    class Driver:
        def __getattr__(self, name: str) -> Callable[..., int]:
            def call(*args: object) -> int:
                driver_calls.append((name, args))
                if name == "cuDeviceGetUuid_v2":
                    address = cast(ctypes.c_void_p, args[0])
                    raw_uuid = ctypes.cast(address, ctypes.POINTER(ctypes.c_ubyte * 16))
                    raw_uuid.contents[:] = list(UUID(DEVICE.removeprefix("GPU-")).bytes)
                if name == "cuMemGetAllocationGranularity":
                    address = cast(ctypes.c_void_p, args[0])
                    size = ctypes.cast(address, ctypes.POINTER(ctypes.c_size_t))
                    size[0] = 2 * 1024**2
                return 0

            return call

    monkeypatch.setattr(idle.ctypes, "CDLL", lambda _: Driver())
    monkeypatch.setattr(idle.signal, "pthread_sigmask", lambda *_: None)
    monkeypatch.setattr(idle.signal, "sigwait", lambda _: None)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", OTHER)
    reader, writer = socket.socketpair()
    with reader, writer:
        idle._hold(DEVICE, mib, writer)
        with reader.makefile("rb") as reply:
            assert int(reply.readline()) == allocated_mib * 1024**2
    call, args = driver_calls[-2]
    assert os.environ["CUDA_VISIBLE_DEVICES"] == DEVICE
    assert call == "cuMemCreate"
    assert isinstance(args[1], ctypes.c_size_t)
    assert args[1].value == allocated_mib * 1024**2
    assert driver_calls[-1][0] == "cuMemRelease"

    driver_calls.clear()
    reader, writer = socket.socketpair()
    with reader, writer:
        with pytest.raises(idle.IdleVramError, match="different physical UUID"):
            idle._hold(OTHER, mib, writer)
        writer.close()
        assert reader.recv(1) == b""
    assert "cuMemCreate" not in [name for name, _ in driver_calls]


@pytest.mark.parametrize("unsupported", [False, True])
def test_pulse_worker_only_acknowledges_after_kernel_launch(
    monkeypatch: pytest.MonkeyPatch, unsupported: bool
) -> None:
    calls: list[str] = []

    class Driver:
        def __getattr__(self, name: str) -> Callable[..., int]:
            if unsupported and name == "cuLaunchKernel":
                raise AttributeError(name)

            def call(*args: object) -> int:
                calls.append(name)
                if name == "cuDeviceGetUuid_v2":
                    address = cast(ctypes.c_void_p, args[0])
                    raw_uuid = ctypes.cast(address, ctypes.POINTER(ctypes.c_ubyte * 16))
                    raw_uuid.contents[:] = list(UUID(DEVICE.removeprefix("GPU-")).bytes)
                if name == "cuMemGetAllocationGranularity":
                    address = cast(ctypes.c_void_p, args[0])
                    size = ctypes.cast(address, ctypes.POINTER(ctypes.c_size_t))
                    size[0] = 2 * 1024**2
                return 0

            return call

    monkeypatch.setattr(idle.ctypes, "CDLL", lambda _: Driver())
    monkeypatch.setattr(idle.signal, "pthread_sigmask", lambda *_: None)
    signals = iter((None, object()))

    def timed_wait(_signals: object, timeout: float) -> object:
        assert timeout == pytest.approx(0.4)
        return next(signals)

    monkeypatch.setattr(idle.signal, "sigtimedwait", timed_wait)
    reader, writer = socket.socketpair()
    with reader, writer:
        if unsupported:
            with pytest.raises(idle.IdleVramError, match="does not provide cuLaunchKernel"):
                idle._hold(DEVICE, 512, writer, "vram_and_sm_pulse")
            writer.close()
            assert reader.recv(1) == b""
        else:
            idle._hold(DEVICE, 512, writer, "vram_and_sm_pulse")
            assert reader.recv(64) == b"536870912\n"
            assert calls.count("cuLaunchKernel") == calls.count("cuCtxSynchronize") == 2
    assert calls[-2:] == ["cuCtxDestroy_v2", "cuMemRelease"]
