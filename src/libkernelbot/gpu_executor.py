"""Acquire shared-host GPUs and run bounded evaluations with durable attempt receipts."""

from __future__ import annotations

import contextlib
import dataclasses
import datetime as dt
import fcntl
import functools
import hashlib
import importlib
import json
import math
import os
import re
import signal
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from libkernelbot import gpu_idle_vram
from libkernelbot.gpu_bookings import Booking, BookingPolicy, BookingRegistry, PolicyConflict
from libkernelbot.run_eval import FullResult
from libkernelbot.watchdog import boot_time_ns, process_start_ticks
from libkernelbot.watchdog import request as watchdog_request

Json = dict[str, Any]
GpuProbe = Callable[[str], tuple[int, bool] | tuple[int, bool, Json]]
EvaluatePass = Callable[[Json, Json], FullResult]
_GPU_UUID = re.compile(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}")
_ATTEMPT = re.compile(r"[A-Za-z0-9_-]{1,128}")


class DeviceContention(RuntimeError):
    """The host observed a foreign GPU process and stopped the affected evaluation."""


class CleanupUncertain(DeviceContention):
    """The evaluation stopped but the device needs operator attention before reuse."""


def _gpu_probe(device: str) -> tuple[int, bool, Json]:
    """Read host index and instantaneous eligibility directly from the local driver."""
    command = ["nvidia-smi", "--id", device, "--format=csv,noheader,nounits"]
    row = (
        subprocess.check_output(
            [*command, "--query-gpu=index,uuid,utilization.gpu,memory.used"],
            text=True,
            timeout=5,
        )
        .strip()
        .split(",")
    )
    index, uuid, usage, memory = [field.strip() for field in row]
    if uuid != device or not usage.isdecimal() or not memory.isdecimal():
        raise ValueError("GPU telemetry does not identify a measurable physical device")
    pids = subprocess.check_output(
        [*command, "--query-compute-apps=pid"],
        text=True,
        timeout=5,
    ).strip()
    compute_pids = (
        [] if pids in {"", "No running processes found"} else list(map(int, pids.splitlines()))
    )
    baseline = {"utilization": int(usage), "used_mib": int(memory), "compute_pids": compute_pids}
    return int(index), not compute_pids and int(usage) == 0 and int(memory) <= 4, baseline


def _json_default(value: object) -> object:
    if isinstance(value, dt.datetime):
        return value.isoformat()
    raise TypeError(f"Unsupported receipt field {type(value)}")


def _write(path: Path, data: Json) -> None:
    """Atomically replace a private JSON record and make the rename durable."""
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as file:
        tmp = Path(file.name)
        try:
            json.dump(data, file, default=_json_default, allow_nan=False)
            file.flush()
            os.fsync(file.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    os.replace(tmp, path)
    descriptor = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


@contextlib.contextmanager
def _locked(path: Path) -> Iterator[None]:
    with path.open("a") as file:
        fcntl.flock(file, fcntl.LOCK_EX)
        yield


def _plugin(callback: EvaluatePass) -> Json:
    args: tuple[Any, ...] = ()
    kwargs: Json = {}
    if isinstance(callback, functools.partial):
        args = callback.args
        kwargs = callback.keywords or {}
        callback = callback.func
    if callback.__module__ == "__main__" or not callback.__name__.isidentifier():
        raise ValueError("Evaluation callback must be importable by the host job process")
    if (
        getattr(importlib.import_module(callback.__module__), callback.__name__, None)
        is not callback
    ):
        raise ValueError("Evaluation callback must be a top-level function")
    return {
        "module": callback.__module__,
        "name": callback.__name__,
        "args": args,
        "kwargs": kwargs,
    }


def _source_revision() -> str | None:
    revision = os.getenv("KERNELBOT_REVISION")
    if revision:
        return revision
    try:
        return subprocess.check_output(
            ["git", "-C", str(Path(__file__).resolve().parents[2]), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


@dataclasses.dataclass(frozen=True)
class _Lease:
    device: str
    index: int
    acquired_at: float
    boot_ns: int
    idle_baseline: Json | None
    marker: Path
    descriptor: int


def _allocate_for_demand(
    demand: list[list[str]], devices: list[str], existing: list[Booking],
    reserve: Callable[[str], bool],
) -> None:
    used: set[str] = set()
    reusable = {
        booking.gpu_uuid for booking in existing
        if booking.state == "booked" and booking.attempt_id is None
    }
    occupied = {booking.gpu_uuid for booking in existing} - reusable
    choices = ([device for device in devices if device in job and device not in occupied]
               for job in demand)
    for job in sorted(choices, key=len):
        for device in sorted(job, key=lambda uuid: uuid not in reusable):
            if device not in used and (device in reusable or reserve(device)):
                used.add(device)
                break


class GpuExecutor:
    """Claim only qualified local GPUs and persist idempotent host responses.

    Parameters
    ----------
    host, state_dir, lock_dir, devices
        Trusted host identity, operator-owned state and shared lock directories,
        and the host's allowed physical device UUIDs.
    evaluate_pass
        Importable trusted evaluator, optionally bound to JSON configuration via
        functools.partial. It must monitor in-flight GPU ownership, observe the
        cancellation file/deadline, clean up its own processes and restore clocks.
    probe
        Local telemetry provider returning the host index and idle verdict.
    watchdog_socket
        Host-private endpoint for independently enforced ranked attempts.
    booking_enabled
        Enable the authoritative GPU booking policy in this lock namespace.
    """

    def __init__(
        self,
        host: str,
        state_dir: Path,
        lock_dir: Path,
        devices: list[str],
        evaluate_pass: EvaluatePass,
        *,
        probe: GpuProbe = _gpu_probe,
        watchdog_socket: str | Path | None = None,
        booking_enabled: bool = False,
    ) -> None:
        if not host or any(not _GPU_UUID.fullmatch(uuid) for uuid in devices):
            raise ValueError("Configured host and physical GPU UUIDs are required")
        self.host = host
        self.state_dir = Path(state_dir).resolve()
        self.lock_dir = Path(lock_dir).resolve()
        self.devices = list(dict.fromkeys(devices))
        self.plugin = _plugin(evaluate_pass)
        self.probe = probe
        self.watchdog_socket = Path(watchdog_socket) if watchdog_socket else None
        self.revision = _source_revision()
        self.state_dir.mkdir(parents=True, mode=0o700, exist_ok=True)
        self.lock_dir.mkdir(parents=True, mode=0o755 if booking_enabled else 0o777, exist_ok=True)
        self.booking_enabled = booking_enabled
        self.bookings = BookingRegistry(self.lock_dir, self.devices) if booking_enabled else None

    def booking_policy(self, payload: Json | None = None) -> Json:
        """Read or conditionally stage the local executor's booking policy."""
        if self.bookings is None:
            return {"error": "unavailable", "detail": "GPU bookings are disabled"}
        try:
            if payload is None:
                return self.bookings.describe_policy()
            return self.bookings.stage(payload)
        except PolicyConflict as exc:
            return {"error": "conflict", "detail": str(exc)}
        except ValueError as exc:
            return {"error": "invalid_policy", "detail": str(exc)}
        except (OSError, sqlite3.Error):
            return {"error": "unavailable", "detail": "GPU booking authority is unavailable"}

    def gpu_bookings(self) -> Json | None:
        """Return an applied local booking snapshot, if the authority is available."""
        try:
            return self.bookings.snapshot() if self.bookings else None
        except (OSError, sqlite3.Error, ValueError):
            return None

    def _device_path(self, device: str, suffix: str) -> Path:
        return self.lock_dir / f"{hashlib.sha256(device.encode()).hexdigest()}.{suffix}"

    @contextlib.contextmanager
    def _device_lock(self, device: str) -> Iterator[int | None]:
        descriptor = os.open(
            self._device_path(device, "lock"),
            os.O_RDONLY | os.O_CREAT | os.O_NOFOLLOW,
            0o666,
        )
        with os.fdopen(descriptor, "rb"):
            try:
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                yield None
            else:
                yield descriptor

    def _held(self, device: str) -> bool:
        return any(
            os.path.lexists(self._device_path(device, suffix))
            for suffix in ("scheduler-owner", "watchdog-maintenance", "watchdog-scope")
        )

    def _probe(self, device: str) -> tuple[int, bool, Json | None]:
        try:
            index, idle, *baseline = self.probe(device)
        except (ValueError, OSError, subprocess.SubprocessError):
            return -1, False, None
        return index, idle, baseline[0] if baseline else None

    def _probe_for_attempt(
        self, device: str, booking: Booking | None, queue_deadline: float,
    ) -> tuple[int, bool, Json | None]:
        if booking is None or booking.state != "recovering":
            return self._probe(device)
        # Driver-wide VRAM accounting can lag after the CUDA process disappears.
        until = min(queue_deadline, time.time() + 1.0)
        while True:
            index, idle, baseline = self._probe(device)
            remaining = until - time.time()
            if (
                idle or not baseline or remaining <= 0
                or baseline.get("compute_pids") != [] or baseline.get("utilization") != 0
            ):
                return index, idle, baseline
            time.sleep(min(0.05, remaining))

    def _attempt_cleared(self, booking: Booking) -> bool:
        # The supervisor publishes verified cleanup before unlinking its marker
        # and releasing the inherited flock. A crash before launch leaves no input.
        if self._held(booking.gpu_uuid):
            return False
        if booking.attempt_id is None:
            return True
        root = self.state_dir / booking.attempt_id
        status = root / "status.json"
        try:
            row = json.loads(status.read_text())
        except FileNotFoundError:
            return not (root / "input.json").exists()
        except (OSError, ValueError):
            return False
        if row.get("state") == "absent":
            return not (root / "input.json").exists()
        return (
            row.get("state") in {"completed", "failed", "timed_out", "cancelled", "contended"}
            and not row.get("cleanup_uncertain")
        )

    def _clear_idle_vram(self, booking: Booking, *, publish: bool = False) -> Booking | None:
        assert self.bookings is not None
        if booking.owner is None:
            return booking
        if not gpu_idle_vram.stop(booking.gpu_uuid, booking.owner):
            self.bookings.save(dataclasses.replace(
                booking, state="draining" if booking.state == "draining" else "recovering",
                reason="Idle CUDA process or allocation exit is unresolved",
            ), publish=publish)
            return None
        booking = dataclasses.replace(booking, owner=None)
        self.bookings.save(booking, publish=publish)
        return booking

    def _reconcile_idle(self, booking: Booking, policy: BookingPolicy) -> None:
        assert self.bookings is not None
        if booking.owner is not None and policy.idle_retention == "keep":
            if (
                booking.owner["mib"] == policy.idle_vram_mib
                and gpu_idle_vram.inspect(booking.gpu_uuid, booking.owner) == "ready"
            ):
                self.bookings.save(dataclasses.replace(booking, state="booked", reason=None))
                return
        booking = self._clear_idle_vram(booking)
        if booking is None:
            return
        if policy.idle_retention == "release":
            self.bookings.save(dataclasses.replace(booking, state="booked", reason=None))
            return
        booking = dataclasses.replace(booking, state="recovering", reason="Waiting for idle GPU")
        self.bookings.save(booking)
        if not self._probe(booking.gpu_uuid)[1]:
            return

        def record_owner(owner: gpu_idle_vram.IdleVramOwner) -> None:
            self.bookings.save(dataclasses.replace(booking, owner=owner))

        try:
            owner = gpu_idle_vram.start(booking.gpu_uuid, policy.idle_vram_mib, record_owner)
        except gpu_idle_vram.IdleVramError:
            current = self.bookings.get(booking.gpu_uuid)
            assert current is not None
            self.bookings.save(dataclasses.replace(current, reason="Idle VRAM allocation failed"))
        else:
            ready = dataclasses.replace(booking, state="booked", owner=owner, reason=None)
            self.bookings.save(ready)

    def recheck_bookings(self, demand: list[list[str]]) -> Json | None:
        """Apply one policy revision against eligible queued demand and local ownership."""
        if self.bookings is None:
            return None
        if not isinstance(demand, list) or any(
            not isinstance(job, list) or not all(isinstance(device, str) for device in job)
            for job in demand
        ):
            raise ValueError("GPU booking demand must contain lists of eligible UUIDs")
        with self.bookings.gate(exclusive=True) as entered, contextlib.ExitStack() as locks:
            if not entered:
                return self.gpu_bookings()
            policy = self.bookings.desired()
            if policy is None:
                return None
            self._recheck(policy, demand, locks)
        return self.gpu_bookings()

    def _recheck(
        self, policy: BookingPolicy, demand: list[list[str]], locks: contextlib.ExitStack,
    ) -> None:
        assert self.bookings is not None
        existing = self.bookings.list_bookings()
        devices = [device for device in policy.eligible_gpu_uuids if device in self.devices]
        demanded = {device for candidates in demand for device in candidates if device in devices}
        locked = {
            row.gpu_uuid for row in existing
            if locks.enter_context(self._device_lock(row.gpu_uuid)) is not None
        }
        clean = {
            row.gpu_uuid for row in existing
            if row.gpu_uuid in locked and self._attempt_cleared(row)
        }
        keep = self._retained_bookings(policy, existing, devices, demanded, clean)
        releases = self._maintain_bookings(policy, existing, locked, clean, keep)
        self._book_waiting_devices(policy, demand, devices)
        self.bookings.publish(policy, releases)

    @staticmethod
    def _retained_bookings(
        policy: BookingPolicy, existing: list[Booking], devices: list[str],
        demanded: set[str], clean: set[str],
    ) -> set[str]:
        active = any(row.attempt_id is not None and row.gpu_uuid not in clean for row in existing)
        keep = [
            row for row in existing if row.gpu_uuid in devices and row.state != "draining"
        ]
        keep.sort(key=lambda row: (row.gpu_uuid in clean, row.gpu_uuid not in demanded))
        keep_devices = {row.gpu_uuid for row in keep[:policy.limit]}
        if not demanded and not active and policy.idle_retention == "release":
            keep_devices.clear()
        if demanded and len(existing) >= policy.limit and demanded - keep_devices:
            # An idle booking that cannot serve queued work can give its slot
            # to another eligible device on the next poll.
            keep_devices.difference_update(clean - demanded)
        return keep_devices

    def _maintain_bookings(
        self, policy: BookingPolicy, existing: list[Booking], locked: set[str],
        clean: set[str], keep_devices: set[str],
    ) -> list[Booking]:
        assert self.bookings is not None
        releases = []
        for row in existing:
            device = row.gpu_uuid
            if device not in keep_devices:
                row = dataclasses.replace(row, state="draining")
                self.bookings.save(row)
                if device in clean:
                    row = self._clear_idle_vram(dataclasses.replace(row, attempt_id=None))
                    if row is not None:
                        self.bookings.save(row)
                        releases.append(row)
            elif device in clean:
                row = dataclasses.replace(row, attempt_id=None, boot_id=self.bookings.boot_id)
                self._reconcile_idle(row, policy)
            elif device in locked:
                self.bookings.save(dataclasses.replace(
                    row, state="recovering", reason="Evaluation cleanup is unresolved",
                ))
            elif row.owner is not None and (
                policy.idle_retention == "release" or row.owner["mib"] != policy.idle_vram_mib
            ):
                self.bookings.save(dataclasses.replace(
                    row, state="recovering", reason="Waiting to update idle VRAM",
                ))
        return releases

    def _book_waiting_devices(
        self, policy: BookingPolicy, demand: list[list[str]], devices: list[str],
    ) -> None:
        assert self.bookings is not None
        existing = self.bookings.list_bookings()
        # Keep verified removals excluded until publication under their locks.
        capacity = policy.limit - len(existing)
        unavailable: set[str] = set()

        def reserve(device: str) -> bool:
            nonlocal capacity
            if capacity <= 0:
                return False
            if device in unavailable:
                return False
            with self._device_lock(device) as fd:
                if fd is None or self._held(device) or not self._probe(device)[1]:
                    unavailable.add(device)
                    return False
                assert self.bookings is not None
                row = self.bookings.reserve(device, policy)
                if row is not None:
                    capacity -= 1
                    self._reconcile_idle(row, policy)
                return row is not None

        if capacity > 0:
            _allocate_for_demand(demand, devices, existing, reserve)

    def handle(self, payload: Json) -> Json:
        """Serve one authenticated claim, reconciliation or cancellation request."""
        op = payload["op"]
        if op == "health":
            return {"host": self.host, "kernelbot_revision": self.revision}
        attempt = payload["attempt_id"]
        if op not in {"claim", "status", "cancel"} or not _ATTEMPT.fullmatch(attempt):
            raise ValueError("Invalid shared GPU request")
        root = self.state_dir / attempt
        root.mkdir(mode=0o700, exist_ok=True)
        with _locked(root / "protocol.lock"):
            status_path = root / "status.json"
            if status_path.exists():
                return self._existing(root, op)
            identity = {
                "attempt_id": attempt,
                "host": self.host,
                "kernelbot_revision": self.revision,
            }
            if op == "claim":
                gate = (
                    self.bookings.gate(exclusive=False) if self.bookings
                    else contextlib.nullcontext(True)
                )
                with gate as entered:
                    result = self._claim(root, identity, payload["request"]) if entered else None
                if result is not None:
                    return result
                state = "busy"
            elif op == "cancel":
                state = "cancelled"
            else:
                # Fence delayed claim RPCs after an authoritative absence check.
                state = "absent"
            record = {**identity, "state": state}
            _write(status_path, record)
            return record

    def _existing(self, root: Path, op: str) -> Json:
        status_path = root / "status.json"
        record = json.loads(status_path.read_text())
        if record["state"] not in {"running", "unresolved"}:
            return record
        spec = json.loads((root / "input.json").read_text())
        watch = spec["placement"].get("watchdog")
        cancellation = None
        if watch and op == "cancel":
            cancellation = _watchdog(watch, "cancel")
        # A dead supervisor cannot finish its receipt. Its container may still exist.
        with (root / "supervisor.lock").open("a") as supervisor:
            try:
                fcntl.flock(supervisor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                if op == "cancel" and (not watch or cancellation.get("verdict") == "cancelled"):
                    (root / "cancel").touch(mode=0o600)
            else:
                if watch:
                    receipt = cancellation or _watchdog(watch, "receipt")
                    record = _recover_host_receipt(root, spec, record, receipt)
                if record["state"] in {"running", "unresolved"}:
                    record.update(
                        state="unresolved", error="Executor cleanup requires reconciliation"
                    )
                _write(status_path, record)
        return record

    def _claim(self, root: Path, identity: Json, request: Json) -> Json | None:
        queue_deadline = float(request["queue_deadline"])
        budget = float(request["execution_timeout_seconds"])
        if not math.isfinite(queue_deadline) or not math.isfinite(budget) or budget <= 0:
            raise ValueError("Invalid shared GPU queue deadline or execution budget")
        allowed = request["devices"].get(self.host, [])
        policy = self.bookings.applied() if self.bookings else None
        if self.bookings and policy is None:
            return None
        for device in self.devices:
            if time.time() >= queue_deadline:
                return None
            if device not in allowed:
                continue
            with self._device_lock(device) as descriptor:
                if descriptor is None or self._held(device):
                    continue
                booking = self._prepare_booked_gpu(device, policy) if policy else None
                if policy and booking is None:
                    continue
                index, idle, baseline = self._probe_for_attempt(device, booking, queue_deadline)
                acquired = time.time()
                acquired_boot_ns = boot_time_ns()
                if not idle or acquired >= queue_deadline:
                    continue
                grant = _Lease(
                    device, index, acquired, acquired_boot_ns, baseline,
                    self._device_path(device, "scheduler-owner"), descriptor,
                )
                if self.bookings and booking:
                    self.bookings.save(dataclasses.replace(
                        booking, state="evaluating", attempt_id=identity["attempt_id"], reason=None,
                    ), publish=True)
                watchdog = self._register_watchdog(identity, request, grant, budget)
                return self._start(root, identity, request, grant, budget, watchdog)
        return None

    def _prepare_booked_gpu(self, device: str, policy: BookingPolicy) -> Booking | None:
        assert self.bookings is not None
        booking = self.bookings.get(device)
        if (
            device not in policy.eligible_gpu_uuids or booking is None
            or booking.state != "booked" or booking.boot_id != self.bookings.boot_id
            or booking.attempt_id is not None
        ):
            return None
        if policy.idle_retention == "keep" and (
            booking.owner is None or gpu_idle_vram.inspect(device, booking.owner) != "ready"
        ):
            self.bookings.save(dataclasses.replace(
                booking, state="recovering", reason="Idle VRAM ownership is unresolved",
            ), publish=True)
            return None
        if booking.owner is not None:
            booking = dataclasses.replace(
                booking, state="recovering", reason="Preparing evaluation",
            )
            self.bookings.save(booking, publish=True)
        return self._clear_idle_vram(booking, publish=True)

    def _register_watchdog(
        self, identity: Json, request: Json, lease: _Lease, budget: float
    ) -> Json | None:
        if self.watchdog_socket is None:
            return None
        profile = request["watchdog_profiles"][self.host]
        if profile["wall_time_s"] != budget:
            raise ValueError("Watchdog policy differs from the admitted execution budget")
        if lease.idle_baseline is None:
            raise ValueError("Supervised leases require host idle baseline telemetry")
        watchdog = {
            "socket": str(self.watchdog_socket),
            "job_id": "kernelbot-" + identity["attempt_id"],
            "generation": identity["attempt_id"],
        }
        _watchdog(
            watchdog,
            "admit",
            policy=profile["name"],
            policy_revision=profile["revision"],
            gpu_uuid=lease.device,
            campaign=request["passes"][0]["run_id"],
        )
        return watchdog

    def _start(
        self,
        root: Path,
        identity: Json,
        request: Json,
        lease: _Lease,
        budget: float,
        watchdog: Json | None,
    ) -> Json:
        placement = {
            **identity,
            "gpu_uuid": lease.device,
            "gpu_index": lease.index,
            "acquired_at": lease.acquired_at,
            "deadline": lease.acquired_at + budget,
            "cancel_path": str(root / "cancel"),
        }
        if watchdog:
            placement["watchdog"] = watchdog
            placement["deadline_boot_ns"] = lease.boot_ns + round(budget * 1_000_000_000)
        # A single launch handoff. The supervisor inherits this exact flock;
        # it outlives both the dispatcher's RPC and the broker that spawned it.
        _write(
            root / "input.json",
            {
                "passes": request["passes"],
                "plugin": self.plugin,
                "marker": str(lease.marker),
                "placement": placement,
            },
        )
        _write(lease.marker, {**identity, "state_dir": str(root)})
        record = {**placement, "state": "running"}
        record.pop("cancel_path")
        record.pop("watchdog", None)
        _write(root / "status.json", record)
        process: subprocess.Popen[bytes] | None = None
        try:
            with (
                (root / "worker.log").open("ab") as log,
                (root / "supervisor.lock").open("a") as supervisor,
            ):
                fcntl.flock(supervisor, fcntl.LOCK_EX)
                process = subprocess.Popen(
                    [
                        sys.executable,
                        "-m",
                        "libkernelbot.gpu_executor",
                        str(root),
                        str(lease.descriptor),
                    ],
                    env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
                    pass_fds=(lease.descriptor, supervisor.fileno()),
                    start_new_session=True,
                    stdin=subprocess.PIPE if watchdog else subprocess.DEVNULL,
                    stdout=log,
                    stderr=log,
                )
                if watchdog:
                    assert process.stdin is not None
                    with process.stdin as gate:
                        armed = _watchdog(
                            watchdog,
                            "start",
                            fds=(lease.descriptor,),
                            target={
                                "kind": "cgroup",
                                "pid": process.pid,
                                "start_ticks": process_start_ticks(process.pid),
                            },
                            lease_boot_ns=lease.boot_ns,
                            idle_baseline=lease.idle_baseline,
                            lock_dir=str(self.lock_dir),
                            manual_completion=True,
                        )
                        if not armed.get("release"):
                            _apply_host_verdict(record, armed)
                            raise RuntimeError("Watchdog deadline elapsed before release")
                        gate.write(b"1")
        except (OSError, ValueError, RuntimeError) as exc:
            try:
                if process:
                    process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                record["cleanup_uncertain"] = True
                threading.Thread(target=process.wait, daemon=True).start()
            else:
                lease.marker.unlink()
            if record["state"] == "running":
                record["state"] = "failed"
            record.update(error=str(exc), finished_at=time.time())
            _write(root / "status.json", record)
        else:
            # Reap this child during normal service; it remains independent on crash.
            threading.Thread(target=process.wait, daemon=True).start()
        return record


def _watchdog(
    watchdog: Json, action: str, *, fds: tuple[int, ...] = (), **params: object
) -> Json:
    return watchdog_request(
        watchdog["socket"], action, fds=fds, job_id=watchdog["job_id"],
        generation=watchdog["generation"], **params,
    )


def _recover_host_receipt(root: Path, spec: Json, record: Json, receipt: Json) -> Json:
    draft = root / "native-draft.json"
    if receipt.get("verdict") in {"success", "failure"} and draft.is_file():
        record = json.loads(draft.read_text())
        marker = Path(spec["marker"])
        if (
            not record.get("cleanup_uncertain")
            and marker.is_file()
            and json.loads(marker.read_text())["attempt_id"] == record["attempt_id"]
        ):
            marker.unlink()
    _apply_host_verdict(record, receipt)
    return record


def _apply_host_verdict(record: Json, receipt: Json) -> None:
    record["host_receipt"] = {
        key: receipt[key]
        for key in (
            "job_id", "generation", "verdict", "deadline_boot_ns", "deadline_at",
            "exit_reason", "stop_requested_at", "exit_at", "cleanup", "cleanup_error", "revision",
        )
        if key in receipt
    }
    match receipt.get("verdict"):
        case "time_limit_exceeded":
            record.update(state="timed_out", error="Host watchdog deadline reached")
            record.pop("results", None)
        case "cancelled":
            record.update(state="cancelled")
            record.pop("results", None)
        case "infrastructure_error":
            record.update(state="failed", error="Host watchdog lost execution evidence")
            record.pop("results", None)


def _clock_evidence(result: FullResult) -> Json:
    for entry in result.runs.values():
        if entry.run:
            clocks = entry.run.result.get("campaign", {}).get("clock_evidence")
            if clocks:
                return {
                    key: clocks[key]
                    for key in ("requested_mhz", "observed_mhz", "compliant", "active_samples")
                    if key in clocks
                }
    return {}


def _run_passes(root: Path, spec: Json, placement: Json, record: Json) -> None:
    results = []
    watchdog = placement.get("watchdog")
    plugin = spec["plugin"]
    evaluator = getattr(importlib.import_module(plugin["module"]), plugin["name"])
    for phase in spec["passes"]:
        if (root / "cancel").exists():
            raise InterruptedError("Submission cancelled")
        if watchdog and boot_time_ns() >= placement["deadline_boot_ns"]:
            raise TimeoutError("Host execution deadline expired")
        if not watchdog and time.time() >= placement["deadline"]:
            raise TimeoutError("Execution deadline expired")
        result = evaluator(*plugin["args"], phase, dict(placement), **plugin["kwargs"])
        if not isinstance(result, FullResult):
            raise TypeError("Expected a native FullResult")
        results.append(dataclasses.asdict(result))
        clocks = _clock_evidence(result)
        if clocks:
            record.setdefault("clock_evidence", {})[phase["phase"]] = clocks
    if not watchdog and time.time() >= placement["deadline"]:
        raise TimeoutError("Execution deadline expired")
    record.update(state="completed", results=results)


def _complete_watchdog(root: Path, watchdog: Json, record: Json, cleanup_known: bool) -> None:
    record["cleanup_uncertain"] = not cleanup_known
    try:
        _write(root / "native-draft.json", record)
    except (TypeError, ValueError) as exc:
        _invalid_result(record, exc)
        _write(root / "native-draft.json", record)
    completed = record["state"] == "completed" and all(
        result["success"] for result in record["results"]
    )
    receipt = _watchdog(
        watchdog, "complete",
        exit_code=int(not completed), cleanup_required=not cleanup_known,
    )
    _apply_host_verdict(record, receipt)


def _invalid_result(record: Json, error: Exception) -> None:
    # A native plugin can return non-finite timings or unsupported metadata.
    record.pop("results", None)
    record.pop("clock_evidence", None)
    if record["state"] == "completed":
        record["state"] = "failed"
    record["error"] = f"Invalid native evaluator receipt: {error}"


def _publish_receipt(
    root: Path, spec: Json, record: Json, cleanup_known: bool, legacy: bool,
) -> None:
    marker = Path(spec["marker"])
    with _locked(root / "protocol.lock"):
        if legacy and (root / "cancel").exists():
            record.pop("results", None)
            record["state"] = "cancelled"
        try:
            _write(root / "status.json", record)
        except (TypeError, ValueError) as exc:
            _invalid_result(record, exc)
            _write(root / "status.json", record)
        if cleanup_known:
            marker.unlink()
        else:
            _write(
                marker, {**spec["placement"], "reason": record.get("error", "cleanup uncertain")}
            )


def _supervise(root: Path, lease_fd: int) -> None:
    # Keep this descriptor open until terminal receipt and cleanup are complete.
    os.fstat(lease_fd)
    spec = json.loads((root / "input.json").read_text())
    placement = spec["placement"]
    watchdog = placement.get("watchdog")
    if watchdog and sys.stdin.buffer.read(1) != b"1":
        return
    record = json.loads((root / "status.json").read_text())
    cleanup_known = True

    def interrupt(signum: int, frame: object) -> None:
        raise InterruptedError("Host execution deadline expired or supervisor was interrupted")

    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGALRM, interrupt)
    try:
        if not watchdog:
            remaining = placement["deadline"] - time.time()
            if remaining <= 0:
                raise TimeoutError("Execution deadline expired before evaluator startup")
            signal.setitimer(signal.ITIMER_REAL, remaining)
        _run_passes(root, spec, placement, record)
    except CleanupUncertain as exc:
        cleanup_known = False
        record.update(state="contended", error=str(exc))
    except DeviceContention as exc:
        record.update(state="contended", error=str(exc))
    except Exception as exc:
        record.update(state="failed", error=f"{type(exc).__name__}: {exc}")
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        record["finished_at"] = time.time()
        record["gpu_seconds"] = record["finished_at"] - record["acquired_at"]
        if watchdog:
            try:
                _complete_watchdog(root, watchdog, record, cleanup_known)
            except (OSError, ValueError, RuntimeError) as exc:
                # No score can be published without an authoritative terminal decision.
                record.pop("results", None)
                record.update(state="unresolved", error=f"Lost host verdict: {exc}")
                cleanup_known = False
        _publish_receipt(root, spec, record, cleanup_known, legacy=not watchdog)
        os.close(lease_fd)


if __name__ == "__main__":
    # Import through the package name so plugin exception and result types agree.
    from libkernelbot.gpu_executor import _supervise as supervise

    supervise(Path(sys.argv[1]), int(sys.argv[2]))
