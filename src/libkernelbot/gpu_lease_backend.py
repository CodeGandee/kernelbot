"""Host GPU arbitration for the KernelBot attempt executor."""

from __future__ import annotations

import contextlib
import dataclasses
import fcntl
import hashlib
import json
import logging
import os
import pwd
import socket
import sqlite3
import subprocess
import time
from collections.abc import Callable, Collection, Iterator
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any, Literal, Protocol

from libkernelbot import gpu_idle_vram
from libkernelbot.gpu_bookings import Booking, BookingPolicy, BookingRegistry, PolicyConflict
from libkernelbot.watchdog import boot_time_ns

Json = dict[str, Any]
GpuProbe = Callable[[str], tuple[int, bool] | tuple[int, bool, Json]]
StandaloneMode = Literal["pick_idle", "pinned", "booked"]
LeaseBackendName = Literal["canhazgpu", "standalone"]
DeviceSelection = list[str] | Literal["auto"]
_TAKEOVER_COOLDOWN_S = 30.0
_RPC_TIMEOUT_S = 8.0
_RPC_FRAME_LIMIT = 1024 * 1024
_QUEUE_POLL_S = 0.2
_LOG = logging.getLogger(__name__)


@contextlib.contextmanager
def judge_admission(
    socket_path: Path,
    limit: int | None,
    deadline: float,
    cancelled: Callable[[], bool] | None = None,
) -> Iterator[bool]:
    """Bound concurrent judge operations before they request GPU leases.

    Parameters
    ----------
    socket_path
        Canonical host administrator socket shared by judge consumers.
    limit
        Host-wide operation limit, or ``None`` for unrestricted admission.
    deadline
        Absolute Unix time at which waiting must end.
    cancelled
        Optional cancellation predicate.

    Yields
    ------
    bool
        Whether admission was acquired. The slot lasts through the context.
    """
    if limit is None:
        yield True
        return
    if type(limit) is not int or limit < 1:
        raise ValueError("Judge concurrency limit must be a positive integer")
    directory = socket_path.resolve().parent / ".judge-admission"
    directory.mkdir(mode=0o700, exist_ok=True)
    while time.time() < deadline and not (cancelled and cancelled()):
        for index in range(limit):
            descriptor = os.open(
                directory / f"{socket_path.name}.{index}.lock",
                os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW,
                0o600,
            )
            try:
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                os.close(descriptor)
                continue
            try:
                yield True
            finally:
                os.close(descriptor)
            return
        time.sleep(min(0.05, max(0.0, deadline - time.time())))
    yield False


@dataclasses.dataclass(frozen=True)
class HostGpuInventory:
    """An advisory observation of an eligible GPU.

    Attributes
    ----------
    device, index
        Physical GPU UUID and its host index.
    available
        Whether the backend currently sees the GPU as eligible and idle.
    idle_baseline
        Local telemetry sampled with the observation, when available.
    """

    device: str
    index: int
    available: bool
    idle_baseline: Json | None


@dataclasses.dataclass(frozen=True)
class HostGpuLease:
    """A verified claim on a physical GPU for one evaluation attempt.

    Attributes
    ----------
    device, index
        Physical GPU UUID and its host index.
    acquired_at, boot_ns
        Wall and boot clocks at the clean handoff.
    idle_baseline
        Telemetry for the watchdog's pre-run baseline.
    """

    device: str
    index: int
    acquired_at: float
    boot_ns: int
    idle_baseline: Json | None


@dataclasses.dataclass(frozen=True)
class StandaloneGpuLease(HostGpuLease):
    """A local claim inherited by the standalone attempt supervisor.

    Attributes
    ----------
    marker, descriptor
        Persistent ownership marker and the held physical UUID lock.
    """

    marker: Path
    descriptor: int


@dataclasses.dataclass(frozen=True)
class CanhazgpuLease(HostGpuLease):
    """An arbiter claim owned by the attempt supervisor.

    Attributes
    ----------
    grant
        Private token for updates from the owning process.
    """

    grant: str


class HostGpuLeaseBackend(Protocol):
    """Provide advisory inventory and hold a host GPU for an attempt handoff."""

    def inventory(self) -> list[HostGpuInventory]:
        """Return eligible devices with their last observed availability."""
        ...

    def acquire(
        self, allowed: Collection[str], attempt_id: str, queue_deadline: float
    ) -> AbstractContextManager[HostGpuLease | None]:
        """Claim one allowed GPU or yield no lease when capacity is unavailable."""
        ...


def gpu_probe(device: str) -> tuple[int, bool, Json]:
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


def _discover_devices() -> list[str]:
    try:
        result = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    return list(dict.fromkeys(line.strip() for line in result.splitlines() if line.strip()))


def _allocate_for_demand(
    demand: list[list[str]],
    devices: list[str],
    existing: list[Booking],
    reserve: Callable[[str], bool],
) -> None:
    used: set[str] = set()
    reusable = {
        booking.gpu_uuid
        for booking in existing
        if booking.state == "booked" and booking.attempt_id is None
    }
    occupied = {booking.gpu_uuid for booking in existing} - reusable
    choices = (
        [device for device in devices if device in job and device not in occupied] for job in demand
    )
    for job in sorted(choices, key=len):
        for device in sorted(job, key=lambda uuid: uuid not in reusable):
            if device not in used and (device in reusable or reserve(device)):
                used.add(device)
                break


class ArbiterError(RuntimeError):
    """The allocator rejected a request or returned an invalid result."""


class ArbiterStopping(ArbiterError):
    """The allocator daemon is temporarily unavailable during shutdown."""


class ArbiterPoolStopping(ArbiterError):
    """A stopping pool can no longer grant a queued request."""


@dataclasses.dataclass
class _PendingClaim:
    grant: str = ""
    attempted: bool = False
    acquired_at: float = 0.0
    acquired_boot_ns: int = 0


class CanhazgpuLeaseBackend:
    """Lease GPUs through the local arbiter's administrator socket.

    Parameters
    ----------
    socket_path
        Trusted host-local administrator socket.
    devices
        Operator-configured physical UUIDs, or the arbiter's eligible pool.
    cancelled
        Optional notification that the owning attempt no longer needs a GPU.
    judge_concurrency_limit
        Optional host-wide admission limit shared with other judge consumers.
    """

    def __init__(
        self,
        socket_path: Path,
        devices: DeviceSelection,
        *,
        cancelled: Callable[[], bool] | None = None,
        judge_concurrency_limit: int | None = None,
    ) -> None:
        self.socket_path = socket_path
        self.devices = devices
        self.cancelled = cancelled
        self.judge_concurrency_limit = judge_concurrency_limit

    @property
    def bookings(self) -> None:
        """Coordinated mode has no local booking registry."""
        return None

    def inventory(self) -> list[HostGpuInventory]:
        """Read advisory judge capacity from the host allocator."""
        try:
            result = self._call("status")
            if not isinstance(result, list):
                raise ArbiterError("Invalid arbiter inventory")
            peer = pwd.getpwuid(os.geteuid()).pw_name
            rows = []
            for row in result:
                if not isinstance(row, dict):
                    raise ArbiterError("Invalid arbiter inventory row")
                uuid, index = row.get("uuid"), row.get("gpu_id")
                if not isinstance(uuid, str) or type(index) is not int or index < 0:
                    continue
                if self.devices != "auto" and uuid not in self.devices:
                    continue
                pin = row.get("pin") or {}
                if not isinstance(pin, dict):
                    raise ArbiterError("Invalid arbiter device pin")
                eligible = pin.get("role") in (None, "judge") and pin.get("owner") in (None, peer)
                available = (
                    eligible
                    and row.get("device_state") in ("IDLE", "STANDBY")
                    and type(row.get("memory_used_mib")) is int
                    and type(row.get("signal_mib")) is int
                    and row.get("memory_used_mib", 5) - row.get("signal_mib", 0) <= 4
                    and row.get("utilization") == 0
                )
                rows.append(HostGpuInventory(uuid, index, available, None))
        except (ArbiterError, KeyError, OSError, ValueError):
            return []
        else:
            return rows

    def booking_policy(self, payload: Json | None = None) -> Json:
        """Report that standalone booking policies do not apply."""
        return {"error": "unavailable", "detail": "The host arbiter owns GPU reservations"}

    def gpu_bookings(self) -> None:
        """Report that standalone bookings do not apply."""

    def recheck_bookings(self, demand: list[list[str]]) -> None:
        """Leave coordinated reservations to the host arbiter."""

    def _call(self, operation: str, *, timeout: float = _RPC_TIMEOUT_S, **params: object) -> Any:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
            connection.settimeout(timeout)
            connection.connect(str(self.socket_path))
            data = {"version": 1, "operation": operation, "params": params}
            connection.sendall(json.dumps(data, allow_nan=False).encode() + b"\n")
            with connection.makefile("rb") as reader:
                frame = reader.readline(_RPC_FRAME_LIMIT + 1)
        if not frame:
            raise ConnectionError("The arbiter disconnected before replying")
        if len(frame) > _RPC_FRAME_LIMIT or not frame.endswith(b"\n"):
            raise ArbiterError("Invalid arbiter response framing")
        try:
            reply = json.loads(frame)
            if reply["version"] != 1 or type(reply["ok"]) is not bool:
                raise ValueError("Invalid response envelope")
            if not reply["ok"]:
                message = str(reply.get("error", "The arbiter rejected the operation"))
                match message.casefold():
                    case "service is stopping":
                        raise ArbiterStopping(message)
                    case "pool is stopping":
                        raise ArbiterPoolStopping(message)
                    case _:
                        raise ArbiterError(message)
            return reply["result"]
        except (KeyError, TypeError, ValueError) as exc:
            raise ArbiterError("Invalid arbiter response") from exc

    @contextlib.contextmanager
    def acquire(
        self, allowed: Collection[str], attempt_id: str, queue_deadline: float
    ) -> Iterator[CanhazgpuLease | None]:
        """Acquire a strict clean judge grant from the calling process."""
        eligible = sorted(
            set(allowed) if self.devices == "auto" else set(self.devices).intersection(allowed)
        )
        with judge_admission(
            self.socket_path, self.judge_concurrency_limit, queue_deadline, self.cancelled
        ) as admitted:
            lease = (
                self._claim(eligible, attempt_id, queue_deadline) if admitted and eligible else None
            )
            yield lease

    def _claim(
        self, eligible: list[str], attempt_id: str, queue_deadline: float
    ) -> CanhazgpuLease | None:
        wait = queue_deadline - time.time()
        if wait <= 0:
            return None
        request_id = (
            f"kb:{attempt_id}"
            if len(attempt_id) <= 125
            else hashlib.sha256(attempt_id.encode()).hexdigest()
        )
        params = {
            "request_id": request_id,
            "count": 1,
            "eligible_uuids": eligible,
            "kind": "run",
            "role": "judge",
            "idle_profile": "strict",
            "clean_vram": True,
            "wait": wait,
        }
        pending = _PendingClaim()
        lease = None
        try:
            while self._can_continue_claim(queue_deadline):
                pending.attempted = True
                try:
                    done, lease = self._poll_claim(params, pending, eligible, queue_deadline)
                except (OSError, ArbiterStopping):
                    # The original request ID can recover a reply lost at daemon restart.
                    done = False
                if done:
                    if not self._can_continue_claim(queue_deadline):
                        lease = None
                    return lease
                time.sleep(min(_QUEUE_POLL_S, max(0, queue_deadline - time.time())))
        finally:
            # No workload has received this grant. If a reply was lost before
            # we learnt the token, cancel also unwinds an unattached grant.
            if lease is None and pending.attempted:
                self._unwind_claim(pending, request_id)
        return None

    def _unwind_claim(self, pending: _PendingClaim, request_id: str) -> None:
        try:
            if pending.grant:
                self.abort(pending.grant)
            else:
                self._call("cancel", request_id=request_id)
        except (ArbiterError, OSError):
            _LOG.exception("Could not unwind coordinated GPU claim %s", request_id)

    def _can_continue_claim(self, queue_deadline: float) -> bool:
        return time.time() < queue_deadline and not (self.cancelled and self.cancelled())

    def _poll_claim(
        self, params: Json, pending: _PendingClaim, eligible: list[str], queue_deadline: float
    ) -> tuple[bool, CanhazgpuLease | None]:
        remaining = queue_deadline - time.time()
        if remaining <= 0:
            return True, None
        try:
            result = self._call("claim", timeout=min(_RPC_TIMEOUT_S, remaining), **params)
        except ArbiterPoolStopping:
            return True, None
        if not isinstance(result, dict):
            raise ArbiterError("Invalid arbiter claim response")
        state = result.get("state")
        if state == "waiting":
            return False, None
        if state in ("busy", "expired", "stopped", "stopping", "pool is stopping", "cancelled"):
            return True, None
        token = result.get("grant")
        if state != "granted" or not isinstance(token, str) or not token:
            raise ArbiterError("Invalid arbiter claim state")
        if not pending.grant:
            pending.grant = token
            pending.acquired_at, pending.acquired_boot_ns = time.time(), boot_time_ns()
        elif token != pending.grant:
            raise ArbiterError("The arbiter changed the grant for the same attempt")
        if not self._can_continue_claim(queue_deadline):
            return True, None
        device, index = self._grant_device(result, eligible)
        return True, self._confirm_lease(
            token, device, index, pending.acquired_at, pending.acquired_boot_ns
        )

    @staticmethod
    def _grant_device(result: Json, eligible: list[str]) -> tuple[str, int]:
        ids, uuids = result.get("ids"), result.get("uuids")
        if (
            not isinstance(ids, list)
            or len(ids) != 1
            or type(ids[0]) is not int
            or ids[0] < 0
            or not isinstance(uuids, list)
            or len(uuids) != 1
            or uuids[0] not in eligible
        ):
            raise ArbiterError("Arbiter granted a GPU outside the attempt allowlist")
        return uuids[0], ids[0]

    def _confirm_lease(
        self, grant: str, device: str, index: int, acquired_at: float, acquired_boot_ns: int
    ) -> CanhazgpuLease | None:
        result = self._call("check_contention", grant=grant)
        if not isinstance(result, dict) or result.get("active") is not True:
            raise ArbiterError("The new arbiter grant could not be verified")
        rows = result.get("devices")
        if not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], dict):
            raise ArbiterError("The new grant has no physical device telemetry")
        row = rows[0]
        if row.get("gpu_uuid") != device or row.get("gpu_id") != index:
            raise ArbiterError("Arbiter telemetry differs from the granted physical GPU")
        memory, utilization, pids = (
            row.get("memory_used_mib"),
            row.get("utilization_pct"),
            row.get("processes"),
        )
        if type(memory) is not int or type(utilization) is not int or not isinstance(pids, list):
            raise ArbiterError("Incomplete arbiter idle telemetry for the granted GPU")
        if not 0 <= memory <= 4 or utilization != 0 or pids:
            self.report_contention(device, "GPU ceased to be idle before KernelBot evaluation")
            return None
        baseline = {"used_mib": memory, "utilization": utilization, "compute_pids": []}
        return CanhazgpuLease(device, index, acquired_at, acquired_boot_ns, baseline, grant)

    def heartbeat(self, lease: CanhazgpuLease) -> bool:
        """Renew an active grant and report whether the allocator still owns it."""
        result = self._call("heartbeat", grant=lease.grant)
        return isinstance(result, dict) and result.get("active") is True

    def release(
        self, lease: CanhazgpuLease, *, degraded: bool, timeout: float = _RPC_TIMEOUT_S
    ) -> bool:
        """Complete a grant after evaluation cleanup."""
        result = self._call(
            "complete",
            timeout=min(timeout, _RPC_TIMEOUT_S),
            grant=lease.grant,
            quality="degraded" if degraded else "good",
        )
        if not isinstance(result, dict) or type(result.get("active")) is not bool:
            raise ArbiterError("Invalid arbiter completion response")
        return result["active"]

    def abort(self, grant: str, *, timeout: float = _RPC_TIMEOUT_S) -> None:
        """Release an unused or exited owner's grant, idempotently."""
        result = self._call("abort", timeout=min(timeout, _RPC_TIMEOUT_S), grant=grant)
        if not isinstance(result, dict) or type(result.get("active")) is not bool:
            raise ArbiterError("Invalid arbiter abort response")

    def report_contention(self, device: str, reason: str) -> None:
        """Put a contended device in cooldown before relinquishing the grant."""
        result = self._call("report_contention", gpu_uuid=device, reason=reason)
        if not isinstance(result, dict) or all(
            not isinstance(rows := result.get(key), list) or device not in rows
            for key in ("marked", "skipped_fenced")
        ):
            raise ArbiterError("The arbiter did not acknowledge the device cooldown")

    def fence(self, device: str, reason: str, *, owner: str) -> None:
        """Withhold a device until its independent cleanup hold is resolved."""
        result = self._call("fence", gpu_uuid=device, reason=reason, owner=owner)
        if (
            not isinstance(result, dict)
            or result.get("gpu_uuid") != device
            or result.get("status") != "FENCED"
            or result.get("owner") != owner
        ):
            raise ArbiterError("The arbiter did not acknowledge the owner-scoped device fence")


class StandaloneLeaseBackend:
    """Manage local physical GPU locks and optional idle bookings.

    Parameters
    ----------
    state_dir, lock_dir
        Host-local attempt state and shared GPU lock paths.
    devices
        Qualified physical UUIDs on this host.
    probe
        Local GPU telemetry provider.
    booking_enabled
        Use the host's booking registry for GPU admission.
    mode
        Select opportunistic, pinned, or booked admission explicitly.
    """

    def __init__(
        self,
        state_dir: Path,
        lock_dir: Path,
        devices: DeviceSelection,
        probe: GpuProbe,
        *,
        booking_enabled: bool,
        mode: StandaloneMode | None = None,
    ) -> None:
        if mode not in (None, "pick_idle", "pinned", "booked"):
            raise ValueError("Unsupported standalone GPU lease mode")
        self.mode: StandaloneMode = mode or ("booked" if booking_enabled else "pick_idle")
        if booking_enabled and self.mode != "booked":
            raise ValueError("Local bookings require standalone booked mode")
        if (not devices or devices == "auto") and self.mode != "pick_idle":
            raise ValueError("Pinned and booked modes require configured physical GPU UUIDs")
        self.state_dir = state_dir
        self.lock_dir = lock_dir
        self.devices = devices
        self.probe = probe
        self._external_busy_until: dict[str, float] = {}
        self._replacement_slots = 0
        self.lock_dir.mkdir(
            parents=True, mode=0o755 if self.mode == "booked" else 0o777, exist_ok=True
        )
        self.bookings = (
            BookingRegistry(self.lock_dir, devices)
            if self.mode == "booked" and devices != "auto"
            else None
        )

    def _devices(self) -> list[str]:
        return _discover_devices() if self.devices == "auto" else self.devices

    def inventory(self) -> list[HostGpuInventory]:
        """Report advisory availability from local telemetry and booking state."""
        policy = self.bookings.applied() if self.bookings else None
        rows: list[HostGpuInventory] = []
        for device in self._devices():
            index, idle, baseline = self._probe(device)
            if self.bookings:
                booking = self.bookings.get(device)
                idle = (
                    policy is not None
                    and device in policy.eligible_gpu_uuids
                    and booking is not None
                    and booking.state == "booked"
                    and booking.attempt_id is None
                    and booking.boot_id == self.bookings.boot_id
                    and (
                        idle
                        if booking.owner is None
                        else gpu_idle_vram.inspect(device, booking.owner) == "ready"
                    )
                )
            with self._device_lock(device) as descriptor:
                available = idle and descriptor is not None and not self._held(device)
            rows.append(HostGpuInventory(device, index, available, baseline))
        return rows

    @contextlib.contextmanager
    def acquire(
        self, allowed: Collection[str], attempt_id: str, queue_deadline: float
    ) -> Iterator[StandaloneGpuLease | None]:
        """Claim the first clean eligible GPU and hold its flock through handoff."""
        gate = (
            self.bookings.gate(exclusive=False) if self.bookings else contextlib.nullcontext(True)
        )
        with gate as entered:
            if entered:
                yield from self._acquire(allowed, attempt_id, queue_deadline)
            else:
                yield None

    def _acquire(
        self, allowed: Collection[str], attempt_id: str, queue_deadline: float
    ) -> Iterator[StandaloneGpuLease | None]:
        policy = self.bookings.applied() if self.bookings else None
        if not self.bookings or policy is not None:
            for device in self._devices():
                if time.time() >= queue_deadline:
                    break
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
                    lease = StandaloneGpuLease(
                        device,
                        index,
                        acquired,
                        acquired_boot_ns,
                        baseline,
                        self._device_path(device, "scheduler-owner"),
                        descriptor,
                    )
                    if self.bookings and booking:
                        self.bookings.save(
                            dataclasses.replace(
                                booking,
                                state="evaluating",
                                attempt_id=attempt_id,
                                reason=None,
                            ),
                            publish=True,
                        )
                    yield lease
                    return
        yield None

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
        self,
        device: str,
        booking: Booking | None,
        queue_deadline: float,
    ) -> tuple[int, bool, Json | None]:
        if booking is None or booking.state != "recovering":
            return self._probe(device)
        # Driver-wide VRAM accounting can lag after the CUDA process disappears.
        until = min(queue_deadline, time.time() + 1.0)
        while True:
            index, idle, baseline = self._probe(device)
            remaining = until - time.time()
            if (
                idle
                or not baseline
                or remaining <= 0
                or baseline.get("compute_pids") != []
                or baseline.get("utilization") != 0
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
        return row.get("state") in {
            "completed",
            "failed",
            "timed_out",
            "cancelled",
            "contended",
        } and not row.get("cleanup_uncertain")

    def _clear_idle_vram(self, booking: Booking, *, publish: bool = False) -> Booking | None:
        assert self.bookings is not None
        if booking.owner is None:
            return booking
        if not gpu_idle_vram.stop(booking.gpu_uuid, booking.owner):
            self.bookings.save(
                dataclasses.replace(
                    booking,
                    state="draining" if booking.state == "draining" else "recovering",
                    reason="Idle CUDA process or allocation exit is unresolved",
                ),
                publish=publish,
            )
            return None
        booking = dataclasses.replace(booking, owner=None)
        self.bookings.save(booking, publish=publish)
        return booking

    def _reconcile_idle(self, booking: Booking, policy: BookingPolicy) -> None:
        registry = self.bookings
        assert registry is not None
        if (
            booking.owner is not None
            and policy.idle_retention == "keep"
            and booking.owner["mib"] == policy.idle_vram_mib
            and booking.owner.get("mode", "vram") == policy.idle_signal_mode
            and gpu_idle_vram.inspect(booking.gpu_uuid, booking.owner) == "ready"
        ):
            registry.save(dataclasses.replace(booking, state="booked", reason=None))
            return
        cleared = self._clear_idle_vram(booking)
        if cleared is None:
            return
        if policy.idle_retention == "release":
            registry.save(dataclasses.replace(cleared, state="booked", reason=None))
            return
        booking = dataclasses.replace(cleared, state="recovering", reason="Waiting for idle GPU")
        registry.save(booking)
        if not self._probe(booking.gpu_uuid)[1]:
            return

        def record_owner(owner: gpu_idle_vram.IdleVramOwner) -> None:
            registry.save(dataclasses.replace(booking, owner=owner))

        try:
            owner = gpu_idle_vram.start(
                booking.gpu_uuid,
                policy.idle_vram_mib,
                record_owner,
                mode=policy.idle_signal_mode,
            )
        except gpu_idle_vram.IdleVramError:
            current = registry.get(booking.gpu_uuid)
            assert current is not None
            registry.save(dataclasses.replace(current, reason="Idle VRAM allocation failed"))
        else:
            ready = dataclasses.replace(booking, state="booked", owner=owner, reason=None)
            registry.save(ready)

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
        self,
        policy: BookingPolicy,
        demand: list[list[str]],
        locks: contextlib.ExitStack,
    ) -> None:
        assert self.bookings is not None
        existing = self.bookings.list_bookings()
        configured = set(self._devices())
        devices = [device for device in policy.eligible_gpu_uuids if device in configured]
        demanded = {device for candidates in demand for device in candidates if device in devices}
        locked = {
            row.gpu_uuid
            for row in existing
            if locks.enter_context(self._device_lock(row.gpu_uuid)) is not None
        }
        clean = {
            row.gpu_uuid
            for row in existing
            if row.gpu_uuid in locked and self._attempt_cleared(row)
        }
        keep = self._retained_bookings(policy, existing, devices, demanded, clean)
        takeovers = self._yield_external_bookings(existing, clean)
        displaced = {row.gpu_uuid for row in takeovers}
        existing = [row for row in existing if row.gpu_uuid not in displaced]
        releases = self._maintain_bookings(policy, existing, locked, clean, keep)
        if takeovers:
            self.bookings.release_drained(takeovers)
            self._replacement_slots += len(displaced & keep)
        self._book_waiting_devices(policy, demand, devices)
        self.bookings.publish(policy, releases)

    def _yield_external_bookings(
        self, existing: list[Booking], candidates: set[str]
    ) -> list[Booking]:
        assert self.bookings is not None
        releases = []
        for booking in existing:
            device, owner = booking.gpu_uuid, booking.owner
            if device not in candidates:
                continue
            if (
                booking.state == "draining"
                and booking.reason == "External takeover"
                and owner is None
            ):
                releases.append(booking)
                continue
            if owner is not None:
                if gpu_idle_vram.inspect(
                    device, owner
                ) != "external" or not gpu_idle_vram.stop_owned_worker(
                    device,
                    owner,
                ):
                    continue
            elif booking.state not in {
                "booked",
                "evaluating",
                "recovering",
            } or not self._occupied_without_worker(
                device
            ):
                continue
            self._external_busy_until[device] = time.monotonic() + _TAKEOVER_COOLDOWN_S
            row = dataclasses.replace(
                booking,
                state="draining",
                owner=None,
                attempt_id=None,
                reason="External takeover",
            )
            self.bookings.save(row)
            releases.append(row)
        return releases

    def _occupied_without_worker(self, device: str) -> bool:
        index, idle, baseline = self._probe(device)
        if index < 0 or idle:
            return False
        if baseline is None:
            # An injected probe may report only index and known idle/busy state.
            return True
        utilization, pids = baseline.get("utilization"), baseline.get("compute_pids")
        return (type(utilization) is int and utilization > 0) or (
            isinstance(pids, list) and any(type(pid) is int and pid > 0 for pid in pids)
        )

    @staticmethod
    def _retained_bookings(
        policy: BookingPolicy,
        existing: list[Booking],
        devices: list[str],
        demanded: set[str],
        clean: set[str],
    ) -> set[str]:
        active = any(row.attempt_id is not None and row.gpu_uuid not in clean for row in existing)
        keep = [
            row
            for row in existing
            if row.gpu_uuid in devices
            and (row.state != "draining" or row.reason == "External takeover")
        ]
        keep.sort(key=lambda row: (row.gpu_uuid in clean, row.gpu_uuid not in demanded))
        keep_devices = {row.gpu_uuid for row in keep[: policy.limit]}
        if not demanded and not active and policy.idle_retention == "release":
            keep_devices.clear()
        if demanded and len(existing) >= policy.limit and demanded - keep_devices:
            # An idle booking that cannot serve queued work can give its slot
            # to another eligible device on the next poll.
            keep_devices.difference_update(clean - demanded)
        return keep_devices

    def _maintain_bookings(
        self,
        policy: BookingPolicy,
        existing: list[Booking],
        locked: set[str],
        clean: set[str],
        keep_devices: set[str],
    ) -> list[Booking]:
        assert self.bookings is not None
        releases = []
        for row in existing:
            device = row.gpu_uuid
            if device not in keep_devices:
                row = dataclasses.replace(row, state="draining")
                self.bookings.save(row)
                if device in clean:
                    cleared = self._clear_idle_vram(dataclasses.replace(row, attempt_id=None))
                    if cleared is not None:
                        self.bookings.save(cleared)
                        releases.append(cleared)
            elif device in clean:
                row = dataclasses.replace(row, attempt_id=None, boot_id=self.bookings.boot_id)
                self._reconcile_idle(row, policy)
            elif device in locked:
                self.bookings.save(
                    dataclasses.replace(
                        row,
                        state="recovering",
                        reason="Evaluation cleanup is unresolved",
                    )
                )
            elif row.owner is not None and (
                policy.idle_retention == "release"
                or row.owner["mib"] != policy.idle_vram_mib
                or row.owner.get("mode", "vram") != policy.idle_signal_mode
            ):
                self.bookings.save(
                    dataclasses.replace(
                        row,
                        state="recovering",
                        reason="Waiting to update idle VRAM",
                    )
                )
        return releases

    def _book_waiting_devices(
        self,
        policy: BookingPolicy,
        demand: list[list[str]],
        devices: list[str],
    ) -> None:
        assert self.bookings is not None
        existing = self.bookings.list_bookings()
        # Keep verified removals excluded until publication under their locks.
        capacity = policy.limit - len(existing)
        now = time.monotonic()
        self._external_busy_until = {
            uuid: until for uuid, until in self._external_busy_until.items() if until > now
        }
        if policy.idle_retention == "release" and not demand:
            self._replacement_slots = 0
        else:
            self._replacement_slots = min(self._replacement_slots, max(0, capacity))
        unavailable: set[str] = set()

        def reserve(device: str) -> bool:
            nonlocal capacity
            if capacity <= 0:
                return False
            if device in unavailable or device in self._external_busy_until:
                return False
            with self._device_lock(device) as fd:
                if fd is None or self._held(device) or not self._probe(device)[1]:
                    unavailable.add(device)
                    return False
                assert self.bookings is not None
                row = self.bookings.reserve(device, policy)
                if row is not None:
                    capacity -= 1
                    self._replacement_slots = max(0, self._replacement_slots - 1)
                    self._reconcile_idle(row, policy)
                return row is not None

        if capacity > 0:
            _allocate_for_demand(demand, devices, existing, reserve)
        occupied = {row.gpu_uuid for row in existing}
        occupied.update(row.gpu_uuid for row in self.bookings.list_bookings())
        for device in (device for device in devices if device not in occupied):
            if not self._replacement_slots or capacity <= 0:
                break
            reserve(device)

    def _prepare_booked_gpu(self, device: str, policy: BookingPolicy) -> Booking | None:
        assert self.bookings is not None
        booking = self.bookings.get(device)
        if (
            device not in policy.eligible_gpu_uuids
            or booking is None
            or booking.state != "booked"
            or booking.boot_id != self.bookings.boot_id
            or booking.attempt_id is not None
        ):
            return None
        if policy.idle_retention == "keep" and (
            booking.owner is None or gpu_idle_vram.inspect(device, booking.owner) != "ready"
        ):
            self.bookings.save(
                dataclasses.replace(
                    booking,
                    state="recovering",
                    reason="Idle VRAM ownership is unresolved",
                ),
                publish=True,
            )
            return None
        if booking.owner is not None:
            booking = dataclasses.replace(
                booking,
                state="recovering",
                reason="Preparing evaluation",
            )
            self.bookings.save(booking, publish=True)
        return self._clear_idle_vram(booking, publish=True)
