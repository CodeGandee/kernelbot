"""Host GPU arbitration for the KernelBot attempt executor."""

from __future__ import annotations

import contextlib
import dataclasses
import fcntl
import hashlib
import json
import os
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
DeviceSelection = list[str] | Literal["auto"]
_TAKEOVER_COOLDOWN_S = 30.0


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
    compute_pids = [] if pids in {"", "No running processes found"} else list(map(int, pids.splitlines()))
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
    reusable = {booking.gpu_uuid for booking in existing if booking.state == "booked" and booking.attempt_id is None}
    occupied = {booking.gpu_uuid for booking in existing} - reusable
    choices = ([device for device in devices if device in job and device not in occupied] for job in demand)
    for job in sorted(choices, key=len):
        for device in sorted(job, key=lambda uuid: uuid not in reusable):
            if device not in used and (device in reusable or reserve(device)):
                used.add(device)
                break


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
        self.lock_dir.mkdir(parents=True, mode=0o755 if self.mode == "booked" else 0o777, exist_ok=True)
        self.bookings = BookingRegistry(self.lock_dir, devices) if self.mode == "booked" and devices != "auto" else None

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
                    and (idle if booking.owner is None else gpu_idle_vram.inspect(device, booking.owner) == "ready")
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
        gate = self.bookings.gate(exclusive=False) if self.bookings else contextlib.nullcontext(True)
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
        return row.get("state") in {"completed", "failed", "timed_out", "cancelled", "contended"} and not row.get(
            "cleanup_uncertain"
        )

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
            not isinstance(job, list) or not all(isinstance(device, str) for device in job) for job in demand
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
        locked = {row.gpu_uuid for row in existing if locks.enter_context(self._device_lock(row.gpu_uuid)) is not None}
        clean = {row.gpu_uuid for row in existing if row.gpu_uuid in locked and self._attempt_cleared(row)}
        keep = self._retained_bookings(policy, existing, devices, demanded, clean)
        takeovers = self._yield_external_bookings(existing, clean)
        if takeovers:
            self.bookings.publish(policy, takeovers)
            displaced = {row.gpu_uuid for row in takeovers}
            existing = [row for row in existing if row.gpu_uuid not in displaced]
            self._replacement_slots += len(displaced & keep)
        releases = self._maintain_bookings(policy, existing, locked, clean, keep)
        self._book_waiting_devices(policy, demand, devices)
        self.bookings.publish(policy, releases)

    def _yield_external_bookings(self, existing: list[Booking], candidates: set[str]) -> list[Booking]:
        assert self.bookings is not None
        releases = []
        for booking in existing:
            device, owner = booking.gpu_uuid, booking.owner
            if (
                device not in candidates
                or owner is None
                or gpu_idle_vram.inspect(device, owner) != "external"
                or not gpu_idle_vram.stop_owned_worker(device, owner)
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

    @staticmethod
    def _retained_bookings(
        policy: BookingPolicy,
        existing: list[Booking],
        devices: list[str],
        demanded: set[str],
        clean: set[str],
    ) -> set[str]:
        active = any(row.attempt_id is not None and row.gpu_uuid not in clean for row in existing)
        keep = [row for row in existing if row.gpu_uuid in devices and row.state != "draining"]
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
                policy.idle_retention == "release" or row.owner["mib"] != policy.idle_vram_mib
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
        self._external_busy_until = {uuid: until for uuid, until in self._external_busy_until.items() if until > now}
        if policy.idle_retention != "keep":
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
        for device in devices:
            if not self._replacement_slots or capacity <= 0:
                break
            if device not in occupied:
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
