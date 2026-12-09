"""Acquire shared-host GPUs and run bounded evaluations with durable attempt receipts."""

from __future__ import annotations

import contextlib
import dataclasses
import datetime as dt
import fcntl
import functools
import importlib
import json
import logging
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from libkernelbot.gpu_bookings import BookingRegistry
from libkernelbot.gpu_lease_backend import (
    ArbiterError,
    ArbiterStopping,
    CanhazgpuLease,
    CanhazgpuLeaseBackend,
    DeviceSelection,
    GpuProbe,
    HostGpuInventory,
    HostGpuLease,
    LeaseBackendName,
    StandaloneGpuLease,
    StandaloneLeaseBackend,
    StandaloneMode,
)
from libkernelbot.gpu_lease_backend import (
    gpu_probe as _gpu_probe,
)
from libkernelbot.run_eval import FullResult
from libkernelbot.watchdog import WatchdogError, boot_time_ns, process_start_ticks
from libkernelbot.watchdog import request as watchdog_request

Json = dict[str, Any]
EvaluatePass = Callable[[Json, Json], FullResult]
_GPU_UUID = re.compile(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}")
_ATTEMPT = re.compile(r"[A-Za-z0-9_-]{1,128}")
_LAUNCH_REPLY_S = 1.0
_MULTI_HOST_CLAIM_S = 3.0
_HEARTBEAT_S = 2.0
_HEARTBEAT_GRACE_S = 22.0
_LEASE_RELEASE_GRACE_S = 18.0
_LOG = logging.getLogger(__name__)


class DeviceContention(RuntimeError):
    """The host observed a foreign GPU process and stopped the affected evaluation."""


class CleanupUncertain(DeviceContention):
    """The evaluation stopped but the device needs operator attention before reuse."""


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
    try:
        os.replace(tmp, path)
    except OSError:
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)
        raise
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
    standalone_mode
        Select opportunistic discovery, static pinning, or local bookings.
    lease_backend, canhazgpu_admin_socket
        Select local standalone arbitration or the coordinated administrator socket.
    judge_concurrency_limit
        Optional host-wide admission limit shared with managed profiling.
    """

    def __init__(
        self,
        host: str,
        state_dir: Path,
        lock_dir: Path,
        devices: DeviceSelection,
        evaluate_pass: EvaluatePass,
        *,
        probe: GpuProbe = _gpu_probe,
        watchdog_socket: str | Path | None = None,
        booking_enabled: bool = False,
        standalone_mode: StandaloneMode | None = None,
        lease_backend: LeaseBackendName = "standalone",
        canhazgpu_admin_socket: str | Path | None = None,
        judge_concurrency_limit: int | None = None,
    ) -> None:
        if not host or (
            devices != "auto" and any(not _GPU_UUID.fullmatch(uuid) for uuid in devices)
        ):
            raise ValueError("Configured host and physical GPU UUIDs are required")
        self.host = host
        self.state_dir = Path(state_dir).resolve()
        self.lock_dir = Path(lock_dir).resolve()
        self.devices: DeviceSelection = (
            "auto" if devices == "auto" else list(dict.fromkeys(devices))
        )
        self.plugin = _plugin(evaluate_pass)
        self.watchdog_socket = Path(watchdog_socket) if watchdog_socket else None
        self.judge_concurrency_limit = judge_concurrency_limit
        self.revision = _source_revision()
        self.state_dir.mkdir(parents=True, mode=0o700, exist_ok=True)
        self.lease_backend: StandaloneLeaseBackend | CanhazgpuLeaseBackend
        if lease_backend == "canhazgpu":
            if not canhazgpu_admin_socket or booking_enabled or standalone_mode is not None:
                raise ValueError(
                    "Coordinated GPU leasing requires only the arbiter administrator socket"
                )
            self.lease_backend = CanhazgpuLeaseBackend(
                Path(canhazgpu_admin_socket).resolve(), self.devices
            )
        elif lease_backend == "standalone" and canhazgpu_admin_socket is None:
            self.lease_backend = StandaloneLeaseBackend(
                self.state_dir,
                self.lock_dir,
                self.devices,
                probe,
                booking_enabled=booking_enabled,
                mode=standalone_mode,
            )
        else:
            raise ValueError("Invalid GPU lease backend configuration")

    @property
    def bookings(self) -> BookingRegistry | None:
        """Return the local booking registry when standalone bookings are enabled."""
        return self.lease_backend.bookings

    def inventory(self) -> list[HostGpuInventory]:
        """Return host GPU observations from the local lease backend."""
        return self.lease_backend.inventory()

    def booking_policy(self, payload: Json | None = None) -> Json:
        """Read or conditionally stage the local executor's booking policy."""
        return self.lease_backend.booking_policy(payload)

    def gpu_bookings(self) -> Json | None:
        """Return an applied local booking snapshot, if the authority is available."""
        return self.lease_backend.gpu_bookings()

    def recheck_bookings(self, demand: list[list[str]]) -> Json | None:
        """Apply the next booking policy against eligible waiting work."""
        return self.lease_backend.recheck_bookings(demand)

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
                result = self._claim(root, identity, payload["request"])
                if result is not None:
                    record = result
                else:
                    record = {**identity, "state": "busy"}
                    _write(status_path, record)
            elif op == "cancel":
                return _state(root, identity, "cancelled")
            else:
                # Fence delayed claim RPCs after an authoritative absence check.
                return _state(root, identity, "absent")
        if record["state"] == "claiming":
            deadline = time.monotonic() + _LAUNCH_REPLY_S
            while record["state"] == "claiming" and time.monotonic() < deadline:
                time.sleep(0.025)
                # Atomic replacement permits nonblocking observation until the
                # child has acknowledged placement or queued with the allocator.
                record = json.loads(status_path.read_text())
        return record

    def _existing(self, root: Path, op: str) -> Json:
        status_path = root / "status.json"
        record = json.loads(status_path.read_text())
        coordination = root / "coordination.json"
        active = record["state"] in {"claiming", "running", "unresolved"}
        completed_reconciliation = (
            record["state"] == "unresolved" and (root / "claim-input.json").exists()
        )
        if not coordination.exists() and (not active or completed_reconciliation):
            return record
        spec_path = root / "input.json"
        spec = json.loads(spec_path.read_text()) if spec_path.exists() else {}
        watch = spec.get("placement", {}).get("watchdog")
        # A dead supervisor cannot finish its receipt. Its container may still exist.
        with (root / "supervisor.lock").open("a") as supervisor:
            try:
                fcntl.flock(supervisor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                if active and op == "cancel":
                    _request_cancel(root, record, watch, coordinated=coordination.exists())
            else:
                if coordination.exists():
                    return _recover_coordinated_attempt(root, spec, record)
                if active:
                    return _recover_standalone_attempt(root, spec, record, op)
        return record

    def _claim(self, root: Path, identity: Json, request: Json) -> Json | None:
        queue_deadline = float(request["queue_deadline"])
        budget = float(request["execution_timeout_seconds"])
        if not math.isfinite(queue_deadline) or not math.isfinite(budget) or budget <= 0:
            raise ValueError("Invalid shared GPU queue deadline or execution budget")
        allowed = request["devices"].get(self.host, [])
        backend = self.lease_backend
        if isinstance(backend, CanhazgpuLeaseBackend):
            if not allowed or time.time() >= queue_deadline:
                return None
            return self._start_coordinated(root, identity, request, budget, queue_deadline, backend)
        with backend.acquire(allowed, identity["attempt_id"], queue_deadline) as lease:
            if lease is None:
                return None
            watchdog = self._register_watchdog(identity, request, lease, budget)
            return self._start(root, identity, request, lease, budget, watchdog)

    def _start_coordinated(
        self,
        root: Path,
        identity: Json,
        request: Json,
        budget: float,
        queue_deadline: float,
        backend: CanhazgpuLeaseBackend,
    ) -> Json:
        if len(request["devices"]) > 1:
            queue_deadline = min(queue_deadline, time.time() + _MULTI_HOST_CLAIM_S)
        _write(
            root / "claim-input.json",
            {
                "identity": identity,
                "allowed": request["devices"][self.host],
                "devices": self.devices,
                "queue_deadline": queue_deadline,
                "budget": budget,
                "plugin": self.plugin,
                "passes": request["passes"],
                "lock_dir": str(self.lock_dir),
                "arbiter_socket": str(backend.socket_path),
                "judge_concurrency_limit": self.judge_concurrency_limit,
                "watchdog_socket": str(self.watchdog_socket) if self.watchdog_socket else None,
                "profile": request.get("watchdog_profiles", {}).get(self.host),
            },
        )
        record = _state(root, identity, "claiming")
        try:
            with (
                (root / "worker.log").open("ab") as log,
                (root / "supervisor.lock").open("a") as supervisor,
            ):
                fcntl.flock(supervisor, fcntl.LOCK_EX)
                process = subprocess.Popen(
                    [sys.executable, "-m", "libkernelbot.gpu_executor", str(root), "canhazgpu"],
                    env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
                    pass_fds=(supervisor.fileno(),),
                    start_new_session=True,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=log,
                )
        except OSError as exc:
            return _state(root, identity, "failed", error=str(exc), finished_at=time.time())
        threading.Thread(target=process.wait, daemon=True).start()
        return record

    def _register_watchdog(
        self, identity: Json, request: Json, lease: HostGpuLease, budget: float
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
        lease: StandaloneGpuLease,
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
                assert process is not None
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


def _watchdog(watchdog: Json, action: str, *, fds: tuple[int, ...] = (), **params: object) -> Json:
    return watchdog_request(
        watchdog["socket"],
        action,
        fds=fds,
        job_id=watchdog["job_id"],
        generation=watchdog["generation"],
        **params,
    )


def _state(root: Path, identity: Json, state: str, **fields: object) -> Json:
    record = {**identity, **fields, "state": state}
    _write(root / "status.json", record)
    return record


def _request_cancel(root: Path, record: Json, watch: Json | None, *, coordinated: bool) -> None:
    cancellation = None
    if watch:
        try:
            cancellation = _watchdog(watch, "cancel")
        except (OSError, WatchdogError, ValueError):
            if not coordinated:
                raise
            _LOG.exception("Watchdog cancellation failed for %s", record["attempt_id"])
    if (
        record["state"] == "claiming"
        or not watch
        or (cancellation or {}).get("verdict") == "cancelled"
    ):
        (root / "cancel").touch(mode=0o600)


def _recover_standalone_attempt(root: Path, spec: Json, record: Json, op: str) -> Json:
    if record["state"] == "claiming":
        return _state(root, record, "cancelled" if op == "cancel" else "absent")
    if watch := spec.get("placement", {}).get("watchdog"):
        receipt = _watchdog(watch, "cancel" if op == "cancel" else "receipt")
        record = _recover_host_receipt(root, spec, record, receipt)
    if record["state"] in {"running", "unresolved"}:
        record.update(state="unresolved", error="Executor cleanup requires reconciliation")
    _write(root / "status.json", record)
    return record


def _interrupted_watchdog_receipt(spec: Json, record: Json) -> Json:
    if watch := spec.get("placement", {}).get("watchdog"):
        try:
            return _watchdog(watch, "receipt")
        except (OSError, WatchdogError, ValueError):
            _LOG.exception("Could not recover Watchdog receipt for %s", record["attempt_id"])
    return {}


def _settle_interrupted_grant(pending: Json, receipt: Json, reason: str) -> tuple[bool, bool]:
    # A Watchdog guard with a terminal verdict and a withheld lease must drain
    # the arbiter grant before it can publish verified cleanup and release.
    unresolved = _watchdog_cleanup_unresolved(receipt)
    verified = not unresolved and (
        receipt.get("cleanup") == "verified" or pending.get("cleanup_verified") is True
    )
    armed = pending.get("watch_armed") is True or receipt.get("origin_boot_ns") is not None
    guard_settling = (
        armed
        and receipt.get("verdict") is not None
        and receipt.get("cleanup") in {"pending", "verified"}
        and receipt.get("lease_disposition") == "withheld"
        and receipt.get("cleanup_fence_error")
        in {
            None,
            "arbiter_lease_active",
            "arbiter_fence_unavailable",
            "maintenance_hold_present",
        }
    )
    device = pending.get("gpu_uuid") or pending["device"]
    backend = CanhazgpuLeaseBackend(Path(pending["socket"]), [device])
    protected = verified or guard_settling or pending.get("fenced") is True
    if not protected:
        protected = _fence_interrupted_grant(backend, device, reason)
        if protected:
            pending["fenced"] = True
    if not (protected or armed):
        return False, verified
    try:
        grant = pending.get("grant")
        if grant and pending.get("grant_aborted") is not True:
            _retry_arbiter_cleanup(lambda remaining: backend.abort(grant, timeout=remaining))
            pending["grant_aborted"] = True
    except (ArbiterError, OSError):
        _LOG.exception("Could not settle interrupted coordinated lease for %s", device)
        return False, verified
    return protected and not guard_settling, verified


def _fence_interrupted_grant(backend: CanhazgpuLeaseBackend, device: str, reason: str) -> bool:
    try:
        # A fallback hold must be owned by KernelBot when Watchdog cannot reconcile it.
        backend.fence(device, reason, owner="kernelbot")
    except (ArbiterError, OSError):
        _LOG.exception("Could not fence interrupted coordinated lease for %s", device)
        return False
    return True


def _recover_coordinated_attempt(root: Path, spec: Json, record: Json) -> Json:
    coordination = root / "coordination.json"
    pending = json.loads(coordination.read_text())
    receipt = _interrupted_watchdog_receipt(spec, record)
    reason = "The KernelBot supervisor exited without a coordinated cleanup receipt"
    settled, verified = _settle_interrupted_grant(pending, receipt, reason)
    verdict = receipt.get("verdict")
    if verdict in {
        "time_limit_exceeded",
        "cancelled",
        "unresolved",
    } or _watchdog_cleanup_unresolved(receipt):
        _apply_host_verdict(record, receipt)
    elif (
        settled
        and verified
        and verdict in {"success", "failure"}
        and "arbiter_cleanup_error" not in record
    ):
        record = _recover_host_receipt(root, spec, record, receipt)
        if verdict == "failure" and record["state"] in {"claiming", "running"}:
            record.update(state="failed", error="Watchdog recorded a failed execution")
    if record["state"] in {"claiming", "running"}:
        record.update(state="contended" if settled and not verified else "unresolved", error=reason)
    if not verified or not settled or record["state"] == "unresolved":
        record["cleanup_uncertain"] = True
        record.pop("results", None)
    elif record.get("cleanup_uncertain") and verified:
        record["cleanup_uncertain"] = False
    _write(root / "status.json", record)
    if settled:
        coordination.unlink(missing_ok=True)
    else:
        _write(coordination, pending)
    return record


def _recover_host_receipt(root: Path, spec: Json, record: Json, receipt: Json) -> Json:
    draft = root / "native-draft.json"
    if receipt.get("verdict") in {"success", "failure"} and draft.is_file():
        record = json.loads(draft.read_text())
        if spec.get("marker"):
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
            "job_id",
            "generation",
            "verdict",
            "deadline_boot_ns",
            "deadline_at",
            "exit_reason",
            "stop_requested_at",
            "exit_at",
            "cleanup",
            "cleanup_error",
            "lease_disposition",
            "cleanup_fence_error",
            "revision",
        )
        if key in receipt
    }
    unresolved = _watchdog_cleanup_unresolved(receipt)
    if unresolved:
        record["cleanup_uncertain"] = True
    match receipt.get("verdict"):
        case "time_limit_exceeded":
            record.update(state="timed_out", error="Host watchdog deadline reached")
            record.pop("results", None)
        case "cancelled":
            record.update(state="cancelled")
            record.pop("results", None)
        case _ if unresolved:
            record.update(state="unresolved", error="Host watchdog cleanup is unresolved")
            record.pop("results", None)
        case "infrastructure_error":
            record.update(state="failed", error="Host watchdog lost execution evidence")
            record.pop("results", None)


def _watchdog_cleanup_unresolved(receipt: Json) -> bool:
    return "unresolved" in (
        receipt.get("verdict"),
        receipt.get("cleanup"),
        receipt.get("lease_disposition"),
    )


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
        watchdog,
        "complete",
        exit_code=int(not completed),
        cleanup_required=not cleanup_known,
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
    root: Path,
    spec: Json,
    record: Json,
    cleanup_known: bool,
    legacy: bool,
) -> None:
    marker = Path(spec["marker"]) if spec.get("marker") else None
    with _locked(root / "protocol.lock"):
        if legacy and (root / "cancel").exists():
            record.pop("results", None)
            record["state"] = "cancelled"
        try:
            _write(root / "status.json", record)
        except (TypeError, ValueError) as exc:
            _invalid_result(record, exc)
            _write(root / "status.json", record)
        if marker is None:
            return
        if cleanup_known:
            marker.unlink()
        else:
            _write(
                marker, {**spec["placement"], "reason": record.get("error", "cleanup uncertain")}
            )


def _execute_passes(root: Path, spec: Json, record: Json) -> bool:
    placement = spec["placement"]
    watchdog = placement.get("watchdog")
    cleanup_known = True

    def interrupt(signum: int, frame: object) -> None:
        raise InterruptedError("Host execution deadline expired or supervisor was interrupted")

    previous_term = signal.signal(signal.SIGTERM, interrupt)
    previous_alarm = signal.signal(signal.SIGALRM, interrupt)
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
    except Exception as exc:  # noqa: BLE001 - Record failures from evaluator plugins.
        record.update(state="failed", error=f"{type(exc).__name__}: {exc}")
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGTERM, previous_term)
        signal.signal(signal.SIGALRM, previous_alarm)
        record["finished_at"] = time.time()
        record["gpu_seconds"] = record["finished_at"] - record["acquired_at"]
    return cleanup_known


def _finish_watchdog(root: Path, watchdog: Json, record: Json, cleanup_known: bool) -> bool:
    try:
        _complete_watchdog(root, watchdog, record, cleanup_known)
    except (OSError, ValueError, RuntimeError) as exc:
        # No score can be published without an authoritative terminal decision.
        record.pop("results", None)
        record.update(state="unresolved", error=f"Lost host verdict: {exc}")
        return False
    return cleanup_known and not record.get("cleanup_uncertain", False)


def _supervise(root: Path, lease_fd: int) -> None:
    # Keep this descriptor open until terminal receipt and cleanup are complete.
    os.fstat(lease_fd)
    spec = json.loads((root / "input.json").read_text())
    watchdog = spec["placement"].get("watchdog")
    if watchdog and sys.stdin.buffer.read(1) != b"1":
        return
    record = json.loads((root / "status.json").read_text())
    cleanup_known = _execute_passes(root, spec, record)
    if watchdog:
        cleanup_known = _finish_watchdog(root, watchdog, record, cleanup_known)
    _publish_receipt(root, spec, record, cleanup_known, legacy=not watchdog)
    os.close(lease_fd)


def _coordinated_watchdog(claim: Json) -> Json | None:
    if claim["watchdog_socket"] is None:
        return None
    profile = claim["profile"]
    if not isinstance(profile, dict) or profile.get("wall_time_s") != claim["budget"]:
        raise ValueError("Watchdog policy differs from the admitted execution budget")
    attempt = claim["identity"]["attempt_id"]
    return {
        "socket": claim["watchdog_socket"],
        "job_id": "kernelbot-" + attempt,
        "generation": attempt,
    }


def _admit_coordinated_watchdog(claim: Json, watchdog: Json, lease: CanhazgpuLease) -> None:
    profile = claim["profile"]
    _watchdog(
        watchdog,
        "admit",
        policy=profile["name"],
        policy_revision=profile["revision"],
        gpu_uuid=lease.device,
        campaign=claim["passes"][0]["run_id"],
    )


def _arm_coordinated_watchdog(
    claim: Json,
    watchdog: Json,
    lease: CanhazgpuLease,
    record: Json,
) -> bool:
    pid = os.getpid()
    armed = _watchdog(
        watchdog,
        "start",
        canhazgpu_grant=lease.grant,
        target={"kind": "cgroup", "pid": pid, "start_ticks": process_start_ticks(pid)},
        lease_boot_ns=lease.boot_ns,
        idle_baseline=lease.idle_baseline,
        lock_dir=claim["lock_dir"],
        manual_completion=True,
    )
    if armed.get("release") is not True:
        _apply_host_verdict(record, armed)
        return False
    return True


@contextlib.contextmanager
def _keep_coordinated_lease(
    root: Path,
    backend: CanhazgpuLeaseBackend,
    lease: CanhazgpuLease,
) -> Iterator[threading.Event]:
    done, lost = threading.Event(), threading.Event()

    def pulse() -> None:
        last = time.monotonic()
        next_interval = _HEARTBEAT_S
        while not done.wait(next_interval):
            try:
                valid = backend.heartbeat(lease)
            except (OSError, ArbiterStopping):
                if time.monotonic() - last < _HEARTBEAT_GRACE_S:
                    next_interval = 0.25
                    continue
                valid = False
            except ArbiterError:
                valid = False
            if not valid:
                lost.set()
                (root / "cancel").touch(mode=0o600)
                return
            last, next_interval = time.monotonic(), _HEARTBEAT_S

    thread = threading.Thread(target=pulse, daemon=True)
    thread.start()
    try:
        yield lost
    finally:
        done.set()
        thread.join()


def _settle_coordinated_lease(
    root: Path,
    backend: CanhazgpuLeaseBackend,
    lease: CanhazgpuLease,
    spec: Json,
    record: Json,
    cleanup_known: bool,
    pending: Json,
    fenced: bool,
) -> None:
    reason = record.get("error") or "KernelBot cleanup could not be verified"
    degraded = record["state"] == "contended"
    if not cleanup_known:
        record["cleanup_uncertain"] = True
        record.pop("results", None)
    try:
        if not cleanup_known and not fenced:
            backend.fence(lease.device, reason, owner="kernelbot")
            pending["fenced"] = True
        elif cleanup_known and degraded:
            backend.report_contention(lease.device, reason)
        pending["cleanup_verified"] = cleanup_known
        _write(root / "coordination.json", pending)
        _release_coordinated_lease(backend, lease, degraded=degraded or not cleanup_known)
    except (ArbiterError, OSError) as exc:
        cleanup_known = False
        record.pop("results", None)
        if record["state"] not in {"timed_out", "cancelled"}:
            record["state"] = "unresolved"
        record.setdefault("error", "The arbiter did not verify coordinated lease completion")
        record.update(
            cleanup_uncertain=True,
            arbiter_cleanup_error=str(exc).replace(lease.grant, "[redacted]"),
        )
        _LOG.exception("Could not complete coordinated lease for %s", lease.device)
        _publish_receipt(root, spec, record, cleanup_known, legacy=False)
        return
    _publish_receipt(
        root,
        spec,
        record,
        cleanup_known,
        legacy=not spec["placement"].get("watchdog") and cleanup_known,
    )
    if record["state"] != "unresolved" or (
        pending.get("fenced") is True
        and record.get("host_receipt", {}).get("lease_disposition") == "unresolved"
    ):
        (root / "coordination.json").unlink(missing_ok=True)


def _release_coordinated_lease(
    backend: CanhazgpuLeaseBackend,
    lease: CanhazgpuLease,
    *,
    degraded: bool,
) -> None:
    def release(remaining: float) -> None:
        if not backend.release(lease, degraded=degraded, timeout=remaining):
            raise ArbiterError("The arbiter no longer recognizes the active grant")

    _retry_arbiter_cleanup(release)


def _retry_arbiter_cleanup(operation: Callable[[float], None]) -> None:
    deadline = time.monotonic() + _LEASE_RELEASE_GRACE_S
    delay = 0.25
    while (remaining := deadline - time.monotonic()) > 0:
        try:
            operation(remaining)
        except (OSError, ArbiterStopping):
            remaining = deadline - time.monotonic()
            if remaining <= delay:
                raise
            time.sleep(delay)
            delay = min(2.0, delay * 2)
        else:
            return
    raise TimeoutError("The arbiter did not acknowledge lease cleanup within the retry budget")


def _rollback_coordinated_setup(
    root: Path,
    backend: CanhazgpuLeaseBackend,
    lease: CanhazgpuLease,
    spec: Json,
    record: Json,
    *,
    watch_started: bool,
) -> None:
    watchdog = spec["placement"].get("watchdog")
    disarmed = not watchdog
    if watchdog and watch_started:
        try:
            # No evaluator entered this scope. Completion lets the guard retire
            # it without signalling the supervisor that still owns the grant.
            _watchdog(watchdog, "complete", exit_code=1, cleanup_required=False)
        except (OSError, RuntimeError, ValueError):
            _LOG.exception("Could not disarm Watchdog for %s", record["attempt_id"])
        else:
            disarmed = True
    aborted = _abort_setup_grant(backend, lease)
    if watchdog and not disarmed:
        disarmed = _cancel_watchdog_setup(watchdog)
    if not (disarmed and aborted):
        record.update(state="unresolved", cleanup_uncertain=True)
    _publish_receipt(root, spec, record, cleanup_known=disarmed and aborted, legacy=False)
    if disarmed and aborted:
        (root / "coordination.json").unlink(missing_ok=True)


def _cancel_watchdog_setup(watchdog: Json) -> bool:
    try:
        _watchdog(watchdog, "cancel")
    except (OSError, WatchdogError, ValueError) as exc:
        if isinstance(exc, WatchdogError) and exc.code == "not_found":
            return True
        _LOG.exception("Could not cancel Watchdog setup for %s", watchdog["job_id"])
        return False
    return True


def _abort_setup_grant(backend: CanhazgpuLeaseBackend, lease: CanhazgpuLease) -> bool:
    try:
        _retry_arbiter_cleanup(lambda remaining: backend.abort(lease.grant, timeout=remaining))
    except (ArbiterError, OSError):
        _LOG.exception("Could not abort the unstarted coordinated lease for %s", lease.device)
        return False
    return True


def _coordinated_setup_state(error: Exception) -> str:
    if isinstance(error, InterruptedError):
        return "cancelled"
    if isinstance(error, (OSError, ArbiterStopping, json.JSONDecodeError)):
        return "contended"
    if isinstance(error, WatchdogError) and error.code in {
        "conflict",
        "runtime_unavailable",
        "setup_failed",
    }:
        return "contended"
    return "failed"


def _run_leased_attempt(
    root: Path,
    claim: Json,
    backend: CanhazgpuLeaseBackend,
    lease: CanhazgpuLease,
    spec: Json,
    record: Json,
    lost: threading.Event,
    pending: Json,
) -> bool | None:
    watch_started = False
    try:
        _write(root / "coordination.json", pending)
        watchdog = _coordinated_watchdog(claim)
        if watchdog:
            spec["placement"]["watchdog"] = watchdog
        _write(root / "input.json", spec)
        if lost.is_set():
            raise ConnectionError("The arbiter grant was lost before execution")
        if (root / "cancel").exists():
            raise InterruptedError("Attempt was cancelled before execution")
        if not backend.heartbeat(lease):
            raise ConnectionError("The arbiter grant was lost before execution")
        if watchdog:
            _admit_coordinated_watchdog(claim, watchdog, lease)
            watch_started = True  # A transport error may lose the successful reply.
            if not _arm_coordinated_watchdog(claim, watchdog, lease, record):
                raise TimeoutError("Watchdog did not release the attempt for execution")
            pending["watch_armed"] = True
            _write(root / "coordination.json", pending)
        with _locked(root / "protocol.lock"):
            _write(root / "status.json", record)
    except (OSError, ValueError, RuntimeError) as exc:
        if record["state"] == "running":
            record["state"] = _coordinated_setup_state(exc)
        record.update(error=str(exc).replace(lease.grant, "[redacted]"), finished_at=time.time())
        _rollback_coordinated_setup(root, backend, lease, spec, record, watch_started=watch_started)
        return None
    return _execute_passes(root, spec, record)


def _start_coordinated_passes(
    root: Path, claim: Json, backend: CanhazgpuLeaseBackend, lease: CanhazgpuLease
) -> None:
    fence_owner = "watchdog" if claim["watchdog_socket"] else "kernelbot"
    pending = {
        "socket": str(backend.socket_path),
        "gpu_uuid": lease.device,
        "grant": lease.grant,
        "fence_owner": fence_owner,
        "watch_armed": False,
    }
    budget = claim["budget"]
    record = {
        **claim["identity"],
        "gpu_uuid": lease.device,
        "gpu_index": lease.index,
        "acquired_at": lease.acquired_at,
        "deadline": lease.acquired_at + budget,
        "deadline_boot_ns": lease.boot_ns + round(budget * 1_000_000_000),
        "state": "running",
    }
    placement = {key: value for key, value in record.items() if key != "state"}
    placement["cancel_path"] = str(root / "cancel")
    spec = {"placement": placement, "passes": claim["passes"], "plugin": claim["plugin"]}
    with _keep_coordinated_lease(root, backend, lease) as lost:
        cleanup_known = _run_leased_attempt(
            root, claim, backend, lease, spec, record, lost, pending
        )
    if cleanup_known is None:
        return
    if lost.is_set():
        cleanup_known = False
        record.update(state="contended", error="The arbiter grant could not be kept alive")
    fenced = False
    if placement.get("watchdog"):
        if not cleanup_known:
            record.pop("results", None)
            # Establish the hold while our lease is active and before Watchdog
            # starts reconciliation, which may subsequently clear its fence.
            try:
                backend.fence(
                    lease.device,
                    record.get("error", "Unverified KernelBot cleanup"),
                    owner=fence_owner,
                )
            except (ArbiterError, OSError):
                pass
            else:
                fenced = True
        cleanup_known = _finish_watchdog(root, placement["watchdog"], record, cleanup_known)
    _settle_coordinated_lease(root, backend, lease, spec, record, cleanup_known, pending, fenced)


def _supervise_coordinated(root: Path) -> None:
    claim = json.loads((root / "claim-input.json").read_text())
    cancelled = (root / "cancel").exists
    backend = CanhazgpuLeaseBackend(
        Path(claim["arbiter_socket"]),
        claim["devices"],
        cancelled=cancelled,
        judge_concurrency_limit=claim.get("judge_concurrency_limit"),
    )
    try:
        with backend.acquire(
            claim["allowed"], claim["identity"]["attempt_id"], claim["queue_deadline"]
        ) as lease:
            if lease is not None:
                _start_coordinated_passes(root, claim, backend, lease)
                return
    except (ArbiterError, OSError, ValueError) as exc:
        if (root / "coordination.json").exists():
            # Reconciliation will fence and invalidate the unclosed attempt.
            raise
        with _locked(root / "protocol.lock"):
            _state(root, claim["identity"], "busy", error=str(exc))
    else:
        with _locked(root / "protocol.lock"):
            _state(root, claim["identity"], "cancelled" if cancelled() else "busy")


if __name__ == "__main__":
    # Import through the package name so plugin exception and result types agree.
    from libkernelbot.gpu_executor import _supervise as supervise
    from libkernelbot.gpu_executor import _supervise_coordinated as supervise_coordinated

    if sys.argv[2] == "canhazgpu":
        supervise_coordinated(Path(sys.argv[1]))
    else:
        supervise(Path(sys.argv[1]), int(sys.argv[2]))
