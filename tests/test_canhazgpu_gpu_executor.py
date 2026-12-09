"""Exercise the coordinated executor against a versioned local Unix socket."""

from __future__ import annotations

import contextlib
import functools
import json
import os
import signal
import socket
import socketserver
import struct
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from test_shared_gpu_executor import GPU, GPU2, evaluate_fixture, request_for, rpc

from libkernelbot import gpu_executor
from libkernelbot.gpu_executor import GpuExecutor
from libkernelbot.gpu_lease_backend import (
    ArbiterError,
    CanhazgpuLease,
    CanhazgpuLeaseBackend,
    judge_admission,
)
from libkernelbot.launchers.shared_gpu import SharedGpuLauncher
from libkernelbot.watchdog import WatchdogError, boot_time_ns

Json = dict[str, Any]


def test_judge_admission_bounds_work_without_reserving_gpu_ids(tmp_path: Path) -> None:
    socket_path = tmp_path / "admin.sock"
    with judge_admission(socket_path, 2, time.time() + 1) as first:
        assert first
        with judge_admission(socket_path, 2, time.time() + 1) as second:
            assert second
            with judge_admission(socket_path, 2, time.time() + 0.05) as third:
                assert not third
        with judge_admission(socket_path, 2, time.time() + 1) as replacement:
            assert replacement


def test_judge_admission_releases_after_exception(tmp_path: Path) -> None:
    socket_path = tmp_path / "admin.sock"
    with pytest.raises(RuntimeError, match="cancel"):
        with judge_admission(socket_path, 1, time.time() + 1) as admitted:
            assert admitted
            raise RuntimeError("cancel")
    with judge_admission(socket_path, 1, time.time() + 1) as admitted:
        assert admitted


class _Server(socketserver.UnixStreamServer):
    def __init__(self, path: Path, *, watchdog: bool = False) -> None:
        super().__init__(str(path), _Handler)
        self.requests: list[tuple[str, Json, int]] = []
        self.watchdog = watchdog
        self.expect_wait = False
        self.drop_heartbeat = False
        self.drop_event = threading.Event()
        self.grant_uuid = GPU
        self.replies: dict[str, list[Any]] = {}

    def reply(self, operation: str, params: Json, pid: int) -> Any:
        self.requests.append((operation, params, pid))
        if replies := self.replies.get(operation):
            return replies.pop(0)
        if self.watchdog:
            return {"start": {"release": True}, "complete": {"verdict": "success"}}.get(
                operation, {}
            )
        if operation == "status":
            return [
                {
                    "uuid": GPU,
                    "gpu_id": 2,
                    "device_state": "STANDBY",
                    "memory_used_mib": 516,
                    "signal_mib": 512,
                    "utilization": 0,
                },
                {"uuid": GPU2, "gpu_id": 3, "device_state": "FENCED"},
            ]
        if operation == "claim":
            if self.expect_wait:
                return {"state": "waiting", "ids": [], "uuids": [], "grant": ""}
            return {
                "state": "granted",
                "ids": [2],
                "uuids": [self.grant_uuid],
                "grant": "private-token",
            }
        if operation == "check_contention":
            return {
                "active": True,
                "devices": [
                    {
                        "gpu_uuid": GPU,
                        "gpu_id": 2,
                        "memory_used_mib": 4,
                        "utilization_pct": 0,
                        "processes": [],
                    }
                ],
            }
        if operation == "heartbeat" and self.drop_heartbeat:
            self.drop_heartbeat = False
            self.drop_event.set()
            return None
        if operation == "report_contention":
            return {"marked": [params["gpu_uuid"]]}
        if operation == "fence":
            return {"status": "FENCED", "gpu_uuid": params["gpu_uuid"], "owner": params["owner"]}
        return {"active": True}


class _Handler(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        request = json.loads(self.rfile.readline())
        assert request["version"] == 1
        server = self.server
        assert isinstance(server, _Server)
        pid, _, _ = struct.unpack(
            "3i", self.request.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12)
        )
        value = server.reply(request["operation"], request["params"], pid)
        if value is None:
            return
        if isinstance(value, WatchdogError):
            response = {"ok": False, "error": {"code": value.code, "message": str(value)}}
        elif isinstance(value, ArbiterError):
            response = {"ok": False, "error": str(value)}
        else:
            response = {"ok": True, "result": value}
        self.wfile.write(json.dumps({"version": 1, **response}).encode() + b"\n")


@contextlib.contextmanager
def _serve(path: Path, *, watchdog: bool = False) -> Iterator[_Server]:
    with _Server(path, watchdog=watchdog) as server:
        thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        )
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join()


def _executor(root: Path, *, watchdog: bool = False) -> GpuExecutor:
    return GpuExecutor(
        "one",
        root / "state",
        root / "locks",
        [GPU, GPU2],
        functools.partial(evaluate_fixture, str(root)),
        lease_backend="canhazgpu",
        canhazgpu_admin_socket=root / "arb.sock",
        watchdog_socket=root / "watch.sock" if watchdog else None,
    )


def _observe(executor: GpuExecutor, *, states: set[str]) -> Json:
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        status = rpc(executor, "status")
        if status["state"] in states:
            return status
        time.sleep(0.015)
    raise AssertionError(status)


def _watch_request(*, hold: bool = False) -> Json:
    request = request_for("one", hold=hold)
    request["watchdog_profiles"] = {
        "one": {
            "wall_time_s": request["execution_timeout_seconds"],
            "name": "ranked",
            "revision": "r1",
        }
    }
    request["passes"][0]["run_id"] = "campaign"
    return request


def _operations(server: _Server) -> list[str]:
    return [operation for operation, _, _ in server.requests]


def test_judge_grant_is_owned_by_worker_until_both_passes_finish(tmp_path: Path) -> None:
    with _serve(tmp_path / "arb.sock") as server:
        executor = _executor(tmp_path)
        assert [(device.device, device.available) for device in executor.inventory()] == [
            (GPU, True),
            (GPU2, False),
        ]
        assert executor.bookings is None and not executor.lock_dir.exists()
        request = request_for("one", hold=True)
        try:
            assert rpc(executor, "claim", request=request)["state"] in {"claiming", "running"}
            assert _observe(executor, states={"running"})["gpu_index"] == 2
            assert rpc(_executor(tmp_path), "claim", request=request)["state"] == "running"
            server.drop_heartbeat = True
            assert server.drop_event.wait(5)
            deadline = time.monotonic() + 5
            while sum(operation == "heartbeat" for operation, _, _ in server.requests) < 3:
                assert time.monotonic() < deadline
                time.sleep(0.025)
        finally:
            (tmp_path / "release").touch()
        receipt = _observe(executor, states={"completed", "failed", "unresolved"})
        assert len(SharedGpuLauncher.results(receipt)) == 2
        worker = int((tmp_path / "job" / "pid").read_text())
        assert worker != os.getpid()
        claim, *updates = [entry for entry in server.requests if entry[0] != "status"]
        assert claim[0] == "claim"
        assert claim[1]["eligible_uuids"] == [GPU]
        assert claim[1]["role"] == "judge"
        assert claim[1]["clean_vram"] is True
        assert claim[1]["idle_profile"] == "strict"
        assert all(pid == worker for _, _, pid in [claim, *updates])
        assert updates[-1][:2] == ("complete", {"grant": "private-token", "quality": "good"})
        assert "private-token" not in json.dumps(receipt)


@pytest.mark.parametrize(
    ("trigger", "update"), [("contended", "report_contention"), ("uncertain", "fence")]
)
def test_contention_and_fences_are_recorded_before_release(
    tmp_path: Path, trigger: str, update: str
) -> None:
    with _serve(tmp_path / "arb.sock") as server:
        executor = _executor(tmp_path)
        request = request_for("one")
        request["passes"][0][trigger] = True
        rpc(executor, "claim", request=request)
        receipt = _observe(executor, states={"contended", "unresolved", "failed"})
        assert receipt["state"] == "contended"
        assert "results" not in receipt
        assert bool(receipt.get("cleanup_uncertain")) is (trigger == "uncertain")
        assert [operation for operation, _, _ in server.requests][-2:] == [update, "complete"]
        assert server.requests[-2][1]["gpu_uuid"] == GPU


def test_waiting_judge_cancels_its_arbiter_request(tmp_path: Path) -> None:
    with _serve(tmp_path / "arb.sock") as server:
        server.expect_wait = True
        executor = _executor(tmp_path)
        assert rpc(executor, "claim", request=request_for("one"))["state"] == "claiming"
        assert rpc(executor, "cancel")["state"] == "claiming"
        assert _observe(executor, states={"cancelled", "busy"})["state"] == "cancelled"
        assert server.requests[-1][0] == "cancel"
        assert server.requests[-1][1]["request_id"] == server.requests[0][1]["request_id"]
        assert not (tmp_path / "job").exists()


def test_watchdog_start_proof_is_from_the_grant_owning_child(tmp_path: Path) -> None:
    with (
        _serve(tmp_path / "arb.sock") as arbiter,
        _serve(tmp_path / "watch.sock", watchdog=True) as watchdog,
    ):
        executor = _executor(tmp_path, watchdog=True)
        rpc(executor, "claim", request=_watch_request())
        receipt = _observe(executor, states={"completed", "failed", "unresolved"})
        assert receipt["host_receipt"]["verdict"] == "success"
        assert [operation for operation, _, _ in watchdog.requests] == [
            "admit",
            "start",
            "complete",
        ]
        _, params, watchdog_peer = watchdog.requests[1]
        assert watchdog_peer == params["target"]["pid"] == arbiter.requests[0][2]
        assert params["target"]["start_ticks"] > 0
        assert params["canhazgpu_grant"] == "private-token"
        assert params["idle_baseline"] == {"used_mib": 4, "utilization": 0, "compute_pids": []}
        assert receipt["deadline_boot_ns"] == params["lease_boot_ns"] + 20_000_000_000
        assert "private-token" not in json.dumps(receipt)


@pytest.mark.parametrize("verdict", ["time_limit_exceeded", "cancelled"])
def test_watchdog_killed_supervisor_recovers_verdict_and_aborts_grant(
    tmp_path: Path, verdict: str
) -> None:
    with (
        _serve(tmp_path / "arb.sock") as arbiter,
        _serve(tmp_path / "watch.sock", watchdog=True) as watchdog,
    ):
        executor = _executor(tmp_path, watchdog=True)
        rpc(executor, "claim", request=_watch_request(hold=True))
        running = _observe(executor, states={"running"})
        coordination = tmp_path / "state" / "job" / "coordination.json"
        assert coordination.stat().st_mode & 0o777 == 0o600
        persisted = json.loads(coordination.read_text())
        assert persisted["gpu_uuid"] == GPU
        assert persisted["grant"] == "private-token"
        assert persisted["fence_owner"] == "watchdog"
        assert persisted["watch_armed"] is True
        assert running["deadline_boot_ns"] > boot_time_ns()
        terminal = "timed_out" if verdict == "time_limit_exceeded" else "cancelled"
        watchdog.replies["receipt"] = [
            {
                "verdict": verdict,
                "cleanup": "pending",
                "lease_disposition": "withheld",
                "cleanup_fence_error": "arbiter_lease_active",
            }
        ]
        arbiter.replies["abort"] = [ArbiterError("Service is stopping")]
        os.kill(watchdog.requests[1][2], signal.SIGKILL)
        receipt = _observe(executor, states={terminal, "contended", "unresolved"})
        assert receipt["state"] == terminal
        assert receipt["host_receipt"]["verdict"] == verdict
        assert "private-token" not in json.dumps(receipt)
        assert arbiter.requests[-1][:2] == ("abort", {"grant": "private-token"})
        assert _operations(arbiter).count("abort") == 2
        assert "fence" not in _operations(arbiter)
        assert coordination.exists()

        watchdog.replies["receipt"] = [
            {"verdict": verdict, "cleanup": "verified", "lease_disposition": "released"}
        ]
        receipt = rpc(executor, "status")
        assert receipt["state"] == terminal
        assert receipt["cleanup_uncertain"] is False
        assert not coordination.exists()
        assert "fence" not in _operations(arbiter)


@pytest.mark.parametrize("transient", [None, ArbiterError("Service is stopping")])
def test_release_retries_without_fencing_clean_gpu(
    tmp_path: Path, transient: ArbiterError | None
) -> None:
    with (
        _serve(tmp_path / "arb.sock") as arbiter,
        _serve(tmp_path / "watch.sock", watchdog=True) as watchdog,
    ):
        arbiter.replies["complete"] = [transient, {"active": True}]
        executor = _executor(tmp_path, watchdog=True)
        rpc(executor, "claim", request=_watch_request())
        receipt = _observe(executor, states={"completed", "failed", "unresolved"})
        assert receipt["state"] == "completed"
        assert len(SharedGpuLauncher.results(receipt)) == 2
        assert _operations(arbiter).count("complete") == 2
        assert "fence" not in _operations(arbiter)
        assert _operations(watchdog) == ["admit", "start", "complete"]


@pytest.mark.parametrize("unresolved_watch", [False, True])
def test_permanent_release_failure_or_unresolved_watch_exits(
    tmp_path: Path, unresolved_watch: bool
) -> None:
    with (
        _serve(tmp_path / "arb.sock") as arbiter,
        _serve(tmp_path / "watch.sock", watchdog=True) as watchdog,
    ):
        if unresolved_watch:
            result = {
                "verdict": "success",
                "cleanup": "verified",
                "lease_disposition": "unresolved",
            }
            watchdog.replies.update(complete=[result], receipt=[result])
        else:
            arbiter.replies["complete"] = [ArbiterError("Invalid grant")]
        executor = _executor(tmp_path, watchdog=unresolved_watch)
        request = _watch_request() if unresolved_watch else request_for("one")
        rpc(executor, "claim", request=request)
        receipt = _observe(executor, states={"unresolved", "contended", "failed", "completed"})
        assert receipt["state"] == "unresolved"
        assert receipt["cleanup_uncertain"] is True
        assert "results" not in receipt
        assert not unresolved_watch or receipt["host_receipt"]["lease_disposition"] == "unresolved"
        deadline = time.monotonic() + 2
        while Path(f"/proc/{arbiter.requests[0][2]}").exists():
            assert time.monotonic() < deadline
            time.sleep(0.015)
        assert _operations(arbiter).count("complete") == 1
        if not unresolved_watch:
            assert "fence" not in _operations(arbiter)
        assert rpc(executor, "status")["state"] == "unresolved"
        assert not (tmp_path / "state" / "job" / "coordination.json").exists()


@pytest.mark.parametrize("failed_write", ["initial", "armed", "status"])
def test_setup_persistence_failures_abort_grant_and_disarm_watchdog(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failed_write: str,
) -> None:
    with (
        _serve(tmp_path / "arb.sock") as arbiter,
        _serve(tmp_path / "watch.sock", watchdog=True) as watchdog,
    ):
        actual_write = gpu_executor._write

        def write(path: Path, record: Json) -> None:
            stage = None
            if path.name == "coordination.json":
                stage = "armed" if record["watch_armed"] else "initial"
            elif path.name == "status.json" and record["state"] == "running":
                stage = "status"
            if stage == failed_write:
                raise OSError("No space left on device")
            actual_write(path, record)

        monkeypatch.setattr(gpu_executor, "_write", write)
        backend = CanhazgpuLeaseBackend(tmp_path / "arb.sock", [GPU])
        request = _watch_request()
        claim = {
            "identity": {"attempt_id": "job", "host": "one"},
            "watchdog_socket": str(tmp_path / "watch.sock"),
            "profile": request["watchdog_profiles"]["one"],
            "budget": request["execution_timeout_seconds"],
            "passes": request["passes"],
            "plugin": {},
            "lock_dir": str(tmp_path / "locks"),
        }
        lease = CanhazgpuLease(GPU, 2, time.time(), boot_time_ns(), {}, "private-token")
        gpu_executor._start_coordinated_passes(tmp_path, claim, backend, lease)
        assert arbiter.requests[-1][:2] == ("abort", {"grant": "private-token"})
        assert _operations(watchdog) == (
            [] if failed_write == "initial" else ["admit", "start", "complete"]
        )
        assert json.loads((tmp_path / "status.json").read_text())["state"] == "contended"
        assert not (tmp_path / "coordination.json").exists()


def test_watchdog_pre_execution_scope_conflict_is_retryable(tmp_path: Path) -> None:
    with (
        _serve(tmp_path / "arb.sock") as arbiter,
        _serve(tmp_path / "watch.sock", watchdog=True) as watchdog,
    ):
        watchdog.replies["start"] = [WatchdogError("conflict", "Previous scope is still settling")]
        executor = _executor(tmp_path, watchdog=True)
        rpc(executor, "claim", request=_watch_request())
        assert (
            _observe(executor, states={"contended", "unresolved", "failed"})["state"] == "contended"
        )
        assert "abort" in _operations(arbiter)
        assert not (tmp_path / "job").exists()


def test_daemon_stopping_heartbeat_keeps_attempt_running(tmp_path: Path) -> None:
    with _serve(tmp_path / "arb.sock") as arbiter:
        executor = _executor(tmp_path)
        rpc(executor, "claim", request=request_for("one", hold=True))
        _observe(executor, states={"running"})
        try:
            arbiter.replies["heartbeat"] = [ArbiterError("Service is stopping")]
            deadline = time.monotonic() + 5
            while _operations(arbiter).count("heartbeat") < 3:
                assert time.monotonic() < deadline
                time.sleep(0.025)
            assert rpc(executor, "status")["state"] == "running"
        finally:
            (tmp_path / "release").touch()
        assert (
            _observe(executor, states={"completed", "contended", "unresolved"})["state"]
            == "completed"
        )
        assert "fence" not in _operations(arbiter)


@pytest.mark.parametrize("response", [{"state": "stopping"}, ArbiterError("pool is stopping")])
def test_stopping_pool_returns_without_waiting_for_claim_deadline(
    tmp_path: Path, response: Any
) -> None:
    with _serve(tmp_path / "arb.sock") as arbiter:
        arbiter.replies["claim"] = [{"state": "waiting"}, response]
        executor = _executor(tmp_path)
        rpc(executor, "claim", request=request_for("one"))
        assert _observe(executor, states={"busy"})["state"] == "busy"
        assert _operations(arbiter) == ["claim", "claim", "cancel"]


def test_claim_cleanup_error_keeps_primary_diagnostic(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with _serve(tmp_path / "arb.sock") as arbiter:
        arbiter.replies["claim"] = [ArbiterError("primary claim error")]
        arbiter.replies["cancel"] = [ArbiterError("cleanup error")]
        backend = CanhazgpuLeaseBackend(tmp_path / "arb.sock", [GPU])
        with (
            pytest.raises(ArbiterError, match="primary claim error"),
            backend.acquire([GPU], "job", time.time() + 10),
        ):
            pytest.fail("Claim error was lost")
        assert "cleanup error" in caplog.text


def test_unresolved_watchdog_scope_aborts_dead_grant_even_if_fence_fails(tmp_path: Path) -> None:
    with (
        _serve(tmp_path / "arb.sock") as arbiter,
        _serve(tmp_path / "watch.sock", watchdog=True) as watchdog,
    ):
        executor = _executor(tmp_path, watchdog=True)
        rpc(executor, "claim", request=_watch_request(hold=True))
        _observe(executor, states={"running"})
        watchdog.replies["receipt"] = [
            {
                "verdict": "time_limit_exceeded",
                "cleanup": "verified",
                "lease_disposition": "unresolved",
                "cleanup_fence_error": "scope_identity_unverified",
            }
        ]
        arbiter.replies["fence"] = [ArbiterError("Unable to create fence")]
        os.kill(watchdog.requests[1][2], signal.SIGKILL)
        receipt = _observe(executor, states={"timed_out", "unresolved", "contended"})
        assert receipt["state"] == "timed_out"
        assert receipt["cleanup_uncertain"] is True
        assert _operations(arbiter)[-2:] == ["fence", "abort"]
        assert arbiter.requests[-2][1]["owner"] == "kernelbot"
        assert (tmp_path / "state" / "job" / "coordination.json").exists()


def test_retry_with_inactive_grant_cannot_publish_ranked_result(tmp_path: Path) -> None:
    with (
        _serve(tmp_path / "arb.sock") as arbiter,
        _serve(tmp_path / "watch.sock", watchdog=True) as watchdog,
    ):
        arbiter.replies["complete"] = [ArbiterError("Service is stopping"), {"active": False}]
        verdict = {"verdict": "success", "cleanup": "pending", "lease_disposition": "withheld"}
        watchdog.replies.update(complete=[verdict], receipt=[verdict])
        executor = _executor(tmp_path, watchdog=True)
        rpc(executor, "claim", request=_watch_request())
        receipt = _observe(executor, states={"completed", "failed", "unresolved"})
        assert receipt["state"] == "unresolved"
        assert receipt["cleanup_uncertain"] is True
        assert "results" not in receipt
        assert _operations(arbiter).count("complete") == 2
        assert "fence" not in _operations(arbiter)
        watchdog.replies["receipt"] = [
            {
                "verdict": "success",
                "cleanup": "verified",
                "lease_disposition": "released",
            }
        ]
        assert rpc(executor, "status")["state"] == "unresolved"


def test_evaluation_restores_sigterm_handling_before_settlement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = signal.getsignal(signal.SIGTERM)
    monkeypatch.setattr(gpu_executor, "_run_passes", lambda *args: None)
    spec = {"placement": {"watchdog": True}}
    assert gpu_executor._execute_passes(tmp_path, spec, {"acquired_at": time.time()})
    assert signal.getsignal(signal.SIGTERM) == original
