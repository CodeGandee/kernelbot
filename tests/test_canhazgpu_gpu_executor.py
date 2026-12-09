"""Exercise the coordinated executor against a versioned local Unix socket."""

from __future__ import annotations

import contextlib
import functools
import json
import os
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

from libkernelbot.gpu_executor import GpuExecutor
from libkernelbot.launchers.shared_gpu import SharedGpuLauncher

Json = dict[str, Any]


class _Server(socketserver.UnixStreamServer):
    def __init__(self, path: Path, *, watchdog: bool = False) -> None:
        super().__init__(str(path), _Handler)
        self.requests: list[tuple[str, Json, int]] = []
        self.watchdog = watchdog
        self.expect_wait = False
        self.drop_heartbeat = False
        self.drop_event = threading.Event()
        self.grant_uuid = GPU

    def reply(self, operation: str, params: Json, pid: int) -> Any:
        self.requests.append((operation, params, pid))
        if self.watchdog:
            return {"start": {"release": True}, "complete": {"verdict": "success"}}.get(operation, {})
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
            return {"state": "granted", "ids": [2], "uuids": [self.grant_uuid], "grant": "private-token"}
        if operation == "check_contention":
            return {
                "active": True,
                "devices": [
                    {"gpu_uuid": GPU, "gpu_id": 2, "memory_used_mib": 4, "utilization_pct": 0, "processes": []}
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
        pid, _, _ = struct.unpack("3i", self.request.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
        value = server.reply(request["operation"], request["params"], pid)
        if value is not None:
            self.wfile.write(json.dumps({"version": 1, "ok": True, "result": value}).encode() + b"\n")


@contextlib.contextmanager
def _serve(path: Path, *, watchdog: bool = False) -> Iterator[_Server]:
    with _Server(path, watchdog=watchdog) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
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


def test_judge_grant_is_owned_by_worker_until_both_passes_finish(tmp_path: Path) -> None:
    with _serve(tmp_path / "arb.sock") as server:
        executor = _executor(tmp_path)
        assert [(device.device, device.available) for device in executor.inventory()] == [(GPU, True), (GPU2, False)]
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


@pytest.mark.parametrize(("trigger", "update"), [("contended", "report_contention"), ("uncertain", "fence")])
def test_contention_and_fences_are_recorded_before_release(tmp_path: Path, trigger: str, update: str) -> None:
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
    with _serve(tmp_path / "arb.sock") as arbiter, _serve(tmp_path / "watch.sock", watchdog=True) as watchdog:
        executor = _executor(tmp_path, watchdog=True)
        request = request_for("one")
        request["watchdog_profiles"] = {
            "one": {"wall_time_s": request["execution_timeout_seconds"], "name": "ranked", "revision": "r1"}
        }
        request["passes"][0]["run_id"] = "campaign"
        rpc(executor, "claim", request=request)
        receipt = _observe(executor, states={"completed", "failed", "unresolved"})
        assert receipt["host_receipt"]["verdict"] == "success"
        assert [operation for operation, _, _ in watchdog.requests] == ["admit", "start", "complete"]
        _, params, watchdog_peer = watchdog.requests[1]
        assert watchdog_peer == params["target"]["pid"] == arbiter.requests[0][2]
        assert params["target"]["start_ticks"] > 0
        assert params["canhazgpu_grant"] == "private-token"
        assert params["idle_baseline"] == {"used_mib": 4, "utilization": 0, "compute_pids": []}
        assert "private-token" not in json.dumps(receipt)
