"""Boundary tests for the real supervisor, filesystem leases and RPC adapter."""

import asyncio
import concurrent.futures
import datetime as dt
import fcntl
import functools
import hashlib
import json
import os
import signal
import socketserver
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from libkernelbot.consts import SubmissionMode, register_gpu
from libkernelbot.gpu_executor import CleanupUncertain, DeviceContention, GpuExecutor
from libkernelbot.gpu_lease_backend import StandaloneLeaseBackend
from libkernelbot.launchers.shared_gpu import SharedGpuLauncher, register_shared_gpu_launcher
from libkernelbot.run_eval import EvalResult, FullResult, RunResult, SystemInfo

GPU = "GPU-aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
GPU2 = "GPU-bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"


def evaluate_fixture(directory, phase, placement):
    """Run an importable evaluator in a separate process and retain its observations."""
    root = Path(directory)
    (root / placement["attempt_id"]).mkdir(exist_ok=True)
    (root / placement["attempt_id"] / "pid").write_text(str(os.getpid()))
    with (root / placement["attempt_id"] / "journal").open("a") as journal:
        journal.write(json.dumps([phase["phase"], phase["seed"], placement["gpu_uuid"]]) + "\n")
    if "deadline_boot_ns" in placement:
        with (root / placement["attempt_id"] / "deadlines").open("a") as journal:
            journal.write(f"{placement['deadline_boot_ns']}\n")
    if "hold" in phase:
        while not (root / phase["hold"]).exists():
            if Path(placement["cancel_path"]).exists():
                raise InterruptedError("cancelled")
            time.sleep(0.01)
    if phase.get("contended"):
        raise DeviceContention("foreign PID")
    if phase.get("uncertain"):
        raise CleanupUncertain("clock policy pending")
    now = dt.datetime.now(dt.timezone.utc)
    passed = phase.get("passed", True)
    run = RunResult(
        True,
        passed,
        "fixture",
        "",
        "",
        0,
        float("nan") if phase.get("invalid_timing") else 0.01,
        {"campaign": {"clock_evidence": {"observed_mhz": [1500], "before": {"pids": [665]}}}},
    )
    return FullResult(
        True,
        "",
        SystemInfo(hostname=placement["host"]),
        {"leaderboard": EvalResult(now, now, None, run, None)},
    )


@pytest.fixture
def make_executor(tmp_path):
    def create(host="one", probe=lambda uuid: (5, True), device=GPU):
        return GpuExecutor(
            host,
            tmp_path / host / "state",
            tmp_path / host / "locks",
            [device],
            functools.partial(evaluate_fixture, str(tmp_path)),
            probe=probe,
        )

    return create


def request_for(*hosts, hold=False):
    public = {"phase": "leaderboard", "seed": 7}
    if hold:
        public["hold"] = "release"
    return {
        "hosts": list(hosts),
        "devices": {host: [GPU if host == "one" else GPU2] for host in hosts},
        "passes": [public, {"phase": "private", "seed": 3, "passed": False}],
        "queue_deadline": time.time() + 25,
        "execution_timeout_seconds": 20,
        "placement_policy": "pooled",
    }


def rpc(executor, op, attempt_id="job", request=None):
    return executor.handle({"op": op, "attempt_id": attempt_id, "request": request})


def terminal(executor, attempt_id="job"):
    for _ in range(500):
        receipt = rpc(executor, "status", attempt_id)
        if receipt["state"] != "running":
            return receipt
        time.sleep(0.015)
    raise AssertionError("No terminal receipt")


def test_one_claim_and_grouped_native_results(make_executor, tmp_path):
    executor = make_executor()
    req = request_for("one", hold=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        answers = list(pool.map(lambda key: rpc(executor, "claim", key, req), ["a", "b"]))
    assert sorted(row["state"] for row in answers) == ["busy", "running"]
    job = next(row["attempt_id"] for row in answers if row["state"] == "running")
    # Rebuild broker object to simulate losing the original connection.
    restarted = make_executor()
    assert rpc(restarted, "claim", job, req)["state"] == "running"
    assert rpc(restarted, "status", job)["gpu_index"] == 5
    (tmp_path / "release").touch()
    receipt = terminal(restarted, job)
    assert receipt["state"] == "completed"
    assert json.loads((tmp_path / job / "journal").read_text().splitlines()[1]) == [
        "private",
        3,
        GPU,
    ]
    assert receipt["clock_evidence"] == {
        phase: {"observed_mhz": [1500]} for phase in ["leaderboard", "private"]
    }
    results = SharedGpuLauncher.results(receipt)
    assert [r.runs["leaderboard"].run.passed for r in results] == [True, False]
    assert rpc(restarted, "claim", job, req) == receipt


def test_agent_lock_and_fenced_status(make_executor):
    executor = make_executor()
    key = hashlib.sha256(GPU.encode()).hexdigest()
    with (executor.lock_dir / f"{key}.lock").open("a") as agent:
        fcntl.flock(agent, fcntl.LOCK_EX)
        assert rpc(executor, "claim", request=request_for("one"))["state"] == "busy"
    assert rpc(executor, "claim", request=request_for("one"))["state"] == "busy"
    for op, state in (("status", "absent"), ("cancel", "cancelled")):
        assert rpc(executor, op, op)["state"] == state
        assert rpc(executor, "claim", op, request_for("one"))["state"] == state


@pytest.mark.parametrize("suffix", ["scheduler-owner", "watchdog-scope", "watchdog-maintenance"])
def test_persistent_device_holds_block_ranked_acquisition(make_executor, suffix):
    executor = make_executor()
    key = hashlib.sha256(GPU.encode()).hexdigest()
    lock = executor.lock_dir / f"{key}.lock"
    lock.touch(mode=0o444)
    marker = executor.lock_dir / f"{key}.{suffix}"
    marker.touch()
    assert rpc(executor, "claim", "held", request_for("one"))["state"] == "busy"
    marker.unlink()
    assert rpc(executor, "claim", "released", request_for("one"))["state"] == "running"
    assert terminal(executor, "released")["state"] == "completed"


def test_telemetry_and_deadline(make_executor):
    def unavailable(uuid):
        raise ValueError("GPU telemetry unavailable")

    for probe in (unavailable, lambda uuid: (3, False)):
        executor = make_executor(probe=probe)
        assert (
            rpc(executor, "claim", str(time.monotonic_ns()), request_for("one"))["state"] == "busy"
        )
    req = request_for("one")
    req["queue_deadline"] = time.time() - 1
    assert rpc(make_executor(), "claim", request=req)["state"] == "busy"


@pytest.mark.parametrize("contention_type", ["contended", "uncertain"])
def test_measurement_contention_and_clock_quarantine(make_executor, contention_type):
    executor = make_executor()
    req = request_for("one")
    req["passes"][1][contention_type] = True
    rpc(executor, "claim", request=req)
    receipt = terminal(executor)
    assert receipt["state"] == "contended" and "results" not in receipt
    new = rpc(executor, "claim", "retry", request_for("one"))
    assert new["state"] == ("running" if contention_type == "contended" else "busy")
    if new["state"] == "running":
        assert terminal(executor, "retry")["state"] == "completed"


def test_lost_supervisor_quarantines_device(make_executor, tmp_path):
    executor = make_executor()
    rpc(executor, "claim", request=request_for("one", hold=True))
    pid_path = tmp_path / "job" / "pid"
    for _ in range(400):
        if pid_path.is_file() and pid_path.read_text():
            break
        time.sleep(0.02)
    os.kill(int(pid_path.read_text()), signal.SIGKILL)
    assert terminal(executor)["state"] == "unresolved"
    assert rpc(executor, "claim", "retry", request_for("one"))["state"] == "busy"


def test_active_cancellation_and_reuse(make_executor):
    executor = make_executor()
    rpc(executor, "claim", request=request_for("one", hold=True))
    rpc(executor, "cancel")
    assert terminal(executor)["state"] == "cancelled"
    assert rpc(executor, "claim", "retry", request_for("one"))["state"] == "running"
    assert terminal(executor, "retry")["state"] == "completed"


def watchdog_fixture_handler(expected, budget, observed):
    class Watchdog(socketserver.StreamRequestHandler):
        def handle(self):
            envelope = json.loads(self.rfile.readline())
            operation, params = envelope["operation"], envelope["params"]
            observed[operation] = params
            result = {"verdict": observed.get("verdict")}
            if operation == "start":
                result["release"] = True
                if expected == "timed_out":
                    def timeout():
                        observed["verdict"] = "time_limit_exceeded"
                        os.kill(params["target"]["pid"], signal.SIGTERM)

                    timer = threading.Timer(budget, timeout)
                    timer.daemon = True
                    timer.start()
            elif operation == "cancel":
                observed["verdict"] = result["verdict"] = "cancelled"
                os.kill(observed["start"]["target"]["pid"], signal.SIGTERM)
            elif operation == "complete" and result["verdict"] is None:
                verdict = "success" if params["exit_code"] == 0 else "failure"
                observed["verdict"] = result["verdict"] = verdict
            reply = {"version": 1, "ok": True, "result": result}
            self.wfile.write(json.dumps(reply).encode() + b"\n")
    return Watchdog


@pytest.mark.parametrize("expected", ["completed", "timed_out", "cancelled", "contended"])
def test_ranked_attempt_uses_one_host_clock(tmp_path, expected):
    """Freeze the chosen profile and consume the host verdict before returning results."""
    socket_path = tmp_path / "host"
    budget = 0.8 if expected == "timed_out" else 20
    observed = {}
    handler = watchdog_fixture_handler(expected, budget, observed)
    with socketserver.UnixStreamServer(str(socket_path), handler) as host:
        thread = threading.Thread(target=host.serve_forever)
        thread.start()
        try:
            baseline = {"utilization": 0, "used_mib": 2, "compute_pids": []}
            executor = GpuExecutor(
                "one", tmp_path / "state", tmp_path / "locks", [GPU],
                functools.partial(evaluate_fixture, str(tmp_path)),
                probe=lambda device: (5, True, baseline),
                watchdog_socket=socket_path,
            )
            req = request_for("one", hold=expected in {"timed_out", "cancelled"})
            req["execution_timeout_seconds"] = budget
            req["watchdog_profiles"] = {
                "one": {"revision": "archived", "name": "ranked", "wall_time_s": budget}
            }
            for phase in req["passes"]:
                phase["run_id"] = "campaign"
            if expected == "contended":
                req["passes"][1]["contended"] = True
            claimed = rpc(executor, "claim", request=req)
            assert claimed["state"] == "running"
            if expected == "cancelled":
                child = tmp_path / "job" / "pid"
                end = time.monotonic() + 3
                while not child.exists() and time.monotonic() < end:
                    time.sleep(0.01)
                assert child.exists()
                rpc(executor, "cancel")
            receipt = terminal(executor)
            assert receipt["state"] == expected
            assert ("results" in receipt) == (expected == "completed")
            assert rpc(executor, "claim", request=req) == receipt
            assert observed["admit"]["policy_revision"] == "archived"
            assert observed["admit"]["campaign"] == "campaign"
            assert observed["start"]["idle_baseline"] == baseline
            assert observed["start"]["manual_completion"] is True
            deadlines = (tmp_path / "job" / "deadlines").read_text().splitlines()
            assert {int(value) for value in deadlines} == {claimed["deadline_boot_ns"]}
            assert len(deadlines) == (2 if expected in {"completed", "contended"} else 1)
        finally:
            host.shutdown()
            thread.join()


def test_unserializable_native_result_releases_device(make_executor):
    executor = make_executor()
    request = request_for("one")
    request["passes"][1]["invalid_timing"] = True
    rpc(executor, "claim", request=request)
    receipt = terminal(executor)
    assert receipt["state"] == "failed" and "results" not in receipt
    assert "Invalid native evaluator receipt" in receipt["error"]
    assert rpc(executor, "claim", "retry", request_for("one"))["state"] == "running"
    assert terminal(executor, "retry")["state"] == "completed"


@pytest.mark.asyncio
async def test_launcher_pool_and_pinned_policy(make_executor, tmp_path):
    register_gpu("PoolTest", value="PoolTest", runner="shared", arch="100")
    a, b = make_executor(), make_executor("two", device=GPU2)
    request = request_for("one", "two", hold=True)
    sched = SharedGpuLauncher("PoolTest", {"one": a.handle, "two": b.handle}, lambda *_: request)
    assert (
        sched.prepare(SimpleNamespace(gpus=["PoolTest"]), SubmissionMode.LEADERBOARD, 1) is request
    )
    receipts = await asyncio.gather(
        sched.claim("one", "a", request), sched.claim("two", "b", request)
    )
    assert [(r["state"], r["gpu_uuid"]) for r in receipts] == [("running", GPU), ("running", GPU2)]
    pinned = request_for("one")
    pinned["placement_policy"] = "reference"
    assert (await sched.claim("one", "pinned", pinned))["state"] == "busy"
    with pytest.raises(ValueError, match="outside"):
        await sched.claim("two", "pinned2", pinned)
    (tmp_path / "release").touch()
    assert terminal(a, "a")["state"] == terminal(b, "b")["state"] == "completed"
    request["hosts"].append("unqualified")
    with pytest.raises(ValueError):
        sched.prepare(SimpleNamespace(gpus=["PoolTest"]), SubmissionMode.LEADERBOARD, 1)


def test_trusted_factory_registration(make_executor, monkeypatch):
    import sys

    register_gpu("FactoryTest", value="FactoryTest", runner="shared", arch="100")
    backend = SimpleNamespace(register_launcher=lambda launcher: seen.append(launcher))
    seen = []
    launcher = SharedGpuLauncher("FactoryTest", {"one": make_executor().handle}, lambda *_: None)
    monkeypatch.setattr(
        sys.modules[__name__], "fixture_factory", lambda backend: launcher, raising=False
    )
    assert register_shared_gpu_launcher(backend, __name__ + ":fixture_factory") is launcher
    assert backend.shared_gpu_launcher is launcher and seen == [launcher]


@pytest.mark.asyncio
async def test_unavailable_host_before_and_after_claim():
    register_gpu("FailoverTest", value="FailoverTest", runner="shared", arch="100")
    calls = []

    def transport(message):
        calls.append(message["op"])
        if message["op"] == "health" and len(calls) > 1:
            return {"host": "one"}
        raise OSError("connection dropped")

    launcher = SharedGpuLauncher("FailoverTest", {"one": transport}, lambda *_: request_for("one"))
    assert (await launcher.claim("one", "first", request_for("one")))["state"] == "busy"
    assert calls == ["health"]
    with pytest.raises(OSError, match="connection dropped"):
        await launcher.claim("one", "second", request_for("one"))
    assert calls == ["health", "health", "claim"]


@pytest.fixture
def booking_executor(tmp_path, monkeypatch):
    from libkernelbot import gpu_idle_vram

    owners = {}
    foreign = set()
    stop_times = []
    pid = 1

    def start(device, mib, record, *, mode="vram"):
        nonlocal pid
        pid += 1
        evidence = {
            "uuid": device, "mib": mib, "pid": pid, "boot_id": "boot", "start_ticks": 1,
            "confirmed": False, "mode": mode,
        }
        record(evidence)
        owners[device] = {**evidence, "confirmed": True}
        return owners[device]

    def stop(device, owner):
        if owners.get(device) == owner:
            owners.pop(device)
            stop_times.append(time.time())
        return device not in owners

    def inspect(device, owner):
        if owners.get(device) == owner:
            return "external" if device in foreign else "ready"
        return "absent" if device not in owners else "uncertain"

    monkeypatch.setattr(gpu_idle_vram, "start", start)
    monkeypatch.setattr(gpu_idle_vram, "stop", stop)
    monkeypatch.setattr(gpu_idle_vram, "stop_owned_worker", stop, raising=False)
    monkeypatch.setattr(gpu_idle_vram, "inspect", inspect)

    def make():
        return GpuExecutor(
            "one",
            tmp_path / "state",
            tmp_path / "locks",
            [GPU, GPU2],
            functools.partial(evaluate_fixture, str(tmp_path)),
            probe=lambda device: (5, device not in owners and device not in foreign),
            booking_enabled=True,
        )

    return make, owners, foreign, stop_times


def stage_booking_policy(executor, **updates):
    revision = executor.booking_policy()["desired_revision"]
    return executor.booking_policy({
        "expected_revision": revision, "limit": 2, "eligible_gpu_uuids": [GPU, GPU2], **updates,
    })


def booking_states(snapshot):
    return {row["gpu_uuid"]: row["state"] for row in snapshot["bookings"]}


def test_booking_recheck_uses_demand_and_skips_foreign_work(booking_executor):
    make, owners, foreign, _ = booking_executor
    executor = make()
    stage_booking_policy(executor)
    assert executor.gpu_bookings() is None
    assert booking_states(executor.recheck_bookings([])) == {}
    foreign.add(GPU)
    assert booking_states(executor.recheck_bookings([[GPU, GPU2]])) == {GPU2: "booked"}
    assert foreign == {GPU}
    assert owners[GPU2]["mib"] == 512
    generation = executor.bookings.get(GPU2).generation

    restarted = make()
    assert booking_states(restarted.recheck_bookings([])) == {GPU2: "booked"}
    assert restarted.bookings.get(GPU2).generation == generation
    initial_pid = owners[GPU2]["pid"]
    stage_booking_policy(restarted, idle_vram_mib=128)
    assert owners[GPU2]["mib"] == 512
    assert booking_states(restarted.recheck_bookings([])) == {GPU2: "booked"}
    assert owners[GPU2]["mib"] == 128
    assert owners[GPU2]["pid"] != initial_pid
    stage_booking_policy(restarted, idle_retention="release")
    assert booking_states(restarted.recheck_bookings([])) == {}
    assert owners == {}


def test_timed_booking_handoff_and_drain_after_restart(booking_executor, tmp_path):
    make, owners, _, stop_times = booking_executor
    executor = make()
    stage_booking_policy(executor)
    assert rpc(executor, "claim", "unbooked", request_for("one"))["state"] == "busy"
    assert booking_states(executor.recheck_bookings([[GPU], [GPU2]])) == {
        GPU: "booked", GPU2: "booked",
    }
    req = request_for("one", hold=True)
    req2 = {**req, "devices": {"one": [GPU2]}}
    original_probe = executor.lease_backend.probe
    pending_vram_samples = {GPU, GPU2}

    def delayed_vram_accounting(device):
        if device in pending_vram_samples and device not in owners:
            pending_vram_samples.remove(device)
            return 5, False, {"compute_pids": [], "utilization": 0, "used_mib": 300}
        return original_probe(device)

    executor.lease_backend.probe = delayed_vram_accounting
    first = rpc(executor, "claim", "a", req)
    second = rpc(executor, "claim", "b", req2)
    assert first["state"] == second["state"] == "running"
    assert first["acquired_at"] >= stop_times[0]
    assert second["acquired_at"] >= stop_times[1]
    assert pending_vram_samples == set()
    assert owners == {}

    restarted = make()
    stage_booking_policy(restarted, limit=1)
    assert booking_states(restarted.recheck_bookings([])) == {GPU: "evaluating", GPU2: "draining"}
    assert rpc(restarted, "claim", "b", req2)["deadline"] == second["deadline"]
    assert rpc(restarted, "claim", "c", req2)["state"] == "busy"

    (tmp_path / "release").touch()
    for attempt, device in (("a", GPU), ("b", GPU2)):
        result = terminal(restarted, attempt)
        assert result["state"] == "completed"
        assert result["gpu_uuid"] == device
        phases = (tmp_path / attempt / "journal").read_text().splitlines()
        assert [json.loads(phase)[2] for phase in phases] == [device, device]
    for _ in range(300):
        if booking_states(restarted.recheck_bookings([])) == {GPU: "booked"}:
            break
        time.sleep(0.01)
    assert booking_states(restarted.gpu_bookings()) == {GPU: "booked"}
    assert owners[GPU]["mib"] == 512
    assert GPU2 not in owners

    stage_booking_policy(restarted, eligible_gpu_uuids=[GPU2])
    assert booking_states(restarted.recheck_bookings([])) == {}
    assert owners == {}


def test_unresolved_cleanup_withholds_booking(booking_executor):
    make, owners, _, _ = booking_executor
    executor = make()
    stage_booking_policy(executor)
    executor.recheck_bookings([[GPU]])
    req = request_for("one")
    req["passes"][0]["uncertain"] = True
    assert rpc(executor, "claim", "uncertain", req)["state"] == "running"
    assert terminal(executor, "uncertain")["state"] == "contended"
    stage_booking_policy(executor, limit=0)
    assert booking_states(executor.recheck_bookings([])) == {GPU: "draining"}
    assert owners == {}


def test_project_lease_wins_before_booking(booking_executor):
    make, owners, _, _ = booking_executor
    executor = make()
    stage_booking_policy(executor)
    with executor.lease_backend._device_lock(GPU) as held:
        assert held is not None
        assert booking_states(executor.recheck_bookings([[GPU, GPU2]])) == {GPU2: "booked"}
    assert set(owners) == {GPU2}


def test_standalone_pick_idle_and_pinned_use_different_eligible_sets(tmp_path, monkeypatch):
    monkeypatch.setattr("libkernelbot.gpu_lease_backend._discover_devices", lambda: [GPU, GPU2])

    def probe(device):
        return (0, False) if device == GPU else (1, True)

    idle = StandaloneLeaseBackend(tmp_path, tmp_path / "locks", "auto", probe, booking_enabled=False)
    pinned = StandaloneLeaseBackend(
        tmp_path, tmp_path / "locks", [GPU], probe, booking_enabled=False, mode="pinned",
    )
    assert [(row.device, row.available) for row in idle.inventory()] == [(GPU, False), (GPU2, True)]
    assert [(row.device, row.available) for row in pinned.inventory()] == [(GPU, False)]
    deadline = time.time() + 10
    with idle.acquire([GPU, GPU2], "idle", deadline) as lease:
        assert lease is not None and lease.device == GPU2
    with idle.acquire([GPU], "restricted", deadline) as lease:
        assert lease is None
    with pinned.acquire([GPU, GPU2], "pinned", deadline) as lease:
        assert lease is None


def test_booked_takeover_yields_owned_signal_and_replaces_it_without_demand(booking_executor):
    make, owners, foreign, _ = booking_executor
    executor = make()
    stage_booking_policy(executor, limit=1)
    assert booking_states(executor.recheck_bookings([[GPU, GPU2]])) == {GPU: "booked"}

    foreign.add(GPU)
    assert booking_states(executor.recheck_bookings([])) == {GPU2: "booked"}
    assert foreign == {GPU}
    assert set(owners) == {GPU2}

    foreign.clear()
    stage_booking_policy(executor, limit=2)
    assert booking_states(executor.recheck_bookings([[GPU]])) == {GPU2: "booked"}


def test_booked_takeover_keeps_vacated_slot_until_an_alternate_is_idle(booking_executor):
    make, owners, foreign, _ = booking_executor
    executor = make()
    stage_booking_policy(executor, limit=1)
    assert booking_states(executor.recheck_bookings([[GPU]])) == {GPU: "booked"}

    foreign.update((GPU, GPU2))
    assert booking_states(executor.recheck_bookings([])) == {}
    assert owners == {}
    foreign.remove(GPU2)
    assert booking_states(executor.recheck_bookings([])) == {GPU2: "booked"}


@pytest.mark.parametrize("retention", ["keep", "release"])
def test_booked_takeover_replaces_reservation_without_worker(booking_executor, retention):
    make, owners, foreign, _ = booking_executor
    executor = make()
    stage_booking_policy(executor, limit=1, idle_retention=retention)
    assert booking_states(executor.recheck_bookings([[GPU, GPU2]])) == {GPU: "booked"}
    if retention == "keep":
        request = request_for("one")
        assert rpc(executor, "claim", request=request)["state"] == "running"
        assert terminal(executor, "job")["state"] == "completed"
    assert not owners
    assert executor.bookings.get(GPU).owner is None
    foreign.add(GPU)
    demand = [[GPU, GPU2]] if retention == "release" else []
    assert booking_states(executor.recheck_bookings(demand)) == {GPU2: "booked"}
    assert foreign == {GPU}


def test_takeover_does_not_publish_policy_when_maintenance_fails(booking_executor, monkeypatch):
    make, owners, foreign, _ = booking_executor
    executor = make()
    old_revision = stage_booking_policy(executor, limit=1)["desired_revision"]
    executor.recheck_bookings([[GPU]])
    new_revision = stage_booking_policy(executor, limit=1, idle_vram_mib=128)["desired_revision"]
    foreign.add(GPU)

    def fail(*args):
        raise OSError("Maintenance unavailable")

    with monkeypatch.context() as patch:
        patch.setattr(executor.lease_backend, "_maintain_bookings", fail)
        with pytest.raises(OSError, match="Maintenance unavailable"):
            executor.recheck_bookings([])
    assert executor.booking_policy()["applied_revision"] == old_revision
    assert booking_states(executor.recheck_bookings([])) == {GPU2: "booked"}
    assert executor.booking_policy()["applied_revision"] == new_revision
    assert owners[GPU2]["mib"] == 128


def test_mode_switch_reconciles_worker_after_busy_lock_clears(booking_executor):
    make, owners, _, _ = booking_executor
    executor = make()
    stage_booking_policy(executor, limit=1)
    executor.recheck_bookings([[GPU]])
    old_pid = owners[GPU]["pid"]
    stage_booking_policy(executor, limit=1, idle_signal_mode="vram_and_sm_pulse")
    with executor.lease_backend._device_lock(GPU) as lock:
        assert lock is not None
        assert booking_states(executor.recheck_bookings([])) == {GPU: "recovering"}
        assert owners[GPU]["pid"] == old_pid
    assert booking_states(executor.recheck_bookings([])) == {GPU: "booked"}
    assert owners[GPU]["mode"] == "vram_and_sm_pulse"
    assert owners[GPU]["pid"] != old_pid

    # Switching back to vram on a clean idle GPU also recycles the active worker immediately.
    pulse_pid = owners[GPU]["pid"]
    stage_booking_policy(executor, limit=1, idle_signal_mode="vram")
    assert booking_states(executor.recheck_bookings([])) == {GPU: "booked"}
    assert owners[GPU]["mode"] == "vram"
    assert owners[GPU]["pid"] != pulse_pid


def test_booked_takeover_replaces_recovering_reservation_without_worker(booking_executor):
    make, owners, foreign, _ = booking_executor
    executor = make()
    stage_booking_policy(executor, limit=1, idle_retention="keep")
    assert booking_states(executor.recheck_bookings([[GPU, GPU2]])) == {GPU: "booked"}

    # Simulate _prepare_booked_gpu stopping the worker (state="recovering", owner=None)
    # and a foreign compute process taking the GPU before the evaluation claims it.
    booking = executor.bookings.get(GPU)
    assert booking is not None
    assert executor.lease_backend._clear_idle_vram(booking, publish=True) is not None
    cleared = executor.bookings.get(GPU)
    assert cleared is not None and cleared.owner is None
    executor.bookings.save(
        type(cleared)(
            cleared.gpu_uuid,
            cleared.generation,
            cleared.boot_id,
            "recovering",
            None,
            None,
            "Preparing evaluation",
        ),
        publish=True,
    )
    foreign.add(GPU)
    assert booking_states(executor.recheck_bookings([])) == {GPU2: "booked"}
    assert foreign == {GPU}
    assert set(owners) == {GPU2}
