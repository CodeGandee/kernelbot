"""Native scheduling integration tests using disposable PostgreSQL data and a simulated executor."""

import dataclasses
import datetime as dt
import json
import os
import time
import uuid
from unittest.mock import Mock

import pytest

from libkernelbot.consts import Language, SubmissionMode
from libkernelbot.gpu_scheduler import DurableGpuScheduler
from libkernelbot.leaderboard_db import LeaderboardDB
from libkernelbot.run_eval import EvalResult, FullResult, RunResult, SystemInfo
from libkernelbot.submission import ProcessedSubmissionRequest
from libkernelbot.task import LeaderboardDefinition, LeaderboardTask, PythonTaskData


class Executor:
    def __init__(self):
        self.states = {}
        self.deadline = time.time() + 120
        self.busy = False
        self.pass_private = True

    def prepare(self, req, mode, sub_id):
        return {
            "hosts": ["host-a", "host-b"],
            "queue_deadline": self.deadline,
            "placement_policy": "pooled",
            "max_outstanding_per_agent": (req.context or {}).get("limit"),
            "execution_timeout_seconds": 20,
            "case_id": (req.context or {}).get("case_id", "case1"),
            "passes": [req.code, req.secret_seed],
        }

    async def claim(self, host, attempt_id, request):
        if self.busy:
            return {"state": "busy"}
        state = {
            "state": "running",
            "host": host,
            "gpu_uuid": "GPU-test",
            "gpu_index": 3,
            "acquired_at": time.time(),
        }
        self.states[attempt_id] = state
        return state

    async def status(self, host, attempt_id):
        return self.states.get(attempt_id, {"state": "absent"})

    async def cancel(self, host, attempt_id):
        return {"state": "cancelled"}

    def results(self, receipt):
        now = dt.datetime.now(dt.UTC)

        def result(passed):
            run = RunResult(
                True,
                passed,
                "measure",
                "",
                "",
                0,
                1.0,
                {"benchmark-count": 1, "benchmark.0.mean": 1.0},
            )
            return FullResult(
                True, "", SystemInfo(), {"leaderboard": EvalResult(now, now, None, run, None)}
            )

        return [result(True), result(self.pass_private)]


@pytest.fixture
def fixture(request):
    # An explicitly supplied migrated test DB also supports workstations without Docker.
    dsn = os.environ.get("KERNELBOT_SCHEDULER_TEST_DATABASE_URL")
    db = LeaderboardDB(dsn, "disable") if dsn else request.getfixturevalue("database")
    board = uuid.uuid4().hex
    task = LeaderboardTask(
        Language.Python, {"submission.py": "@SUBMISSION@"}, PythonTaskData("submission.py")
    )
    with db:
        db.create_leaderboard(
            name=board,
            deadline=dt.datetime.now(dt.UTC) + dt.timedelta(hours=2),
            definition=LeaderboardDefinition(task),
            creator_id=0,
            forum_id=0,
            gpu_types=["B200"],
        )
    backend = Mock(db=db, score_providers={})
    executor = Executor()
    scheduler = DurableGpuScheduler(backend, executor, board, interval=0)
    req = ProcessedSubmissionRequest(
        code="import torch",
        file_name="test.py",
        user_id=1,
        user_name="tester",
        gpus=["B200"],
        leaderboard=board,
        task=task,
        secret_seed=123,
        mode_category="leaderboard",
        context={"operation_id": board},
    )
    return scheduler, executor, req, db


def test_atomic_accept_and_rollback(fixture):
    scheduler, exe, req, db = fixture
    exe.deadline = 0
    with pytest.raises(Exception, match="deadline"):
        scheduler.accept(req, SubmissionMode.LEADERBOARD)
    with db:
        assert db.get_leaderboard_submission_ids(req.leaderboard) == []
    exe.deadline = time.time() + 60
    accepted = scheduler.accept(req, SubmissionMode.LEADERBOARD)
    assert scheduler.accept(req, SubmissionMode.LEADERBOARD) == accepted
    with db:
        sub = db.get_submission_by_id(accepted[0])
        assert (
            sub["scheduling"]["state"] == "waiting_for_gpu"
            and sub["scheduling"]["gpu_uuid"] is None
        )
        assert (
            db.get_scheduled_submission_id(scheduler.scope, req.context["operation_id"])
            == accepted[0]
        )
        db.cursor.execute(
            "SELECT request FROM leaderboard.gpu_job WHERE submission_id=%s", (accepted[0],)
        )
        assert db.cursor.fetchone()[0]["passes"] == ["import torch", 123]


@pytest.mark.parametrize("private_pass", [True, False])
@pytest.mark.asyncio
async def test_busy_partition_recovery_and_finalization(fixture, private_pass):
    scheduler, exe, req, db = fixture
    sub_id, _, _ = scheduler.accept(req, SubmissionMode.LEADERBOARD)
    exe.busy = True
    before = scheduler._take()
    assert before.host == "host-a"
    await scheduler._step(before)
    with db:
        assert db.get_submission_by_id(sub_id)["scheduling"]["state"] == "waiting_for_gpu"
    exe.busy = False
    claimed = scheduler._take()
    assert claimed.host == "host-b"
    # The host starts correctly but the coordinator loses its reply, then restarts.
    await exe.claim(claimed.host, claimed.attempt_id, claimed.request)
    scheduler._record(claimed, {"state": "reconciling"})
    recovered = DurableGpuScheduler(scheduler.backend, exe, scheduler.scope, interval=0)
    poll = recovered._take()
    assert (poll.action, poll.host, poll.attempt_id) == ("status", claimed.host, claimed.attempt_id)
    await recovered._step(poll)
    with db:
        assert db.get_submission_by_id(sub_id)["scheduling"]["gpu_index"] == 3
    exe.pass_private = private_pass
    reply = {
        **exe.states[claimed.attempt_id],
        "state": "completed",
        "gpu_seconds": 2,
        "clock_evidence": {"leaderboard": {"observed_mhz": [1500], "before": {"pids": [452]}}},
    }
    recovered._record(poll, reply)
    recovered._record(poll, reply)
    with db:
        record = db.get_submission_by_id(sub_id)
        assert record["job_status"] == ("succeeded" if private_pass else "failed")
        assert record["done"]
        assert [r["secret"] for r in record["runs"]] == [False, True]
        assert record["scheduling"]["clock_evidence"] == {"observed_mhz": [1500]}
        assert all((r["score"] is not None) == private_pass for r in record["runs"])
        assert record["scheduling"]["gpu_seconds"] == 2


@pytest.mark.asyncio
async def test_host_timeout_fences_duplicate_late_scoring_callback(fixture):
    scheduler, executor, request, db = fixture
    submission, _, _ = scheduler.accept(request, SubmissionMode.LEADERBOARD)
    dispatch = scheduler._take()
    await scheduler._step(dispatch)
    original = executor.states[dispatch.attempt_id]
    scheduler._record(dispatch, {
        **original,
        "state": "timed_out",
        "gpu_seconds": 2,
        "host_receipt": {"verdict": "time_limit_exceeded"},
    })
    for _ in range(2):
        scheduler._record(dispatch, {**original, "state": "completed"})
    with db:
        record = db.get_submission_by_id(submission)
        assert record["job_status"] == "timed_out"
        assert not record["runs"]
        assert record["scheduling"]["gpu_seconds"] == 2
        assert record["scheduling"]["queue_seconds"] >= 0


@pytest.mark.parametrize("cancel", [True, False])
def test_cancel_and_expire(fixture, cancel):
    scheduler, _, req, db = fixture
    sub_id, _, _ = scheduler.accept(req, SubmissionMode.LEADERBOARD)
    if cancel:
        assert scheduler.cancel_submission(sub_id)
    else:
        with db:
            db.cursor.execute(
                """UPDATE leaderboard.gpu_job SET queue_deadline=clock_timestamp()
                   WHERE submission_id=%s""",
                (sub_id,),
            )
            db.connection.commit()
    assert scheduler._take() is None
    with db:
        sub = db.get_submission_by_id(sub_id)
        assert sub["scheduling"]["gpu_seconds"] == 0
        assert sub["done"] and sub["job_status"] == ("cancelled" if cancel else "queue_expired")


@pytest.mark.asyncio
async def test_contended_attempt_requeues_and_rejects_late_result(fixture):
    scheduler, _, req, db = fixture
    sub_id, _, _ = scheduler.accept(req, SubmissionMode.LEADERBOARD)
    contested = scheduler._take()
    await scheduler._step(contested)
    scheduler._record(contested, {"state": "contended", "gpu_seconds": 1})
    fresh = scheduler._take()
    assert fresh.attempt_id != contested.attempt_id
    scheduler._record(contested, {"state": "completed", "gpu_seconds": 5})
    with db:
        sub = db.get_submission_by_id(sub_id)
        assert (
            sub["runs"] == []
            and sub["job_status"] == "claiming"
            and sub["scheduling"]["gpu_seconds"] == 1
        )


@pytest.mark.asyncio
async def test_drain_accepted_work_after_cutoff_and_wait_budget(fixture):
    scheduler, exe, req, db = fixture
    sub_id, _, _ = scheduler.accept(req, SubmissionMode.LEADERBOARD)
    scheduler.backend.check_submission_admission.side_effect = ValueError("cutoff")
    with pytest.raises(ValueError, match="cutoff"):
        scheduler.accept(dataclasses.replace(req, context={}), SubmissionMode.LEADERBOARD)
    with db:
        db.cursor.execute(
            """UPDATE leaderboard.gpu_job SET wait_since=clock_timestamp()-interval '1 hour'
               WHERE submission_id=%s""",
            (sub_id,),
        )
        db.connection.commit()
    recovered = DurableGpuScheduler(scheduler.backend, exe, scheduler.scope, interval=0)
    claim = recovered._take()
    await recovered._step(claim)
    assert recovered._take().action == "status"
    with db:
        placement = db.get_submission_by_id(sub_id)["scheduling"]
        assert placement["gpu_seconds"] < 10
        assert placement["queue_seconds"] >= 3600


def test_dispatch_rotates_cases_then_agents(fixture):
    scheduler, _, req, _ = fixture

    def queue(case, agent):
        return scheduler.accept(
            dataclasses.replace(
                req, user_id=agent, context={"operation_id": uuid.uuid4().hex, "case_id": case}
            ),
            SubmissionMode.LEADERBOARD,
        )[0]

    first, same, other_agent, other_case = [
        queue(case, agent) for case, agent in [("one", 3), ("one", 3), ("one", 4), ("two", 3)]
    ]
    assert [scheduler._take().submission_id for _ in range(4)] == [
        first,
        other_case,
        other_agent,
        same,
    ]


@pytest.mark.asyncio
async def test_authenticated_status_and_sse_hide_private_data(fixture, monkeypatch):
    from kernelbot.api import main

    scheduler, exe, req, db = fixture
    sub_id, _, _ = scheduler.accept(req, SubmissionMode.LEADERBOARD)
    monkeypatch.setattr(main, "backend_instance", None)

    async def no_queue(record):
        return None

    monkeypatch.setattr(main, "get_submission_runner_queue_status", no_queue)

    async def check_state(state):
        record = await main.get_user_submission(sub_id, {"user_id": req.user_id}, db)
        assert record["job"]["scheduling"]["state"] == state
        with pytest.raises(main.HTTPException) as err:
            await main.get_user_submission(sub_id, {"user_id": "unrelated"}, db)
        assert err.value.status_code == 403

    await check_state("waiting_for_gpu")
    claimed = scheduler._take()
    await scheduler._step(claimed)
    await check_state("running")
    scheduler._record(
        claimed,
        {
            **exe.states[claimed.attempt_id],
            "state": "completed",
            "gpu_seconds": 1,
            "clock_evidence": {
                "leaderboard": {"requested_mhz": 1500},
                "private": {"observed_mhz": ["secret-sentinel"]},
            },
        },
    )
    await check_state("succeeded")
    with db:
        db.cursor.execute(
            "UPDATE leaderboard.runs SET result=%s::jsonb WHERE submission_id=%s AND secret",
            ('{"key":"secret-sentinel"}', sub_id),
        )
        db.connection.commit()
    stream = [event async for event in main._stream_scheduled_submission(sub_id, scheduler.backend)]
    assert len(stream) == 1 and "secret-sentinel" not in stream[0]
    data = json.loads(stream[0].split("data: ")[1])
    assert data["scheduling"]["gpu_uuid"] == "GPU-test"
    assert len(data["results"]) == 1 and data["results"][0]["runs"]["leaderboard"]["run"]["passed"]


def test_outstanding_bound_and_idempotent_replay(fixture):
    scheduler, _, req, db = fixture
    req.context["limit"] = 1
    accepted = scheduler.accept(req, SubmissionMode.LEADERBOARD)
    assert scheduler.accept(req, SubmissionMode.LEADERBOARD) == accepted
    new_req = dataclasses.replace(req, context={"operation_id": "another", "limit": 1})
    with pytest.raises(Exception, match="Outstanding"):
        scheduler.accept(new_req, SubmissionMode.LEADERBOARD)
    with db:
        assert db.get_leaderboard_submission_ids(req.leaderboard) == [accepted[0]]
    scheduler.cancel_submission(accepted[0])
    assert scheduler._take() is None
    assert scheduler.accept(new_req, SubmissionMode.LEADERBOARD)[0] != accepted[0]


@pytest.mark.asyncio
async def test_two_coordinators_accept_same_operation_and_dispatch_once(fixture):
    import asyncio

    first, exe, req, db = fixture
    second = DurableGpuScheduler(first.backend, exe, first.scope, interval=0)
    accepted = await asyncio.gather(
        *(
            asyncio.to_thread(worker.accept, req, SubmissionMode.LEADERBOARD)
            for worker in (first, second)
        )
    )
    assert accepted[0] == accepted[1]
    choices = await asyncio.gather(*(asyncio.to_thread(worker._take) for worker in (first, second)))
    assert sum(choice is not None for choice in choices) == 1
    with db:
        assert db.get_leaderboard_submission_ids(req.leaderboard) == [accepted[0][0]]


@pytest.mark.asyncio
async def test_booking_rechecks_use_current_durable_demand(fixture, monkeypatch):
    import asyncio

    scheduler, executor, req, db = fixture
    host = "host-a"
    gpu = "GPU-a"
    prepare = executor.prepare
    monkeypatch.setattr(executor, "prepare", lambda *args: {
        **prepare(*args), "devices": {host: [gpu]},
    })
    seen = asyncio.Queue()

    async def recheck(host, demand):
        seen.put_nowait((host, demand))

    monkeypatch.setattr(executor, "recheck_bookings", recheck, raising=False)
    background = asyncio.create_task(scheduler._serve_booking_rechecks((host,)))
    try:
        async def expect(demand):
            while await asyncio.wait_for(seen.get(), 2) != (host, demand):
                pass

        await expect([])
        sub, _, _ = scheduler.accept(req, SubmissionMode.LEADERBOARD)
        await expect([[gpu]])
        assert scheduler.cancel_submission(sub)
        await expect([])

        context = {**req.context, "operation_id": req.context["operation_id"] + "-expiry"}
        sub, _, _ = scheduler.accept(
            dataclasses.replace(req, context=context), SubmissionMode.LEADERBOARD
        )
        await expect([[gpu]])
        with db:
            db.cursor.execute(
                "UPDATE leaderboard.gpu_job SET queue_deadline=clock_timestamp() "
                "WHERE submission_id=%s", (sub,),
            )
            db.connection.commit()
        await expect([])
    finally:
        background.cancel()
        await asyncio.gather(background, return_exceptions=True)
