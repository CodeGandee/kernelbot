"""Native scheduling integration tests using disposable PostgreSQL data and a simulated executor."""

import datetime as dt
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
        return dict(
            hosts=["host-a", "host-b"],
            queue_deadline=self.deadline,
            placement_policy="pooled",
            execution_timeout_seconds=20,
            case_id="case1",
            passes=[req.code, req.secret_seed],
        )

    async def claim(self, host, attempt_id, request):
        if self.busy:
            return {"state": "busy"}
        state = dict(
            state="running", host=host, gpu_uuid="GPU-test", gpu_index=3, acquired_at=time.time()
        )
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


@pytest.mark.parametrize("cancel", [True, False])
def test_cancel_and_expire(fixture, cancel):
    scheduler, _, req, db = fixture
    sub_id, _, _ = scheduler.accept(req, SubmissionMode.LEADERBOARD)
    if cancel:
        assert scheduler.cancel_submission(sub_id)
    else:
        with db:
            db.cursor.execute(
                "UPDATE leaderboard.gpu_job SET queue_deadline=clock_timestamp() WHERE submission_id=%s",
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
