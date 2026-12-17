"""Exercise registered private campaigns against migrated disposable PostgreSQL."""

import hashlib
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Barrier

import pytest
from test_gpu_scheduler import Executor
from test_gpu_scheduler import fixture as fixture

from libkernelbot.consts import SubmissionMode
from libkernelbot.gpu_scheduler import DurableGpuScheduler, PrivateSchedule
from libkernelbot.submission import ProcessedSubmissionRequest
from libkernelbot.utils import KernelBotError


class _Run(Executor):
    def __init__(self, fixture, *, width=2, pending=1, budget=None, duration=3600):
        super().__init__()
        base, _, self.req, self.db = fixture
        self.backend = base.backend
        self.scope = uuid.uuid4().hex
        self.settings = PrivateSchedule(
            self.scope + "-reg", "rev-1", width, pending, 600, 24, budget
        )
        self.now = time.time()
        self.cutoff = self.now + duration
        self.scheduler = self.restart()
        self.scheduler.open_competition(self.cutoff)

    def restart(self) -> DurableGpuScheduler:
        return DurableGpuScheduler(
            self.backend,
            self,
            self.scope,
            interval=0,
            private_schedule=self.settings,
            clock=lambda: self.now,
        )

    def prepare(self, req: ProcessedSubmissionRequest, mode: SubmissionMode, sub_id: int) -> dict:
        kind = req.context["purpose"]
        setup = kind in ("interface-test", "admin-test")
        deadline = self.cutoff + 10 if setup else self.cutoff
        return {
            **super().prepare(req, mode, sub_id),
            "submission_id": sub_id,
            "run_id": self.scope,
            "registration_id": self.settings.registration_id,
            "schedule_revision": self.settings.schedule_revision,
            "operation_id": req.context["operation_id"],
            "agent_id": str(req.user_id),
            "candidate_sha256": hashlib.sha256(req.code.encode()).hexdigest(),
            "commit_sha": req.context["commit"],
            "purpose": kind,
            "deadline": deadline,
            "queue_deadline": deadline if setup else deadline + self.settings.worst_case,
            "execution_timeout_seconds": self.settings.execution_timeout_seconds,
            "max_retryable_attempts": 1,
        }

    def send(self, op, user=1, kind="submit", case="a", commit="abc"):
        mode = {
            "submit": SubmissionMode.LEADERBOARD,
            "profile": SubmissionMode.PROFILE,
            "interface-test": SubmissionMode.TEST,
            "admin-test": SubmissionMode.LEADERBOARD,
        }[kind]
        req = replace(
            self.req,
            user_id=user,
            context={"operation_id": op, "case_id": case, "purpose": kind, "commit": commit},
        )
        return self.scheduler.accept(req, mode)[0]

    def state(self, sub_id):
        with self.db as db:
            return db.get_submission_by_id(sub_id)["scheduling"]["state"]


def test_private_101_and_native_quota_isolation(fixture):
    """Bypass the entire daily update only on the trusted private path."""
    run = _Run(fixture, budget=101)
    user = uuid.uuid4().int % 2**31
    with run.db as db:
        db.cursor.execute(
            """INSERT INTO leaderboard.user_info(
                   id,user_name,submission_count_date,daily_submission_count)
               VALUES(%s,'example',
                  (statement_timestamp() AT TIME ZONE 'America/Los_Angeles')::date,100)
               RETURNING submission_count_date""",
            (str(user),),
        )
        today = db.cursor.fetchone()[0]
        db.connection.commit()
    ordinary, _, req, _ = fixture
    with pytest.raises(KernelBotError, match="Daily submission limit"):
        ordinary.accept(
            replace(
                req,
                user_id=user,
                context={
                    "private": True,
                    "registration_id": run.scope,
                    "private_schedule": {},
                    "operation_id": "forged",
                },
            ),
            SubmissionMode.LEADERBOARD,
        )
    for i in range(101):
        sub = run.send(str(i), user)
        assert run.scheduler.cancel_submission(sub)
        assert run.scheduler._take() is None
    assert run.scheduler.capacity(str(user))["admissions_left"] == 0
    with run.db as db:
        db.cursor.execute(
            "SELECT submission_count_date,daily_submission_count "
            "FROM leaderboard.user_info WHERE id=%s",
            (str(user),),
        )
        assert db.cursor.fetchone() == (today, 100)
        db.cursor.execute(
            "UPDATE leaderboard.user_info SET submission_count_date=submission_count_date-1 "
            "WHERE id=%s",
            (str(user),),
        )
        db.connection.commit()
    for kind in ("profile", "interface-test", "admin-test"):
        sub = run.send(kind, user, kind)
        assert run.scheduler.cancel_submission(sub)
        assert run.scheduler._take() is None
    with run.db as db:
        db.cursor.execute(
            "SELECT submission_count_date<%s,daily_submission_count "
            "FROM leaderboard.user_info WHERE id=%s",
            (today, str(user)),
        )
        assert db.cursor.fetchone() == (True, 100)
    with pytest.raises(KernelBotError, match="competition_budget"):
        run.send("102", user)
    second = _Run(fixture, budget=1)
    assert second.send("102", user)
    assert run.scheduler.capacity(str(user))["pending"] == 0


@pytest.mark.parametrize("personal", [True, False])
def test_simultaneous_admissions_and_replay(fixture, personal):
    """A profile competes for personal capacity, a second competitor for the last charge."""
    run = _Run(fixture, budget=None if personal else 1)
    barrier = Barrier(2)
    calls = [("one", 1, "submit"), ("two", 1, "profile") if personal else ("two", 2, "submit")]

    def compete(args):
        barrier.wait(timeout=10)
        try:
            return run.send(*args)
        except KernelBotError as exc:
            assert exc.http_code == 429
            return str(exc)

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(compete, calls))
    reason = "personal_limit" if personal else "competition_budget"
    assert outcomes.count(reason) == 1
    winner = 1 - outcomes.index(reason)
    args = calls[winner]
    assert run.send(*args) == outcomes[winner]
    with pytest.raises(KernelBotError, match="different inputs"):
        run.send(*args, commit="changed")
    original = run.scheduler._take()
    run.scheduler._record(original, {"state": "failed"})
    assert run.send(*args) == outcomes[winner]
    balance = run.scheduler.capacity(str(args[1]))
    assert balance["pending_ids"] == []
    assert balance["admissions_left"] == (None if personal else 0)
    assert run.send("profile", args[1], "profile")


def test_fail_closed_invalid_registration_and_changed_policy(fixture):
    """An unverified manager, changed binding or shifted cutoff cannot inherit a run."""
    run = _Run(fixture)
    with pytest.raises(ValueError, match="original authoring cutoff"):
        run.scheduler.open_competition(run.cutoff + 1)
    run.settings = replace(run.settings, judge_width=7)
    with pytest.raises(ValueError, match="inconsistent"):
        run.restart()
    run.backend.admission_hook = None
    with pytest.raises(ValueError, match="verified"):
        run.restart()


def test_change_cutoff_preserves_admission_and_inflight_grants(fixture):
    """Retain historical acceptance while granting queued work under the effective cutoff."""
    run = _Run(fixture, width=1, budget=3)
    initial = run.cutoff
    boards = [run.req.leaderboard]
    submit = run.send("first")
    claim = run.scheduler._take()
    assert claim.submission_id == submit
    run.scheduler._record(claim, {"state": "running", "acquired_at": run.now})
    pending = run.send("second", 2)
    change = {
        "wave_id": "wave",
        "revision": 1,
        "previous_cutoff": initial,
        "cutoff": initial + 10000,
    }
    assert run.scheduler.amend_competition(change, boards) == change
    assert run.restart().deadline_amendment() == change
    assert run.restart().amend_competition(change, boards) == change
    assert run.send("second", 2) == pending
    assert run.scheduler.capacity("2")["admissions_left"] == 1
    current = run.scheduler._take()
    assert current.attempt_id == claim.attempt_id
    assert current.request["_grant_authority"] == claim.request["_grant_authority"]
    run.scheduler._record(current, {"state": "failed"})
    run.cutoff = change["cutoff"]
    run.now = initial + 30
    assert run.restart().freeze_drain() is None
    attempt = run.scheduler._take()
    assert attempt.submission_id == pending
    assert attempt.request["deadline"] == initial
    assert attempt.request["_grant_authority"]["deadline_revision"] == 1
    assert attempt.request["_grant_authority"]["grant_before_utc"] == run.cutoff
    with run.db as db:
        db.cursor.execute(
            """SELECT EXTRACT(epoch FROM queue_deadline)::double precision FROM leaderboard.gpu_job
               WHERE submission_id=%s""",
            (pending,),
        )
        assert db.cursor.fetchone()[0] == pytest.approx(
            run.cutoff + run.settings.worst_case, abs=1e-5
        )
        db.cursor.execute(
            "SELECT EXTRACT(epoch FROM deadline)::double precision "
            "FROM leaderboard.leaderboard WHERE name=%s",
            (boards[0],),
        )
        assert db.cursor.fetchone()[0] == pytest.approx(run.cutoff, abs=1e-5)
    run.send("third", 3)
    shortened = {
        "wave_id": "wave",
        "revision": 2,
        "previous_cutoff": run.cutoff,
        "cutoff": run.now + 60,
    }
    assert run.scheduler.amend_competition(shortened, boards) == shortened
    run.scheduler._record(attempt, {"state": "deferred"})
    retry = run.scheduler._take()
    assert retry.submission_id == pending and retry.attempt_id != attempt.attempt_id
    assert retry.request["_grant_authority"]["grant_before_utc"] == shortened["cutoff"]
    run.now = shortened["cutoff"]
    drain = run.restart().freeze_drain()
    assert drain["cutoff_utc"] == shortened["cutoff"]
    assert drain["operation_ids"] == ["second", "third"]
    run.now -= 30
    with pytest.raises(ValueError, match="closed"):
        run.scheduler.amend_competition(
            dict(change, previous_cutoff=shortened["cutoff"], revision=3), boards
        )
    assert run.restart().freeze_drain() == drain


def test_cutoff_conflict_and_vanished_board_leave_window_intact(fixture):
    """Roll back incomplete revisions and reject replay from another wave or an expired cutoff."""
    run = _Run(fixture)
    change = {
        "wave_id": "wave",
        "revision": 1,
        "previous_cutoff": run.cutoff,
        "cutoff": run.cutoff + 2,
    }
    boards = [run.req.leaderboard]
    for invalid in (
        {"revision": True},
        {"revision": 2},
        {"cutoff": run.now},
        {"previous_cutoff": run.now + 2},
    ):
        with pytest.raises(ValueError):
            run.scheduler.amend_competition({**change, **invalid}, boards)
    with pytest.raises(ValueError, match="leaderboard"):
        run.scheduler.amend_competition(change, boards + ["missing-board"])
    assert run.restart().deadline_amendment() is None
    assert run.send("one")
    run.scheduler.amend_competition(change, boards)
    with pytest.raises(ValueError, match="Stale"):
        run.scheduler.amend_competition(dict(change, cutoff=run.cutoff + 10), boards)
    follow = dict(change, revision=2, previous_cutoff=change["cutoff"], cutoff=change["cutoff"] + 1)
    with pytest.raises(ValueError, match="Stale"):
        run.scheduler.amend_competition(dict(follow, wave_id="other"), boards)
    run.now = change["cutoff"]
    with pytest.raises(ValueError, match="closed"):
        run.scheduler.amend_competition(follow, boards)
    assert run.scheduler.deadline_amendment() == change


def test_cross_cutoff_during_amendment(fixture, monkeypatch):
    """Roll back a deadline change that lost the race with expiry."""
    run = _Run(fixture)
    change = {
        "wave_id": "wave",
        "revision": 1,
        "previous_cutoff": run.cutoff,
        "cutoff": run.cutoff + 2,
    }
    times = iter((run.now, run.cutoff))
    monkeypatch.setattr(run.scheduler, "_clock", lambda: next(times))
    with pytest.raises(ValueError, match="closed during amendment"):
        run.scheduler.amend_competition(change, [run.req.leaderboard])
    assert run.restart().deadline_amendment() is None
    run.now = run.cutoff
    assert run.restart().freeze_drain()["cutoff_utc"] == run.cutoff


def test_fairness_and_control_during_saturation(fixture):
    """Rotate cases then agents, retain FIFO, and never free uncertain physical claims."""
    run = _Run(fixture, width=1, pending=2)
    first = run.send("one")
    second = run.send("two", kind="profile")
    with pytest.raises(KernelBotError, match="personal_limit"):
        run.send("third")
    b, c = run.send("b", 2), run.send("c", 3, case="other")
    cancelling = run.send("cancel", 4)
    with ThreadPoolExecutor(max_workers=4) as pool:
        claims = list(pool.map(lambda _: run.restart()._take(), range(4)))
    assert claims.count(None) == 3
    claim = next(work for work in claims if work)
    assert claim.submission_id == first
    assert run.scheduler.cancel_submission(cancelling)
    assert run.scheduler._take() is None
    assert run.state(cancelling) == "cancelled"
    run.scheduler._record(claim, {"state": "failed", "cleanup_uncertain": True})
    poll = run.restart()._take()
    assert (poll.action, poll.attempt_id) == ("status", claim.attempt_id)
    assert poll.attempt_metadata["cleanup_uncertain"]
    assert run.scheduler._take() is None
    run.scheduler._record(poll, {"state": "contended"})
    for expected in (c, b, first, second):
        claim = run.restart()._take()
        assert claim.submission_id == expected
        run.scheduler._record(claim, {"state": "failed"})


def test_saturated_burst_and_frozen_cutoff(fixture):
    """The 24-worker burst admits all operations but two competing dispatchers claim only G."""
    run = _Run(fixture)
    with ThreadPoolExecutor(max_workers=12) as pool:
        ids = list(pool.map(lambda i: run.send(str(i), i), range(1, 25)))
        dispatches = list(pool.map(lambda _: run.scheduler._take(), range(8)))
    assert len(set(ids)) == 24
    assert len([d for d in dispatches if d]) == 2
    assert sum(run.state(i) == "waiting_for_gpu" for i in ids) == 22
    assert run.scheduler.freeze_drain() is None
    run.now = run.cutoff
    drain = run.scheduler.freeze_drain()
    assert drain["unfinished_count"] == 24
    assert drain["grant_before_utc"] == run.cutoff + 7200
    assert drain["execution_end_utc"] == run.cutoff + 7800
    assert run.send("1") == ids[0]
    with pytest.raises(KernelBotError, match="closed"):
        run.send("late", 25)
    run.now += 7200
    assert run.restart()._take() is None
    assert sum(run.state(i) == "queue_expired" for i in ids) == 22
    assert run.restart().freeze_drain() == drain
    run.now = run.cutoff - 50
    assert run.restart().freeze_drain() == drain
    with pytest.raises(KernelBotError, match="closed"):
        run.send("reopen", 25)


def test_late_close_reconstructs_membership_from_terminal_evidence(fixture):
    """Recover at the original cutoff even if an accepted job has since finished."""
    run = _Run(fixture, width=2)
    run.send("done", 8)
    run.scheduler._record(run.scheduler._take(), {"state": "failed"})
    run.send("profile", kind="profile")
    run.send("queued", 2)
    run.send("lost-ack", 3)
    run.send("setup", 4, "interface-test")
    active = run.scheduler._take()
    run.scheduler._record(active, {"state": "running", "acquired_at": run.now})
    run.now = run.cutoff + 1
    run.scheduler._record(active, {"state": "failed"})
    run.now += 100
    drain = run.restart().freeze_drain()
    assert drain["operation_ids"] == ["profile", "queued", "lost-ack"]
    assert drain["grant_before_utc"] == run.cutoff + 1200
    assert drain["execution_end_utc"] == run.cutoff + 1800
    assert run.scheduler.capacity("1")["pending"] == 0


def test_no_backlog_and_crossing_cutoff_during_admission(fixture):
    """Roll back an operation whose final acceptance falls on the cutoff."""
    run = _Run(fixture)
    run.backend.check_submission_admission.side_effect = lambda *_a, **_k: setattr(
        run, "now", run.cutoff
    )
    with pytest.raises(KernelBotError, match="closed"):
        run.send("late")
    drain = run.scheduler.freeze_drain()
    assert drain["operation_ids"] == []
    assert drain["execution_end_utc"] == drain["grant_before_utc"] == run.cutoff


def test_bounded_wait_handoffs_do_not_spend_retries_or_mutate_the_candidate(fixture):
    """Recover a lost reply and renew proven pre-grant waits under separate authority."""
    run = _Run(fixture, width=1, duration=90000, budget=2)
    sub = run.send("original")
    run.send("peer", 2)
    claim = run.scheduler._take()
    permit = claim.request["_grant_authority"]
    assert permit["grant_before_utc"] == run.cutoff
    assert permit["acquire_before_utc"] == run.now + 86400
    run.scheduler._record(claim, {"state": "reconciling", "evaluator_job_id": "same"})
    poll = run.restart()._take()
    assert poll.attempt_id == claim.attempt_id and poll.request == claim.request
    assert poll.attempt_metadata["evaluator_job_id"] == "same"
    for edge in (run.now + 86400, run.cutoff):
        run.now = edge
        run.scheduler.interval = 1.0
        run.scheduler._record(poll, {"state": "deferred"})
        poll = run.restart()._take()
        assert poll.submission_id == sub
    assert poll.request["_grant_authority"]["phase"] == "drain"
    assert poll.request["_grant_authority"]["grant_before_utc"] == run.cutoff + 1200
    with run.db as db:
        db.cursor.execute("SELECT request FROM leaderboard.gpu_job WHERE submission_id=%s", (sub,))
        assert db.cursor.fetchone()[0] == {
            k: v for k, v in claim.request.items() if k != "_grant_authority"
        }
    run.scheduler._record(poll, {"state": "contended"})
    assert run.state(sub) == "waiting_for_gpu"
    assert run.scheduler.capacity("1")["admissions_left"] == 0


def test_original_execution_clock_and_exact_last_grant(fixture):
    """Keep a running attempt's first grant time when authoring moves into drain."""
    run = _Run(fixture, width=1, duration=100)
    active = run.send("original")
    late = run.send("next", user=2)
    first = run.scheduler._take()
    start = int(run.now)
    run.scheduler._record(first, {"state": "running", "acquired_at": start})
    run.now = run.cutoff
    poll = run.restart()._take()
    assert poll.action == "status"
    assert poll.request["_grant_authority"] == first.request["_grant_authority"]
    run.scheduler._record(poll, {"state": "running", "acquired_at": run.now})
    run.now = start + 600
    timeout = run.scheduler._take()
    assert timeout.action == "cancel"
    run.scheduler._record(timeout, {"state": "cancelled"})
    assert run.state(active) == "timed_out"
    claim = run.scheduler._take()
    assert claim.submission_id == late
    permit = claim.request["_grant_authority"]
    assert permit["phase"] == "drain"
    run.scheduler._record(
        claim,
        {
            "state": "completed",
            "acquired_at": permit["grant_before_utc"],
            "publish_score": True,
        },
    )
    assert run.state(late) == "failed"
    with run.db as db:
        db.cursor.execute("SELECT count(*) FROM leaderboard.runs WHERE submission_id=%s", (late,))
        assert db.cursor.fetchone() == (0,)


def test_setup_uses_its_own_deadline_and_no_drain(fixture):
    """Never lend the competition budget or drain to the setup account."""
    run = _Run(fixture, width=1, duration=10, budget=1)
    setup = run.send("setup", kind="admin-test")
    claim = run.scheduler._take()
    permit = claim.request["_grant_authority"]
    assert permit["phase"] == "setup" and permit["drain"] is None
    assert permit["grant_before_utc"] == permit["execution_end_utc"] == run.cutoff + 10
    run.scheduler._record(claim, {"state": "running", "acquired_at": run.now})
    run.now = run.cutoff
    assert run.scheduler.freeze_drain()["unfinished_count"] == 0
    run.now += 10
    cancel = run.scheduler._take()
    assert cancel.action == "cancel" and cancel.submission_id == setup
    assert run.scheduler.capacity("1")["admissions_left"] == 1
