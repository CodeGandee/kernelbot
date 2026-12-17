"""Durable coordination of submissions dispatched to shared GPU executors."""

import asyncio
import contextlib
import datetime as dt
import logging
import math
import time
import uuid
from dataclasses import dataclass
from typing import Any, Callable, Protocol

from psycopg2.extras import Json, RealDictCursor

from libkernelbot.consts import SubmissionMode
from libkernelbot.kernelguard import enforce_submission_precheck, should_precheck_submission
from libkernelbot.leaderboard_db import LeaderboardDB
from libkernelbot.private_schedule import PrivateSchedule, _timestamp, _Window
from libkernelbot.run_eval import FullResult
from libkernelbot.submission import ProcessedSubmissionRequest, compute_score
from libkernelbot.task import LeaderboardTask
from libkernelbot.utils import KernelBotError

logger = logging.getLogger(__name__)


class ScheduledLauncher(Protocol):
    """Transport between the native scheduler and a trusted executor."""

    gpu_name: str

    def prepare(
        self, req: ProcessedSubmissionRequest, mode: SubmissionMode, sub_id: int
    ) -> dict | None: ...
    async def claim(self, host: str, attempt_id: str, request: dict) -> dict: ...
    async def status(self, host: str, attempt_id: str) -> dict: ...
    async def cancel(self, host: str, attempt_id: str) -> dict: ...
    def results(self, receipt: dict) -> list[FullResult]: ...


@dataclass
class Dispatch:
    """A committed coordinator action. Network I/O starts after the transaction."""

    submission_id: int
    host: str
    attempt_id: str
    action: str
    request: dict
    attempt_metadata: dict | None = None


class DurableGpuScheduler:
    """Dispatch frozen submissions, reconcile host-owned work and finalize native runs."""

    def __init__(
        self,
        backend: Any,
        launcher: ScheduledLauncher,
        scope: str,
        interval: float = 1.0,
        *,
        private_schedule: PrivateSchedule | None = None,
        clock: Callable[[], float] | None = None,
    ):
        self.backend = backend
        self.db = LeaderboardDB(backend.db.url, backend.db.ssl_mode)
        self.launcher = launcher
        self.scope = scope
        self.interval = interval
        self._service: asyncio.Task | None = None
        self._clock = clock or time.time
        self.private_schedule = private_schedule
        if private_schedule is not None:
            if (
                not isinstance(private_schedule, PrivateSchedule)
                or not scope
                or scope == "default"
                or not callable(getattr(backend, "admission_hook", None))
            ):
                raise ValueError("Private scheduling requires a verified run and admission hook")
            with self._session() as db:
                _Window.lock(db, scope, private_schedule, register=True)
                db.connection.commit()

    def _session(self) -> LeaderboardDB:
        # Concurrent private RPCs must never share a transaction or cursor.
        if self.private_schedule is not None:
            return LeaderboardDB(self.db.url, self.db.ssl_mode)
        return self.db

    def _lock_window(self, db: LeaderboardDB) -> _Window:
        if self.private_schedule is None or not callable(
            getattr(self.backend, "admission_hook", None)
        ):
            raise ValueError("No verified private schedule registered")
        return _Window.lock(db, self.scope, self.private_schedule)

    def open_competition(self, cutoff_utc: float) -> None:
        """Persist the original UTC authoring cutoff for a registered run."""
        with self._session() as db:
            self._lock_window(db).open(db, cutoff_utc)
            db.connection.commit()

    def amend_competition(self, change: dict, boards: list[str]) -> dict:
        """Commit one trusted deadline revision with the board and waiting jobs.

        Parameters
        ----------
        change : dict
            Wave identity, next revision, previous and replacement UTC cutoff.
        boards : list[str]
            Board names resolved from the registered wave by the trusted adapter.

        Returns
        -------
        dict
            The exact amendment, including on replay after a lost response.
        """
        with self._session() as db:
            window = self._lock_window(db)
            window.amend(db, change, boards, _timestamp(self._clock()))
            # Recheck after waiting for job and board rows. The scope lock
            # serializes freeze but never lets an expired wave be reopened.
            if window.amendment != change and _timestamp(self._clock()) >= min(
                change["previous_cutoff"], change["cutoff"]
            ):
                raise ValueError("Authoring window closed during amendment")
            db.connection.commit()
            return dict(change)

    def deadline_amendment(self) -> dict | None:
        """Read the last committed revision for recovery of the admission journal."""
        with self._session() as db:
            return self._lock_window(db).amendment

    def freeze_drain(self) -> dict | None:
        """Return the durable cutoff decision or None during preparation and authoring."""
        with self._session() as db:
            decision = self._lock_window(db).freeze(db, _timestamp(self._clock()))
            db.connection.commit()
            return decision

    def capacity(self, agent_id: str) -> dict:
        """Read one participant's pending IDs, allowance and shared submission balance."""
        with self._session() as db:
            return self._lock_window(db).capacity(db, agent_id)

    async def start(self) -> None:
        if self._service is None:
            self._service = asyncio.create_task(self._serve(), name="gpu-scheduler")

    async def stop(self) -> None:
        if self._service:
            self._service.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._service
            self._service = None

    def _lookup(
        self, db: LeaderboardDB, req: ProcessedSubmissionRequest, mode: SubmissionMode, op: str
    ) -> tuple[int, int, bool] | None:
        # The adapter also takes this lock to reconcile a lost commit acknowledgement.
        db.cursor.execute(
            "SELECT pg_advisory_xact_lock(hashtext(%s),hashtext(%s))", (self.scope, op)
        )
        db.cursor.execute(
            """
            SELECT j.submission_id,js.id,s.user_id,l.name,c.code,j.mode,s.file_name,
                   j.runner,j.request,j.accepted_utc
            FROM leaderboard.gpu_job j
            JOIN leaderboard.submission_job_status js USING(submission_id)
            JOIN leaderboard.submission s ON s.id=j.submission_id
            JOIN leaderboard.leaderboard l ON l.id=s.leaderboard_id
            JOIN leaderboard.code_files c ON c.id=s.code_id
            WHERE j.scope=%s AND j.operation_id=%s""",
            (self.scope, op),
        )
        previous = db.cursor.fetchone()
        if not previous:
            return None
        if (
            previous[2],
            previous[3],
            bytes(previous[4]),
            previous[5],
            previous[6],
            previous[7],
            previous[9] is not None,
        ) != (
            str(req.user_id),
            req.leaderboard,
            req.code.encode(),
            mode.value,
            req.file_name,
            (req.gpus or [None])[0],
            self.private_schedule is not None,
        ):
            raise KernelBotError("Operation already accepted with different inputs", code=409)
        if self.private_schedule:
            replay = self.launcher.prepare(req, mode, previous[0])
            if not replay or any(
                replay.get(key) != previous[8].get(key)
                for key in (
                    "run_id",
                    "agent_id",
                    "purpose",
                    "candidate_sha256",
                    "commit_sha",
                    "revision",
                    "registration_id",
                    "schedule_revision",
                    "window_id",
                )
            ):
                raise KernelBotError("Operation already accepted with different inputs", code=409)
        return previous[0], previous[1], True

    def _check_request(
        self,
        db: LeaderboardDB,
        req: ProcessedSubmissionRequest,
        mode: SubmissionMode,
        request: dict,
    ) -> None:
        hosts = request.get("hosts")
        if (
            not isinstance(hosts, list)
            or not hosts
            or not all(isinstance(h, str) and h for h in hosts)
        ):
            raise ValueError("No eligible executor configured")
        if len(req.gpus or []) != 1:
            raise ValueError("Scheduled requests require one logical GPU type")
        deadline = float(request["queue_deadline"])
        if not math.isfinite(deadline) or (not self.private_schedule and deadline <= self._clock()):
            raise KernelBotError("Queue deadline has expired", code=409)
        agent = request.get("agent_id", str(req.user_id))
        if not self.private_schedule:
            self._check_outstanding(db, agent, request.get("max_outstanding_per_agent"))
        if should_precheck_submission(mode):
            enforce_submission_precheck(req.code, req.file_name)
        self.backend.check_submission_admission(req, mode, phase="execute")

    def accept(
        self, req: ProcessedSubmissionRequest, mode: SubmissionMode
    ) -> tuple[int, int, bool]:
        """Create a native submission and persist all scheduled inputs in one transaction."""
        op = (req.context or {}).get("operation_id")
        now = dt.datetime.now(dt.timezone.utc)
        with self._session() as db:
            if op:
                previous = self._lookup(db, req, mode, op)
                if previous:
                    return previous
            window = self._lock_window(db) if self.private_schedule else None
            sub_id = db.create_submission(
                leaderboard=req.leaderboard,
                file_name=req.file_name,
                code=req.code,
                user_id=req.user_id,
                time=now,
                user_name=req.user_name,
                mode_category=req.mode_category,
                commit=False,
                _private_window=window,
            )
            request = self.launcher.prepare(req, mode, sub_id)
            if window:
                if request is None or not isinstance(op, str):
                    raise KernelBotError("invalid", code=400)
                window.validate(request, op, mode, req.code)
            state = "initial"
            if request is not None:
                self._check_request(db, req, mode, request)
                deadline = float(request["queue_deadline"])
                agent = request.get("agent_id", str(req.user_id))
                state = "waiting_for_gpu"
                db.cursor.execute(
                    """
                    INSERT INTO leaderboard.gpu_job(
                        submission_id,scope,operation_id,request,scoring_task,mode,
                        runner,placement_policy,case_id,agent_id,queue_deadline)
                    VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,to_timestamp(%s))
                """,
                    (
                        sub_id,
                        self.scope,
                        op,
                        Json(request),
                        Json(req.task.to_dict()),
                        mode.value,
                        req.gpus[0],
                        request["placement_policy"],
                        request.get("case_id", req.leaderboard),
                        agent,
                        deadline,
                    ),
                )
            job_id = db.upsert_submission_job_status(
                sub_id, state, last_heartbeat=now, commit=False
            )
            if window and request is not None:
                # Stamp acceptance after preparation, under the same run lock
                # as final disposition and the cutoff snapshot.
                window.admit(db, request, _timestamp(self._clock()))
                accepted = _timestamp(self._clock())
                if accepted >= request["deadline"]:
                    raise KernelBotError("closed", code=409)
                db.cursor.execute(
                    "UPDATE leaderboard.gpu_job SET accepted_utc=%s WHERE submission_id=%s",
                    (accepted, sub_id),
                )
            db.connection.commit()
        return sub_id, job_id, request is not None

    def _check_outstanding(self, db: LeaderboardDB, agent: str, limit: int | None) -> None:
        if limit is not None:
            if type(limit) is not int or limit < 1:
                raise ValueError("max_outstanding_per_agent must be a positive integer")
            db.cursor.execute(
                "SELECT pg_advisory_xact_lock(hashtext(%s),hashtext(%s))",
                (self.scope, f"admission:{agent}"),
            )
            db.cursor.execute(
                """SELECT count(*) FROM leaderboard.gpu_job WHERE scope=%s
                                 AND agent_id=%s AND next_poll IS NOT NULL""",
                (self.scope, agent),
            )
            if db.cursor.fetchone()[0] >= limit:
                raise KernelBotError("Outstanding scheduled submission limit reached", code=429)

    def cancel_submission(self, sub_id: int) -> bool:
        with self._session() as db:
            db.cursor.execute(
                """UPDATE leaderboard.gpu_job SET cancel_requested=true
                WHERE submission_id=%s AND scope=%s AND next_poll IS NOT NULL""",
                (sub_id, self.scope),
            )
            found = db.cursor.rowcount == 1
            db.connection.commit()
            return found

    def _publish_state(
        self, db, sub_id: int, state: str, *, terminal: bool = False, error: str | None = None
    ) -> None:
        """Update native history and scheduler state under the same row lock."""
        db.cursor.execute(
            """
            UPDATE leaderboard.gpu_job SET state=%s,
                next_poll=CASE WHEN %s THEN NULL ELSE next_poll END,
                queue_seconds=queue_seconds+CASE WHEN %s AND wait_since IS NOT NULL
                    THEN GREATEST(0,EXTRACT(epoch FROM clock_timestamp()-wait_since)) ELSE 0 END,
                wait_since=CASE WHEN %s THEN NULL ELSE wait_since END WHERE submission_id=%s
        """,
            (state, terminal, terminal, terminal, sub_id),
        )
        db.upsert_submission_job_status(
            sub_id, state, error, dt.datetime.now(dt.timezone.utc), commit=False
        )
        if terminal:
            db.cursor.execute("UPDATE leaderboard.submission SET done=true WHERE id=%s", (sub_id,))
            if self.private_schedule:
                db.cursor.execute(
                    "UPDATE leaderboard.gpu_job SET terminal_utc=%s WHERE submission_id=%s",
                    (_timestamp(self._clock()), sub_id),
                )

    def _private_slot(self, db: LeaderboardDB, window: _Window, now: float) -> bool:
        # Cleanup and receipt polling must progress even when every position is in use.
        drain = window.freeze(db, now)
        db.cursor.execute(
            """SELECT submission_id, cancel_requested FROM leaderboard.gpu_job
               WHERE scope=%s AND state='waiting_for_gpu' AND (
                    cancel_requested OR queue_deadline<=to_timestamp(%s) OR
                    (request->>'purpose' IN ('submit', 'profile') AND %s))
               FOR UPDATE""",
            (self.scope, now, bool(drain and now >= drain["grant_before_utc"])),
        )
        for sub_id, cancelled in db.cursor.fetchall():
            self._publish_state(
                db, sub_id, "cancelled" if cancelled else "queue_expired", terminal=True
            )
        db.cursor.execute(
            """SELECT count(*) FROM leaderboard.gpu_job
               WHERE scope=%s AND next_poll IS NOT NULL AND attempt_id IS NOT NULL""",
            (self.scope,),
        )
        return db.cursor.fetchone()[0] < window.policy.judge_width

    @staticmethod
    def _over_time(row: dict, authority: dict | None, now: float) -> bool:
        if row["acquired_at"] is None:
            return False
        request = row["request"]
        end = row["acquired_at"].timestamp() + request["execution_timeout_seconds"]
        if authority:
            return now >= min(end, authority["execution_end_utc"])
        grace = 30.0 if request.get("execution_backend") == "evaluator-http" else 0.0
        return now > end + grace

    def _take(self) -> Dispatch | None:
        with self._session() as db, db.connection.cursor(cursor_factory=RealDictCursor) as cur:
            window = self._lock_window(db) if self.private_schedule else None
            now = _timestamp(self._clock())
            room = not window or self._private_slot(db, window, now)
            # Deferred handoffs did not consume a turn. Preserve original FIFO order
            # rather than letting a short poll or renewal move the job to the tail.
            cur.execute(
                """
                SELECT j.*,a.host,a.acquired_at,a.receipt AS attempt_receipt,a.grant_authority
                FROM leaderboard.gpu_job j
                LEFT JOIN leaderboard.gpu_attempt a ON a.id=j.attempt_id
                WHERE scope=%s AND next_poll <= clock_timestamp()
                  AND (%s OR j.state <> 'waiting_for_gpu')
                  AND (j.accepted_utc IS NOT NULL)=%s
                ORDER BY (j.state <> 'waiting_for_gpu') DESC,
                  (SELECT MAX(t.created_at) FROM leaderboard.gpu_attempt t
                    JOIN leaderboard.gpu_job k
                    USING(submission_id) WHERE t.state<>'deferred'
                    AND k.scope=j.scope AND k.case_id=j.case_id) NULLS FIRST,
                  (SELECT MAX(t.created_at) FROM leaderboard.gpu_attempt t
                    JOIN leaderboard.gpu_job k
                    USING(submission_id) WHERE t.state<>'deferred'
                    AND k.scope=j.scope AND k.case_id=j.case_id
                    AND k.agent_id=j.agent_id)
                    NULLS FIRST,CASE WHEN j.accepted_utc IS NULL THEN j.next_poll
                    ELSE j.queued_at END,j.submission_id
                LIMIT 1 FOR UPDATE OF j SKIP LOCKED""",
                (self.scope, room, window is not None),
            )
            row = cur.fetchone()
            if row is None:
                if window:
                    db.connection.commit()
                return None
            sub_id = row["submission_id"]
            request = row["request"]
            hosts = request["hosts"]
            host = row["host"]
            attempt = row["attempt_id"]
            raw_meta = row.get("attempt_receipt")
            attempt_metadata = raw_meta if isinstance(raw_meta, dict) else None
            if row["state"] == "waiting_for_gpu":
                if row["cancel_requested"] or row["queue_deadline"].timestamp() <= now:
                    state = "cancelled" if row["cancel_requested"] else "queue_expired"
                    self._publish_state(db, sub_id, state, terminal=True)
                    db.connection.commit()
                    return None
                attempt = str(uuid.uuid4())
                host = hosts[row["host_offset"] % len(hosts)]
                attempt_metadata = None
                authority = window.authority(request, now) if window else None
                cur.execute(
                    """INSERT INTO leaderboard.gpu_attempt(
                       id,submission_id,host,state,grant_authority)
                    VALUES (%s,%s,%s,'claiming',%s)""",
                    (attempt, sub_id, host, Json(authority) if authority else None),
                )
                cur.execute(
                    """UPDATE leaderboard.gpu_job SET attempt_id=%s,host_offset=host_offset+1
                    WHERE submission_id=%s""",
                    (attempt, sub_id),
                )
                self._publish_state(db, sub_id, "claiming")
                action = "claim"
            else:
                authority = row["grant_authority"]
                over_time = self._over_time(row, authority, now)
                action = "cancel" if row["cancel_requested"] or over_time else "status"
            if window:
                if (
                    not authority
                    or authority["schedule_revision"] != window.policy.schedule_revision
                ):
                    raise ValueError("Missing or invalid attempt grant authority")
                request = {**request, "_grant_authority": authority}
            # A second coordinator may reconcile this ID after a crash or lost reply.
            cur.execute(
                """UPDATE leaderboard.gpu_job SET
                    next_poll=clock_timestamp()+interval '10 seconds'
                WHERE submission_id=%s""",
                (sub_id,),
            )
            db.connection.commit()
            return Dispatch(sub_id, host, str(attempt), action, request, attempt_metadata)

    def _finish_runs(self, db, row: dict, reply: dict) -> tuple[str, str | None]:
        from libkernelbot.background_submission_manager import _ranked_completion_status

        try:
            results = self.launcher.results(reply)
        except (KeyError, TypeError, ValueError):
            logger.exception("Malformed terminal receipt for submission %s", row["submission_id"])
            return "failed", "Executor returned an invalid terminal receipt"
        mode = SubmissionMode(row["mode"])
        expected = 2 if mode == SubmissionMode.LEADERBOARD else 1
        if len(results) != expected:
            return "failed", "Executor returned an incomplete set of validation passes"
        status, error = _ranked_completion_status(mode, [row["runner"]], results)
        task = LeaderboardTask.from_dict(row["scoring_task"])
        try:
            scores = [
                compute_score(
                    result,
                    task,
                    row["submission_id"],
                    self.backend.score_providers.get(task.score_provider),
                )
                if (
                    status == "succeeded"
                    and "leaderboard" in result.runs
                    and reply.get("publish_score") is not False
                    and (not self.private_schedule or row["request"]["purpose"] == "submit")
                )
                else None
                for result in results
            ]
        except (ValueError, KeyError, ArithmeticError, TypeError, KernelBotError):
            logger.exception("Invalid scoring receipt for submission %s", row["submission_id"])
            status, error, scores = (
                "failed",
                "Executor returned an invalid scoring receipt",
                [None] * len(results),
            )
        for phase, (result, score) in enumerate(zip(results, scores, strict=True)):
            if not result.success:
                continue
            for name, value in result.runs.items():
                if value.run is not None:
                    db.create_submission_run(
                        row["submission_id"],
                        value.start,
                        value.end,
                        name,
                        phase == 1,
                        row["runner"],
                        score if name == "leaderboard" else None,
                        value.compilation,
                        value.run,
                        result.system,
                        commit=False,
                    )
        return status, error

    @staticmethod
    def _retry_exhausted(cur: Any, sub_id: int, row: dict, state: str) -> bool:
        max_retries = row["request"].get("max_retryable_attempts")
        if state != "contended" or type(max_retries) is not int or max_retries < 0:
            return False
        cur.execute(
            """SELECT count(*) AS cnt FROM leaderboard.gpu_attempt
               WHERE submission_id=%s AND state='contended'""",
            (sub_id,),
        )
        return cur.fetchone()["cnt"] > max_retries

    def _record_terminal(
        self, db: Any, cur: Any, sub_id: int, row: dict, state: str, reply: dict
    ) -> None:
        if state == "cancelled" or (
            row["cancel_requested"]
            and reply.get("host_receipt", {}).get("verdict")
            not in {"success", "failure", "time_limit_exceeded"}
        ):
            final = "cancelled" if row["cancel_requested"] else "timed_out"
            self._publish_state(db, sub_id, final, terminal=True)
        elif state in ("busy", "absent", "contended") or (
            self.private_schedule and state == "deferred"
        ):
            if self._retry_exhausted(cur, sub_id, row, state):
                self._publish_state(
                    db,
                    sub_id,
                    "failed",
                    terminal=True,
                    error=reply.get("error") or "Maximum retryable attempts exceeded",
                )
            else:
                cur.execute(
                    """UPDATE leaderboard.gpu_job SET attempt_id=NULL,
                               wait_since=COALESCE(wait_since,clock_timestamp())
                               WHERE submission_id=%s""",
                    (sub_id,),
                )
                self._publish_state(db, sub_id, "waiting_for_gpu")
        elif state == "completed":
            final, error = self._finish_runs(db, row, reply)
            self._publish_state(db, sub_id, final, terminal=True, error=error)
        elif state in ("failed", "timed_out"):
            self._publish_state(
                db,
                sub_id,
                state,
                terminal=True,
                error=reply.get("error") or "Executor failed to complete the benchmark",
            )
        else:
            raise ValueError(f"Unknown executor state {state!r}")

    @staticmethod
    def _verify_settlement(cur: Any, row: dict, state: str, reply: dict) -> tuple[str, dict]:
        acquired = (
            row["acquired_at"].timestamp() if row["acquired_at"] else reply.get("acquired_at")
        )
        if reply.get("cleanup_uncertain") or (state == "deferred" and acquired is not None):
            return "reconciling", reply
        if (
            acquired is not None
            and _timestamp(acquired) >= row["grant_authority"]["acquire_before_utc"]
        ):
            # Fence any late physical start until authoritative cleanup. Never publish its score.
            if state in {"claiming", "running", "reconciling"}:
                cur.execute(
                    """UPDATE leaderboard.gpu_job SET cancel_requested=true
                       WHERE submission_id=%s""",
                    (row["submission_id"],),
                )
            else:
                return "failed", {
                    **reply,
                    "state": "failed",
                    "publish_score": False,
                    "error": "Grant deadline exceeded",
                }
        return state, reply

    def _record(self, work: Dispatch, reply: dict) -> None:
        with self._session() as db, db.connection.cursor(cursor_factory=RealDictCursor) as cur:
            if self.private_schedule:
                self._lock_window(db)
            cur.execute(
                """SELECT j.*,a.acquired_at,a.grant_authority FROM leaderboard.gpu_job j
                JOIN leaderboard.gpu_attempt a ON a.id=j.attempt_id
                WHERE j.submission_id=%s AND j.attempt_id=%s AND j.next_poll IS NOT NULL
                AND a.finished_at IS NULL FOR UPDATE OF j""",
                (work.submission_id, work.attempt_id),
            )
            row = cur.fetchone()
            if not row:
                return
            sub_id = work.submission_id
            state = reply["state"]
            if (
                reply.get("attempt_id", work.attempt_id) != work.attempt_id
                or reply.get("host", work.host) != work.host
            ):
                logger.error("Wrong host or attempt in executor reply for %s", work.attempt_id)
                reply, state = {}, "reconciling"
            acquired = reply.get("acquired_at")
            if state == "unresolved":
                state = "reconciling"
            if self.private_schedule:
                state, reply = self._verify_settlement(cur, row, state, reply)
            if acquired is not None and row["acquired_at"] is None:
                cur.execute(
                    """UPDATE leaderboard.gpu_job SET
                    queue_seconds=queue_seconds+GREATEST(0,
                        EXTRACT(epoch FROM to_timestamp(%s)-wait_since)),
                    wait_since=NULL WHERE submission_id=%s""",
                    (acquired, sub_id),
                )
            evidence = reply.get("clock_evidence") or {}
            evidence = evidence.get("leaderboard", evidence)
            evidence = {
                k: evidence[k]
                for k in ("requested_mhz", "observed_mhz", "active_samples", "compliant")
                if k in evidence
            }
            in_flight_meta = {
                k: reply[k] for k in ("evaluator_job_id", "job_id") if reply.get(k) is not None
            }
            if self.private_schedule and reply.get("cleanup_uncertain"):
                in_flight_meta["cleanup_uncertain"] = True
            cur.execute(
                """UPDATE leaderboard.gpu_attempt SET state=%s,
                acquired_at=COALESCE(acquired_at,to_timestamp(%s)),
                gpu_uuid=COALESCE(gpu_uuid,%s),gpu_index=COALESCE(gpu_index,%s),
                clock_evidence=COALESCE(%s,clock_evidence),
                receipt=COALESCE(COALESCE(receipt, '{}'::jsonb) || %s::jsonb,receipt)
                WHERE id=%s""",
                (
                    state,
                    acquired,
                    reply.get("gpu_uuid"),
                    reply.get("gpu_index"),
                    Json(evidence) if evidence else None,
                    Json(in_flight_meta) if in_flight_meta else None,
                    work.attempt_id,
                ),
            )
            if state in ("claiming", "running", "reconciling"):
                self._publish_state(db, sub_id, state)
            else:
                gpu_seconds = max(0, float(reply.get("gpu_seconds") or 0))
                cur.execute(
                    """UPDATE leaderboard.gpu_attempt SET
                              finished_at=COALESCE(to_timestamp(%s),clock_timestamp()),gpu_seconds=%s,
                              receipt=%s WHERE id=%s""",
                    (reply.get("finished_at"), gpu_seconds, Json(reply), work.attempt_id),
                )
                cur.execute(
                    """UPDATE leaderboard.gpu_job SET gpu_seconds=gpu_seconds+%s
                       WHERE submission_id=%s""",
                    (gpu_seconds, sub_id),
                )
                self._record_terminal(db, cur, sub_id, row, state, reply)
            cur.execute(
                """UPDATE leaderboard.gpu_job SET next_poll=clock_timestamp()+%s*interval '1 second'
                         WHERE submission_id=%s AND next_poll IS NOT NULL""",
                (0 if state == "deferred" else self.interval, sub_id),
            )
            db.connection.commit()

    async def _step(self, work: Dispatch) -> None:
        try:
            if work.action == "claim":
                reply = await self.launcher.claim(work.host, work.attempt_id, work.request)
            elif work.action == "cancel":
                cancel_attempt = getattr(self.launcher, "cancel_attempt", None)
                if callable(cancel_attempt):
                    reply = await cancel_attempt(
                        work.host, work.attempt_id, work.request, work.attempt_metadata
                    )
                else:
                    reply = await self.launcher.cancel(work.host, work.attempt_id)
            else:
                status_attempt = getattr(self.launcher, "status_attempt", None)
                if callable(status_attempt):
                    reply = await status_attempt(
                        work.host, work.attempt_id, work.request, work.attempt_metadata
                    )
                else:
                    reply = await self.launcher.status(work.host, work.attempt_id)
        except Exception:
            logger.warning("Lost executor reply for attempt %s", work.attempt_id, exc_info=True)
            reply = {"state": "reconciling"}
        self._record(work, reply)

    def _booking_demand(self, hosts: tuple[str, ...]) -> dict[str, list[list[str]]]:
        demand: dict[str, list[list[str]]] = {host: [] for host in hosts}
        with self._session() as db:
            db.cursor.execute(
                """SELECT j.request FROM leaderboard.gpu_job j
                LEFT JOIN leaderboard.gpu_attempt a ON a.id=j.attempt_id
                WHERE j.scope=%s AND j.next_poll IS NOT NULL
                  AND j.state IN ('waiting_for_gpu', 'claiming', 'reconciling')
                  AND a.acquired_at IS NULL
                  AND NOT j.cancel_requested AND j.queue_deadline > clock_timestamp()
                ORDER BY j.wait_since, j.submission_id""",
                (self.scope,),
            )
            for (request,) in db.cursor.fetchall():
                for host in hosts:
                    devices = request["devices"].get(host)
                    if devices:
                        demand[host].append(devices)
        return demand

    async def _recheck_bookings(self, hosts: tuple[str, ...]) -> None:
        demand = self._booking_demand(hosts)
        recheck = getattr(self.launcher, "recheck_bookings", None)
        if not callable(recheck):
            return
        for host, devices in demand.items():
            try:
                await recheck(host, devices)
            except Exception:
                logger.exception("GPU booking recheck failed on %s", host)

    async def _serve_booking_rechecks(self, hosts: tuple[str, ...]) -> None:
        while True:
            started = time.monotonic()
            try:
                await self._recheck_bookings(hosts)
            except Exception:
                logger.exception("Could not read eligible GPU booking demand")
            await asyncio.sleep(max(0, self.interval - (time.monotonic() - started)))

    async def _serve(self) -> None:
        pending: set[asyncio.Task] = set()
        booking_hosts = tuple(getattr(self.launcher, "booking_hosts", ()))
        recheck = (
            asyncio.create_task(self._serve_booking_rechecks(booking_hosts))
            if booking_hosts
            else None
        )
        try:
            while True:
                try:
                    limit = (
                        max(16, self.private_schedule.judge_width + 1)
                        if self.private_schedule
                        else 16
                    )
                    while len(pending) < limit and (work := self._take()) is not None:
                        pending.add(asyncio.create_task(self._step(work)))
                    if pending:
                        done, pending = await asyncio.wait(
                            pending, timeout=self.interval, return_when=asyncio.FIRST_COMPLETED
                        )
                        for task in done:
                            if error := task.exception():
                                logger.error("GPU dispatch will reconcile", exc_info=error)
                    else:
                        await asyncio.sleep(self.interval)
                except Exception:
                    logger.exception("Failed to poll GPU jobs")
                    await asyncio.sleep(self.interval)
        finally:
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            if recheck is not None:
                recheck.cancel()
                await asyncio.gather(recheck, return_exceptions=True)
