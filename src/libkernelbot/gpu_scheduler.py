"""Durable coordination of submissions dispatched to shared GPU executors."""

import asyncio
import contextlib
import datetime as dt
import logging
import math
import time
import uuid
from dataclasses import dataclass
from typing import Any, Protocol

from psycopg2.extras import Json, RealDictCursor

from libkernelbot.consts import SubmissionMode
from libkernelbot.kernelguard import enforce_submission_precheck, should_precheck_submission
from libkernelbot.leaderboard_db import LeaderboardDB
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
        self, backend: Any, launcher: ScheduledLauncher, scope: str, interval: float = 1.0
    ):
        self.backend = backend
        self.db = LeaderboardDB(backend.db.url, backend.db.ssl_mode)
        self.launcher = launcher
        self.scope = scope
        self.interval = interval
        self._service: asyncio.Task | None = None

    async def start(self) -> None:
        if self._service is None:
            self._service = asyncio.create_task(self._serve(), name="gpu-scheduler")

    async def stop(self) -> None:
        if self._service:
            self._service.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._service
            self._service = None

    def accept(
        self, req: ProcessedSubmissionRequest, mode: SubmissionMode
    ) -> tuple[int, int, bool]:
        """Create a native submission and persist all scheduled inputs in one transaction."""
        op = (req.context or {}).get("operation_id")
        now = dt.datetime.now(dt.timezone.utc)
        with self.db as db:
            if op:
                db.cursor.execute(
                    "SELECT pg_advisory_xact_lock(hashtext(%s),hashtext(%s))", (self.scope, op)
                )
                db.cursor.execute(
                    """
                    SELECT j.submission_id,js.id,s.user_id,l.name,c.code,j.mode,s.file_name,j.runner
                    FROM leaderboard.gpu_job j
                    JOIN leaderboard.submission_job_status js USING(submission_id)
                    JOIN leaderboard.submission s ON s.id=j.submission_id
                    JOIN leaderboard.leaderboard l ON l.id=s.leaderboard_id
                    JOIN leaderboard.code_files c ON c.id=s.code_id
                    WHERE j.scope=%s AND j.operation_id=%s""",
                    (self.scope, op),
                )
                previous = db.cursor.fetchone()
                if previous:
                    if (
                        previous[2],
                        previous[3],
                        bytes(previous[4]),
                        previous[5],
                        previous[6],
                        previous[7],
                    ) != (
                        str(req.user_id),
                        req.leaderboard,
                        req.code.encode(),
                        mode.value,
                        req.file_name,
                        (req.gpus or [None])[0],
                    ):
                        raise KernelBotError(
                            "Operation already accepted with different inputs", code=409
                        )
                    return previous[0], previous[1], True
            sub_id = db.create_submission(
                leaderboard=req.leaderboard,
                file_name=req.file_name,
                code=req.code,
                user_id=req.user_id,
                time=now,
                user_name=req.user_name,
                mode_category=req.mode_category,
                commit=False,
            )
            request = self.launcher.prepare(req, mode, sub_id)
            state = "initial"
            if request is not None:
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
                if not math.isfinite(deadline) or deadline <= time.time():
                    raise KernelBotError("Queue deadline has expired", code=409)
                agent = request.get("agent_id", str(req.user_id))
                self._check_outstanding(db, agent, request.get("max_outstanding_per_agent"))
                if should_precheck_submission(mode):
                    enforce_submission_precheck(req.code, req.file_name)
                self.backend.check_submission_admission(req, mode, phase="execute")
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
        with self.db as db:
            db.cursor.execute(
                """UPDATE leaderboard.gpu_job SET cancel_requested=true
                WHERE submission_id=%s AND scope=%s AND next_poll IS NOT NULL""",
                (sub_id, self.scope),
            )
            found = db.cursor.rowcount == 1
            db.connection.commit()
            return found

    @staticmethod
    def _publish_state(
        db, sub_id: int, state: str, *, terminal: bool = False, error: str | None = None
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

    def _take(self) -> Dispatch | None:
        with self.db as db, db.connection.cursor(cursor_factory=RealDictCursor) as cur:
            # Least recently served case, then agent, then FIFO among its waiting submissions.
            cur.execute(
                """
                SELECT j.*,a.host,a.acquired_at,a.receipt AS attempt_receipt
                FROM leaderboard.gpu_job j
                LEFT JOIN leaderboard.gpu_attempt a ON a.id=j.attempt_id
                WHERE scope=%s AND next_poll <= clock_timestamp()
                ORDER BY (j.state <> 'waiting_for_gpu') DESC,
                  (SELECT MAX(t.created_at) FROM leaderboard.gpu_attempt t
                    JOIN leaderboard.gpu_job k
                    USING(submission_id) WHERE k.scope=j.scope AND k.case_id=j.case_id) NULLS FIRST,
                  (SELECT MAX(t.created_at) FROM leaderboard.gpu_attempt t
                    JOIN leaderboard.gpu_job k
                    USING(submission_id) WHERE k.scope=j.scope AND k.case_id=j.case_id
                    AND k.agent_id=j.agent_id)
                    NULLS FIRST,j.next_poll,j.submission_id
                LIMIT 1 FOR UPDATE OF j SKIP LOCKED""",
                (self.scope,),
            )
            row = cur.fetchone()
            if row is None:
                return None
            sub_id = row["submission_id"]
            request = row["request"]
            hosts = request["hosts"]
            host = row["host"]
            attempt = row["attempt_id"]
            raw_meta = row.get("attempt_receipt")
            attempt_metadata = raw_meta if isinstance(raw_meta, dict) else None
            if row["state"] == "waiting_for_gpu":
                if row["cancel_requested"] or row["queue_deadline"].timestamp() <= time.time():
                    state = "cancelled" if row["cancel_requested"] else "queue_expired"
                    self._publish_state(db, sub_id, state, terminal=True)
                    db.connection.commit()
                    return None
                attempt = str(uuid.uuid4())
                host = hosts[row["host_offset"] % len(hosts)]
                attempt_metadata = None
                cur.execute(
                    """INSERT INTO leaderboard.gpu_attempt(id,submission_id,host,state)
                    VALUES (%s,%s,%s,'claiming')""",
                    (attempt, sub_id, host),
                )
                cur.execute(
                    """UPDATE leaderboard.gpu_job SET attempt_id=%s,host_offset=host_offset+1
                    WHERE submission_id=%s""",
                    (attempt, sub_id),
                )
                self._publish_state(db, sub_id, "claiming")
                action = "claim"
            else:
                timeout_grace = (
                    30.0 if request.get("execution_backend") == "evaluator-http" else 0.0
                )
                over_time = row["acquired_at"] is not None and (
                    time.time()
                    > row["acquired_at"].timestamp()
                    + request["execution_timeout_seconds"]
                    + timeout_grace
                )
                action = "cancel" if row["cancel_requested"] or over_time else "status"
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
        elif state in ("busy", "absent", "contended"):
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

    def _record(self, work: Dispatch, reply: dict) -> None:
        with self.db as db, db.connection.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                """SELECT j.*,a.acquired_at FROM leaderboard.gpu_job j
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
            if state == "unresolved":
                state = "reconciling"
            acquired = reply.get("acquired_at")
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
                k: reply[k]
                for k in ("evaluator_job_id", "job_id")
                if reply.get(k) is not None
            }
            cur.execute(
                """UPDATE leaderboard.gpu_attempt SET state=%s,
                acquired_at=COALESCE(acquired_at,to_timestamp(%s)),
                gpu_uuid=COALESCE(gpu_uuid,%s),gpu_index=COALESCE(gpu_index,%s),
                clock_evidence=COALESCE(%s,clock_evidence),
                receipt=COALESCE(%s,receipt)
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
                (self.interval, sub_id),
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
        with self.db as db:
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
        for host, devices in demand.items():
            try:
                await self.launcher.recheck_bookings(host, devices)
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
            if booking_hosts else None
        )
        try:
            while True:
                try:
                    while len(pending) < 16 and (work := self._take()) is not None:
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
