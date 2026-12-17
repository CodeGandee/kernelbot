"""Trusted fleet accounting and cutoff authority for the native GPU queue."""

import hashlib
import math
from dataclasses import asdict, dataclass
from typing import Any

from psycopg2.extras import Json

from libkernelbot.consts import SubmissionMode
from libkernelbot.utils import KernelBotError

_PURPOSES = {
    "admin-test": SubmissionMode.LEADERBOARD,
    "interface-test": SubmissionMode.TEST,
    "profile": SubmissionMode.PROFILE,
    "submit": SubmissionMode.LEADERBOARD,
}
_SETUP = {"admin-test", "interface-test"}


@dataclass(frozen=True)
class PrivateSchedule:
    """Verified private deployment settings supplied by the trusted integration.

    Parameters
    ----------
    registration_id, schedule_revision : str
        Registration and immutable scheduling policy identities.
    judge_width, max_pending_per_agent, execution_timeout_seconds, participant_count : int
        Configured judge GPU count, personal allowance, execution budget and roster size.
    max_submissions : int or None
        Optional competition budget counting accepted submissions for the run.
    """

    registration_id: str
    schedule_revision: str
    judge_width: int
    max_pending_per_agent: int
    execution_timeout_seconds: int
    participant_count: int
    max_submissions: int | None = None

    def __post_init__(self) -> None:
        for value in (self.registration_id, self.schedule_revision):
            if not isinstance(value, str) or not value.strip():
                raise ValueError("A verified registration and schedule revision are required")
        for name, value in asdict(self).items():
            if name in ("registration_id", "schedule_revision") or (
                name == "max_submissions" and value is None
            ):
                continue
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")

    def _duration(self, unfinished: int) -> int:
        return (
            (unfinished + self.judge_width - 1) // self.judge_width
        ) * self.execution_timeout_seconds

    @property
    def worst_case(self) -> int:
        """Return maximum grant time beyond the cutoff, in seconds."""
        return self._duration(self.participant_count * self.max_pending_per_agent)


def _timestamp(value: Any) -> float:
    if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
        raise ValueError("Expected a finite UTC timestamp")
    return float(value)


@dataclass
class _Window:
    """One transaction's view of a locked registration."""

    scope: str
    policy: PrivateSchedule
    cutoff: float | None
    drain: dict | None
    amendment: dict | None

    @classmethod
    def lock(
        cls, db: Any, scope: str, policy: PrivateSchedule, *, register: bool = False
    ) -> "_Window":
        """Serialize admission, final disposition, cutoff and claim reservations per run."""
        if register:
            db.cursor.execute(
                """INSERT INTO leaderboard.private_gpu_schedule(scope,binding)
                   SELECT %s,%s WHERE NOT EXISTS (
                       SELECT FROM leaderboard.gpu_job WHERE scope=%s)
                   ON CONFLICT DO NOTHING""",
                (scope, Json(asdict(policy)), scope),
            )
        db.cursor.execute(
            """SELECT cutoff_utc,drain,deadline_amendment FROM leaderboard.private_gpu_schedule
               WHERE scope=%s AND binding=%s FOR UPDATE""",
            (scope, Json(asdict(policy))),
        )
        row = db.cursor.fetchone()
        if not row:
            raise ValueError("Missing or inconsistent private GPU schedule")
        return cls(scope, policy, *row)

    def open(self, db: Any, cutoff: float) -> None:
        """Fix the original competition cutoff, including for an empty run."""
        cutoff = _timestamp(cutoff)
        if self.cutoff is not None and self.cutoff != cutoff:
            raise ValueError("Cannot replace the original authoring cutoff")
        if cutoff + self.policy.worst_case + self.policy.execution_timeout_seconds >= 253402300800:
            raise ValueError("Private schedule exceeds UTC timestamp range")
        db.cursor.execute(
            "UPDATE leaderboard.private_gpu_schedule SET cutoff_utc=%s WHERE scope=%s",
            (cutoff, self.scope),
        )

    def amend(self, db: Any, change: dict, boards: list[str], now: float) -> None:
        """Revise the live window under the same scope lock as acceptance and drain."""
        if set(change) != {"wave_id", "revision", "previous_cutoff", "cutoff"}:
            raise ValueError("Unexpected deadline fields")
        cutoff = _timestamp(change["cutoff"])
        previous = _timestamp(change["previous_cutoff"])
        revision = change["revision"]
        wave = change["wave_id"]
        if (
            type(revision) is not int
            or revision < 1
            or not isinstance(wave, str)
            or not wave.strip()
            or not boards
            or len(boards) != len(set(boards))
            or cutoff + self.policy.worst_case + self.policy.execution_timeout_seconds
            >= 253402300800
        ):
            raise ValueError("Invalid private deadline amendment")
        if self.amendment == change and self.cutoff == cutoff:
            return
        if (
            previous != self.cutoff
            or cutoff == previous
            or now >= min(previous, cutoff)
            or self.drain is not None
            or revision != (self.amendment["revision"] + 1 if self.amendment else 1)
            or (self.amendment and self.amendment["wave_id"] != wave)
        ):
            raise ValueError("Stale or closed authoring window")
        # Request JSON and attempt grants are evidence of the original decision.
        # Only the mutable queue horizon follows the new competition cutoff.
        db.cursor.execute(
            """UPDATE leaderboard.gpu_job SET queue_deadline=to_timestamp(%s)
               WHERE scope=%s AND accepted_utc IS NOT NULL AND terminal_utc IS NULL
                AND request->>'purpose' IN ('submit','profile')""",
            (cutoff + self.policy.worst_case, self.scope),
        )
        db.cursor.execute(
            "UPDATE leaderboard.leaderboard SET deadline=to_timestamp(%s) WHERE name=ANY(%s)",
            (cutoff, boards),
        )
        if db.cursor.rowcount != len(boards):
            raise ValueError("Missing registered leaderboard")
        db.cursor.execute(
            """UPDATE leaderboard.private_gpu_schedule SET cutoff_utc=%s,deadline_amendment=%s
               WHERE scope=%s""",
            (cutoff, Json(change), self.scope),
        )

    def capacity(self, db: Any, agent: str) -> dict:
        """Return only this participant's pending IDs and the shared competition balance."""
        db.cursor.execute(
            """SELECT operation_id FROM leaderboard.gpu_job
               WHERE scope=%s AND agent_id=%s AND accepted_utc IS NOT NULL AND terminal_utc IS NULL
               ORDER BY submission_id""",
            (self.scope, agent),
        )
        pending = [row[0] for row in db.cursor.fetchall()]
        left = self.policy.max_submissions
        if left is not None:
            db.cursor.execute(
                """SELECT count(*) FROM leaderboard.gpu_job
                   WHERE scope=%s AND accepted_utc IS NOT NULL AND request->>'purpose'='submit'""",
                (self.scope,),
            )
            left -= db.cursor.fetchone()[0]
        return {
            "pending": len(pending),
            "pending_ids": pending,
            "pending_left": self.policy.max_pending_per_agent - len(pending),
            "admissions_left": left,
        }

    def validate(self, request: dict, op: str, mode: SubmissionMode, code: str) -> None:
        """Require the frozen launcher binding. Request metadata never grants an exemption."""
        kind = request.get("purpose")
        if (
            not op
            or request.get("operation_id") != op
            or request.get("run_id") != self.scope
            or request.get("registration_id") != self.policy.registration_id
            or request.get("schedule_revision") != self.policy.schedule_revision
            or not isinstance(kind, str)
            or _PURPOSES.get(kind) != mode
            or not request.get("agent_id")
            or not request.get("commit_sha")
            or request.get("candidate_sha256") != hashlib.sha256(code.encode()).hexdigest()
            or "_grant_authority" in request
        ):
            raise KernelBotError("invalid", code=400)
        deadline = _timestamp(request.get("deadline"))
        timeout = _timestamp(request.get("execution_timeout_seconds"))
        if kind in _SETUP:
            if (
                request["queue_deadline"] != deadline
                or timeout > self.policy.execution_timeout_seconds
            ):
                raise KernelBotError("invalid", code=400)
        elif (
            deadline != self.cutoff
            or timeout != self.policy.execution_timeout_seconds
            or request["queue_deadline"] != deadline + self.policy.worst_case
        ):
            raise KernelBotError("invalid", code=400)

    def admit(self, db: Any, request: dict, now: float) -> None:
        """Check the personal and cumulative allowances in the native insertion transaction."""
        if now >= request["deadline"] or (
            request["purpose"] not in _SETUP and self.drain is not None
        ):
            raise KernelBotError("closed", code=409)
        balance = self.capacity(db, request["agent_id"])
        if balance["pending_left"] <= 0:
            raise KernelBotError("personal_limit", code=429)
        if request["purpose"] == "submit" and balance["admissions_left"] == 0:
            raise KernelBotError("competition_budget", code=429)

    def freeze(self, db: Any, now: float) -> dict | None:
        """Reconstruct the half-open authoring window even after a delayed restart."""
        if self.drain is not None or self.cutoff is None or now < self.cutoff:
            return self.drain
        db.cursor.execute(
            """SELECT operation_id FROM leaderboard.gpu_job
               WHERE scope=%s AND request->>'purpose' IN ('submit','profile')
                 AND accepted_utc < %s AND (terminal_utc IS NULL OR terminal_utc >= %s)
               ORDER BY submission_id""",
            (self.scope, self.cutoff, self.cutoff),
        )
        members = [row[0] for row in db.cursor.fetchall()]
        policy = self.policy
        if len(members) > policy.participant_count * policy.max_pending_per_agent:
            raise ValueError("Unfinished work exceeds the registered roster")
        boundary = self.cutoff + policy._duration(len(members))
        self.drain = {
            "run_id": self.scope,
            "registration_id": policy.registration_id,
            "schedule_revision": policy.schedule_revision,
            "cutoff_utc": self.cutoff,
            "unfinished_count": len(members),
            "operation_ids": members,
            "judge_width": policy.judge_width,
            "execution_timeout_seconds": policy.execution_timeout_seconds,
            "grant_before_utc": boundary,
            "execution_end_utc": boundary + policy.execution_timeout_seconds
            if members
            else boundary,
        }
        db.cursor.execute(
            "UPDATE leaderboard.private_gpu_schedule SET drain=%s WHERE scope=%s",
            (Json(self.drain), self.scope),
        )
        return self.drain

    def authority(self, request: dict, now: float) -> dict:
        """Create a per-attempt handoff without changing the frozen request."""
        deadline = request["deadline"] if request["purpose"] in _SETUP else self.cutoff
        if deadline is None:
            raise ValueError("No open competition")
        if request["purpose"] in _SETUP:
            phase, grant, end, drain = "setup", deadline, deadline, None
        elif self.drain is None:
            phase, grant, end, drain = (
                "authoring",
                deadline,
                deadline + self.policy.execution_timeout_seconds,
                None,
            )
        else:
            drain = self.drain
            if request["operation_id"] not in drain["operation_ids"]:
                raise ValueError("Unverified operation outside the frozen drain")
            phase, grant, end = "drain", drain["grant_before_utc"], drain["execution_end_utc"]
        return {
            "phase": phase,
            "deadline_revision": self.amendment["revision"]
            if self.amendment and phase != "setup"
            else 0,
            "schedule_revision": self.policy.schedule_revision,
            "cutoff_utc": float(deadline),
            "grant_before_utc": float(grant),
            "execution_end_utc": float(end),
            "acquire_before_utc": min(now + 86400.0, grant),
            "drain": drain,
        }
