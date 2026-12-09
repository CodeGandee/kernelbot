"""Durable local policy and ownership for shared GPU bookings."""

from __future__ import annotations

import contextlib
import dataclasses
import fcntl
import json
import os
import secrets
import sqlite3
import stat
import time
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from libkernelbot.gpu_idle_vram import IdleSignalMode, IdleVramOwner

BookingState = Literal["booked", "evaluating", "recovering", "draining"]
_MAX_BOOKINGS = 2
_BOOT_ID = Path("/proc/sys/kernel/random/boot_id")
_SCHEMA = """
BEGIN IMMEDIATE;
CREATE TABLE policies (
    revision INTEGER PRIMARY KEY,
    created_at REAL NOT NULL,
    settings TEXT NOT NULL
);
CREATE TABLE policy_state (
    id INTEGER PRIMARY KEY CHECK (id=1),
    desired_revision INTEGER REFERENCES policies,
    applied_revision INTEGER REFERENCES policies,
    last_recheck_at REAL,
    published_boot TEXT
);
INSERT INTO policy_state(id) VALUES (1);
CREATE TABLE bookings (
    gpu_uuid TEXT PRIMARY KEY,
    generation TEXT NOT NULL,
    boot_id TEXT NOT NULL,
    state TEXT NOT NULL,
    owner TEXT,
    attempt_id TEXT,
    reason TEXT
);
CREATE TABLE published_bookings (
    gpu_uuid TEXT PRIMARY KEY,
    state TEXT NOT NULL
);
COMMIT;
"""


@dataclasses.dataclass(frozen=True)
class BookingPolicy:
    """Resolved immutable booking policy at a particular revision.

    Attributes
    ----------
    revision
        Durable version of the policy.
    limit
        Maximum number of GPU bookings.
    eligible_gpu_uuids
        Physical GPU UUIDs allowed by this policy.
    idle_retention
        Whether to keep an idle reservation after work drains.
    idle_vram_mib
        Size of the worker's VRAM allocation in MiB.
    idle_signal_mode
        Whether the worker holds VRAM alone or also runs periodic SM pulses.
    """

    revision: int
    limit: int
    eligible_gpu_uuids: list[str]
    idle_retention: Literal["keep", "release"]
    idle_vram_mib: int
    idle_signal_mode: IdleSignalMode = "vram"


@dataclasses.dataclass(frozen=True)
class Booking:
    """Ownership of one physical GPU until its exit is verified."""

    gpu_uuid: str
    generation: str
    boot_id: str
    state: BookingState
    owner: IdleVramOwner | None = None
    attempt_id: str | None = None
    reason: str | None = None


class PolicyConflict(ValueError):
    """The expected revision did not match durable desired policy."""


class BookingRegistry:
    """Own one registry for an executor's shared physical GPU lock namespace.

    Parameters
    ----------
    lock_dir
        Trusted common directory used by all local GPU claimants.
    qualified
        Physical UUIDs the executor is permitted to book.
    """

    def __init__(self, lock_dir: Path, qualified: Sequence[str]) -> None:
        parent = lock_dir.stat()
        if parent.st_uid not in {0, os.geteuid()} or parent.st_mode & 0o022:
            raise PermissionError(f"Untrusted shared GPU lock directory: {lock_dir}")
        self.root = lock_dir / "kernelbot-bookings"
        self.path = self.root / "registry.sqlite3"
        self.qualified = frozenset(qualified)
        self.boot_id = _BOOT_ID.read_text().strip()
        try:
            self.root.mkdir(mode=0o700)
        except FileExistsError:
            self._check(self.root, stat.S_ISDIR, 0o700)
            self._check(self.path, stat.S_ISREG, 0o600)
        else:
            fd = os.open(
                self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600
            )
            os.close(fd)
            with self._db() as db:
                db.executescript(_SCHEMA)

    @staticmethod
    def _check(path: Path, kind: Callable[[int], bool], mode: int) -> None:
        info = path.lstat()
        if (
            not kind(info.st_mode)
            or info.st_uid != os.geteuid()
            or stat.S_IMODE(info.st_mode) != mode
        ):
            raise PermissionError(f"Untrusted GPU booking authority path: {path}")

    @contextlib.contextmanager
    def _db(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        self._check(self.root, stat.S_ISDIR, 0o700)
        self._check(self.path, stat.S_ISREG, 0o600)
        with contextlib.closing(sqlite3.connect(f"{self.path.as_uri()}?mode=rw", uri=True)) as db:
            db.row_factory = sqlite3.Row
            with db:
                db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                yield db

    @contextlib.contextmanager
    def gate(self, *, exclusive: bool) -> Iterator[bool]:
        """Serialize rechecks against ranked claim preparation without blocking."""
        self._check(self.root, stat.S_ISDIR, 0o700)
        fd = os.open(
            self.root / "recheck.lock",
            os.O_CREAT | os.O_RDONLY | os.O_NOFOLLOW,
            0o600,
        )
        with os.fdopen(fd, "rb"):
            mode = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
            try:
                fcntl.flock(fd, mode | fcntl.LOCK_NB)
            except BlockingIOError:
                yield False
            else:
                yield True

    @staticmethod
    def _policy(
        db: sqlite3.Connection, which: Literal["desired", "applied"],
    ) -> BookingPolicy | None:
        row = db.execute(
            f"SELECT revision, settings FROM policies JOIN policy_state "
            f"ON policies.revision=policy_state.{which}_revision WHERE policy_state.id=1"
        ).fetchone()
        return BookingPolicy(row["revision"], **json.loads(row["settings"])) if row else None

    def desired(self) -> BookingPolicy | None:
        """Get the latest committed policy, including changes pending recheck."""
        with self._db() as db:
            return self._policy(db, "desired")

    def applied(self) -> BookingPolicy | None:
        """Get the applied policy after this boot's first completed recheck."""
        with self._db() as db:
            row = db.execute("SELECT published_boot FROM policy_state WHERE id=1").fetchone()
            if row[0] != self.boot_id:
                return None
            return self._policy(db, "applied")

    @classmethod
    def _describe_policy(cls, db: sqlite3.Connection) -> dict[str, Any]:
        state = db.execute("SELECT * FROM policy_state WHERE id=1").fetchone()
        desired = cls._policy(db, "desired")
        applied = cls._policy(db, "applied")
        return {
            "desired": dataclasses.asdict(desired) if desired else None,
            "applied": dataclasses.asdict(applied) if applied else None,
            "desired_revision": state["desired_revision"],
            "applied_revision": state["applied_revision"],
            "last_recheck_at": state["last_recheck_at"],
        }

    def describe_policy(self) -> dict[str, Any]:
        """Return a consistent admin view of both policy revisions."""
        with self._db() as db:
            return self._describe_policy(db)

    def stage(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Validate and conditionally persist a complete desired policy."""
        expected, settings = self._policy_settings(payload)
        with self._db(write=True) as db:
            current = self._policy(db, "desired")
            if expected != (current.revision if current else None):
                raise PolicyConflict("Desired GPU booking policy revision changed")
            if current is None or dataclasses.asdict(current) != {**settings, "revision": expected}:
                revision = db.execute(
                    "INSERT INTO policies(created_at, settings) VALUES (?, ?)",
                    (time.time(), json.dumps(settings)),
                ).lastrowid
                db.execute("UPDATE policy_state SET desired_revision=? WHERE id=1", (revision,))
            return self._describe_policy(db)

    def _policy_settings(self, payload: dict[str, Any]) -> tuple[int | None, dict[str, Any]]:
        if not {"expected_revision", "limit", "eligible_gpu_uuids"} <= payload.keys():
            raise ValueError("expected_revision, limit, and eligible_gpu_uuids are required")
        if payload.keys() - {
            "expected_revision", "limit", "eligible_gpu_uuids", "idle_retention", "idle_vram_mib",
            "idle_signal_mode",
        }:
            raise ValueError("Unknown GPU booking policy fields")
        expected = payload["expected_revision"]
        limit = payload["limit"]
        eligible = payload["eligible_gpu_uuids"]
        retention = payload.get("idle_retention", "keep")
        mib = payload.get("idle_vram_mib", 512)
        mode = payload.get("idle_signal_mode", "vram")
        if expected is not None and (type(expected) is not int or expected < 1):
            raise ValueError("Expected revision must be null or a positive integer")
        if type(limit) is not int or not 0 <= limit <= _MAX_BOOKINGS:
            raise ValueError("Booking limit must be an integer from zero to two")
        if (
            not isinstance(eligible, list)
            or not all(isinstance(item, str) and item in self.qualified for item in eligible)
            or len(set(eligible)) != len(eligible)
        ):
            raise ValueError("Eligible UUIDs must be unique qualified physical GPUs")
        if retention not in ("keep", "release"):
            raise ValueError("Idle retention must be keep or release")
        if type(mib) is not int or not 0 < mib < 2**43:
            raise ValueError("Idle VRAM must be a positive MiB amount representable in bytes")
        if mode not in ("vram", "vram_and_sm_pulse"):
            raise ValueError("Idle signal mode must be vram or vram_and_sm_pulse")
        return expected, {
            "limit": limit,
            "eligible_gpu_uuids": eligible,
            "idle_retention": retention,
            "idle_vram_mib": mib,
            "idle_signal_mode": mode,
        }

    @staticmethod
    def _booking(row: sqlite3.Row) -> Booking:
        fields = dict(row)
        fields["owner"] = json.loads(row["owner"]) if row["owner"] is not None else None
        return Booking(**fields)

    def list_bookings(self) -> list[Booking]:
        """Return all protected ownership, including pending transitions."""
        with self._db() as db:
            rows = db.execute("SELECT * FROM bookings ORDER BY rowid")
            return [self._booking(row) for row in rows]

    def get(self, gpu_uuid: str) -> Booking | None:
        """Return current private ownership for a physical UUID."""
        with self._db() as db:
            row = db.execute("SELECT * FROM bookings WHERE gpu_uuid=?", (gpu_uuid,)).fetchone()
            return self._booking(row) if row else None

    def reserve(self, gpu_uuid: str, policy: BookingPolicy) -> Booking | None:
        """Reserve one freshly checked UUID while holding its physical GPU lock."""
        if gpu_uuid not in self.qualified or gpu_uuid not in policy.eligible_gpu_uuids:
            return None
        with self._db(write=True) as db:
            existing = db.execute(
                "SELECT * FROM bookings WHERE gpu_uuid=?", (gpu_uuid,)
            ).fetchone()
            if existing:
                return self._booking(existing)
            if db.execute("SELECT count(*) FROM bookings").fetchone()[0] >= min(
                policy.limit, _MAX_BOOKINGS
            ):
                return None
            booking = Booking(gpu_uuid, secrets.token_hex(16), self.boot_id, "recovering")
            db.execute(
                "INSERT INTO bookings(gpu_uuid, generation, boot_id, state) VALUES (?, ?, ?, ?)",
                (booking.gpu_uuid, booking.generation, booking.boot_id, booking.state),
            )
            return booking

    def save(self, booking: Booking, *, publish: bool = False) -> None:
        """Persist a transition for the same generation under the physical lock."""
        with self._db(write=True) as db:
            if db.execute(
                "UPDATE bookings SET boot_id=?, state=?, owner=?, attempt_id=?, reason=? "
                "WHERE gpu_uuid=? AND generation=?",
                (
                    booking.boot_id, booking.state,
                    json.dumps(booking.owner) if booking.owner is not None else None,
                    booking.attempt_id, booking.reason, booking.gpu_uuid, booking.generation,
                ),
            ).rowcount != 1:
                raise RuntimeError("GPU booking generation changed")
            if publish:
                db.execute(
                    "UPDATE published_bookings SET state=? WHERE gpu_uuid=?",
                    (booking.state, booking.gpu_uuid),
                )

    def publish(self, policy: BookingPolicy, releases: Sequence[Booking] = ()) -> None:
        """Publish a recheck and its verified releases in one transaction."""
        with self._db(write=True) as db:
            self._delete_drained(db, releases)
            db.execute("DELETE FROM published_bookings")
            db.execute("INSERT INTO published_bookings SELECT gpu_uuid, state FROM bookings")
            db.execute(
                "UPDATE policy_state SET applied_revision=?, last_recheck_at=?, published_boot=? "
                "WHERE id=1",
                (policy.revision, time.time(), self.boot_id),
            )

    def release_drained(self, releases: Sequence[Booking]) -> None:
        """Free verified slots under the physical locks before booking replacements."""
        with self._db(write=True) as db:
            self._delete_drained(db, releases)

    @staticmethod
    def _delete_drained(db: sqlite3.Connection, releases: Sequence[Booking]) -> None:
        db.executemany(
            "DELETE FROM bookings WHERE gpu_uuid=? AND generation=? "
            "AND owner IS NULL AND attempt_id IS NULL AND state='draining'",
            [(booking.gpu_uuid, booking.generation) for booking in releases],
        )

    def snapshot(self) -> dict[str, Any] | None:
        """Read the current public snapshot without changing local ownership."""
        with self._db() as db:
            state = db.execute("SELECT published_boot FROM policy_state WHERE id=1").fetchone()
            policy = self._policy(db, "applied")
            if policy is None or state[0] != self.boot_id:
                return None
            # A recheck can crash after reserving a card or starting an idle
            # process. An older view must not report that UUID as available.
            if db.execute(
                "SELECT 1 FROM bookings b LEFT JOIN published_bookings p USING(gpu_uuid) "
                "WHERE p.gpu_uuid IS NULL OR p.state != b.state "
                "UNION ALL SELECT 1 FROM published_bookings p LEFT JOIN bookings b USING(gpu_uuid) "
                "WHERE b.gpu_uuid IS NULL LIMIT 1"
            ).fetchone():
                return None
            return {
                "limit": policy.limit,
                "revision": policy.revision,
                "observed_at": time.time(),
                "bookings": [
                    dict(row) for row in db.execute(
                        "SELECT gpu_uuid, state FROM published_bookings ORDER BY gpu_uuid"
                    )
                ],
            }
