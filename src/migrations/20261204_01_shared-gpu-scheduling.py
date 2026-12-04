"""Persist shared-host scheduling and expose a read-only placement projection."""

from yoyo import step

__depends__ = {"20261130_02_display-name-changes"}

steps = [
    step(
        """
CREATE TABLE leaderboard.gpu_job (
    submission_id integer PRIMARY KEY REFERENCES leaderboard.submission(id) ON DELETE CASCADE,
    scope text NOT NULL,
    operation_id text,
    request jsonb NOT NULL,
    scoring_task jsonb NOT NULL,
    mode text NOT NULL,
    runner text NOT NULL,
    placement_policy text NOT NULL,
    case_id text NOT NULL,
    agent_id text NOT NULL,
    state text NOT NULL DEFAULT 'waiting_for_gpu',
    queued_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    wait_since timestamptz DEFAULT clock_timestamp(),
    queue_seconds double precision NOT NULL DEFAULT 0,
    gpu_seconds double precision NOT NULL DEFAULT 0,
    queue_deadline timestamptz NOT NULL,
    next_poll timestamptz DEFAULT clock_timestamp(),
    attempt_id uuid,
    host_offset integer NOT NULL DEFAULT 0,
    cancel_requested boolean NOT NULL DEFAULT false,
    UNIQUE(scope,operation_id)
);
CREATE INDEX gpu_jobs_due ON leaderboard.gpu_job(scope,next_poll) WHERE next_poll IS NOT NULL;
CREATE TABLE leaderboard.gpu_attempt (
    id uuid PRIMARY KEY,
    submission_id integer NOT NULL REFERENCES leaderboard.gpu_job ON DELETE CASCADE,
    host text NOT NULL,
    state text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    acquired_at timestamptz,
    finished_at timestamptz,
    gpu_uuid text,
    gpu_index integer,
    gpu_seconds double precision NOT NULL DEFAULT 0,
    clock_evidence jsonb,
    receipt jsonb
);
CREATE INDEX gpu_attempt_by_submission ON leaderboard.gpu_attempt(submission_id,acquired_at);

CREATE VIEW leaderboard.gpu_submission_placement AS
SELECT j.submission_id,j.state,j.placement_policy,j.attempt_id,
       CASE WHEN a.gpu_uuid IS NOT NULL THEN a.host END AS host,a.gpu_index,a.gpu_uuid,
       j.queue_seconds + COALESCE(GREATEST(0,EXTRACT(epoch FROM clock_timestamp()-j.wait_since)),0) AS queue_seconds,
       j.gpu_seconds + CASE WHEN a.acquired_at IS NOT NULL AND a.finished_at IS NULL
          THEN GREATEST(0,EXTRACT(epoch FROM clock_timestamp()-a.acquired_at)) ELSE 0 END AS gpu_seconds,
       a.clock_evidence
FROM leaderboard.gpu_job j LEFT JOIN leaderboard.gpu_attempt a ON a.id=j.attempt_id;
""",
        """
DROP VIEW leaderboard.gpu_submission_placement;
DROP TABLE leaderboard.gpu_attempt;
DROP TABLE leaderboard.gpu_job;
""",
    )
]
