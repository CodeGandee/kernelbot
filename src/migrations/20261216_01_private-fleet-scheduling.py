"""Bind a private GPU scheduler to one policy, cutoff and durable drain decision."""

from yoyo import step

__depends__ = {"20261204_01_shared-gpu-scheduling"}

steps = [
    step(
        """
        CREATE TABLE leaderboard.private_gpu_schedule (
            scope text PRIMARY KEY,
            binding jsonb NOT NULL,
            cutoff_utc double precision,
            drain jsonb
        );

        ALTER TABLE leaderboard.gpu_job
            ADD COLUMN accepted_utc double precision,
            ADD COLUMN terminal_utc double precision;
        ALTER TABLE leaderboard.gpu_attempt ADD COLUMN grant_authority jsonb;

        CREATE INDEX private_gpu_pending ON leaderboard.gpu_job(scope,agent_id)
            WHERE accepted_utc IS NOT NULL AND terminal_utc IS NULL;
        CREATE INDEX private_gpu_charges ON leaderboard.gpu_job(scope)
            WHERE accepted_utc IS NOT NULL AND request->>'purpose'='submit';
        """,
        """
        DROP INDEX leaderboard.private_gpu_pending, leaderboard.private_gpu_charges;
        ALTER TABLE leaderboard.gpu_attempt DROP COLUMN grant_authority;
        ALTER TABLE leaderboard.gpu_job DROP COLUMN accepted_utc, DROP COLUMN terminal_utc;
        DROP TABLE leaderboard.private_gpu_schedule;
        """,
    )
]
