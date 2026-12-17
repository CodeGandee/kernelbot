"""Keep the current authoring amendment with the single private scheduling window."""

from yoyo import step

__depends__ = {"20261216_01_private-fleet-scheduling"}

steps = [
    step(
        "ALTER TABLE leaderboard.private_gpu_schedule ADD COLUMN deadline_amendment jsonb",
        "ALTER TABLE leaderboard.private_gpu_schedule DROP COLUMN deadline_amendment",
    )
]
