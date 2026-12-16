# Shared GPU submissions

A board can schedule its logical GPU target across qualified devices or require one reference card. KernelBot admits a ranked submission once, then sends its public and private validation passes to the same host as one attempt. The logical GPU used in the native rankings stays the same. [Launcher and executor configuration](shared-gpu-executor.md)

## Admission and recovery

Apply the yoyo migrations before deploying the API. Set a stable scheduler scope per deployment or campaign when constructing `BackgroundSubmissionManager`. Restarting the manager with the same database, scope and host aliases resumes its accepted work. The trusted launcher freezes the ordered passes, candidate, scoring task, host/device policy and deadlines before the API returns an accepted submission ID. Its optional positive integer `max_outstanding_per_agent` bounds unfinished work for one agent in the scope. Leave it unset to use the deployment's existing admission limits.

The authenticated asynchronous endpoint accepts an optional `Idempotency-Key` header. Reusing the same key for the same owner, source, filename, board, mode and target returns the previously scheduled submission. An incompatible replay receives HTTP 409. Trusted integrations can supply `context.operation_id` and recover their native submission ID using `db.get_scheduled_submission_id(scope, operation_id)`. Application admission checks still apply. The streaming ranked endpoint also returns a submission ID and streams the persisted job. Disconnecting the stream leaves accepted work available through the status endpoint.

| State | What KernelBot does |
| --- | --- |
| `waiting_for_gpu` | Rotates eligible hosts. Waiting submissions get turns by case, agent and queue order. |
| `claiming` | Has committed an attempt and destination. The host checks and locks an eligible card. |
| `running` | Has received the physical host, GPU UUID and local index. Both validation passes use this assignment. |
| `reconciling` | Queries the original host until it proves ownership, a final outcome or a fenced absence. Unresolved work keeps its identity across coordinator restarts. |
| `succeeded` | Has committed the native runs and official score after validation. |
| `failed` | Records an unsuccessful execution or validation. Failed private validation excludes the submission from ranking. |
| `cancelled`, `queue_expired`, `timed_out` | Records operator cancellation, a queue deadline reached before assignment, or an execution timeout. |

The queue deadline is an absolute Unix timestamp. Accepted jobs continue to drain after the board's admission cutoff within their queue policy. The per-attempt execution budget starts at GPU acquisition. `queue_seconds` accumulates capacity wait, including waits between attempts. `gpu_seconds` accumulates time holding a device, including discarded attempts. An authoritative busy, fenced-absent or contended receipt permits a fresh attempt. A lost response requires reconciliation with the original executor. Foreign-work contention discards the timing. The native score and terminal state commit together under the active attempt ID.

## Inspect and cancel

The authenticated owner endpoint `GET /user/submissions/{id}` returns the placement under `job.scheduling`. Administrators can inspect `GET /admin/submissions/{id}` and request cancellation using `POST /admin/submissions/{id}/cancel`. Waiting jobs can cancel immediately. For a dispatched job, the manager keeps checking its executor until execution has stopped.

A dashboard can read `leaderboard.gpu_submission_placement`, joined on `submission_id`, using its existing board access controls. The view contains state, policy, attempt ID, assigned host, physical UUID, local index, wait and GPU seconds, and public clock evidence. Historical submissions have no placement row. Only the trusted scheduler and operator should read `leaderboard.gpu_job` and `leaderboard.gpu_attempt`; their frozen inputs and full receipts can include private validation data.

## Registered private fleets

Apply the private scheduling migration to a fresh run database before registration. The trusted service verifies the database, registration, evaluator and roster. It supplies an admission hook and explicit launcher to `BackgroundSubmissionManager`, sets `scheduler_scope` to the run ID and passes `private_schedule=PrivateSchedule(...)` from `libkernelbot.gpu_scheduler`. The registration ID, schedule revision, judge width, participant count, personal pending allowance, execution timeout and optional maximum submissions are bound together at registration. Reopening the same scope with different settings fails. Ordinary schedulers still use the native daily allowance. Client metadata, routes and service locations cannot select private accounting.

Use `manager.gpu_scheduler.open_competition(cutoff_utc)` once at release, including when no workers submit. A repeated call must supply the identical UTC epoch timestamp. The launcher freezes the verified request and the maximum competition queue deadline at cutoff plus `private_schedule.worst_case` seconds. A setup request uses its bounded test deadline instead. Keep the original request immutable. Each dispatched attempt carries an additional `_grant_authority` entry on its transient request copy. The same authority accompanies recovery, polling and cancellation. The trusted evaluator and physical grant authority must independently verify the registration, revision, operation membership and deadlines.

### Admission

- An exact replay returns the original submission identity even after cutoff. Candidate, purpose, participant, revision and commit mismatches fail.
- The native transaction records acceptance and skips the Pacific daily counter in every private mode. Only an accepted `submit` consumes the run budget. Failures, cancellations and expiry retain the charge. Keep the full native ledger until retirement.
- `capacity(agent_id)` returns the participant's pending operation IDs, count, remaining allowance and remaining submission budget. A null `admissions_left` means unlimited. Native terminal settlement frees the personal place. Queued, claiming, running and uncertain operations all occupy it.
- Definitive private refusals include `personal_limit`, `competition_budget`, `closed` and `invalid`. Recover uncertain replies by the original operation ID before attempting any replacement.

### Dispatch and cutoff

The scheduler reserves at most the registered judge width of physical attempts under a database row lock. It releases the transaction before network I/O. Polling and cancellation continue at saturation. A lost reply, unreachable evaluator or unverified cleanup retains the original claim. Return `deferred` only after proving that a bounded physical wait ended without acquisition. The scheduler renews the wait under a new permit without charging a contention retry or losing FIFO order.

At or after the original cutoff C, `freeze_drain()` returns a durable decision. The dispatcher also freezes it automatically. N counts competition submissions and profiles accepted before C that were still unfinished at C. An empty queue finishes at C. Otherwise, with G registered judge GPUs and execution timeout T in seconds, each physical grant must precede B = C + ceil(N / G) × T. Each grant ends by acquisition plus T and no later than B + T. Before C, every physical handoff ends by C. A single handoff can wait at most 86,400 seconds. Neither a phase change nor a late recovery restarts an execution clock. Report cleanup uncertainty separately until the host confirms settlement.
