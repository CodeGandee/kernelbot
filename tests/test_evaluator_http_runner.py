"""Unit and integration tests for EvaluatorHttpClient, EvaluatorHttpRunner, and campaign wiring."""

from __future__ import annotations

import ast
import asyncio
import http.server
import importlib.util
import json
import os
import socketserver
import threading
import urllib.parse
from pathlib import Path
from typing import Any, Self
from unittest.mock import Mock

import pytest
import yaml
from libkernelbot.consts import Language, SubmissionMode, register_gpu
from libkernelbot.evaluator_http import (
    EXECUTION_BACKEND_EVALUATOR_HTTP,
    EvaluatorContractMismatchError,
    EvaluatorHttpClient,
    EvaluatorHttpConfig,
    EvaluatorHttpRunner,
    EvaluatorUnavailableError,
    classify_evaluation_outcome,
    evaluator_http_config_from_env,
    receipt_to_full_results,
    register_evaluator_http_runner,
    sol_score_provider,
)
from libkernelbot.gpu_scheduler import Dispatch, DurableGpuScheduler
from libkernelbot.submission import ProcessedSubmissionRequest, compute_score
from libkernelbot.task import LeaderboardTask, PythonTaskData

REPO_ROOT = Path(__file__).resolve().parents[4]
COMPOSE_CAMPAIGN_PATH = REPO_ROOT / "dockers/kernel-team/compose.campaign.yaml"
CAMPAIGN_API_PATH = REPO_ROOT / "dockers/kernel-team/campaign_api.py"
EVALUATOR_HTTP_PATH = Path(__file__).resolve().parents[1] / "src/libkernelbot/evaluator_http.py"

CONTRACT_SHA = "a" * 64
CONFIG_SHA = "b" * 64
GPU_UUID = "GPU-aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"


def make_receipt(**overrides: Any) -> dict[str, Any]:
    """Build a realistic EvaluationReceipt payload matching evaluator-service."""
    base: dict[str, Any] = {
        "mode": "official-strict",
        "preset": "sol_b200_official_strict",
        "config_source": "preset:sol_b200_official_strict",
        "overrides": [],
        "config_sha256": CONFIG_SHA,
        "scoring_contract_sha256": CONTRACT_SHA,
        "deviations": [],
        "candidate_sha256": "c" * 64,
        "task_id": "v04_001",
        "host": "b200-aws-2",
        "gpu_uuid": GPU_UUID,
        "gpu_index": 2,
        "driver_version": "570.124.06",
        "image": "sol-execbench:pinned",
        "runtime_lock_sha256": "d" * 64,
        "anchors_sha256": "e" * 64,
        "job_dir": "/tmp/eval-job",
        "passed": True,
        "score": 1.425,
        "mean_sol_score": 1.425,
        "mean_reference_speedup": 2.1,
        "geometric_reference_speedup": 2.05,
        "workload_us": {"wl-0": 12.5, "wl-1": 25.0},
        "audit": [{"uuid": "wl-0", "passed": True}],
        "returncode": 0,
        "cancelled_or_timed_out": False,
        "clock_evidence": {
            "requested_mhz": 1500,
            "observed_mhz": [1500, 1500],
            "active_samples": 12,
            "compliant": True,
        },
        "telemetry_summary": {"peak_temp_c": 64},
        "clock_restored": True,
        "clock_restore_policy": "driver_default",
        "cleanup_uncertain": False,
        "profile_report": None,
        "counters_csv": None,
        "profiler_uid": None,
        "clock_control": None,
        "elapsed_seconds": 4.2,
        "gpu_seconds": 3.5,
        "queue_seconds": 0.4,
        "failure_kind": None,
        "retryable": None,
        "correlation_id": None,
        "public_error": None,
        "internal_error": None,
        "run_quality": "good",
        "contention_events": [],
        "post_contention_action": None,
        "attempts": [],
    }
    base.update(overrides)
    return base


class _FakeEvaluatorHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    service: FakeEvaluatorService

    def log_message(self, format: str, *args: object) -> None:
        del format, args

    def _send_json(self, code: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict[str, Any] | None:
        length = int(self.headers.get("Content-Length") or "0")
        if length <= 0:
            return None
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8")) if raw else None

    def _maybe_fault(self, method: str, path: str, body: dict[str, Any] | None) -> bool:
        with self.service.lock:
            self.service.requests.append((method, path, body))
            if self.service.drop_connection_remaining > 0:
                self.service.drop_connection_remaining -= 1
                self.connection.close()
                return True
            if self.service.transient_503_remaining > 0:
                self.service.transient_503_remaining -= 1
                self._send_json(503, {"error": "temporarily busy"})
                return True
        return False

    def do_GET(self) -> None:
        if self._maybe_fault("GET", self.path, None):
            return
        code, payload = self.service.handle_get(self.path)
        self._send_json(code, payload)

    def do_POST(self) -> None:
        body = self._read_json()
        if self._maybe_fault("POST", self.path, body):
            return
        code, payload = self.service.handle_post(self.path, body)
        self._send_json(code, payload)


class _ThreadingUnixHTTPServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True
    allow_reuse_address = True


class FakeEvaluatorService:
    """In-process fake evaluator-service speaking the exact HTTP/1.1-over-UDS contract."""

    def __init__(self, socket_path: Path) -> None:
        self.socket_path = socket_path
        self.lock = threading.Lock()
        self.contract_sha = CONTRACT_SHA
        self.config_sha = CONFIG_SHA
        self.health_status = "ok"
        self.transient_503_remaining = 0
        self.drop_connection_remaining = 0
        self.requests: list[tuple[str, str, dict[str, Any] | None]] = []
        self.jobs_by_id: dict[str, dict[str, Any]] = {}
        self.eval_id_by_job_id: dict[str, str] = {}
        self.next_seq = 1
        self.submit_handler: Any = None
        self.cancel_handler: Any = None
        self._server: _ThreadingUnixHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def handle_get(self, path: str) -> tuple[int, dict[str, Any]]:
        if path == "/v1/health":
            return (
                200,
                {
                    "service": "rsi-eval",
                    "version": "0.1.0",
                    "run_id": "test-run",
                    "status": self.health_status,
                    "pid": os.getpid(),
                },
            )
        if path.startswith("/v1/evaluations/"):
            eval_id = urllib.parse.unquote(path.removeprefix("/v1/evaluations/"))
            with self.lock:
                job = self.jobs_by_id.get(eval_id)
                if job is None:
                    return 404, {"error": "evaluation not found"}
                return (
                    200,
                    {
                        "evaluation_id": job["evaluation_id"],
                        "job_id": job["job_id"],
                        "status": job["status"],
                        "receipt": job.get("receipt"),
                        "error": job.get("error"),
                    },
                )
        return 404, {"error": "not found"}

    def _handle_preview(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        preset = body["preset"]
        mode = (
            "diagnostic"
            if "diagnostic" in preset
            else "profile"
            if "profile" in preset
            else "official-strict"
        )
        return (
            200,
            {
                "preset": preset,
                "mode": mode,
                "scoring_contract_sha256": self.contract_sha,
                "config_sha256": self.config_sha,
                "deviations": [],
                "config": {"preset": preset, "overrides": body.get("overrides", [])},
            },
        )

    def _handle_submit(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        expected = body.get("expected_scoring_contract_sha256")
        if expected is not None and expected != self.contract_sha:
            return 409, {"error": "scoring_contract_sha256 mismatch"}
        job_id = body["job_id"]
        with self.lock:
            existing_id = self.eval_id_by_job_id.get(job_id)
            if existing_id is not None:
                job = self.jobs_by_id[existing_id]
                code = 200 if body.get("wait") or job["status"] == "completed" else 202
                return (
                    code,
                    {
                        "evaluation_id": job["evaluation_id"],
                        "job_id": job["job_id"],
                        "status": job["status"],
                        "receipt": job.get("receipt"),
                    },
                )
            eval_id = f"eval-{self.next_seq}"
            self.next_seq += 1
            job = {
                "evaluation_id": eval_id,
                "job_id": job_id,
                "status": "queued",
                "receipt": None,
                "error": None,
                "request": body,
            }
            if self.submit_handler is not None:
                self.submit_handler(job, body)
            self.jobs_by_id[eval_id] = job
            self.eval_id_by_job_id[job_id] = eval_id
            code = 200 if body.get("wait") else 202
            return (
                code,
                {
                    "evaluation_id": job["evaluation_id"],
                    "job_id": job["job_id"],
                    "status": job["status"],
                    "receipt": job.get("receipt"),
                },
            )

    def _handle_cancel(self, path: str) -> tuple[int, dict[str, Any]]:
        raw_id = path.removeprefix("/v1/evaluations/").removesuffix("/cancel")
        eval_id = urllib.parse.unquote(raw_id)
        with self.lock:
            job = self.jobs_by_id.get(eval_id)
            if job is None:
                return 404, {"error": "evaluation not found"}
            if self.cancel_handler is not None:
                self.cancel_handler(job)
            elif job["status"] in {"queued", "running"}:
                job["status"] = "cancelled"
            return 200, {"evaluation_id": eval_id, "status": job["status"]}

    def handle_post(self, path: str, body: dict[str, Any] | None) -> tuple[int, dict[str, Any]]:
        if path == "/v1/preview":
            assert body is not None
            return self._handle_preview(body)
        if path == "/v1/evaluations":
            assert body is not None
            return self._handle_submit(body)
        if path.startswith("/v1/evaluations/") and path.endswith("/cancel"):
            return self._handle_cancel(path)
        return 404, {"error": "not found"}

    def start(self) -> None:
        handler_cls = type(
            "_BoundFakeEvaluatorHandler", (_FakeEvaluatorHandler,), {"service": self}
        )
        self._server = _ThreadingUnixHTTPServer(str(self.socket_path), handler_cls)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None
        self.socket_path.unlink(missing_ok=True)


class _StubSchedulerDB:
    """In-memory DB double exercising DurableGpuScheduler._record without Docker."""

    def __init__(self, gpu_name: str, task_dict: dict[str, Any]) -> None:
        self.url = "postgresql://unused"
        self.ssl_mode = "disable"
        self._gpu_name = gpu_name
        self._task_dict = task_dict
        self._last_query = ""
        self.contended_count = 0
        self.published: list[tuple[int, str, bool, str | None]] = []
        self.created_runs: list[tuple[str, bool, float | None]] = []
        self.attempt_receipts: list[Any] = []
        self.requeued = 0
        self.cursor = self
        self.connection = type(
            "Conn", (), {"cursor": lambda _s, **_kw: self, "commit": lambda _s: None}
        )()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        pass

    def execute(self, query: str, params: tuple[Any, ...] = ()) -> None:
        self._last_query = query
        if "UPDATE leaderboard.gpu_job SET attempt_id=NULL" in query:
            self.requeued += 1
        if "UPDATE leaderboard.gpu_attempt SET state=%s" in query:
            self.attempt_receipts.append(params[5])

    def fetchone(self) -> dict[str, Any]:
        if "SELECT count(*) AS cnt" in self._last_query:
            return {"cnt": self.contended_count}
        return {
            "submission_id": 10,
            "mode": SubmissionMode.LEADERBOARD.value,
            "runner": self._gpu_name,
            "scoring_task": self._task_dict,
            "acquired_at": None,
            "cancel_requested": False,
            "request": {
                "execution_backend": EXECUTION_BACKEND_EVALUATOR_HTTP,
                "max_retryable_attempts": 2,
            },
        }

    def upsert_submission_job_status(
        self, sub_id: int, state: str, error: str | None, ts: Any, *, commit: bool = False
    ) -> None:
        del ts, commit
        terminal = state in {"succeeded", "failed", "timed_out", "cancelled"}
        self.published.append((sub_id, state, terminal, error))

    def create_submission_run(
        self,
        sub_id: int,
        start: Any,
        end: Any,
        name: str,
        secret: bool,
        runner_name: str,
        score: float | None,
        compilation: Any,
        run: Any,
        system: Any,
        *,
        commit: bool = False,
    ) -> None:
        del sub_id, start, end, runner_name, compilation, run, system, commit
        self.created_runs.append((name, secret, score))


@pytest.fixture
def fake_service(tmp_path: Path):
    sock = tmp_path / "eval.sock"
    svc = FakeEvaluatorService(sock)
    svc.start()
    try:
        yield svc
    finally:
        svc.stop()


def make_submission_request(
    gpu_name: str,
    *,
    code: str = '{"sources":[{"path":"kernel.py","content":"def run(): pass"}]}',
    context: dict[str, Any] | None = None,
) -> ProcessedSubmissionRequest:
    task = LeaderboardTask(
        lang=Language.Python,
        files={"candidate.json": "@SUBMISSION@"},
        config=PythonTaskData("candidate.json"),
        score_provider="rsi_sol",
        score_direction="higher",
        score_unit="SOL",
        extension_data={"task_id": "v04_001"},
    )
    return ProcessedSubmissionRequest(
        code=code,
        file_name="candidate.py",
        user_id=101,
        user_name="agent-1",
        gpus=[gpu_name],
        leaderboard="test-board",
        task=task,
        secret_seed=999,
        mode_category="leaderboard",
        context=context or {},
    )


def test_evaluator_http_module_has_zero_forbidden_imports():
    """Modules must not import rsi_kernel_study, canhazgpu, watchdog, or broker code."""
    forbidden = {
        "rsi_kernel_study",
        "canhazgpu",
        "worker_broker",
        "gpu_worker",
        "scheduled_evaluation",
        "libkernelbot.watchdog",
        "libkernelbot.gpu_executor",
        "libkernelbot.gpu_lease_backend",
    }
    for path in (EVALUATOR_HTTP_PATH, CAMPAIGN_API_PATH):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module)
        for mod in imported:
            for banned in forbidden:
                assert mod != banned and not mod.startswith(banned + "."), (
                    f"{path.name} unexpectedly imports {mod}"
                )


def test_http_client_endpoints_and_transient_retries(
    fake_service: FakeEvaluatorService, tmp_path: Path
):
    sleeps: list[float] = []
    client = EvaluatorHttpClient(
        fake_service.socket_path,
        timeout=5.0,
        max_retries=3,
        retry_backoff_s=0.05,
        sleep_fn=sleeps.append,
    )

    # 1. Transient 503 retries succeed on health.
    fake_service.transient_503_remaining = 2
    health = client.health()
    assert health["service"] == "rsi-eval"
    assert health["status"] == "ok"
    assert len(sleeps) == 2

    # 2. Transient socket drop retries succeed on preview.
    sleeps.clear()
    fake_service.drop_connection_remaining = 1
    preview = client.preview(
        preset="sol_b200_official_strict",
        overrides=["gpu.kind=b200"],
        config_dirs=["/configs"],
    )
    assert preview["scoring_contract_sha256"] == CONTRACT_SHA
    assert preview["config_sha256"] == CONFIG_SHA
    assert len(sleeps) == 1

    # 3. Submit (202), poll (200), cancel (200).
    cand = tmp_path / "cand.json"
    cand.write_text('{"sources":[{"path":"a.py","content":"x=1"}]}', encoding="utf-8")
    accepted = client.submit_evaluation(
        job_id="42:att-1",
        preset="sol_b200_official_strict",
        overrides=["clock=locked"],
        config_dirs=[],
        candidate_path=str(cand),
        task_id="v04_001",
        passes=["public", "private"],
        expected_scoring_contract_sha256=CONTRACT_SHA,
        wall_timeout_s=300.0,
        eligible_uuids=[GPU_UUID],
        job_dir=str(tmp_path / "job"),
        wait=False,
    )
    eval_id = accepted["evaluation_id"]
    assert accepted["job_id"] == "42:att-1"
    assert accepted["status"] == "queued"

    polled = client.get_evaluation(eval_id)
    assert polled["evaluation_id"] == eval_id
    assert polled["status"] == "queued"

    cancelled = client.cancel_evaluation(eval_id)
    assert cancelled == {"evaluation_id": eval_id, "status": "cancelled"}

    # 4. Synchronous wait=True returns 200 with receipt.
    def finish_immediately(job: dict[str, Any], body: dict[str, Any]) -> None:
        if body.get("wait"):
            job["status"] = "completed"
            job["receipt"] = make_receipt()

    fake_service.submit_handler = finish_immediately
    sync_resp = client.submit_evaluation(
        job_id="43:att-sync",
        preset="sol_b200_official_strict",
        candidate_path=str(cand),
        wait=True,
    )
    assert sync_resp["status"] == "completed"
    assert sync_resp["receipt"]["score"] == pytest.approx(1.425)

    # 5. Non-retryable 409 contract mismatch fails immediately without retries.
    sleeps.clear()
    with pytest.raises(EvaluatorContractMismatchError) as exc_info:
        client.submit_evaluation(
            job_id="44:mismatch",
            preset="sol_b200_official_strict",
            candidate_path=str(cand),
            expected_scoring_contract_sha256="f" * 64,
        )
    assert exc_info.value.status_code == 409
    assert sleeps == []

    # 6. Exhausted 503 raises EvaluatorUnavailableError.
    fake_service.transient_503_remaining = 10
    with pytest.raises(EvaluatorUnavailableError) as unavail:
        client.health()
    assert unavail.value.status_code == 503
    assert unavail.value.retryable is True

    # 7. Missing socket fails with request_sent=False.
    missing = EvaluatorHttpClient(tmp_path / "missing.sock", max_retries=1, retry_backoff_s=0.0)
    with pytest.raises(EvaluatorUnavailableError) as missing_exc:
        missing.health()
    assert missing_exc.value.request_sent is False


def test_classify_evaluation_outcome_matrix():
    """Verify exact receipt-to-outcome mapping for all spec scenarios."""
    passed = classify_evaluation_outcome(
        "completed",
        make_receipt(passed=True, cleanup_uncertain=False, mean_sol_score=1.75),
        expected_scoring_contract_sha256=CONTRACT_SHA,
    )
    assert passed.state == "completed"
    assert passed.terminal is True
    assert passed.publish_score is True
    assert passed.score == pytest.approx(1.75)

    unscored = classify_evaluation_outcome(
        "completed",
        make_receipt(
            score=None,
            mean_sol_score=None,
            measurement_error="Native SOL timing unavailable",
        ),
        expected_scoring_contract_sha256=CONTRACT_SHA,
    )
    assert unscored.state == "completed"
    assert not unscored.publish_score
    assert unscored.score is None
    assert unscored.receipt["passed"] is True

    contention = classify_evaluation_outcome(
        "failed",
        make_receipt(
            passed=False,
            score=None,
            mean_sol_score=None,
            failure_kind="contention",
            retryable=True,
            public_error="Foreign GPU process detected",
        ),
        expected_scoring_contract_sha256=CONTRACT_SHA,
    )
    assert contention.state == "contended"
    assert contention.retryable is True
    assert contention.terminal is False
    assert contention.publish_score is False
    assert contention.score is None

    infra_retry = classify_evaluation_outcome(
        "failed",
        make_receipt(
            passed=None,
            score=None,
            mean_sol_score=None,
            failure_kind="infrastructure",
            retryable=True,
        ),
        expected_scoring_contract_sha256=CONTRACT_SHA,
    )
    assert infra_retry.state == "contended"
    assert infra_retry.retryable is True
    assert infra_retry.publish_score is False
    assert infra_retry.receipt["passed"] is None

    infra_term = classify_evaluation_outcome(
        "failed",
        make_receipt(
            passed=False,
            score=None,
            mean_sol_score=None,
            failure_kind="infrastructure",
            retryable=False,
        ),
        expected_scoring_contract_sha256=CONTRACT_SHA,
    )
    assert infra_term.state == "failed"
    assert infra_term.terminal is True
    assert infra_term.retryable is False
    assert infra_term.publish_score is False

    for flag in (False, True):
        timeout = classify_evaluation_outcome(
            "failed",
            make_receipt(
                passed=False,
                score=None,
                mean_sol_score=None,
                failure_kind="timeout",
                retryable=flag,
                cancelled_or_timed_out=True,
            ),
            expected_scoring_contract_sha256=CONTRACT_SHA,
        )
        assert timeout.state == "timed_out"
        assert timeout.terminal is True
        assert timeout.retryable is False
        assert timeout.publish_score is False
        assert timeout.score is None

    candidate = classify_evaluation_outcome(
        "completed",
        make_receipt(
            passed=False,
            score=None,
            mean_sol_score=None,
            failure_kind="candidate",
            retryable=False,
            public_error="Wrong output tensor",
        ),
        expected_scoring_contract_sha256=CONTRACT_SHA,
    )
    assert candidate.state == "failed"
    assert candidate.terminal is True
    assert candidate.retryable is False
    assert candidate.publish_score is False

    uncertain = classify_evaluation_outcome(
        "completed",
        make_receipt(
            passed=True,
            score=2.5,
            mean_sol_score=2.5,
            cleanup_uncertain=True,
            retryable=True,
        ),
        expected_scoring_contract_sha256=CONTRACT_SHA,
    )
    assert uncertain.state == "failed"
    assert uncertain.terminal is True
    assert uncertain.retryable is False
    assert uncertain.publish_score is False
    assert uncertain.score is None
    assert uncertain.cleanup_uncertain is True

    mismatch = classify_evaluation_outcome(
        "completed",
        make_receipt(passed=True, scoring_contract_sha256="9" * 64),
        expected_scoring_contract_sha256=CONTRACT_SHA,
    )
    assert mismatch.state == "failed"
    assert mismatch.publish_score is False
    assert mismatch.score is None


def test_receipt_projection_separates_kernel_verdict_from_score_and_hosted_report():
    receipt = make_receipt(
        score=None,
        mean_sol_score=None,
        measurement_error="Native SOL timing unavailable",
        hosted_compatibility={
            "hosted_risk_detected": True,
            "findings": [{"evidence": {"workload_uuid": "private-workload"}}],
        },
    )
    for result in receipt_to_full_results(receipt, SubmissionMode.LEADERBOARD):
        run = result.runs["leaderboard"].run
        assert run.success and run.passed
        campaign = run.result["campaign"]
        assert campaign["passed"] is True
        assert campaign["score"] is None
        assert campaign["publish_score"] is False
        assert "hosted_compatibility" not in campaign

    receipt.update(score=1.4, mean_sol_score=1.4, measurement_error=None)
    for result in receipt_to_full_results(receipt, SubmissionMode.LEADERBOARD):
        campaign = result.runs["leaderboard"].run.result["campaign"]
        assert campaign["passed"] is True
        assert campaign["publish_score"] is True
        assert campaign["score"] == 1.4
        assert "hosted_compatibility" not in campaign


@pytest.mark.asyncio
async def test_runner_forwards_explicit_hosted_report_request(
    fake_service: FakeEvaluatorService, tmp_path: Path
):
    gpu_name = "EvalHttpHostedTimingB200"
    register_gpu(gpu_name, value=gpu_name, runner="EvaluatorHttp", arch="100")
    config = EvaluatorHttpConfig(
        socket_path=fake_service.socket_path,
        gpu_name=gpu_name,
        candidate_staging_dir=tmp_path / "candidates",
    )
    runner = EvaluatorHttpRunner(config)
    plain = runner.prepare(make_submission_request(gpu_name), SubmissionMode.LEADERBOARD, 62)
    assert plain is not None
    assert plain["check_hosted_compatibility"] is False
    assert await runner.claim(config.host_alias, "att-plain", plain)
    assert "check_hosted_compatibility" not in fake_service.requests[-1][2]

    preview = runner.client.preview(
        preset=config.preset, check_hosted_compatibility=True
    )
    assert fake_service.requests[-1][2]["check_hosted_compatibility"] is True
    assert preview["scoring_contract_sha256"] == CONTRACT_SHA
    requested = runner.prepare(
        make_submission_request(gpu_name, context={"check_hosted_compatibility": True}),
        SubmissionMode.LEADERBOARD,
        63,
    )
    assert requested is not None
    reply = await runner.claim(config.host_alias, "att-requested", requested)
    job = fake_service.jobs_by_id[reply["evaluator_job_id"]]
    assert job["request"]["check_hosted_compatibility"] is True
    assert job["request"]["expected_scoring_contract_sha256"] == CONTRACT_SHA


@pytest.mark.asyncio
async def test_runner_official_self_check_profile_and_restart_recovery(
    fake_service: FakeEvaluatorService, tmp_path: Path
):
    gpu_name = "EvalHttpB200"
    register_gpu(gpu_name, value=gpu_name, runner="EvaluatorHttp", arch="100")

    config = EvaluatorHttpConfig(
        socket_path=fake_service.socket_path,
        preset="sol_b200_official_strict",
        self_check_preset="sol_b200_diagnostic",
        profile_preset="sol_b200_profile",
        gpu_name=gpu_name,
        state_dir=tmp_path / "runner-state",
        candidate_staging_dir=tmp_path / "candidates",
        wall_timeout_s=120.0,
    )
    runner = EvaluatorHttpRunner(config)

    startup = runner.verify_startup()
    assert startup["scoring_contract_sha256"] == CONTRACT_SHA
    assert runner.pinned_scoring_contract_sha256 == CONTRACT_SHA

    req = make_submission_request(gpu_name)
    frozen = runner.prepare(req, SubmissionMode.LEADERBOARD, 77)
    assert frozen is not None
    assert frozen["execution_backend"] == EXECUTION_BACKEND_EVALUATOR_HTTP
    assert frozen["passes"] == ["public", "private"]
    assert frozen["expected_scoring_contract_sha256"] == CONTRACT_SHA
    assert Path(frozen["candidate_path"]).is_file()

    claim_reply = await runner.claim(config.host_alias, "att-77", frozen)
    assert claim_reply["state"] == "claiming"
    eval_id = claim_reply["evaluator_job_id"]
    assert claim_reply["job_id"] == "77:att-77"

    post_count_before = sum(
        1 for m, p, _ in fake_service.requests if m == "POST" and p == "/v1/evaluations"
    )
    fake_service.jobs_by_id[eval_id]["status"] = "running"

    restarted_runner = EvaluatorHttpRunner(config)
    poll_running = await restarted_runner.status_attempt(
        config.host_alias,
        "att-77",
        frozen,
        attempt_metadata={"evaluator_job_id": eval_id, "job_id": "77:att-77"},
    )
    assert poll_running["state"] == "running"
    assert poll_running["evaluator_job_id"] == eval_id

    fake_service.jobs_by_id[eval_id]["status"] = "completed"
    fake_service.jobs_by_id[eval_id]["receipt"] = make_receipt(mean_sol_score=1.88, score=1.88)
    poll_done = await restarted_runner.status_attempt(
        config.host_alias,
        "att-77",
        frozen,
        attempt_metadata={"evaluator_job_id": eval_id, "job_id": "77:att-77"},
    )
    post_count_after = sum(
        1 for m, p, _ in fake_service.requests if m == "POST" and p == "/v1/evaluations"
    )
    assert post_count_after == post_count_before
    assert poll_done["state"] == "completed"
    assert poll_done["publish_score"] is True
    assert poll_done["score"] == pytest.approx(1.88)

    results = restarted_runner.results(poll_done)
    assert len(results) == 2
    assert compute_score(results[0], req.task, 77, sol_score_provider) == pytest.approx(1.88)

    # Crash before evaluator_job_id was persisted recovers idempotently via job_id.
    fresh_no_state = EvaluatorHttpRunner(
        EvaluatorHttpConfig(
            socket_path=fake_service.socket_path,
            gpu_name=gpu_name,
            candidate_staging_dir=tmp_path / "candidates",
        )
    )
    recovered = await fresh_no_state.status_attempt(
        config.host_alias,
        "att-77",
        frozen,
        attempt_metadata=None,
    )
    assert recovered["evaluator_job_id"] == eval_id
    assert recovered["state"] == "completed"

    # Self-check (TEST) and Profile (PROFILE) dispatch over evaluator.sock.
    sc_req = runner.prepare(req, SubmissionMode.TEST, 78)
    assert sc_req is not None
    assert sc_req["preset"] == "sol_b200_diagnostic"
    assert sc_req["passes"] == ["public"]
    sc_claim = await runner.claim(config.host_alias, "att-78", sc_req)
    sc_eval_id = sc_claim["evaluator_job_id"]
    fake_service.jobs_by_id[sc_eval_id]["status"] = "completed"
    fake_service.jobs_by_id[sc_eval_id]["receipt"] = make_receipt(
        mode="diagnostic",
        preset="sol_b200_diagnostic",
        passed=True,
        score=None,
        mean_sol_score=None,
    )
    sc_done = await runner.status(config.host_alias, "att-78")
    assert sc_done["state"] == "completed"
    assert len(runner.results(sc_done)) == 1

    ncu_rep = tmp_path / "profile.ncu-rep"
    counters_csv = tmp_path / "counters.csv"
    ncu_rep.write_bytes(b"NCU-BINARY")
    counters_csv.write_text("metric,value\nsm_throughput,92.5\n", encoding="utf-8")
    prof_req = runner.prepare(req, SubmissionMode.PROFILE, 79)
    assert prof_req is not None
    assert prof_req["preset"] == "sol_b200_profile"
    prof_claim = await runner.claim(config.host_alias, "att-79", prof_req)
    prof_eval_id = prof_claim["evaluator_job_id"]
    fake_service.jobs_by_id[prof_eval_id]["status"] = "completed"
    fake_service.jobs_by_id[prof_eval_id]["receipt"] = make_receipt(
        mode="profile",
        preset="sol_b200_profile",
        passed=True,
        score=None,
        mean_sol_score=None,
        profile_report=str(ncu_rep),
        counters_csv=str(counters_csv),
    )
    prof_done = await runner.status(config.host_alias, "att-79")
    prof_results = runner.results(prof_done)
    assert len(prof_results) == 1
    assert prof_results[0].runs["profile"].profile is not None
    assert prof_results[0].runs["profile"].profile.profiler == "ncu"


@pytest.mark.asyncio
async def test_runner_direct_run_submission_and_cancel_on_task_cancel(
    fake_service: FakeEvaluatorService, tmp_path: Path
):
    gpu_name = "EvalHttpDirectB200"
    register_gpu(gpu_name, value=gpu_name, runner="EvaluatorHttp", arch="100")
    config = EvaluatorHttpConfig(
        socket_path=fake_service.socket_path,
        gpu_name=gpu_name,
        candidate_staging_dir=tmp_path / "candidates",
        poll_interval_s=0.02,
    )
    runner = EvaluatorHttpRunner(config)

    def complete_sync(job: dict[str, Any], body: dict[str, Any]) -> None:
        del body
        job["status"] = "completed"
        job["receipt"] = make_receipt(
            mode="diagnostic", passed=True, score=None, mean_sol_score=None
        )

    fake_service.submit_handler = complete_sync
    result = await runner.run_submission(
        {
            "mode": SubmissionMode.TEST.value,
            "code": '{"sources":[{"path":"a.py","content":"x=1"}]}',
            "submission_id": 5,
        },
        runner.gpus[0],
        None,
    )
    assert result.success is True
    assert result.runs["test"].run is not None
    assert result.runs["test"].run.passed is True

    # Cancelling the asyncio task forwards POST /v1/evaluations/{id}/cancel.
    fake_service.submit_handler = None
    task = asyncio.create_task(
        runner.run_submission(
            {
                "mode": SubmissionMode.TEST.value,
                "code": '{"sources":[{"path":"a.py","content":"x=2"}]}',
                "submission_id": 6,
            },
            runner.gpus[0],
            None,
        )
    )
    while not any(job["job_id"].startswith("6:") for job in fake_service.jobs_by_id.values()):
        await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    eval_job = next(j for j in fake_service.jobs_by_id.values() if j["job_id"].startswith("6:"))
    assert eval_job["status"] == "cancelled"


@pytest.mark.asyncio
async def test_runner_cancel_forwarding_and_timeout_verdict_precedence(
    fake_service: FakeEvaluatorService, tmp_path: Path
):
    gpu_name = "EvalHttpCancelB200"
    register_gpu(gpu_name, value=gpu_name, runner="EvaluatorHttp", arch="100")
    config = EvaluatorHttpConfig(
        socket_path=fake_service.socket_path,
        gpu_name=gpu_name,
        state_dir=tmp_path / "state",
        candidate_staging_dir=tmp_path / "candidates",
    )
    runner = EvaluatorHttpRunner(config)
    req = make_submission_request(gpu_name)
    frozen = runner.prepare(req, SubmissionMode.LEADERBOARD, 80)
    assert frozen is not None

    claimed = await runner.claim(config.host_alias, "att-cancel", frozen)
    cancelled = await runner.cancel(config.host_alias, "att-cancel")
    assert cancelled["state"] == "cancelled"
    assert cancelled["evaluator_job_id"] == claimed["evaluator_job_id"]

    claimed2 = await runner.claim(config.host_alias, "att-timeout", frozen)
    eval_id2 = claimed2["evaluator_job_id"]
    fake_service.jobs_by_id[eval_id2]["status"] = "failed"
    fake_service.jobs_by_id[eval_id2]["receipt"] = make_receipt(
        passed=False,
        score=None,
        mean_sol_score=None,
        failure_kind="timeout",
        retryable=False,
        cancelled_or_timed_out=True,
    )
    cancel_after_timeout = await runner.cancel(config.host_alias, "att-timeout")
    assert cancel_after_timeout["state"] == "timed_out"
    assert cancel_after_timeout["host_receipt"]["verdict"] == "time_limit_exceeded"


@pytest.mark.asyncio
async def test_runner_unreachable_grace_window_before_retryable_failure(tmp_path: Path):
    gpu_name = "EvalHttpGraceB200"
    register_gpu(gpu_name, value=gpu_name, runner="EvaluatorHttp", arch="100")
    now = [100.0]
    config = EvaluatorHttpConfig(
        socket_path=tmp_path / "down.sock",
        gpu_name=gpu_name,
        candidate_staging_dir=tmp_path / "candidates",
        unreachable_grace_s=10.0,
    )
    client = EvaluatorHttpClient(
        config.socket_path,
        max_retries=1,
        retry_backoff_s=0.0,
    )
    runner = EvaluatorHttpRunner(config, client=client, clock_fn=lambda: now[0])
    frozen = {
        "hosts": [config.host_alias],
        "submission_id": 90,
        "mode": SubmissionMode.LEADERBOARD.value,
        "expected_scoring_contract_sha256": CONTRACT_SHA,
    }
    meta = {"evaluator_job_id": "eval-99", "job_id": "90:att-90"}

    first = await runner.status_attempt(config.host_alias, "att-90", frozen, meta)
    assert first["state"] == "reconciling"
    now[0] = 105.0
    second = await runner.status_attempt(config.host_alias, "att-90", frozen, meta)
    assert second["state"] == "reconciling"

    now[0] = 111.0
    third = await runner.status_attempt(config.host_alias, "att-90", frozen, meta)
    assert third["state"] == "contended"
    assert third["retryable"] is True
    assert third["publish_score"] is False
    private = {**frozen, "_grant_authority": {"phase": "drain"}}
    await runner.status_attempt(config.host_alias, "att-91", private, meta)
    now[0] += 3600
    uncertain = await runner.status_attempt(config.host_alias, "att-91", private, meta)
    assert uncertain["state"] == "reconciling"
    cancellation = await runner.cancel_attempt(config.host_alias, "att-92", private, None)
    assert cancellation["state"] == "reconciling"


def test_runner_preview_contract_pin_mismatch_fails_fast(fake_service: FakeEvaluatorService):
    gpu_name = "EvalHttpPinB200"
    register_gpu(gpu_name, value=gpu_name, runner="EvaluatorHttp", arch="100")
    config = EvaluatorHttpConfig(
        socket_path=fake_service.socket_path,
        gpu_name=gpu_name,
        expected_scoring_contract_sha256="0" * 64,
    )
    runner = EvaluatorHttpRunner(config)
    with pytest.raises(EvaluatorContractMismatchError):
        runner.verify_startup()


def test_scheduler_non_docker_record_maps_outcomes(
    fake_service: FakeEvaluatorService, tmp_path: Path
):
    """Verify DurableGpuScheduler._record() without Docker using an in-memory DB stub."""
    gpu_name = "EvalHttpSchedB200"
    register_gpu(gpu_name, value=gpu_name, runner="EvaluatorHttp", arch="100")
    config = EvaluatorHttpConfig(
        socket_path=fake_service.socket_path,
        gpu_name=gpu_name,
        candidate_staging_dir=tmp_path / "candidates",
        max_retryable_attempts=2,
    )
    runner = EvaluatorHttpRunner(config)
    runner.verify_startup()
    task = make_submission_request(gpu_name).task
    fake_db = _StubSchedulerDB(gpu_name, task.to_dict())

    backend = Mock(db=fake_db, score_providers={"rsi_sol": sol_score_provider})
    scheduler = DurableGpuScheduler(backend, runner, "scope-1", interval=0)
    scheduler.db = fake_db  # type: ignore[assignment]

    work = Dispatch(
        10, config.host_alias, "att-1", "status", {"execution_backend": "evaluator-http"}
    )

    scheduler._record(
        work,
        {
            "host": config.host_alias,
            "attempt_id": "att-1",
            "state": "running",
            "evaluator_job_id": "eval-101",
            "job_id": "10:att-1",
        },
    )
    assert fake_db.attempt_receipts[-1].adapted == {
        "evaluator_job_id": "eval-101",
        "job_id": "10:att-1",
    }

    fake_db.contended_count = 1
    scheduler._record(
        work,
        {
            "host": config.host_alias,
            "attempt_id": "att-1",
            "state": "contended",
            "error": "Foreign GPU process",
        },
    )
    assert fake_db.requeued == 1
    assert fake_db.published[-1][1] == "waiting_for_gpu"

    fake_db.contended_count = 3
    scheduler._record(
        work,
        {
            "host": config.host_alias,
            "attempt_id": "att-1",
            "state": "contended",
            "error": "Foreign GPU process",
        },
    )
    assert fake_db.requeued == 1
    assert fake_db.published[-1][1] == "failed"

    scheduler._record(
        work,
        {
            "host": config.host_alias,
            "attempt_id": "att-1",
            "state": "timed_out",
            "error": "Watchdog deadline exceeded",
            "host_receipt": {"verdict": "time_limit_exceeded"},
        },
    )
    assert fake_db.published[-1][1] == "timed_out"
    assert fake_db.requeued == 1

    uncertain_reply = runner._build_scheduler_reply(
        host=config.host_alias,
        attempt_id="att-1",
        job_id="10:att-1",
        evaluator_job_id="eval-102",
        mode=SubmissionMode.LEADERBOARD.value,
        response={
            "status": "completed",
            "receipt": make_receipt(passed=True, cleanup_uncertain=True, mean_sol_score=3.0),
        },
        expected_scoring_contract_sha256=CONTRACT_SHA,
    )
    assert uncertain_reply["state"] == "failed"
    scheduler._record(work, uncertain_reply)
    assert fake_db.published[-1][1] == "failed"
    assert fake_db.created_runs == []

    unscored_reply = runner._build_scheduler_reply(
        host=config.host_alias,
        attempt_id="att-1",
        job_id="10:att-1",
        evaluator_job_id="eval-102",
        mode=SubmissionMode.LEADERBOARD.value,
        response={
            "status": "completed",
            "receipt": make_receipt(
                passed=True,
                score=None,
                mean_sol_score=None,
                measurement_error="Native SOL timing unavailable",
            ),
        },
        expected_scoring_contract_sha256=CONTRACT_SHA,
    )
    assert not unscored_reply["publish_score"]
    scheduler._record(work, unscored_reply)
    assert fake_db.published[-1][1] == "succeeded"
    assert fake_db.created_runs
    assert all(score is None for _, _, score in fake_db.created_runs)
    fake_db.created_runs.clear()

    passed_reply = runner._build_scheduler_reply(
        host=config.host_alias,
        attempt_id="att-1",
        job_id="10:att-1",
        evaluator_job_id="eval-103",
        mode=SubmissionMode.LEADERBOARD.value,
        response={
            "status": "completed",
            "receipt": make_receipt(
                passed=True,
                cleanup_uncertain=False,
                mean_sol_score=1.65,
                score=1.65,
                hosted_compatibility={"hosted_risk_detected": True},
            ),
        },
        expected_scoring_contract_sha256=CONTRACT_SHA,
    )
    scheduler._record(work, passed_reply)
    assert fake_db.published[-1][1] == "succeeded"
    scores = [score for name, _, score in fake_db.created_runs if name == "leaderboard"]
    assert scores == [pytest.approx(1.65), pytest.approx(1.65)]


def test_compose_campaign_yaml_mounts_only_evaluator_socket_without_privileged_mounts():
    """Verify compose.campaign.yaml binds only EVALUATOR_SOCKET with no privileged mounts."""
    raw = COMPOSE_CAMPAIGN_PATH.read_text(encoding="utf-8")
    parsed = yaml.safe_load(raw)
    kb = parsed["services"]["kernelbot"]

    env = kb["environment"]
    assert "evaluator-http" in str(env["KERNELBOT_EXECUTION_BACKEND"])
    assert "/run/rsi-eval/evaluator.sock" in str(env["EVALUATOR_SOCKET"])

    assert "devices" not in kb
    assert "deploy" not in kb
    assert "privileged" not in kb

    volumes = kb["volumes"]
    eval_mounts = [
        v
        for v in volumes
        if isinstance(v, dict)
        and v.get("type") == "bind"
        and "EVALUATOR_SOCKET" in str(v.get("source"))
    ]
    assert len(eval_mounts) == 1
    expected_target = "${EVALUATOR_SOCKET_CONTAINER_PATH:-/run/rsi-eval/evaluator.sock}"
    assert eval_mounts[0]["target"] == expected_target
    assert eval_mounts[0]["bind"]["create_host_path"] is False

    serialized_volumes = json.dumps(volumes)
    forbidden_mounts = (
        "admin.sock",
        "watchdog.sock",
        "docker.sock",
        "/broker",
        "worker_broker",
        "/dev/nvidia",
    )
    for forbidden in forbidden_mounts:
        assert forbidden not in serialized_volumes, (
            f"Forbidden mount {forbidden!r} found in compose.campaign.yaml"
        )


def test_env_config_and_campaign_adapter_config_builder(
    fake_service: FakeEvaluatorService, tmp_path: Path
):
    cfg = evaluator_http_config_from_env(
        {
            "EVALUATOR_SOCKET": str(fake_service.socket_path),
            "EVALUATOR_PRESET": "sol_b200_official_strict",
            "EVALUATOR_OVERRIDES": '["gpu.kind=b200"]',
            "EVALUATOR_GPU_NAME": "EnvEvalB200",
            "EVALUATOR_WALL_TIMEOUT_S": "240",
        }
    )
    assert cfg.socket_path == fake_service.socket_path
    assert cfg.overrides == ("gpu.kind=b200",)
    assert cfg.wall_timeout_s == 240.0

    backend = Mock(score_providers={})
    backend.register_score_provider.side_effect = (
        lambda name, fn: backend.score_providers.__setitem__(name, fn)
    )
    runner = register_evaluator_http_runner(backend, cfg, verify_startup=True)
    assert backend.shared_gpu_launcher is runner
    assert backend.execution_backend == EXECUTION_BACKEND_EVALUATOR_HTTP
    assert "rsi_sol" in backend.score_providers

    spec = importlib.util.spec_from_file_location("campaign_api_under_test", CAMPAIGN_API_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    adapter_cfg = module.build_evaluator_http_config(
        {
            "state_dir": str(tmp_path / "state"),
            "task_id": "v04_001",
            "evaluator_preset": "sol_b200_official_strict",
            "expected_scoring_contract_sha256": CONTRACT_SHA,
        },
        environ={
            "KERNELBOT_EXECUTION_BACKEND": "evaluator-http",
            "EVALUATOR_SOCKET": str(fake_service.socket_path),
        },
    )
    assert adapter_cfg.socket_path == fake_service.socket_path
    assert adapter_cfg.expected_scoring_contract_sha256 == CONTRACT_SHA
    assert adapter_cfg.candidate_staging_dir == tmp_path / "state" / "bundles"


@pytest.mark.asyncio
async def test_profile_workload_sent_in_body_not_hydra_override(
    fake_service: FakeEvaluatorService, tmp_path: Path
):
    gpu_name = "EvalHttpProfileWlB200"
    register_gpu(gpu_name, value=gpu_name, runner="EvaluatorHttp", arch="100")
    config = EvaluatorHttpConfig(
        socket_path=fake_service.socket_path,
        gpu_name=gpu_name,
        candidate_staging_dir=tmp_path / "candidates",
    )
    runner = EvaluatorHttpRunner(config)
    req = make_submission_request(gpu_name, context={"profile_workload": "wl-42"})
    frozen = runner.prepare(req, SubmissionMode.PROFILE, 91)
    assert frozen is not None
    assert frozen["profile_workload"] == "wl-42"
    assert all("benchmark.workload" not in ov for ov in frozen["overrides"])

    claimed = await runner.claim(config.host_alias, "att-prof-91", frozen)
    eval_id = claimed["evaluator_job_id"]
    sent_body = fake_service.jobs_by_id[eval_id]["request"]
    assert sent_body["profile_workload"] == "wl-42"
    assert all("benchmark.workload" not in ov for ov in sent_body["overrides"])


def test_campaign_api_settle_preserves_attempt_receipt_failure_kind_without_runs():
    """Verify campaign_api falls back to gpu_attempt.receipt when runs is empty."""
    spec = importlib.util.spec_from_file_location("campaign_api_settle_test", CAMPAIGN_API_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    operation = {"id": "op-1", "kind": "official"}

    # 1. Candidate failure with empty runs -> failure_kind="candidate", sanitized evaluation.
    cand_attempt = {
        "state": "failed",
        "failure_kind": "candidate",
        "retryable": False,
        "cleanup_uncertain": False,
        "error": "Wrong output at /data/private/run/job",
        "evaluation_receipt": make_receipt(
            passed=False,
            score=None,
            mean_sol_score=None,
            failure_kind="candidate",
            retryable=False,
            public_error="Wrong output at /data/private/run/job",
            clock_evidence={"requested_mhz": 1500, "pids": [12345]},
            internal_error="secret host traceback",
        ),
    }
    payload, attestation = module._settle_operation_payload(
        operation,
        {"job_status": "failed", "job_error": "Wrong output", "runs": []},
        attempt_receipt=cand_attempt,
    )
    assert attestation is None
    assert payload["passed"] is False
    assert payload["failure_kind"] == "candidate"
    assert payload["retryable"] is False
    assert "score" not in payload
    assert "<path>" in payload["public_error"]
    assert payload["evaluation"]["failure_kind"] == "candidate"
    assert payload["evaluation"]["passed"] is False
    assert payload["evaluation"]["score"] is None
    assert "pids" not in payload["evaluation"]["clock_evidence"]
    assert "internal_error" not in payload["evaluation"]

    # 2. Uncertain cleanup with empty runs -> infrastructure, retryable=False, no score.
    uncertain_attempt = {
        "state": "failed",
        "failure_kind": "infrastructure",
        "retryable": False,
        "cleanup_uncertain": True,
        "error": "Clock restore uncertain",
        "evaluation_receipt": make_receipt(
            passed=True,
            score=2.5,
            mean_sol_score=2.5,
            cleanup_uncertain=True,
            retryable=True,
        ),
    }
    payload2, _ = module._settle_operation_payload(
        operation,
        {"job_status": "failed", "job_error": "Clock restore uncertain", "runs": []},
        attempt_receipt=uncertain_attempt,
    )
    assert payload2["passed"] is True
    assert payload2["failure_kind"] == "infrastructure"
    assert payload2["retryable"] is False
    assert "score" not in payload2
    assert payload2["evaluation"]["passed"] is True
    assert payload2["evaluation"]["score"] is None
    assert payload2["evaluation"]["mean_sol_score"] is None

    # 3. Timeout with empty runs -> failure_kind="timeout", retryable=False.
    timeout_attempt = {
        "state": "timed_out",
        "failure_kind": "timeout",
        "retryable": False,
        "evaluation_receipt": make_receipt(
            passed=False,
            score=None,
            mean_sol_score=None,
            failure_kind="timeout",
            retryable=False,
            cancelled_or_timed_out=True,
        ),
    }
    payload3, _ = module._settle_operation_payload(
        operation,
        {"job_status": "timed_out", "job_error": "Wall limit exceeded", "runs": []},
        attempt_receipt=timeout_attempt,
    )
    assert payload3["failure_kind"] == "timeout"
    assert payload3["retryable"] is False
    assert "score" not in payload3

    # 4. Incomplete evidence remains unset, including without stored runs.
    incomplete = {
        "evaluation_receipt": make_receipt(
            passed=None, failure_kind="infrastructure", public_error="Evaluation interrupted"
        ),
    }
    payload4, _ = module._settle_operation_payload(
        operation, {"job_status": "failed", "runs": []}, attempt_receipt=incomplete
    )
    assert payload4["passed"] is None
    assert payload4["evaluation"]["passed"] is None
    assert payload4["failure_kind"] == "infrastructure"

    # 5. A completed kernel with no measurement has no score or failure warning.
    receipt = make_receipt(
        passed=True,
        score=None,
        mean_sol_score=None,
        measurement_error="Native SOL timing unavailable",
        hosted_compatibility={"hosted_risk_detected": True},
    )
    run = {"secret": False, "passed": True, "score": None, "result": {"campaign": receipt}}
    payload5, _ = module._settle_operation_payload(
        operation,
        {"job_status": "succeeded", "runs": [run]},
        attempt_receipt={"evaluation_receipt": receipt},
    )
    assert payload5["passed"] is True
    assert "score" not in payload5 and "failure_kind" not in payload5
    assert payload5["evaluation"]["measurement_error"] == "Native SOL timing unavailable"
    assert "hosted_compatibility" not in payload5["evaluation"]
    assert "hosted_compatibility" not in payload5

    payload6, _ = module._settle_operation_payload(
        operation,
        {"job_status": "succeeded", "runs": [run]},
        attempt_receipt={"evaluation_receipt": receipt},
        check_hosted_compatibility=True,
    )
    assert payload6["passed"] is True
    assert payload6["hosted_compatibility"] == {"hosted_risk_detected": True}
