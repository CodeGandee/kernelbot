"""Thin stdlib HTTP-over-Unix-socket client and runner for ``evaluator-service``.

This module decouples KernelBot from host GPU allocation, ``canhazgpu-py``,
Watchdog RPCs, and ``rsi_kernel_study`` imports by speaking pure HTTP/1.1 + JSON
over a single mounted ``evaluator.sock`` Unix domain socket.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import dataclasses
import datetime as dt
import hashlib
import http.client
import io
import json
import logging
import math
import os
import re
import socket
import tempfile
import threading
import time
import urllib.parse
import uuid
import zipfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from libkernelbot.consts import SubmissionMode, get_gpu_by_name, register_gpu
from libkernelbot.launchers.launcher import Launcher, RunnerQueueStatus
from libkernelbot.run_eval import EvalResult, FullResult, ProfileResult, RunResult, SystemInfo
from libkernelbot.submission import ProcessedSubmissionRequest
from libkernelbot.task import LeaderboardTask

EXECUTION_BACKEND_EVALUATOR_HTTP: Literal["evaluator-http"] = "evaluator-http"
VALID_FAILURE_KINDS: frozenset[str] = frozenset(
    {"candidate", "infrastructure", "timeout", "contention"}
)
ACTIVE_EVALUATION_STATUSES: frozenset[str] = frozenset({"queued", "running"})
TERMINAL_EVALUATION_STATUSES: frozenset[str] = frozenset({"completed", "failed", "cancelled"})
_RANKED_EVALUATOR_MODES = ("official-strict", "official-like")

Json = dict[str, Any]
OutcomeState = Literal[
    "claiming",
    "running",
    "completed",
    "contended",
    "timed_out",
    "failed",
    "cancelled",
]
PrepareHook = Callable[[ProcessedSubmissionRequest, SubmissionMode, int, Json], Json]

_LOG = logging.getLogger(__name__)
_ATTEMPT_SAFE = re.compile(r"^[A-Za-z0-9_.:-]{1,128}$")
_SENSITIVE_TELEMETRY_KEYS = frozenset({"pids", "foreign_pids", "compute_pids"})


class EvaluatorHttpError(RuntimeError):
    """Error returned by or encountered while speaking with ``evaluator-service``.

    Attributes
    ----------
    status_code : int or None
        HTTP status code when a response was received.
    body : str or None
        Truncated response payload text when available.
    retryable : bool
        Whether the error represents a transient transport or service condition.
    request_sent : bool
        Whether bytes may have been transmitted to the server before failure.
    """

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        body: str | None = None,
        retryable: bool = False,
        request_sent: bool = False,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.body = body
        self.retryable = retryable
        self.request_sent = request_sent


class EvaluatorUnavailableError(EvaluatorHttpError):
    """Transient transport failure or HTTP 503 after exhausting retries."""


class EvaluatorContractMismatchError(EvaluatorHttpError):
    """Observed ``scoring_contract_sha256`` disagrees with the pinned contract."""


class _UnixHTTPConnection(http.client.HTTPConnection):
    """Stdlib HTTP/1.1 connection routed over an ``AF_UNIX`` stream socket."""

    def __init__(self, socket_path: str, timeout: float = 15.0) -> None:
        super().__init__("localhost", timeout=timeout)
        self._socket_path = socket_path
        self.connected_once = False

    def connect(self) -> None:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        try:
            sock.connect(self._socket_path)
        except BaseException:
            sock.close()
            raise
        self.sock = sock
        self.connected_once = True


def _extract_error_detail(raw_text: str) -> str:
    if not raw_text:
        return ""
    try:
        parsed = json.loads(raw_text)
    except ValueError:
        return raw_text.strip()[:512]
    if isinstance(parsed, dict):
        for key in ("error", "detail", "message"):
            value = parsed.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()[:512]
    return raw_text.strip()[:512]


def _strip_sensitive_fields(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            str(key): _strip_sensitive_fields(child)
            for key, child in value.items()
            if str(key) not in _SENSITIVE_TELEMETRY_KEYS
        }
    if isinstance(value, list):
        return [_strip_sensitive_fields(item) for item in value]
    return value


def _atomic_write_json(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, mode="w", encoding="utf-8", delete=False
    ) as fp:
        tmp = Path(fp.name)
        try:
            json.dump(data, fp, sort_keys=True, allow_nan=False)
            fp.flush()
            os.fsync(fp.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    except OSError:
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)
        raise


def _parse_sequence_env(raw: str | None, *, separator: str = ",") -> tuple[str, ...]:
    if not raw or not raw.strip():
        return ()
    stripped = raw.strip()
    if stripped.startswith("["):
        parsed = json.loads(stripped)
        if not isinstance(parsed, list) or not all(isinstance(item, str) for item in parsed):
            raise ValueError("JSON list environment variable must contain only strings")
        return tuple(item for item in parsed if item)
    return tuple(item.strip() for item in stripped.split(separator) if item.strip())


class EvaluatorHttpClient:
    """Pure stdlib HTTP/1.1-over-UDS client for ``evaluator-service``.

    Parameters
    ----------
    socket_path : str or Path
        Filesystem path to ``evaluator-service``'s Unix domain socket.
    timeout : float, default=15.0
        Default per-request socket timeout in seconds.
    max_retries : int, default=3
        Maximum number of retries on transient socket errors or HTTP 503.
    retry_backoff_s : float, default=0.25
        Initial backoff delay in seconds before the first retry.
    max_retry_backoff_s : float, default=2.0
        Upper bound on exponential retry backoff delay in seconds.
    sleep_fn : callable, optional
        Sleep hook used between retries (overridable in unit tests).
    """

    def __init__(
        self,
        socket_path: str | Path,
        *,
        timeout: float = 15.0,
        max_retries: int = 3,
        retry_backoff_s: float = 0.25,
        max_retry_backoff_s: float = 2.0,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be a positive finite number")
        if max_retries < 0:
            raise ValueError("max_retries must be non-negative")
        if not math.isfinite(retry_backoff_s) or retry_backoff_s < 0:
            raise ValueError("retry_backoff_s must be non-negative and finite")
        if not math.isfinite(max_retry_backoff_s) or max_retry_backoff_s < 0:
            raise ValueError("max_retry_backoff_s must be non-negative and finite")
        self.socket_path = Path(socket_path)
        self.timeout = float(timeout)
        self.max_retries = int(max_retries)
        self.retry_backoff_s = float(retry_backoff_s)
        self.max_retry_backoff_s = float(max_retry_backoff_s)
        self._sleep = sleep_fn

    def _backoff(self, attempt: int) -> float:
        return min(self.max_retry_backoff_s, self.retry_backoff_s * (2**attempt))

    def _send_once(
        self,
        method: str,
        path: str,
        body_bytes: bytes | None,
        headers: dict[str, str],
        timeout: float,
    ) -> tuple[int, bytes]:
        conn = _UnixHTTPConnection(str(self.socket_path), timeout=timeout)
        request_sent = False
        try:
            conn.connect()
            request_sent = True
            conn.request(method, path, body=body_bytes, headers=headers)
            response = conn.getresponse()
            return response.status, response.read()
        except (OSError, http.client.HTTPException) as exc:
            raise EvaluatorUnavailableError(
                f"Evaluator socket error on {method} {path}: {exc}",
                retryable=True,
                request_sent=request_sent or conn.connected_once,
            ) from exc
        finally:
            with contextlib.suppress(OSError):
                conn.close()

    @staticmethod
    def _decode_response(
        method: str,
        path: str,
        status: int,
        raw_text: str,
        expected_statuses: tuple[int, ...],
    ) -> Json:
        if status not in expected_statuses:
            detail = _extract_error_detail(raw_text) or f"HTTP {status}"
            if status == 409 and "scoring_contract" in detail.lower():
                raise EvaluatorContractMismatchError(
                    f"Evaluator rejected scoring contract on {method} {path}: {detail}",
                    status_code=status,
                    body=raw_text[:2048],
                    retryable=False,
                    request_sent=True,
                )
            raise EvaluatorHttpError(
                f"Evaluator HTTP {status} on {method} {path}: {detail}",
                status_code=status,
                body=raw_text[:2048],
                retryable=False,
                request_sent=True,
            )
        try:
            parsed = json.loads(raw_text) if raw_text else {}
        except ValueError as exc:
            raise EvaluatorHttpError(
                f"Evaluator returned invalid JSON on {method} {path}: {exc}",
                status_code=status,
                body=raw_text[:2048],
                retryable=False,
                request_sent=True,
            ) from exc
        if not isinstance(parsed, dict):
            raise EvaluatorHttpError(
                f"Evaluator returned non-object JSON payload on {method} {path}",
                status_code=status,
                body=raw_text[:2048],
                retryable=False,
                request_sent=True,
            )
        return parsed

    def _sleep_before_retry(self, attempt: int) -> None:
        delay = self._backoff(attempt)
        if delay > 0:
            self._sleep(delay)

    def _request(
        self,
        method: str,
        path: str,
        payload: Mapping[str, Any] | None = None,
        *,
        expected_statuses: tuple[int, ...] = (200,),
        timeout: float | None = None,
        retry_transient: bool = True,
    ) -> tuple[int, Json]:
        effective_timeout = self.timeout if timeout is None else float(timeout)
        if not math.isfinite(effective_timeout) or effective_timeout <= 0:
            raise ValueError("Request timeout must be positive and finite")

        body_bytes: bytes | None = None
        headers: dict[str, str] = {
            "Host": "localhost",
            "Accept": "application/json",
            "Connection": "close",
        }
        if payload is not None:
            body_bytes = json.dumps(payload, allow_nan=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
            headers["Content-Length"] = str(len(body_bytes))

        total_attempts = (self.max_retries + 1) if retry_transient else 1
        last_error: EvaluatorUnavailableError | None = None

        for attempt in range(total_attempts):
            try:
                status, raw_bytes = self._send_once(
                    method, path, body_bytes, headers, effective_timeout
                )
            except EvaluatorUnavailableError as exc:
                last_error = exc
                if attempt + 1 < total_attempts:
                    self._sleep_before_retry(attempt)
                    continue
                raise

            raw_text = raw_bytes.decode("utf-8", errors="replace")
            if status == 503:
                detail = _extract_error_detail(raw_text) or "service unavailable"
                last_error = EvaluatorUnavailableError(
                    f"Evaluator returned HTTP 503 on {method} {path}: {detail}",
                    status_code=503,
                    body=raw_text[:2048],
                    retryable=True,
                    request_sent=True,
                )
                if attempt + 1 < total_attempts:
                    self._sleep_before_retry(attempt)
                    continue
                raise last_error

            return status, self._decode_response(method, path, status, raw_text, expected_statuses)

        assert last_error is not None
        raise last_error

    def health(self) -> Json:
        """Query ``GET /v1/health`` on ``evaluator-service``.

        Returns
        -------
        dict of str to Any
            Parsed health payload containing ``service``, ``version``,
            ``run_id``, ``status``, and ``pid``.
        """
        _, data = self._request("GET", "/v1/health", expected_statuses=(200,))
        return data

    def preview(
        self,
        *,
        preset: str,
        overrides: Sequence[str] = (),
        config_dirs: Sequence[str] = (),
        check_hosted_compatibility: bool = False,
    ) -> Json:
        """Resolve an evaluator configuration and scoring contract via ``POST /v1/preview``.

        Parameters
        ----------
        preset : str
            Evaluator preset name.
        overrides : sequence of str, optional
            Hydra config overrides.
        config_dirs : sequence of str, optional
            Additional config search directories.
        check_hosted_compatibility : bool, optional
            Include the requested hosted compatibility policy.

        Returns
        -------
        dict of str to Any
            Preview payload including ``scoring_contract_sha256`` and ``config_sha256``.
        """
        if not preset or not isinstance(preset, str):
            raise ValueError("preset must be a non-empty string")
        payload: Json = {
            "preset": preset,
            "overrides": [str(item) for item in overrides],
            "config_dirs": [str(item) for item in config_dirs],
        }
        if check_hosted_compatibility:
            payload["check_hosted_compatibility"] = True
        _, data = self._request("POST", "/v1/preview", payload, expected_statuses=(200,))
        digest = data.get("scoring_contract_sha256")
        if not isinstance(digest, str) or not digest.strip():
            raise EvaluatorHttpError(
                "Evaluator /v1/preview response is missing scoring_contract_sha256",
                status_code=200,
                retryable=False,
                request_sent=True,
            )
        return data

    def submit_evaluation(
        self,
        *,
        job_id: str,
        preset: str,
        candidate_path: str,
        overrides: Sequence[str] = (),
        config_dirs: Sequence[str] = (),
        task_id: str | None = None,
        passes: Sequence[str] | None = None,
        expected_scoring_contract_sha256: str | None = None,
        wall_timeout_s: float | None = None,
        eligible_uuids: Sequence[str] | None = None,
        job_dir: str | None = None,
        profile_workload: str | None = None,
        check_hosted_compatibility: bool = False,
        wait: bool = False,
        timeout: float | None = None,
    ) -> Json:
        """Submit an evaluation job via ``POST /v1/evaluations``.

        Parameters
        ----------
        job_id : str
            Caller-supplied idempotency key (for example ``f"{submission_id}:{attempt_id}"``).
        preset : str
            Evaluator preset name.
        candidate_path : str
            Filesystem path to the immutable candidate bundle JSON.
        overrides : sequence of str, optional
            Hydra config overrides.
        config_dirs : sequence of str, optional
            Additional config search directories.
        task_id : str or None, optional
            Optional task identifier override.
        passes : sequence of str or None, optional
            Ordered passes (for example ``["public", "private"]``).
        expected_scoring_contract_sha256 : str or None, optional
            Pinned contract digest verified by ``evaluator-service`` before launch.
        wall_timeout_s : float or None, optional
            Per-job wall-time execution budget in seconds.
        eligible_uuids : sequence of str or None, optional
            Optional physical GPU UUID allowlist.
        job_dir : str or None, optional
            Optional operator job artifacts directory.
        profile_workload : str or None, optional
            Optional target workload identifier for ``profile`` runs.
        check_hosted_compatibility : bool, optional
            Request the separate hosted compatibility report.
        wait : bool, default=False
            Whether to block for synchronous completion (HTTP 200) instead of
            asynchronous acceptance (HTTP 202).
        timeout : float or None, optional
            Optional request timeout override in seconds.

        Returns
        -------
        dict of str to Any
            Evaluation response with ``evaluation_id``, ``job_id``, ``status``,
            and optional ``receipt``.
        """
        if not job_id or not isinstance(job_id, str):
            raise ValueError("job_id must be a non-empty string")
        if not preset or not isinstance(preset, str):
            raise ValueError("preset must be a non-empty string")
        if not candidate_path or not isinstance(candidate_path, str):
            raise ValueError("candidate_path must be a non-empty string")
        if profile_workload is not None and (
            not isinstance(profile_workload, str) or not profile_workload.strip()
        ):
            raise ValueError("profile_workload must be a non-empty string when provided")
        if wall_timeout_s is not None and (
            not math.isfinite(wall_timeout_s) or wall_timeout_s <= 0
        ):
            raise ValueError("wall_timeout_s must be positive and finite when provided")

        payload: Json = {
            "job_id": job_id,
            "preset": preset,
            "overrides": [str(item) for item in overrides],
            "config_dirs": [str(item) for item in config_dirs],
            "candidate_path": candidate_path,
            "task_id": task_id,
            "passes": [str(item) for item in passes] if passes is not None else None,
            "expected_scoring_contract_sha256": expected_scoring_contract_sha256,
            "wall_timeout_s": float(wall_timeout_s) if wall_timeout_s is not None else None,
            "eligible_uuids": (
                [str(item) for item in eligible_uuids] if eligible_uuids is not None else None
            ),
            "job_dir": job_dir,
            "wait": bool(wait),
        }
        if profile_workload is not None:
            payload["profile_workload"] = profile_workload
        if check_hosted_compatibility:
            payload["check_hosted_compatibility"] = True
        effective_timeout = timeout
        if effective_timeout is None and wait and wall_timeout_s is not None:
            effective_timeout = max(self.timeout, float(wall_timeout_s) + 30.0)
        _, data = self._request(
            "POST",
            "/v1/evaluations",
            payload,
            expected_statuses=(200, 202),
            timeout=effective_timeout,
        )
        eval_id = data.get("evaluation_id")
        status = data.get("status")
        if not isinstance(eval_id, str) or not eval_id.strip() or not isinstance(status, str):
            raise EvaluatorHttpError(
                "Evaluator /v1/evaluations response is missing evaluation_id or status",
                retryable=False,
                request_sent=True,
            )
        return data

    def get_evaluation(self, evaluation_id: str) -> Json:
        """Poll ``GET /v1/evaluations/{evaluation_id}``.

        Parameters
        ----------
        evaluation_id : str
            Server-assigned evaluation identifier returned by ``submit_evaluation``.

        Returns
        -------
        dict of str to Any
            Status envelope with ``evaluation_id``, ``job_id``, ``status``,
            ``receipt``, and ``error``.
        """
        if not evaluation_id or not isinstance(evaluation_id, str):
            raise ValueError("evaluation_id must be a non-empty string")
        quoted = urllib.parse.quote(evaluation_id, safe="")
        _, data = self._request("GET", f"/v1/evaluations/{quoted}", expected_statuses=(200,))
        if not isinstance(data.get("status"), str):
            raise EvaluatorHttpError(
                "Evaluator /v1/evaluations/{id} response is missing status",
                status_code=200,
                retryable=False,
                request_sent=True,
            )
        return data

    def cancel_evaluation(self, evaluation_id: str) -> Json:
        """Forward cancellation via ``POST /v1/evaluations/{evaluation_id}/cancel``.

        Parameters
        ----------
        evaluation_id : str
            Server-assigned evaluation identifier.

        Returns
        -------
        dict of str to Any
            Cancellation response with ``evaluation_id`` and ``status``.
        """
        if not evaluation_id or not isinstance(evaluation_id, str):
            raise ValueError("evaluation_id must be a non-empty string")
        quoted = urllib.parse.quote(evaluation_id, safe="")
        _, data = self._request(
            "POST",
            f"/v1/evaluations/{quoted}/cancel",
            payload={},
            expected_statuses=(200, 202),
        )
        if not isinstance(data.get("status"), str):
            raise EvaluatorHttpError(
                "Evaluator /v1/evaluations/{id}/cancel response is missing status",
                status_code=200,
                retryable=False,
                request_sent=True,
            )
        return data


@dataclasses.dataclass(frozen=True)
class EvaluationOutcome:
    """Normalized KernelBot scheduling decision derived from an evaluator response.

    Attributes
    ----------
    state : OutcomeState
        Scheduler state (``claiming``, ``running``, ``completed``, ``contended``,
        ``timed_out``, ``failed``, or ``cancelled``).
    terminal : bool
        Whether the submission itself has reached a terminal outcome.
    attempt_finished : bool
        Whether the current evaluation attempt has finished.
    retryable : bool
        Whether the scheduler may re-queue a fresh attempt.
    publish_score : bool
        Whether a completed, correct and clean ranked evaluation supplied a finite score.
    score : float or None
        Finite published score when ``publish_score`` is true, otherwise ``None``.
    failure_kind : str or None
        Classified failure category (``candidate``, ``timeout``, ``contention``,
        ``infrastructure``) when not passed.
    cleanup_uncertain : bool
        Whether GPU or clock cleanup was uncertain.
    error : str or None
        Sanitized failure message when unsuccessful.
    receipt : dict of str to Any or None
        Copy of the raw ``EvaluationReceipt`` dictionary when present.
    """

    state: OutcomeState
    terminal: bool
    attempt_finished: bool
    retryable: bool
    publish_score: bool
    score: float | None
    failure_kind: str | None
    cleanup_uncertain: bool
    error: str | None
    receipt: Json | None


def _extract_finite_score(receipt: Mapping[str, Any]) -> tuple[bool, float | None]:
    raw = receipt.get("mean_sol_score")
    if raw is None:
        raw = receipt.get("score")
    if raw is None:
        return True, None
    if isinstance(raw, bool):
        return False, None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return False, None
    if not math.isfinite(value):
        return False, None
    return True, value


def _classify_unpassed_receipt(
    receipt_copy: Json,
    *,
    failure_kind: str | None,
    err_text: str | None,
) -> EvaluationOutcome:
    raw_retryable = receipt_copy.get("retryable")
    retryable_flag = raw_retryable if isinstance(raw_retryable, bool) else None
    cancelled_or_timed_out = bool(receipt_copy.get("cancelled_or_timed_out"))

    if failure_kind == "timeout" or (
        cancelled_or_timed_out and failure_kind not in {"contention", "candidate"}
    ):
        return EvaluationOutcome(
            state="timed_out",
            terminal=True,
            attempt_finished=True,
            retryable=False,
            publish_score=False,
            score=None,
            failure_kind="timeout",
            cleanup_uncertain=False,
            error=err_text or "Evaluation exceeded the execution time limit",
            receipt=receipt_copy,
        )
    if failure_kind == "candidate":
        return EvaluationOutcome(
            state="failed",
            terminal=True,
            attempt_finished=True,
            retryable=False,
            publish_score=False,
            score=None,
            failure_kind="candidate",
            cleanup_uncertain=False,
            error=err_text or "Candidate failed evaluation",
            receipt=receipt_copy,
        )
    if failure_kind == "contention":
        retry = retryable_flag is not False
        return EvaluationOutcome(
            state="contended" if retry else "failed",
            terminal=not retry,
            attempt_finished=True,
            retryable=retry,
            publish_score=False,
            score=None,
            failure_kind="contention",
            cleanup_uncertain=False,
            error=err_text or "GPU contention interrupted the evaluation",
            receipt=receipt_copy,
        )
    retry = retryable_flag is True
    return EvaluationOutcome(
        state="contended" if retry else "failed",
        terminal=not retry,
        attempt_finished=True,
        retryable=retry,
        publish_score=False,
        score=None,
        failure_kind=failure_kind or "infrastructure",
        cleanup_uncertain=False,
        error=err_text
        or ("Retryable evaluation infrastructure error" if retry else "Evaluation failed"),
        receipt=receipt_copy,
    )


def _classify_terminal_receipt(
    status: str,
    receipt_copy: Json,
    *,
    error: str | None,
    expected_scoring_contract_sha256: str | None,
) -> EvaluationOutcome:
    raw_kind = receipt_copy.get("failure_kind")
    failure_kind = (
        raw_kind if isinstance(raw_kind, str) and raw_kind in VALID_FAILURE_KINDS else None
    )
    public_error = receipt_copy.get("public_error")
    err_text = public_error if isinstance(public_error, str) and public_error.strip() else error

    if bool(receipt_copy.get("cleanup_uncertain")):
        return EvaluationOutcome(
            state="failed",
            terminal=True,
            attempt_finished=True,
            retryable=False,
            publish_score=False,
            score=None,
            failure_kind=failure_kind or "infrastructure",
            cleanup_uncertain=True,
            error=err_text or "Evaluation cleanup is uncertain; score withheld",
            receipt=receipt_copy,
        )
    if expected_scoring_contract_sha256 is not None and (
        receipt_copy.get("scoring_contract_sha256") != expected_scoring_contract_sha256
    ):
        return EvaluationOutcome(
            state="failed",
            terminal=True,
            attempt_finished=True,
            retryable=False,
            publish_score=False,
            score=None,
            failure_kind="infrastructure",
            cleanup_uncertain=False,
            error="Evaluator receipt scoring_contract_sha256 does not match pinned contract",
            receipt=receipt_copy,
        )
    if receipt_copy.get("passed") is True and status == "completed":
        score_ok, score = _extract_finite_score(receipt_copy)
        if not score_ok:
            return EvaluationOutcome(
                state="failed",
                terminal=True,
                attempt_finished=True,
                retryable=False,
                publish_score=False,
                score=None,
                failure_kind="infrastructure",
                cleanup_uncertain=False,
                error="Evaluator receipt returned a non-finite score",
                receipt=receipt_copy,
            )
        publish_score = (
            score is not None and receipt_copy.get("mode") in _RANKED_EVALUATOR_MODES
        )
        return EvaluationOutcome(
            state="completed",
            terminal=True,
            attempt_finished=True,
            retryable=False,
            publish_score=publish_score,
            score=score if publish_score else None,
            failure_kind=None,
            cleanup_uncertain=False,
            error=None,
            receipt=receipt_copy,
        )
    return _classify_unpassed_receipt(
        receipt_copy, failure_kind=failure_kind, err_text=err_text
    )


def classify_evaluation_outcome(
    status: str,
    receipt: Mapping[str, Any] | None,
    *,
    error: str | None = None,
    expected_scoring_contract_sha256: str | None = None,
) -> EvaluationOutcome:
    """Map an ``evaluator-service`` status and ``EvaluationReceipt`` to KernelBot semantics.

    Parameters
    ----------
    status : str
        Job status reported by ``evaluator-service`` (``queued``, ``running``,
        ``completed``, ``failed``, or ``cancelled``).
    receipt : Mapping[str, Any] or None
        Serialized ``EvaluationReceipt`` dictionary, if produced.
    error : str or None, optional
        Top-level server error string from the status envelope.
    expected_scoring_contract_sha256 : str or None, optional
        Pinned contract digest expected for ranked runs.

    Returns
    -------
    EvaluationOutcome
        Normalized scheduler state, retryability, and score-publication gate.
    """
    receipt_copy = dict(receipt) if isinstance(receipt, Mapping) else None

    if status in ACTIVE_EVALUATION_STATUSES:
        return EvaluationOutcome(
            state="claiming" if status == "queued" else "running",
            terminal=False,
            attempt_finished=False,
            retryable=False,
            publish_score=False,
            score=None,
            failure_kind=None,
            cleanup_uncertain=False,
            error=None,
            receipt=receipt_copy,
        )
    if status == "cancelled":
        uncertain = bool(receipt_copy.get("cleanup_uncertain")) if receipt_copy else False
        return EvaluationOutcome(
            state="cancelled",
            terminal=True,
            attempt_finished=True,
            retryable=False,
            publish_score=False,
            score=None,
            failure_kind=None,
            cleanup_uncertain=uncertain,
            error=error or "Evaluation cancelled",
            receipt=receipt_copy,
        )
    if status not in {"completed", "failed"}:
        return EvaluationOutcome(
            state="failed",
            terminal=True,
            attempt_finished=True,
            retryable=False,
            publish_score=False,
            score=None,
            failure_kind="infrastructure",
            cleanup_uncertain=False,
            error=error or f"Unknown evaluator status: {status!r}",
            receipt=receipt_copy,
        )
    if receipt_copy is None:
        return EvaluationOutcome(
            state="failed",
            terminal=True,
            attempt_finished=True,
            retryable=False,
            publish_score=False,
            score=None,
            failure_kind="infrastructure",
            cleanup_uncertain=False,
            error=error or "Evaluator finished without returning a receipt",
            receipt=None,
        )
    return _classify_terminal_receipt(
        status,
        receipt_copy,
        error=error,
        expected_scoring_contract_sha256=expected_scoring_contract_sha256,
    )


def _sanitized_campaign_payload(
    receipt: Mapping[str, Any],
    *,
    allow_score: bool,
    strip_internal: bool = True,
) -> Json:
    payload: Json = {}
    for key, value in receipt.items():
        if strip_internal and key == "internal_error":
            continue
        if key in {"hosted_compatibility", "hosted_timing", "hosted_timing_bindings"}:
            continue
        if key == "clock_evidence":
            payload[key] = _strip_sensitive_fields(value)
        else:
            payload[key] = value
    if not allow_score:
        payload["score"] = None
        payload["mean_sol_score"] = None
    return payload


def _build_profile_result(
    receipt: Mapping[str, Any], result_map: Json
) -> ProfileResult | None:
    report_raw = receipt.get("profile_report")
    counters_raw = receipt.get("counters_csv")
    audits = receipt.get("audit")
    workload = (
        str(audits[0].get("uuid", "selected-workload"))
        if isinstance(audits, list) and audits and isinstance(audits[0], Mapping)
        else "selected-workload"
    )
    if isinstance(report_raw, str) and report_raw:
        report_path = Path(report_raw)
        counters_path = (
            Path(counters_raw)
            if isinstance(counters_raw, str) and counters_raw
            else report_path.with_name("counters.csv")
        )
        if report_path.is_file() and counters_path.is_file():
            archive = io.BytesIO()
            with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zf:
                zf.write(report_path, "profile.ncu-rep")
                zf.write(counters_path, "counters.csv")
            result_map.update(
                {
                    "benchmark-count": 1,
                    "benchmark.0.spec": workload,
                    "benchmark.0.report": base64.b64encode(
                        counters_path.read_bytes(), altchars=b"+*"
                    ).decode("ascii"),
                }
            )
            return ProfileResult(
                "ncu",
                base64.b64encode(archive.getvalue()).decode("ascii"),
                None,
            )
    return ProfileResult("ncu", "", None)


def _single_full_result(
    receipt: Mapping[str, Any],
    mode: SubmissionMode,
    *,
    host: str,
    started: dt.datetime,
    ended: dt.datetime,
    allow_score: bool,
    completed: bool = True,
) -> FullResult:
    passed = receipt.get("passed") is True
    success = completed and passed and not receipt.get("cleanup_uncertain")
    campaign = _sanitized_campaign_payload(receipt, allow_score=allow_score and success)
    campaign["publish_score"] = allow_score and success
    measurements = receipt.get("workload_us") or {}
    if isinstance(measurements, Mapping):
        items = list(measurements.items())
    elif isinstance(measurements, list):
        items = [(f"workload-{idx}", val) for idx, val in enumerate(measurements)]
    else:
        items = []

    result_map: Json = {
        "benchmark-count": len(items),
        "test-count": 0,
        "campaign": campaign,
    }
    for index, (spec, value) in enumerate(items):
        result_map.update(
            {
                f"benchmark.{index}.mean": float(value) * 1000.0,
                f"benchmark.{index}.std": 0.0,
                f"benchmark.{index}.err": 0.0,
                f"benchmark.{index}.spec": str(spec),
            }
        )

    profile: ProfileResult | None = None
    if mode == SubmissionMode.PROFILE and success:
        profile = _build_profile_result(receipt, result_map)

    duration = float(receipt.get("elapsed_seconds") or max(0.0, (ended - started).total_seconds()))
    if not math.isfinite(duration) or duration < 0:
        duration = 0.0

    run = RunResult(
        success=success,
        passed=passed,
        command="evaluator-service HTTP/UDS",
        stdout="",
        stderr=str(receipt.get("public_error") or ""),
        exit_code=0 if success else int(receipt.get("returncode") or 1),
        duration=duration,
        result=result_map,
    )
    entry = EvalResult(started, ended, None, run, profile)
    if mode == SubmissionMode.PROFILE:
        runs = {"profile": entry}
    elif mode in {SubmissionMode.LEADERBOARD, SubmissionMode.PRIVATE}:
        runs = {"test": entry, "benchmark": entry, "leaderboard": entry}
    else:
        runs = {"test": entry}

    return FullResult(
        success=True,
        error="",
        runs=runs,
        system=SystemInfo(
            gpu=str(receipt.get("gpu_uuid") or ""),
            runtime="CUDA",
            hostname=str(receipt.get("host") or host),
        ),
    )


def receipt_to_full_results(
    receipt: Mapping[str, Any],
    mode: SubmissionMode,
    *,
    host: str = EXECUTION_BACKEND_EVALUATOR_HTTP,
    started: dt.datetime | None = None,
    ended: dt.datetime | None = None,
) -> list[FullResult]:
    """Convert an ``EvaluationReceipt`` dictionary into KernelBot ``FullResult`` entries.

    Parameters
    ----------
    receipt : Mapping[str, Any]
        Terminal ``EvaluationReceipt`` from ``evaluator-service``.
    mode : SubmissionMode
        KernelBot submission mode (``LEADERBOARD``, ``TEST``, or ``PROFILE``).
    host : str, default="evaluator-http"
        Fallback host identifier if the receipt omits ``host``.
    started, ended : datetime or None, optional
        UTC timestamps bracketing execution.

    Returns
    -------
    list of FullResult
        Two entries ``[public, private]`` for ``SubmissionMode.LEADERBOARD``,
        or one entry for ``TEST`` / ``PROFILE``.
    """
    end_ts = ended or dt.datetime.now(dt.timezone.utc)
    elapsed = receipt.get("elapsed_seconds")
    if started is not None:
        start_ts = started
    elif isinstance(elapsed, (int, float)) and math.isfinite(elapsed) and elapsed >= 0:
        start_ts = end_ts - dt.timedelta(seconds=float(elapsed))
    else:
        start_ts = end_ts

    score_ok, score = _extract_finite_score(receipt)
    allow_score = (
        mode in {SubmissionMode.LEADERBOARD, SubmissionMode.PRIVATE}
        and receipt.get("mode") in _RANKED_EVALUATOR_MODES
        and score_ok
        and score is not None
    )

    if mode != SubmissionMode.LEADERBOARD:
        return [
            _single_full_result(
                receipt,
                mode,
                host=host,
                started=start_ts,
                ended=end_ts,
                allow_score=allow_score,
            )
        ]

    pass_map = receipt.get("passes")
    if not isinstance(pass_map, Mapping):
        pass_map = receipt.get("pass_receipts")

    public_receipt: Mapping[str, Any] = receipt
    private_receipt: Mapping[str, Any] = receipt
    if isinstance(pass_map, Mapping):
        pub_candidate = pass_map.get("public")
        priv_candidate = pass_map.get("private")
        if isinstance(pub_candidate, Mapping):
            public_receipt = {**receipt, **pub_candidate}
        if isinstance(priv_candidate, Mapping):
            private_receipt = {**receipt, **priv_candidate}

    public_result = _single_full_result(
        public_receipt,
        SubmissionMode.LEADERBOARD,
        host=host,
        started=start_ts,
        ended=end_ts,
        allow_score=allow_score,
    )
    private_result = _single_full_result(
        private_receipt,
        SubmissionMode.PRIVATE,
        host=host,
        started=start_ts,
        ended=end_ts,
        allow_score=allow_score,
    )
    return [public_result, private_result]


def sol_score_provider(result: FullResult, task: LeaderboardTask) -> float:
    """Extract a validated SOL score from a KernelBot ``FullResult``.

    Parameters
    ----------
    result : FullResult
        Native evaluation result built from an ``EvaluationReceipt``.
    task : LeaderboardTask
        Task metadata associated with the leaderboard.

    Returns
    -------
    float
        Finite SOL score for ranking.
    """
    del task
    leaderboard_run = result.runs.get("leaderboard")
    if leaderboard_run is None or leaderboard_run.run is None:
        raise ValueError("Missing leaderboard run in evaluation result")
    campaign = leaderboard_run.run.result.get("campaign")
    if not isinstance(campaign, Mapping):
        raise TypeError("Missing campaign receipt payload in evaluation result")
    if campaign.get("cleanup_uncertain"):
        raise ValueError("Refusing to score an evaluation with uncertain cleanup")
    if campaign.get("passed") is not True:
        raise ValueError("Refusing to score an unsuccessful evaluation")
    ok, score = _extract_finite_score(campaign)
    if not ok or score is None:
        raise ValueError("Evaluator receipt did not provide a finite SOL score")
    return score


@dataclasses.dataclass(frozen=True)
class EvaluatorHttpConfig:
    """Configuration for ``EvaluatorHttpRunner`` (``execution_backend="evaluator-http"``).

    Attributes
    ----------
    socket_path : Path
        Mounted Unix domain socket path for ``evaluator-service``.
    preset : str, default="sol_b200_official_strict"
        Evaluator preset for official ranked submissions.
    overrides : tuple of str, optional
        Hydra overrides applied to official ranked submissions.
    config_dirs : tuple of str, optional
        Extra evaluator config directories passed to ``evaluator-service``.
    self_check_preset : str, default="sol_b200_diagnostic"
        Evaluator preset for ``SubmissionMode.TEST`` (``self_check``) runs.
    self_check_overrides : tuple of str, optional
        Hydra overrides for ``self_check`` runs.
    profile_preset : str, default="sol_b200_profile"
        Evaluator preset for ``SubmissionMode.PROFILE`` (``ncu``) runs.
    profile_overrides : tuple of str, optional
        Hydra overrides for ``profile`` runs.
    gpu_name : str, default="CampaignB200"
        Logical KernelBot GPU target name.
    host_alias : str, default="evaluator-http"
        Logical host label recorded in ``leaderboard.gpu_attempt``.
    task_id : str or None, optional
        Default task identifier sent to ``evaluator-service``.
    candidate_staging_dir : Path or None, optional
        Directory where KernelBot writes immutable candidate bundles when the
        caller has not already supplied ``candidate_path`` in ``req.context``.
    state_dir : Path or None, optional
        Optional local directory persisting ``attempt_id -> evaluator_job_id``
        mappings for restart recovery alongside PostgreSQL attempt metadata.
    eligible_uuids : tuple of str or None, optional
        Optional physical GPU UUID allowlist forwarded to ``evaluator-service``.
    wall_timeout_s : float, default=600.0
        Per-evaluation wall-time budget in seconds.
    queue_timeout_s : float, default=3600.0
        Default queue deadline offset in seconds from admission time.
    max_outstanding_per_agent : int or None, default=2
        Maximum concurrent scheduled submissions per agent.
    max_retryable_attempts : int or None, default=3
        Maximum retryable (contention/infrastructure) re-queues per submission.
    poll_interval_s : float, default=1.0
        Polling interval used by synchronous ``run_submission`` calls.
    request_timeout_s : float, default=15.0
        Per-RPC HTTP/UDS socket timeout in seconds.
    unreachable_grace_s : float, default=30.0
        Grace window while polling an unreachable ``evaluator.sock`` before
        marking the attempt retryably contended.
    expected_scoring_contract_sha256 : str or None, optional
        Optional pre-pinned contract digest verified against ``POST /v1/preview``.
    schedule_non_ranked : bool, default=True
        Whether ``TEST`` and ``PROFILE`` submissions are also scheduled through
        ``DurableGpuScheduler`` for durable ``evaluator_job_id`` tracking.
    """

    socket_path: Path
    preset: str = "sol_b200_official_strict"
    overrides: tuple[str, ...] = ()
    config_dirs: tuple[str, ...] = ()
    self_check_preset: str = "sol_b200_diagnostic"
    self_check_overrides: tuple[str, ...] = ()
    profile_preset: str = "sol_b200_profile"
    profile_overrides: tuple[str, ...] = ()
    gpu_name: str = "CampaignB200"
    host_alias: str = EXECUTION_BACKEND_EVALUATOR_HTTP
    task_id: str | None = None
    candidate_staging_dir: Path | None = None
    state_dir: Path | None = None
    eligible_uuids: tuple[str, ...] | None = None
    wall_timeout_s: float = 600.0
    queue_timeout_s: float = 3600.0
    max_outstanding_per_agent: int | None = 2
    max_retryable_attempts: int | None = 3
    poll_interval_s: float = 1.0
    request_timeout_s: float = 15.0
    unreachable_grace_s: float = 30.0
    expected_scoring_contract_sha256: str | None = None
    schedule_non_ranked: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.socket_path, Path):
            object.__setattr__(self, "socket_path", Path(self.socket_path))
        if self.candidate_staging_dir is not None and not isinstance(
            self.candidate_staging_dir, Path
        ):
            object.__setattr__(
                self, "candidate_staging_dir", Path(self.candidate_staging_dir)
            )
        if self.state_dir is not None and not isinstance(self.state_dir, Path):
            object.__setattr__(self, "state_dir", Path(self.state_dir))
        if not self.preset:
            raise ValueError("preset must be non-empty")
        if not self.gpu_name:
            raise ValueError("gpu_name must be non-empty")
        if not self.host_alias:
            raise ValueError("host_alias must be non-empty")
        if not math.isfinite(self.wall_timeout_s) or self.wall_timeout_s <= 0:
            raise ValueError("wall_timeout_s must be positive and finite")
        if not math.isfinite(self.queue_timeout_s) or self.queue_timeout_s <= 0:
            raise ValueError("queue_timeout_s must be positive and finite")
        if not math.isfinite(self.unreachable_grace_s) or self.unreachable_grace_s < 0:
            raise ValueError("unreachable_grace_s must be non-negative and finite")


def _extract_clock_evidence(receipt: Mapping[str, Any] | None) -> Json:
    if not isinstance(receipt, Mapping):
        return {}
    raw = receipt.get("clock_evidence")
    if not isinstance(raw, Mapping):
        return {}
    cleaned = _strip_sensitive_fields(raw)
    return cleaned if isinstance(cleaned, dict) else {}


def _verdict_for_outcome(outcome: EvaluationOutcome) -> str | None:
    if outcome.state == "completed":
        return "success"
    if outcome.state == "timed_out":
        return "time_limit_exceeded"
    if outcome.state == "cancelled":
        return "cancelled"
    if outcome.state == "failed":
        return "failure"
    return None


class EvaluatorHttpRunner(Launcher):
    """Thin KernelBot launcher and scheduler runner delegating to ``evaluator-service``.

    Implements ``execution_backend="evaluator-http"`` for ``DurableGpuScheduler``
    (``prepare``, ``claim``, ``status``, ``status_attempt``, ``cancel``,
    ``cancel_attempt``, ``results``) as well as ``Launcher.run_submission``.

    Parameters
    ----------
    config : EvaluatorHttpConfig
        Socket, preset, timeout, and recovery settings.
    client : EvaluatorHttpClient or None, optional
        Pre-constructed HTTP-over-UDS client (primarily for testing).
    prepare_hook : callable, optional
        Optional hook ``(req, mode, sub_id, request) -> request`` allowing a
        deployment adapter to enrich frozen request fields (such as custom
        ``candidate_path``, ``job_dir``, ``queue_deadline``, or ``case_id``).
    clock_fn : callable, optional
        Monotonic clock used for disconnect grace windows.
    """

    execution_backend: Literal["evaluator-http"] = EXECUTION_BACKEND_EVALUATOR_HTTP
    booking_hosts: tuple[str, ...] = ()

    def __init__(
        self,
        config: EvaluatorHttpConfig,
        *,
        client: EvaluatorHttpClient | None = None,
        prepare_hook: PrepareHook | None = None,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        gpu = get_gpu_by_name(config.gpu_name)
        if gpu is None:
            gpu = register_gpu(
                config.gpu_name,
                value=config.gpu_name,
                runner="EvaluatorHttp",
                arch="100",
            )
        self.name = "Evaluator HTTP"
        self.gpus = [gpu]  # type: ignore[assignment]
        self.gpu_name = gpu.name
        self.config = config
        self.client = client or EvaluatorHttpClient(
            config.socket_path,
            timeout=config.request_timeout_s,
        )
        self._prepare_hook = prepare_hook
        self._clock = clock_fn
        self._lock = threading.Lock()
        self._pinned_preview: Json | None = None
        self._pinned_scoring_contract_sha256: str | None = None
        self._attempt_records: dict[str, Json] = {}
        self._unreachable_since: dict[str, float] = {}

    @property
    def pinned_scoring_contract_sha256(self) -> str | None:
        """Return the cached pinned ``scoring_contract_sha256`` digest, if resolved."""
        with self._lock:
            return self._pinned_scoring_contract_sha256

    @property
    def pinned_preview(self) -> Json | None:
        """Return a copy of the cached ``/v1/preview`` payload, if resolved."""
        with self._lock:
            return dict(self._pinned_preview) if self._pinned_preview is not None else None

    def pin_scoring_contract(self, *, refresh: bool = False) -> str:
        """Fetch and pin ``scoring_contract_sha256`` via ``POST /v1/preview``.

        Parameters
        ----------
        refresh : bool, default=False
            Force re-fetching from ``evaluator-service`` even if already cached.

        Returns
        -------
        str
            Pinned ``scoring_contract_sha256`` digest.

        Raises
        ------
        EvaluatorContractMismatchError
            If ``config.expected_scoring_contract_sha256`` is set and differs
            from the preview response.
        """
        with self._lock:
            if not refresh and self._pinned_scoring_contract_sha256 is not None:
                return self._pinned_scoring_contract_sha256

        preview = self.client.preview(
            preset=self.config.preset,
            overrides=self.config.overrides,
            config_dirs=self.config.config_dirs,
        )
        digest = str(preview["scoring_contract_sha256"])
        expected = self.config.expected_scoring_contract_sha256
        if expected is not None and digest != expected:
            raise EvaluatorContractMismatchError(
                "Evaluator /v1/preview scoring_contract_sha256 does not match configured pin: "
                f"expected={expected}, observed={digest}",
                retryable=False,
                request_sent=True,
            )

        with self._lock:
            self._pinned_preview = dict(preview)
            self._pinned_scoring_contract_sha256 = digest
        return digest

    def verify_startup(self) -> Json:
        """Verify ``evaluator-service`` health and pin ``scoring_contract_sha256``.

        Returns
        -------
        dict of str to Any
            Combined ``health``, ``preview``, and ``scoring_contract_sha256`` summary.
        """
        health = self.client.health()
        if health.get("status") != "ok":
            raise EvaluatorHttpError(
                f"Evaluator service is not healthy: {health!r}",
                retryable=True,
                request_sent=True,
            )
        digest = self.pin_scoring_contract(refresh=True)
        return {
            "health": health,
            "preview": self.pinned_preview,
            "scoring_contract_sha256": digest,
        }

    def _attempt_file(self, attempt_id: str) -> Path | None:
        if self.config.state_dir is None:
            return None
        if not _ATTEMPT_SAFE.fullmatch(attempt_id):
            raise ValueError(f"Unsafe attempt identifier: {attempt_id!r}")
        return self.config.state_dir / "attempts" / f"{attempt_id}.json"

    def _save_attempt_record(self, attempt_id: str, record: Mapping[str, Any]) -> None:
        copied = dict(record)
        with self._lock:
            self._attempt_records[attempt_id] = copied
        path = self._attempt_file(attempt_id)
        if path is not None:
            _atomic_write_json(path, copied)

    def _load_attempt_record(
        self, attempt_id: str, attempt_metadata: Mapping[str, Any] | None = None
    ) -> Json | None:
        with self._lock:
            cached = self._attempt_records.get(attempt_id)
            if cached is not None:
                return dict(cached)
        if isinstance(attempt_metadata, Mapping) and attempt_metadata.get("evaluator_job_id"):
            recovered = dict(attempt_metadata)
            with self._lock:
                self._attempt_records[attempt_id] = recovered
            return recovered
        path = self._attempt_file(attempt_id)
        if path is not None and path.is_file():
            try:
                loaded = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return None
            if isinstance(loaded, dict):
                with self._lock:
                    self._attempt_records[attempt_id] = dict(loaded)
                return loaded
        return None

    def _stage_candidate(self, code: str, sub_id: int) -> tuple[str, str]:
        encoded = code.encode("utf-8")
        digest = hashlib.sha256(encoded).hexdigest()
        base = self.config.candidate_staging_dir or (
            self.config.state_dir / "candidates" if self.config.state_dir is not None else None
        )
        if base is None:
            raise ValueError(
                "candidate_path must be provided in submission context or "
                "candidate_staging_dir/state_dir must be configured"
            )
        base.mkdir(parents=True, mode=0o755, exist_ok=True)
        target = base / f"sub-{sub_id}-{digest[:16]}.json"
        if not target.exists():
            with tempfile.NamedTemporaryFile(
                dir=base, mode="wb", delete=False
            ) as fp:
                tmp = Path(fp.name)
                try:
                    fp.write(encoded)
                    fp.flush()
                    os.fsync(fp.fileno())
                except BaseException:
                    tmp.unlink(missing_ok=True)
                    raise
            os.chmod(tmp, 0o444)
            os.replace(tmp, target)
        return str(target), digest

    def _mode_parameters(
        self, mode: SubmissionMode, context: Mapping[str, Any]
    ) -> tuple[str, list[str], list[str], str | None]:
        extra_overrides = [
            str(item) for item in (context.get("overrides") or ())
        ]
        if mode == SubmissionMode.LEADERBOARD:
            digest = self.pin_scoring_contract()
            preset = str(context.get("preset") or self.config.preset)
            overrides = [*self.config.overrides, *extra_overrides]
            return preset, overrides, ["public", "private"], digest
        if mode == SubmissionMode.PROFILE:
            preset = str(context.get("preset") or self.config.profile_preset)
            overrides = [*self.config.profile_overrides, *extra_overrides]
            return preset, overrides, ["public"], None
        preset = str(context.get("preset") or self.config.self_check_preset)
        overrides = [*self.config.self_check_overrides, *extra_overrides]
        return preset, overrides, ["public"], None

    def prepare(
        self, req: ProcessedSubmissionRequest, mode: SubmissionMode, sub_id: int
    ) -> Json | None:
        """Freeze an ``evaluator-http`` submission request at admission time.

        Pins ``scoring_contract_sha256`` via ``POST /v1/preview`` for ranked
        submissions and returns the durable request payload stored in
        ``leaderboard.gpu_job``.
        """
        if not req.gpus or self.gpu_name not in req.gpus:
            return None
        if list(req.gpus) != [self.gpu_name]:
            raise ValueError("Evaluator HTTP runner requires a single logical GPU target")
        if mode != SubmissionMode.LEADERBOARD and not self.config.schedule_non_ranked:
            return None

        context = dict(req.context or {})
        preset, overrides, passes, expected_digest = self._mode_parameters(mode, context)

        candidate_path = context.get("candidate_path")
        candidate_sha256 = hashlib.sha256(req.code.encode("utf-8")).hexdigest()
        if not isinstance(candidate_path, str) or not candidate_path.strip():
            candidate_path, candidate_sha256 = self._stage_candidate(req.code, sub_id)

        task_id = context.get("task_id")
        if (
            task_id is None
            and req.task is not None
            and isinstance(req.task.extension_data, Mapping)
        ):
            task_id = req.task.extension_data.get("task_id")
        if task_id is None:
            task_id = self.config.task_id

        wall_timeout_s = float(
            context.get("wall_timeout_s", self.config.wall_timeout_s)
        )
        queue_deadline = float(
            context.get("queue_deadline", time.time() + self.config.queue_timeout_s)
        )
        eligible_uuids = context.get("eligible_uuids")
        if eligible_uuids is None and self.config.eligible_uuids is not None:
            eligible_uuids = list(self.config.eligible_uuids)

        profile_workload = context.get("profile_workload")
        if (
            profile_workload is None
            and mode == SubmissionMode.PROFILE
            and isinstance(req.profile_options, Mapping)
        ):
            profile_workload = req.profile_options.get("workload")

        request: Json = {
            "execution_backend": self.execution_backend,
            "hosts": [self.config.host_alias],
            "placement_policy": str(context.get("placement_policy") or "pooled"),
            "queue_deadline": queue_deadline,
            "execution_timeout_seconds": wall_timeout_s,
            "submission_id": sub_id,
            "mode": mode.value,
            "preset": preset,
            "overrides": overrides,
            "config_dirs": list(context.get("config_dirs") or self.config.config_dirs),
            "candidate_path": candidate_path,
            "candidate_sha256": candidate_sha256,
            "task_id": str(task_id) if task_id is not None else None,
            "passes": list(context.get("passes") or passes),
            "expected_scoring_contract_sha256": expected_digest,
            "wall_timeout_s": wall_timeout_s,
            "eligible_uuids": list(eligible_uuids) if eligible_uuids is not None else None,
            "job_dir": str(context["job_dir"]) if context.get("job_dir") else None,
            "profile_workload": (
                str(profile_workload) if profile_workload is not None else None
            ),
            "check_hosted_compatibility": context.get("check_hosted_compatibility") is True,
            "agent_id": str(context.get("agent_id") or req.user_id),
            "case_id": str(context.get("case_id") or req.leaderboard),
            "max_outstanding_per_agent": context.get(
                "max_outstanding_per_agent", self.config.max_outstanding_per_agent
            ),
            "max_retryable_attempts": context.get(
                "max_retryable_attempts", self.config.max_retryable_attempts
            ),
        }
        if self._prepare_hook is not None:
            request = self._prepare_hook(req, mode, sub_id, request)
        return request

    @staticmethod
    def job_id_for_attempt(request: Mapping[str, Any], attempt_id: str) -> str:
        """Build the deterministic idempotent ``job_id`` for one submission attempt."""
        sub_id = request.get("submission_id")
        if sub_id is not None:
            return f"{sub_id}:{attempt_id}"
        return attempt_id

    @staticmethod
    def _attach_receipt_telemetry(reply: Json, receipt: Mapping[str, Any] | None) -> None:
        if receipt is None:
            return
        reply["evaluation_receipt"] = dict(receipt)
        if receipt.get("gpu_uuid") is not None:
            reply["gpu_uuid"] = receipt["gpu_uuid"]
        if isinstance(receipt.get("gpu_index"), int):
            reply["gpu_index"] = receipt["gpu_index"]
        if isinstance(receipt.get("gpu_seconds"), (int, float)):
            reply["gpu_seconds"] = max(0.0, float(receipt["gpu_seconds"]))
        clock_evidence = _extract_clock_evidence(receipt)
        if clock_evidence:
            reply["clock_evidence"] = clock_evidence

    def _build_scheduler_reply(
        self,
        *,
        host: str,
        attempt_id: str,
        job_id: str,
        evaluator_job_id: str,
        mode: str,
        response: Mapping[str, Any],
        expected_scoring_contract_sha256: str | None,
    ) -> Json:
        status = str(response.get("status", "failed"))
        receipt = response.get("receipt")
        server_error = response.get("error")
        outcome = classify_evaluation_outcome(
            status,
            receipt if isinstance(receipt, Mapping) else None,
            error=str(server_error) if isinstance(server_error, str) and server_error else None,
            expected_scoring_contract_sha256=expected_scoring_contract_sha256,
        )
        reply: Json = {
            "execution_backend": self.execution_backend,
            "host": host,
            "attempt_id": attempt_id,
            "job_id": job_id,
            "evaluator_job_id": evaluator_job_id,
            "mode": mode,
            "state": outcome.state,
            "retryable": outcome.retryable,
            "publish_score": outcome.publish_score,
            "cleanup_uncertain": outcome.cleanup_uncertain,
            "expected_scoring_contract_sha256": expected_scoring_contract_sha256,
        }
        if outcome.failure_kind is not None:
            reply["failure_kind"] = outcome.failure_kind
        if outcome.error is not None:
            reply["error"] = outcome.error
        if outcome.publish_score and outcome.score is not None:
            reply["score"] = outcome.score
        verdict = _verdict_for_outcome(outcome)
        if verdict is not None:
            reply["host_receipt"] = {"verdict": verdict}
        self._attach_receipt_telemetry(reply, outcome.receipt)
        if response.get("acquired_at") is not None:
            reply["acquired_at"] = response["acquired_at"]
        elif outcome.state == "running":
            reply["acquired_at"] = time.time()
        if outcome.attempt_finished:
            reply["finished_at"] = time.time()
        return reply

    def _submit_attempt_sync(self, host: str, attempt_id: str, request: Json) -> Json:
        if host != self.config.host_alias and host not in request.get("hosts", ()):
            raise ValueError(f"Host {host!r} is outside configured evaluator-http hosts")

        existing = self._load_attempt_record(attempt_id)
        if existing and existing.get("evaluator_job_id"):
            fallback_mode = request.get("mode") or SubmissionMode.LEADERBOARD.value
            return self._poll_attempt_sync(
                host,
                attempt_id,
                str(existing["evaluator_job_id"]),
                job_id=str(
                    existing.get("job_id") or self.job_id_for_attempt(request, attempt_id)
                ),
                mode=str(existing.get("mode") or fallback_mode),
                expected_digest=existing.get("expected_scoring_contract_sha256"),
                private="_grant_authority" in request,
            )

        job_id = self.job_id_for_attempt(request, attempt_id)
        mode = str(request.get("mode") or SubmissionMode.LEADERBOARD.value)
        expected_digest = request.get("expected_scoring_contract_sha256")
        if mode == SubmissionMode.LEADERBOARD.value and not expected_digest:
            expected_digest = self.pin_scoring_contract()

        wall_timeout = request.get("wall_timeout_s", request.get("execution_timeout_seconds"))
        raw_profile_workload = request.get("profile_workload")
        profile_workload = (
            str(raw_profile_workload)
            if isinstance(raw_profile_workload, str) and raw_profile_workload.strip()
            else None
        )
        try:
            response = self.client.submit_evaluation(
                job_id=job_id,
                preset=str(request["preset"]),
                overrides=request.get("overrides") or (),
                config_dirs=request.get("config_dirs") or (),
                candidate_path=str(request["candidate_path"]),
                task_id=request.get("task_id"),
                passes=request.get("passes"),
                expected_scoring_contract_sha256=expected_digest,
                wall_timeout_s=wall_timeout,
                eligible_uuids=request.get("eligible_uuids"),
                job_dir=request.get("job_dir"),
                profile_workload=profile_workload,
                check_hosted_compatibility=request.get("check_hosted_compatibility") is True,
                wait=False,
            )
        except EvaluatorContractMismatchError as exc:
            return {
                "execution_backend": self.execution_backend,
                "host": host,
                "attempt_id": attempt_id,
                "job_id": job_id,
                "mode": mode,
                "state": "failed",
                "retryable": False,
                "publish_score": False,
                "cleanup_uncertain": False,
                "failure_kind": "infrastructure",
                "error": str(exc),
                "finished_at": time.time(),
            }
        except EvaluatorUnavailableError as exc:
            if not exc.request_sent:
                return {
                    "execution_backend": self.execution_backend,
                    "host": host,
                    "attempt_id": attempt_id,
                    "job_id": job_id,
                    "mode": mode,
                    "state": "busy",
                    "retryable": True,
                    "error": str(exc),
                }
            return {
                "execution_backend": self.execution_backend,
                "host": host,
                "attempt_id": attempt_id,
                "job_id": job_id,
                "mode": mode,
                "state": "reconciling",
                "error": str(exc),
            }
        except EvaluatorHttpError as exc:
            if "_grant_authority" in request and exc.request_sent and exc.status_code is None:
                return {"state": "reconciling", "job_id": job_id}
            return {
                "execution_backend": self.execution_backend,
                "host": host,
                "attempt_id": attempt_id,
                "job_id": job_id,
                "mode": mode,
                "state": "failed",
                "retryable": False,
                "publish_score": False,
                "cleanup_uncertain": False,
                "failure_kind": "infrastructure",
                "error": str(exc),
                "finished_at": time.time(),
            }

        evaluator_job_id = str(response["evaluation_id"])
        self._save_attempt_record(
            attempt_id,
            {
                "attempt_id": attempt_id,
                "job_id": job_id,
                "evaluator_job_id": evaluator_job_id,
                "submission_id": request.get("submission_id"),
                "mode": mode,
                "expected_scoring_contract_sha256": expected_digest,
            },
        )
        with self._lock:
            self._unreachable_since.pop(attempt_id, None)
        return self._build_scheduler_reply(
            host=host,
            attempt_id=attempt_id,
            job_id=job_id,
            evaluator_job_id=evaluator_job_id,
            mode=mode,
            response=response,
            expected_scoring_contract_sha256=expected_digest,
        )

    def _poll_attempt_sync(
        self,
        host: str,
        attempt_id: str,
        evaluator_job_id: str,
        *,
        job_id: str,
        mode: str,
        expected_digest: str | None,
        private: bool = False,
    ) -> Json:
        try:
            response = self.client.get_evaluation(evaluator_job_id)
        except EvaluatorUnavailableError as exc:
            now = self._clock()
            with self._lock:
                first_seen = self._unreachable_since.setdefault(attempt_id, now)
            if private or now - first_seen < self.config.unreachable_grace_s:
                return {
                    "execution_backend": self.execution_backend,
                    "host": host,
                    "attempt_id": attempt_id,
                    "job_id": job_id,
                    "evaluator_job_id": evaluator_job_id,
                    "mode": mode,
                    "state": "reconciling",
                    "error": str(exc),
                }
            with self._lock:
                self._unreachable_since.pop(attempt_id, None)
            return {
                "execution_backend": self.execution_backend,
                "host": host,
                "attempt_id": attempt_id,
                "job_id": job_id,
                "evaluator_job_id": evaluator_job_id,
                "mode": mode,
                "state": "contended",
                "retryable": True,
                "publish_score": False,
                "cleanup_uncertain": False,
                "failure_kind": "infrastructure",
                "error": f"Evaluator remained unreachable past grace window: {exc}",
                "finished_at": time.time(),
            }
        except EvaluatorHttpError as exc:
            with self._lock:
                self._unreachable_since.pop(attempt_id, None)
            if private:
                return {
                    "state": "reconciling", "job_id": job_id, "evaluator_job_id": evaluator_job_id
                }
            if exc.status_code == 404:
                return {
                    "execution_backend": self.execution_backend,
                    "host": host,
                    "attempt_id": attempt_id,
                    "job_id": job_id,
                    "evaluator_job_id": evaluator_job_id,
                    "mode": mode,
                    "state": "absent",
                    "retryable": True,
                    "error": str(exc),
                    "finished_at": time.time(),
                }
            return {
                "execution_backend": self.execution_backend,
                "host": host,
                "attempt_id": attempt_id,
                "job_id": job_id,
                "evaluator_job_id": evaluator_job_id,
                "mode": mode,
                "state": "failed",
                "retryable": False,
                "publish_score": False,
                "cleanup_uncertain": False,
                "failure_kind": "infrastructure",
                "error": str(exc),
                "finished_at": time.time(),
            }

        with self._lock:
            self._unreachable_since.pop(attempt_id, None)
        return self._build_scheduler_reply(
            host=host,
            attempt_id=attempt_id,
            job_id=job_id,
            evaluator_job_id=evaluator_job_id,
            mode=mode,
            response=response,
            expected_scoring_contract_sha256=expected_digest,
        )

    def _status_attempt_sync(
        self,
        host: str,
        attempt_id: str,
        request: Json | None = None,
        attempt_metadata: Mapping[str, Any] | None = None,
    ) -> Json:
        record = self._load_attempt_record(attempt_id, attempt_metadata)
        if record and record.get("evaluator_job_id"):
            evaluator_job_id = str(record["evaluator_job_id"])
            job_id = str(
                record.get("job_id")
                or (self.job_id_for_attempt(request, attempt_id) if request else attempt_id)
            )
            mode = str(
                record.get("mode")
                or (request.get("mode") if request else None)
                or SubmissionMode.LEADERBOARD.value
            )
            expected_digest = record.get("expected_scoring_contract_sha256")
            if expected_digest is None and request is not None:
                expected_digest = request.get("expected_scoring_contract_sha256")
            return self._poll_attempt_sync(
                host,
                attempt_id,
                evaluator_job_id,
                job_id=job_id,
                mode=mode,
                expected_digest=expected_digest,
                private=bool(request and "_grant_authority" in request),
            )

        # KernelBot restarted after committing the attempt row but before
        # persisting evaluator_job_id: re-submit with the exact idempotent job_id
        # so evaluator-service returns the already-existing evaluation record.
        if request is not None:
            recovered = self._submit_attempt_sync(host, attempt_id, request)
            if "_grant_authority" in request and not recovered.get("evaluator_job_id"):
                # A failed replay cannot establish whether the first request reached the host.
                return {"state": "reconciling"}
            return recovered

        return {
            "execution_backend": self.execution_backend,
            "host": host,
            "attempt_id": attempt_id,
            "state": "absent",
        }

    def _cancel_attempt_sync(
        self,
        host: str,
        attempt_id: str,
        request: Json | None = None,
        attempt_metadata: Mapping[str, Any] | None = None,
    ) -> Json:
        record = self._load_attempt_record(attempt_id, attempt_metadata)
        evaluator_job_id = (
            str(record["evaluator_job_id"])
            if record and record.get("evaluator_job_id")
            else None
        )
        job_id = str(
            (record or {}).get("job_id")
            or (self.job_id_for_attempt(request, attempt_id) if request else attempt_id)
        )
        mode = str(
            (record or {}).get("mode")
            or (request.get("mode") if request else None)
            or SubmissionMode.LEADERBOARD.value
        )
        expected_digest = (record or {}).get("expected_scoring_contract_sha256")
        if expected_digest is None and request is not None:
            expected_digest = request.get("expected_scoring_contract_sha256")

        if evaluator_job_id is None:
            if request and "_grant_authority" in request:
                # A lost submission acknowledgement cannot prove cancellation.
                # Never create a new evaluation to discover a cancellation target.
                return {"state": "reconciling", "job_id": job_id}
            return {
                "execution_backend": self.execution_backend,
                "host": host,
                "attempt_id": attempt_id,
                "job_id": job_id,
                "mode": mode,
                "state": "cancelled",
                "retryable": False,
                "publish_score": False,
                "cleanup_uncertain": False,
                "finished_at": time.time(),
            }

        try:
            cancel_resp = self.client.cancel_evaluation(evaluator_job_id)
        except EvaluatorUnavailableError as exc:
            return {
                "execution_backend": self.execution_backend,
                "host": host,
                "attempt_id": attempt_id,
                "job_id": job_id,
                "evaluator_job_id": evaluator_job_id,
                "mode": mode,
                "state": "reconciling",
                "error": str(exc),
            }
        except EvaluatorHttpError as exc:
            if request and "_grant_authority" in request:
                return {
                    "state": "reconciling", "job_id": job_id, "evaluator_job_id": evaluator_job_id
                }
            if exc.status_code == 404:
                return {
                    "execution_backend": self.execution_backend,
                    "host": host,
                    "attempt_id": attempt_id,
                    "job_id": job_id,
                    "evaluator_job_id": evaluator_job_id,
                    "mode": mode,
                    "state": "cancelled",
                    "retryable": False,
                    "publish_score": False,
                    "cleanup_uncertain": False,
                    "finished_at": time.time(),
                }
            raise

        cancel_status = str(cancel_resp.get("status", "cancelled"))
        if cancel_status in {"completed", "failed"} or (
            cancel_status == "cancelled" and request and "_grant_authority" in request
        ):
            # Fetch the authoritative terminal receipt (for example a Watchdog timeout verdict).
            return self._poll_attempt_sync(
                host,
                attempt_id,
                evaluator_job_id,
                job_id=job_id,
                mode=mode,
                expected_digest=expected_digest,
                private=bool(request and "_grant_authority" in request),
            )
        if cancel_status in ACTIVE_EVALUATION_STATUSES or cancel_status == "cancelling":
            return {
                "execution_backend": self.execution_backend,
                "host": host,
                "attempt_id": attempt_id,
                "job_id": job_id,
                "evaluator_job_id": evaluator_job_id,
                "mode": mode,
                "state": "reconciling",
            }
        return {
            "execution_backend": self.execution_backend,
            "host": host,
            "attempt_id": attempt_id,
            "job_id": job_id,
            "evaluator_job_id": evaluator_job_id,
            "mode": mode,
            "state": "cancelled",
            "retryable": False,
            "publish_score": False,
            "cleanup_uncertain": False,
            "host_receipt": {"verdict": "cancelled"},
            "finished_at": time.time(),
        }

    async def claim(self, host: str, attempt_id: str, request: Json) -> Json:
        """Dispatch an idempotent evaluation job to ``evaluator-service``."""
        return await asyncio.to_thread(self._submit_attempt_sync, host, attempt_id, request)

    async def status(self, host: str, attempt_id: str) -> Json:
        """Poll ``evaluator-service`` using cached or persisted attempt metadata."""
        return await asyncio.to_thread(self._status_attempt_sync, host, attempt_id)

    async def status_attempt(
        self,
        host: str,
        attempt_id: str,
        request: Json,
        attempt_metadata: Json | None = None,
    ) -> Json:
        """Poll ``evaluator-service`` with durable attempt metadata for restart recovery."""
        return await asyncio.to_thread(
            self._status_attempt_sync, host, attempt_id, request, attempt_metadata
        )

    async def cancel(self, host: str, attempt_id: str) -> Json:
        """Forward cancellation for a known attempt."""
        return await asyncio.to_thread(self._cancel_attempt_sync, host, attempt_id)

    async def cancel_attempt(
        self,
        host: str,
        attempt_id: str,
        request: Json,
        attempt_metadata: Json | None = None,
    ) -> Json:
        """Forward cancellation using durable attempt metadata for restart recovery."""
        return await asyncio.to_thread(
            self._cancel_attempt_sync, host, attempt_id, request, attempt_metadata
        )

    def results(self, receipt: Json) -> list[FullResult]:
        """Convert a completed scheduler attempt reply into KernelBot ``FullResult`` items.

        Refuses to emit scoring results when ``cleanup_uncertain`` is true,
        ``passed`` is not true, or ``scoring_contract_sha256`` mismatches.
        """
        if receipt.get("state") != "completed":
            raise ValueError("Only a completed evaluator-http attempt has native results")
        if receipt.get("cleanup_uncertain"):
            raise ValueError("Refusing to materialize results for an uncertain-cleanup receipt")
        eval_receipt = receipt.get("evaluation_receipt")
        if not isinstance(eval_receipt, Mapping):
            raise TypeError("Completed evaluator-http reply is missing evaluation_receipt")
        if eval_receipt.get("cleanup_uncertain") or eval_receipt.get("passed") is not True:
            raise ValueError("Evaluator receipt is not eligible for score publication")
        expected_digest = receipt.get("expected_scoring_contract_sha256")
        if (
            expected_digest is not None
            and eval_receipt.get("scoring_contract_sha256") != expected_digest
        ):
            raise ValueError("Evaluator receipt scoring_contract_sha256 mismatch")
        mode = SubmissionMode(str(receipt.get("mode") or SubmissionMode.LEADERBOARD.value))
        return receipt_to_full_results(
            eval_receipt,
            mode,
            host=str(receipt.get("host") or self.config.host_alias),
        )

    async def run_submission(
        self, config: dict[str, Any], gpu_type: Any, status: Any
    ) -> FullResult:
        """Execute a direct non-scheduled submission over ``evaluator.sock``."""
        del gpu_type, status
        raw_mode = str(config.get("mode") or SubmissionMode.TEST.value)
        mode = SubmissionMode(raw_mode)
        context = dict(config.get("submission_context") or {})
        sub_id = int(config.get("submission_id", -1))
        attempt_id = str(context.get("attempt_id") or uuid.uuid4())
        preset, overrides, passes, expected_digest = self._mode_parameters(mode, context)

        candidate_path = context.get("candidate_path")
        if not isinstance(candidate_path, str) or not candidate_path.strip():
            code = str(config.get("code") or "")
            candidate_path, _ = self._stage_candidate(code, sub_id)

        profile_workload = context.get("profile_workload")
        if profile_workload is None and isinstance(config.get("profile_options"), Mapping):
            profile_workload = config["profile_options"].get("workload")

        request: Json = {
            "execution_backend": self.execution_backend,
            "hosts": [self.config.host_alias],
            "submission_id": sub_id,
            "mode": mode.value,
            "preset": preset,
            "overrides": overrides,
            "config_dirs": list(context.get("config_dirs") or self.config.config_dirs),
            "candidate_path": candidate_path,
            "task_id": context.get("task_id") or self.config.task_id,
            "passes": list(context.get("passes") or passes),
            "expected_scoring_contract_sha256": expected_digest,
            "wall_timeout_s": float(context.get("wall_timeout_s", self.config.wall_timeout_s)),
            "eligible_uuids": (
                list(context["eligible_uuids"])
                if context.get("eligible_uuids") is not None
                else (list(self.config.eligible_uuids) if self.config.eligible_uuids else None)
            ),
            "job_dir": str(context["job_dir"]) if context.get("job_dir") else None,
            "profile_workload": (
                str(profile_workload) if profile_workload is not None else None
            ),
            "check_hosted_compatibility": context.get("check_hosted_compatibility") is True,
        }

        reply = await self.claim(self.config.host_alias, attempt_id, request)
        try:
            while reply["state"] in {"claiming", "running", "reconciling"}:
                await asyncio.sleep(self.config.poll_interval_s)
                meta = {
                    "evaluator_job_id": reply.get("evaluator_job_id"),
                    "job_id": reply.get("job_id"),
                }
                reply = await self.status_attempt(
                    self.config.host_alias, attempt_id, request, meta
                )
        except asyncio.CancelledError:
            with contextlib.suppress(Exception):
                meta = {
                    "evaluator_job_id": reply.get("evaluator_job_id"),
                    "job_id": reply.get("job_id"),
                }
                await self.cancel_attempt(
                    self.config.host_alias, attempt_id, request, meta
                )
            raise

        if reply["state"] == "completed":
            return self.results(reply)[0]
        eval_receipt = reply.get("evaluation_receipt")
        if isinstance(eval_receipt, Mapping):
            return _single_full_result(
                eval_receipt,
                mode,
                host=self.config.host_alias,
                started=dt.datetime.now(dt.timezone.utc),
                ended=dt.datetime.now(dt.timezone.utc),
                allow_score=False,
                completed=False,
            )
        return FullResult(
            success=False,
            error=str(reply.get("error") or f"Evaluation ended in state {reply['state']!r}"),
            system=SystemInfo(hostname=self.config.host_alias),
        )

    async def get_queue_status(
        self, gpu_type: Any, config: Json | None = None
    ) -> RunnerQueueStatus:
        """Report health-backed runner availability without inspecting host GPUs."""
        del config
        try:
            health = await asyncio.to_thread(self.client.health)
            ok = health.get("status") == "ok"
        except EvaluatorHttpError as exc:
            return RunnerQueueStatus(
                runner=self.name,
                gpu=gpu_type.name,
                queued_jobs=None,
                status="unavailable",
                error=str(exc),
            )
        return RunnerQueueStatus(
            runner=self.name,
            gpu=gpu_type.name,
            queued_jobs=0,
            status="available" if ok else "unavailable",
            error=None if ok else "evaluator-service reported unhealthy status",
        )


def evaluator_http_config_from_env(
    environ: Mapping[str, str] | None = None,
) -> EvaluatorHttpConfig:
    """Build an ``EvaluatorHttpConfig`` from standard container environment variables.

    Parameters
    ----------
    environ : Mapping[str, str] or None, optional
        Environment mapping (defaults to ``os.environ``).

    Returns
    -------
    EvaluatorHttpConfig
        Parsed evaluator HTTP-over-UDS configuration.
    """
    env = os.environ if environ is None else environ
    socket_raw = env.get("EVALUATOR_SOCKET", "").strip()
    if not socket_raw:
        raise ValueError("EVALUATOR_SOCKET must be set for execution_backend='evaluator-http'")

    staging_raw = env.get("EVALUATOR_CANDIDATE_DIR", "").strip()
    state_raw = env.get("EVALUATOR_STATE_DIR", "").strip()
    uuids = _parse_sequence_env(env.get("EVALUATOR_ELIGIBLE_UUIDS"))
    max_out_raw = env.get("EVALUATOR_MAX_OUTSTANDING_PER_AGENT", "").strip()
    max_retry_raw = env.get("EVALUATOR_MAX_RETRYABLE_ATTEMPTS", "").strip()

    return EvaluatorHttpConfig(
        socket_path=Path(socket_raw),
        preset=env.get("EVALUATOR_PRESET", "sol_b200_official_strict").strip()
        or "sol_b200_official_strict",
        overrides=_parse_sequence_env(env.get("EVALUATOR_OVERRIDES")),
        config_dirs=_parse_sequence_env(env.get("EVALUATOR_CONFIG_DIRS"), separator=os.pathsep),
        self_check_preset=env.get("EVALUATOR_SELF_CHECK_PRESET", "sol_b200_diagnostic").strip()
        or "sol_b200_diagnostic",
        self_check_overrides=_parse_sequence_env(env.get("EVALUATOR_SELF_CHECK_OVERRIDES")),
        profile_preset=env.get("EVALUATOR_PROFILE_PRESET", "sol_b200_profile").strip()
        or "sol_b200_profile",
        profile_overrides=_parse_sequence_env(env.get("EVALUATOR_PROFILE_OVERRIDES")),
        gpu_name=env.get("EVALUATOR_GPU_NAME", "CampaignB200").strip() or "CampaignB200",
        host_alias=env.get("EVALUATOR_HOST_ALIAS", EXECUTION_BACKEND_EVALUATOR_HTTP).strip()
        or EXECUTION_BACKEND_EVALUATOR_HTTP,
        task_id=env.get("EVALUATOR_TASK_ID", "").strip() or None,
        candidate_staging_dir=Path(staging_raw) if staging_raw else None,
        state_dir=Path(state_raw) if state_raw else None,
        eligible_uuids=uuids or None,
        wall_timeout_s=float(env.get("EVALUATOR_WALL_TIMEOUT_S", "600")),
        queue_timeout_s=float(env.get("EVALUATOR_QUEUE_TIMEOUT_S", "3600")),
        max_outstanding_per_agent=int(max_out_raw) if max_out_raw else 2,
        max_retryable_attempts=int(max_retry_raw) if max_retry_raw else 3,
        request_timeout_s=float(env.get("EVALUATOR_REQUEST_TIMEOUT_S", "15")),
        unreachable_grace_s=float(env.get("EVALUATOR_UNREACHABLE_GRACE_S", "30")),
        expected_scoring_contract_sha256=(
            env.get("EVALUATOR_EXPECTED_SCORING_CONTRACT_SHA256", "").strip() or None
        ),
    )


def register_evaluator_http_runner(
    backend: Any,
    config: EvaluatorHttpConfig,
    *,
    client: EvaluatorHttpClient | None = None,
    prepare_hook: PrepareHook | None = None,
    verify_startup: bool = False,
) -> EvaluatorHttpRunner:
    """Register ``EvaluatorHttpRunner`` as the active scheduled launcher on a ``KernelBackend``.

    Parameters
    ----------
    backend : KernelBackend
        KernelBot backend receiving the launcher and score provider.
    config : EvaluatorHttpConfig
        Socket and preset configuration.
    client : EvaluatorHttpClient or None, optional
        Optional pre-built HTTP client.
    prepare_hook : callable, optional
        Optional hook customizing frozen requests.
    verify_startup : bool, default=False
        When true, immediately verify ``/v1/health`` and pin ``/v1/preview``.

    Returns
    -------
    EvaluatorHttpRunner
        Registered HTTP-over-UDS evaluator runner.
    """
    runner = EvaluatorHttpRunner(config, client=client, prepare_hook=prepare_hook)
    if verify_startup:
        runner.verify_startup()
    score_providers = getattr(backend, "score_providers", None)
    if isinstance(score_providers, dict) and "rsi_sol" not in score_providers:
        backend.register_score_provider("rsi_sol", sol_score_provider)
    backend.register_launcher(runner)
    backend.shared_gpu_launcher = runner
    backend.execution_backend = EXECUTION_BACKEND_EVALUATOR_HTTP
    return runner
