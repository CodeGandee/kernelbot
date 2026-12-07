"""Shared-host GPU launcher for the durable native submission manager."""

import asyncio
import datetime as dt
import importlib
import math
from collections.abc import Callable, Mapping
from typing import Any

from libkernelbot.consts import SubmissionMode, get_gpu_by_name
from libkernelbot.launchers.launcher import Launcher, RunnerQueueStatus
from libkernelbot.run_eval import (
    CompileResult,
    CPUCompileInfo,
    EvalResult,
    FullResult,
    ProfileResult,
    RunResult,
    SystemInfo,
)
from libkernelbot.submission import ProcessedSubmissionRequest

Json = dict[str, Any]
Rpc = Callable[[Json], Json]
Prepare = Callable[[ProcessedSubmissionRequest, SubmissionMode, int], Json | None]


def _decode_result(data: Json) -> FullResult:
    """Restore a host receipt's native timestamps and evaluation dataclasses."""
    runs = {}
    for mode, row in data["runs"].items():
        runs[mode] = EvalResult(
            start=dt.datetime.fromisoformat(row["start"]),
            end=dt.datetime.fromisoformat(row["end"]),
            compilation=CompileResult(**row["compilation"]) if row["compilation"] else None,
            run=RunResult(**row["run"]) if row["run"] else None,
            profile=ProfileResult(**row["profile"]) if row["profile"] else None,
        )
    return FullResult(
        success=data["success"],
        error=data["error"],
        system=SystemInfo(**data["system"]),
        runs=runs,
        cpu_compile=CPUCompileInfo(**data["cpu_compile"]) if data.get("cpu_compile") else None,
        profile_metadata=data.get("profile_metadata"),
    )


class SharedGpuLauncher(Launcher):
    """Dispatch a grouped submission to operator-configured host brokers.

    Parameters
    ----------
    gpu_name
        Registered logical GPU target used for native rankings.
    hosts
        Trusted mapping of executor names to authenticated RPC callables.
    prepare_passes
        Deployment callback freezing the placement constraints and ordered inputs.
    fallback
        Optional legacy launcher serving unscheduled diagnostic runs.
    booking_hosts
        Executor names with host-local GPU booking enabled.
    """

    def __init__(
        self,
        gpu_name: str,
        hosts: Mapping[str, Rpc],
        prepare_passes: Prepare,
        fallback: Launcher | None = None,
        *,
        booking_hosts: tuple[str, ...] = (),
    ) -> None:
        gpu = get_gpu_by_name(gpu_name)
        if gpu is None or not hosts:
            raise ValueError("Shared GPU launcher requires a registered target and executors")
        self.name = "Shared GPU"
        self.gpus = [gpu]
        self.gpu_name = gpu_name
        self.hosts = dict(hosts)
        if not set(booking_hosts).issubset(self.hosts):
            raise ValueError("Booking hosts must belong to configured executors")
        self.booking_hosts = booking_hosts
        self._prepare = prepare_passes
        self._fallback = fallback

    def prepare(
        self, req: ProcessedSubmissionRequest, mode: SubmissionMode, sub_id: int
    ) -> Json | None:
        """Freeze one submission's execution contract before admission completes."""
        if not req.gpus or self.gpu_name not in req.gpus:
            return None
        if list(req.gpus) != [self.gpu_name]:
            raise ValueError("A pooled submission must select a single logical GPU target")
        request = self._prepare(req, mode, sub_id)
        if request is None:
            return None
        self._validate(request, mode)
        return request

    def _validate(self, request: Json, mode: SubmissionMode) -> None:
        hosts = request["hosts"]
        devices = request["devices"]
        if not hosts or len(set(hosts)) != len(hosts) or set(devices) != set(hosts):
            raise ValueError("Each eligible host must have a device allowlist")
        if any(host not in self.hosts or not devices[host] for host in hosts):
            raise ValueError("Shared GPU request includes an unconfigured host or empty pool")
        policy = request["placement_policy"]
        if policy not in {"pooled", "reference"}:
            raise ValueError("Unknown placement policy")
        if policy == "reference" and (len(hosts) != 1 or len(devices[hosts[0]]) != 1):
            raise ValueError("Reference policy requires exactly one physical GPU")
        if not math.isfinite(request["queue_deadline"]):
            raise ValueError("Shared GPU queue deadline must be finite")
        timeout = request["execution_timeout_seconds"]
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Execution budget must be positive and finite")
        phases = [item["phase"] for item in request["passes"]]
        expected = [mode.value, "private"] if mode == SubmissionMode.LEADERBOARD else [mode.value]
        if phases != expected:
            raise ValueError(f"Expected ordered evaluation phases {expected!r}")

    async def claim(self, host: str, attempt_id: str, request: Json) -> Json:
        """Try to acquire a host-local device and start one bounded attempt."""
        if host not in request["hosts"]:
            raise ValueError("Host outside the submission placement policy")
        # No mutating RPC has been sent at this point. A disconnected host can be
        # skipped safely; transport errors after dispatch must go to reconciliation.
        try:
            health = await asyncio.to_thread(self.hosts[host], {"op": "health"})
        except (OSError, RuntimeError, EOFError, ValueError):
            return {"state": "busy", "host": host, "attempt_id": attempt_id}
        if health.get("host") != host:
            return {"state": "busy", "host": host, "attempt_id": attempt_id}
        return await asyncio.to_thread(
            self.hosts[host], {"op": "claim", "attempt_id": attempt_id, "request": request}
        )

    async def status(self, host: str, attempt_id: str) -> Json:
        """Obtain an authoritative state from the original executor."""
        return await asyncio.to_thread(self.hosts[host], {"op": "status", "attempt_id": attempt_id})

    async def cancel(self, host: str, attempt_id: str) -> Json:
        """Request cancellation or fence an attempt that has not started."""
        return await asyncio.to_thread(self.hosts[host], {"op": "cancel", "attempt_id": attempt_id})

    async def recheck_bookings(self, host: str, demand: list[list[str]]) -> Json | None:
        """Recheck bookings for an enabled executor using eligible jobs' UUID lists."""
        if host not in self.booking_hosts:
            raise ValueError("GPU bookings are disabled for this executor")
        return await asyncio.to_thread(
            self.hosts[host], {"op": "booking_recheck", "host": host, "demand": demand}
        )

    @staticmethod
    def results(receipt: Json) -> list[FullResult]:
        """Restore the ordered native results used by validation and scoring."""
        if receipt["state"] != "completed":
            raise ValueError("Only a completed attempt has native results")
        return [_decode_result(result) for result in receipt["results"]]

    async def run_submission(self, config, gpu_type, status):
        if self._fallback is None or config.get("mode") in {"leaderboard", "private"}:
            raise ValueError("Submit shared GPU benchmarks through the background submission API")
        return await self._fallback.run_submission(config, gpu_type, status)

    async def get_queue_status(self, gpu_type, config=None) -> RunnerQueueStatus:
        if self._fallback:
            return await self._fallback.get_queue_status(gpu_type, config)
        return await super().get_queue_status(gpu_type, config)


def register_shared_gpu_launcher(backend: Any, factory: str) -> SharedGpuLauncher:
    """Register the launcher built by an operator-configured module:factory callable."""
    module, sep, name = factory.partition(":")
    if (
        not sep
        or not name.isidentifier()
        or not all(part.isidentifier() for part in module.split("."))
    ):
        raise ValueError("Shared GPU factory must be a module:callable reference")
    launcher = getattr(importlib.import_module(module), name)(backend)
    if not isinstance(launcher, SharedGpuLauncher):
        raise TypeError("Shared GPU factory must return a SharedGpuLauncher")
    backend.register_launcher(launcher)
    backend.shared_gpu_launcher = launcher
    return launcher
