"""In-memory state manager for worker lifecycle, job queue, and sync waiters."""

from __future__ import annotations

import asyncio
import time
from collections import OrderedDict
from typing import Dict, Optional

from .models import ComputeDevice, JobResult, JobSubmission, WorkerState


class GatewayState:
    """Tracks the Kaggle GPU worker status, pending jobs, and recent results."""

    def __init__(
        self,
        heartbeat_ttl_s: int = 45,
        history_limit: int = 100,
        boot_cooldown_s: int = 180,
    ) -> None:
        self.heartbeat_ttl_s = heartbeat_ttl_s
        self.history_limit = history_limit
        self.boot_cooldown_s = boot_cooldown_s

        self.tunnel_url: Optional[str] = None
        self.tunnel_enabled: Optional[bool] = None
        self.worker_id: Optional[str] = None
        self.gpu_name: Optional[str] = None
        self.accelerator: Optional[ComputeDevice] = None
        self.capabilities: list[str] = []
        self.last_heartbeat: float = 0.0
        self.last_boot_push: float = 0.0
        self.shutdown_requested: bool = False

        self.boot_lock = asyncio.Lock()
        self.job_queue: asyncio.Queue[JobSubmission] = asyncio.Queue()
        self.job_waiters: Dict[str, asyncio.Future[JobResult]] = {}
        self.known_jobs: set[str] = set()
        self.cancelled_jobs: "OrderedDict[str, None]" = OrderedDict()
        self.completed_jobs: "OrderedDict[str, JobResult]" = OrderedDict()

    def is_worker_online(self, now: Optional[float] = None) -> bool:
        if self.last_heartbeat <= 0:
            return False
        current = time.monotonic() if now is None else now
        return (current - self.last_heartbeat) < self.heartbeat_ttl_s

    def current_state(self, now: Optional[float] = None) -> WorkerState:
        current = time.monotonic() if now is None else now
        if self.is_worker_online(current):
            return WorkerState.SHUTTING_DOWN if self.shutdown_requested else WorkerState.ONLINE
        if self.last_boot_push > 0 and (current - self.last_boot_push) < self.boot_cooldown_s:
            return WorkerState.BOOTING
        return WorkerState.OFFLINE

    def record_worker_heartbeat(
        self,
        *,
        tunnel_url: Optional[str] = None,
        tunnel_enabled: Optional[bool] = None,
        worker_id: Optional[str] = None,
        gpu_name: Optional[str] = None,
        accelerator: Optional[ComputeDevice] = None,
        capabilities: Optional[list[str]] = None,
        now: Optional[float] = None,
    ) -> None:
        current = time.monotonic() if now is None else now
        was_online = self.is_worker_online(current)
        # Clear stale shutdown flags when a brand-new worker connects
        if worker_id and worker_id != self.worker_id:
            if not was_online or self.shutdown_requested:
                self.shutdown_requested = False
            self.worker_id = worker_id
        elif not was_online and self.shutdown_requested:
            self.shutdown_requested = False

        self.last_heartbeat = current
        if tunnel_url is not None:
            cleaned = tunnel_url.strip().rstrip("/")
            self.tunnel_url = cleaned or None
        if tunnel_enabled is not None:
            self.tunnel_enabled = tunnel_enabled
        if gpu_name is not None:
            self.gpu_name = gpu_name.strip() or None
        if accelerator is not None:
            self.accelerator = accelerator
        if capabilities is not None:
            self.capabilities = list(capabilities)

    def mark_boot_pushed(
        self,
        now: Optional[float] = None,
        accelerator: Optional[ComputeDevice] = None,
    ) -> None:
        self.last_boot_push = time.monotonic() if now is None else now
        self.shutdown_requested = False
        self.tunnel_url = None
        self.tunnel_enabled = None
        self.worker_id = None
        self.gpu_name = None
        self.capabilities = []
        if accelerator is not None:
            self.accelerator = accelerator

    def clear_boot_push(self) -> None:
        self.last_boot_push = 0.0

    def request_shutdown(self) -> None:
        self.shutdown_requested = True
        # Allow immediate /wake after the dying worker goes offline
        self.last_boot_push = 0.0

    def create_waiter(self, job_id: str) -> asyncio.Future[JobResult]:
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[JobResult] = loop.create_future()
        self.job_waiters[job_id] = fut
        self.known_jobs.add(job_id)
        if len(self.known_jobs) > self.history_limit * 4:
            self.known_jobs = set(self.job_waiters.keys()) | set(self.completed_jobs.keys())
        return fut

    def drop_waiter(self, job_id: str) -> None:
        self.job_waiters.pop(job_id, None)

    def cancel_job(self, job_id: str) -> None:
        self.cancelled_jobs[job_id] = None
        self.cancelled_jobs.move_to_end(job_id)
        self.job_waiters.pop(job_id, None)
        max_cancelled = self.history_limit * 4
        while len(self.cancelled_jobs) > max_cancelled:
            self.cancelled_jobs.popitem(last=False)

    def is_job_cancelled(self, job_id: str) -> bool:
        return job_id in self.cancelled_jobs

    def consume_cancelled(self, job_id: str) -> bool:
        if job_id in self.cancelled_jobs:
            self.cancelled_jobs.pop(job_id, None)
            return True
        return False

    def store_result(self, result: JobResult) -> bool:
        """Store result only for known/enqueued jobs to prevent history eviction."""
        if (
            result.job_id not in self.known_jobs
            and result.job_id not in self.job_waiters
        ):
            return False
        self.known_jobs.discard(result.job_id)
        stamped = result.model_copy(update={"finished_at": time.time()})
        self.completed_jobs[stamped.job_id] = stamped
        self.completed_jobs.move_to_end(stamped.job_id)
        while len(self.completed_jobs) > self.history_limit:
            self.completed_jobs.popitem(last=False)

        fut = self.job_waiters.get(stamped.job_id)
        if fut is not None and not fut.done():
            fut.set_result(stamped)
        return True

    def get_result(self, job_id: str) -> Optional[JobResult]:
        return self.completed_jobs.get(job_id)
