"""Internal endpoints called exclusively by the Kaggle GPU worker."""

from __future__ import annotations

import asyncio
import logging

from fastapi import APIRouter, Depends, Request

from ..auth import require_worker_token
from ..models import (
    JobResult,
    NextJobResponse,
    WorkerHeartbeatResponse,
    WorkerRegisterRequest,
)

logger = logging.getLogger("gateway.internal")
router = APIRouter(prefix="/internal", tags=["internal"], dependencies=[Depends(require_worker_token)])


@router.post("/register", response_model=WorkerHeartbeatResponse)
async def register_worker(payload: WorkerRegisterRequest, request: Request) -> WorkerHeartbeatResponse:
    """Register or refresh the live Kaggle GPU worker heartbeat and tunnel URL."""
    state = request.app.state.gateway_state
    was_online = state.is_worker_online()
    state.record_worker_heartbeat(
        tunnel_url=payload.tunnel_url,
        tunnel_enabled=payload.tunnel_enabled,
        worker_id=payload.worker_id,
        gpu_name=payload.gpu_name,
        accelerator=payload.accelerator,
        capabilities=payload.capabilities,
    )
    if not was_online:
        logger.info(
            "GPU worker came online (id=%s, gpu=%s, tunnel=%s, capabilities=%s)",
            state.worker_id,
            state.gpu_name,
            state.tunnel_url,
            state.capabilities,
        )
    return WorkerHeartbeatResponse(ok=True, should_shutdown=state.shutdown_requested)


@router.get("/next-job", response_model=NextJobResponse)
async def next_job(request: Request) -> NextJobResponse:
    """Long-poll for the next non-cancelled queued /serverless job."""
    settings = request.app.state.settings
    state = request.app.state.gateway_state
    state.record_worker_heartbeat()

    if state.shutdown_requested:
        return NextJobResponse(job=None, should_shutdown=True)

    loop = asyncio.get_running_loop()
    deadline = loop.time() + settings.poll_wait_s
    while True:
        remaining = deadline - loop.time()
        if remaining <= 0:
            return NextJobResponse(job=None, should_shutdown=state.shutdown_requested)
        try:
            job = await asyncio.wait_for(state.job_queue.get(), timeout=remaining)
        except asyncio.TimeoutError:
            return NextJobResponse(job=None, should_shutdown=state.shutdown_requested)
        except asyncio.CancelledError:
            raise

        if state.consume_cancelled(job.job_id):
            logger.info("Skipping cancelled/timed-out job %s", job.job_id)
            continue

        if state.shutdown_requested:
            # Re-enqueue so the job isn't lost while this worker shuts down
            await state.job_queue.put(job)
            return NextJobResponse(job=None, should_shutdown=True)

        logger.info("Dispatched job %s to GPU worker", job.job_id)
        return NextJobResponse(job=job, should_shutdown=False)


@router.post("/result", response_model=WorkerHeartbeatResponse)
async def submit_result(payload: JobResult, request: Request) -> WorkerHeartbeatResponse:
    """Accept a finished job result from the worker and unblock waiting callers."""
    state = request.app.state.gateway_state
    state.record_worker_heartbeat()
    stored = state.store_result(payload)
    if not stored:
        logger.warning("Ignoring result for unknown job_id %s", payload.job_id)
        return WorkerHeartbeatResponse(ok=False, should_shutdown=state.shutdown_requested)
    logger.info("Stored result for job %s (ok=%s, rc=%s)", payload.job_id, payload.ok, payload.returncode)
    return WorkerHeartbeatResponse(ok=True, should_shutdown=state.shutdown_requested)
