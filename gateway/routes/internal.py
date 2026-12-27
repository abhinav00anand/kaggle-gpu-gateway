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
        gpu_name=payload.gpu_name,
        accelerator=payload.accelerator,
        capabilities=payload.capabilities,
    )
    if not was_online:
        logger.info(
            "GPU worker came online (gpu=%s, tunnel=%s, capabilities=%s)",
            state.gpu_name,
            state.tunnel_url,
            state.capabilities,
        )
    return WorkerHeartbeatResponse(ok=True, should_shutdown=state.shutdown_requested)


@router.get("/next-job", response_model=NextJobResponse)
async def next_job(request: Request) -> NextJobResponse:
    """Long-poll for the next queued /serverless job."""
    settings = request.app.state.settings
    state = request.app.state.gateway_state
    state.record_worker_heartbeat()

    if state.shutdown_requested:
        return NextJobResponse(job=None, should_shutdown=True)

    try:
        job = await asyncio.wait_for(state.job_queue.get(), timeout=settings.poll_wait_s)
        logger.info("Dispatched job %s to GPU worker", job.job_id)
        return NextJobResponse(job=job, should_shutdown=state.shutdown_requested)
    except asyncio.TimeoutError:
        return NextJobResponse(job=None, should_shutdown=state.shutdown_requested)


@router.post("/result", response_model=WorkerHeartbeatResponse)
async def submit_result(payload: JobResult, request: Request) -> WorkerHeartbeatResponse:
    """Accept a finished job result from the worker and unblock waiting callers."""
    state = request.app.state.gateway_state
    state.record_worker_heartbeat()
    state.store_result(payload)
    logger.info("Stored result for job %s (ok=%s, rc=%s)", payload.job_id, payload.ok, payload.returncode)
    return WorkerHeartbeatResponse(ok=True, should_shutdown=state.shutdown_requested)
