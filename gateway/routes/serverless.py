"""Synchronous /serverless execution endpoint (waits 1–5 minutes)."""

from __future__ import annotations

import asyncio
import logging
import uuid

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import JSONResponse

from ..auth import require_api_token
from ..models import JobResult, JobSubmission, ServerlessRequest

logger = logging.getLogger("gateway.serverless")
router = APIRouter(tags=["serverless"])


@router.post(
    "/serverless",
    response_model=JobResult,
    dependencies=[Depends(require_api_token)],
)
async def run_serverless(body: ServerlessRequest, request: Request) -> JSONResponse:
    """Queue a Python script, wake the worker if offline, and wait synchronously."""
    settings = request.app.state.settings
    state = request.app.state.gateway_state
    launcher = request.app.state.launcher

    timeout = body.timeout if body.timeout is not None else settings.serverless_default_timeout_s
    if timeout > settings.serverless_max_timeout_s:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"timeout must be <= {settings.serverless_max_timeout_s}s",
        )

    await launcher.ensure_worker_booting(
        accelerator=body.accelerator,
        machine_shape=body.machine_shape,
        strict_accelerator=True,
    )

    job_id = uuid.uuid4().hex
    submission = JobSubmission(
        job_id=job_id,
        script=body.script,
        timeout=timeout,
        env=body.env,
    )
    waiter = state.create_waiter(job_id)
    await state.job_queue.put(submission)
    logger.info("Enqueued serverless job %s (timeout=%ss)", job_id, timeout)

    try:
        result = await asyncio.wait_for(waiter, timeout=timeout)
        logger.info("Completed serverless job %s (ok=%s, rc=%s)", job_id, result.ok, result.returncode)
        return JSONResponse(status_code=status.HTTP_200_OK, content=result.model_dump())
    except asyncio.TimeoutError:
        state.cancel_job(job_id)
        logger.warning("Timed out waiting for serverless job %s after %ss", job_id, timeout)
        return JSONResponse(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            content={
                "ok": False,
                "job_id": job_id,
                "error": (
                    f"Timed out after {timeout}s waiting for GPU worker result. "
                    f"You can check GET /serverless/{job_id} shortly in case it finished late."
                ),
            },
        )
    except asyncio.CancelledError:
        state.cancel_job(job_id)
        raise
    finally:
        state.drop_waiter(job_id)


@router.get(
    "/serverless/{job_id}",
    response_model=JobResult,
    responses={
        202: {"description": "Job is still running or waiting for the worker."},
        404: {"description": "Job ID not found in recent history."},
    },
    dependencies=[Depends(require_api_token)],
)
async def get_serverless_result(job_id: str, request: Request) -> JSONResponse:
    """Look up a recently completed serverless job result by ID."""
    state = request.app.state.gateway_state
    result = state.get_result(job_id)
    if result is None:
        if job_id in state.job_waiters:
            return JSONResponse(
                status_code=status.HTTP_202_ACCEPTED,
                content={"detail": "Job is still running or waiting for the GPU worker."},
            )
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Job ID not found in recent history.",
        )
    return JSONResponse(status_code=status.HTTP_200_OK, content=result.model_dump())
