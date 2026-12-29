"""Health, status, wake, and shutdown endpoints."""

from __future__ import annotations

import time

from typing import Optional

from fastapi import APIRouter, Depends, Request

from ..auth import require_api_token
from ..models import ComputeDevice, StatusResponse, WakeRequest, WakeResponse, WorkerState

router = APIRouter(tags=["lifecycle"])


@router.get("/health")
async def health() -> dict[str, str]:
    """Unauthenticated liveness probe for VPS monitoring."""
    return {"status": "ok"}


@router.get("/status", response_model=StatusResponse, dependencies=[Depends(require_api_token)])
async def status(request: Request) -> StatusResponse:
    """Return current Kaggle worker state, accelerator, and queue metrics."""
    state = request.app.state.gateway_state
    now = time.monotonic()
    online = state.is_worker_online(now)
    return StatusResponse(
        state=state.current_state(now),
        worker_online=online,
        tunnel_url=state.tunnel_url if online else None,
        gpu_name=state.gpu_name if online else None,
        accelerator=state.accelerator,
        capabilities=state.capabilities if online else [],
        last_heartbeat_ago_s=round(now - state.last_heartbeat, 1) if state.last_heartbeat else None,
        last_boot_ago_s=round(now - state.last_boot_push, 1) if state.last_boot_push else None,
        queued_jobs=state.job_queue.qsize(),
        pending_waiters=len(state.job_waiters),
        shutdown_requested=state.shutdown_requested,
    )


@router.post("/wake", response_model=WakeResponse, dependencies=[Depends(require_api_token)])
async def wake(
    request: Request,
    body: Optional[WakeRequest] = None,
) -> WakeResponse:
    """Trigger the Kaggle worker to boot on GPU (default) or CPU if offline."""
    accelerator = body.accelerator if body is not None else ComputeDevice.GPU
    machine_shape = body.machine_shape if body is not None else None
    launcher = request.app.state.launcher
    state = request.app.state.gateway_state
    worker_state = await launcher.ensure_worker_booting(
        accelerator=accelerator,
        machine_shape=machine_shape,
    )
    messages = {
        WorkerState.ONLINE: "Worker is already online.",
        WorkerState.BOOTING: f"Worker boot triggered ({accelerator.value.upper()}). Poll /status until online.",
        WorkerState.SHUTTING_DOWN: "Worker is currently shutting down.",
        WorkerState.OFFLINE: "Auto-boot is disabled; worker remains offline.",
    }
    return WakeResponse(
        state=worker_state,
        accelerator=state.accelerator or accelerator,
        message=messages[worker_state],
    )


@router.post("/shutdown", response_model=WakeResponse, dependencies=[Depends(require_api_token)])
async def shutdown(request: Request) -> WakeResponse:
    """Signal the Kaggle GPU worker to exit on its next heartbeat/poll."""
    state = request.app.state.gateway_state
    state.request_shutdown()
    if state.is_worker_online():
        return WakeResponse(
            state=WorkerState.SHUTTING_DOWN,
            message="Shutdown flag set. Worker will exit on its next heartbeat or poll.",
        )
    return WakeResponse(
        state=state.current_state(),
        message="Worker is not currently online; shutdown flag recorded.",
    )
