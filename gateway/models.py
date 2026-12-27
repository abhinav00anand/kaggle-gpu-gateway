"""Pydantic schemas for public and internal gateway endpoints."""

from __future__ import annotations

from enum import Enum
from typing import Dict, Optional

from pydantic import BaseModel, Field


class ComputeDevice(str, Enum):
    GPU = "gpu"
    CPU = "cpu"


class WorkerState(str, Enum):
    OFFLINE = "offline"
    BOOTING = "booting"
    ONLINE = "online"
    SHUTTING_DOWN = "shutting_down"


class ServerlessRequest(BaseModel):
    script: str = Field(..., min_length=1, max_length=200_000, description="Python source code to execute on the worker.")
    timeout: int = Field(default=300, ge=10, le=300, description="Max seconds to wait for boot and execution (10–300).")
    accelerator: ComputeDevice = Field(default=ComputeDevice.GPU, description="Target Kaggle accelerator: 'gpu' or 'cpu'.")
    machine_shape: Optional[str] = Field(default=None, max_length=64, description="Optional Kaggle GPU machine shape (defaults to NvidiaTeslaT4 for GPU).")
    env: Dict[str, str] = Field(default_factory=dict, description="Optional non-secret environment variables for the job.")


class JobResult(BaseModel):
    job_id: str
    ok: bool
    returncode: int
    stdout: str
    stderr: str
    duration_s: float
    truncated: bool = False
    finished_at: Optional[float] = None


class JobSubmission(BaseModel):
    job_id: str
    script: str
    timeout: int
    env: Dict[str, str] = Field(default_factory=dict)


class WorkerRegisterRequest(BaseModel):
    tunnel_url: Optional[str] = Field(default=None, max_length=512)
    gpu_name: Optional[str] = Field(default=None, max_length=256)
    accelerator: Optional[ComputeDevice] = None
    capabilities: list[str] = Field(default_factory=list)


class WorkerHeartbeatResponse(BaseModel):
    ok: bool = True
    should_shutdown: bool = False


class NextJobResponse(BaseModel):
    job: Optional[JobSubmission] = None
    should_shutdown: bool = False


class StatusResponse(BaseModel):
    state: WorkerState
    worker_online: bool
    tunnel_url: Optional[str] = None
    gpu_name: Optional[str] = None
    accelerator: Optional[ComputeDevice] = None
    capabilities: list[str] = Field(default_factory=list)
    last_heartbeat_ago_s: Optional[float] = None
    last_boot_ago_s: Optional[float] = None
    queued_jobs: int = 0
    pending_waiters: int = 0
    shutdown_requested: bool = False


class WakeRequest(BaseModel):
    accelerator: ComputeDevice = Field(default=ComputeDevice.GPU, description="Target Kaggle accelerator: 'gpu' or 'cpu'.")
    machine_shape: Optional[str] = Field(default=None, max_length=64, description="Optional Kaggle GPU machine shape (defaults to NvidiaTeslaT4 for GPU).")


class WakeResponse(BaseModel):
    state: WorkerState
    accelerator: Optional[ComputeDevice] = None
    message: str
