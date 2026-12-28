"""Pydantic schemas for public and internal gateway endpoints."""

from __future__ import annotations

import ipaddress
import os
import re
from enum import Enum
from typing import Dict, Optional
from urllib.parse import urlparse

from pydantic import BaseModel, Field, field_validator

_ALLOWED_PINGGY_HOST_RE = re.compile(
    r"^(?!dashboard\.|www\.|docs\.|blog\.)[a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-]+)*\.(?:pinggy-free\.link|(?:free\.)?pinggy\.(?:link|net|io|online))$"
)


def validate_tunnel_url(url: str) -> str:
    """Validate that a worker tunnel URL is safe HTTPS on an allowed host."""
    cleaned = url.strip().rstrip("/")
    parsed = urlparse(cleaned)
    if parsed.scheme.lower() != "https":
        raise ValueError("tunnel_url must use https://")
    if parsed.username or parsed.password:
        raise ValueError("tunnel_url must not contain embedded credentials")
    host = (parsed.hostname or "").lower()
    if not host:
        raise ValueError("tunnel_url is missing a hostname")

    # Reject raw IP addresses (prevents loopback, private, and cloud metadata SSRF)
    try:
        ipaddress.ip_address(host)
        raise ValueError("tunnel_url must not use an IP address")
    except ValueError as exc:
        if "must not use an IP address" in str(exc):
            raise

    extra_allowed = {
        h.strip().lower()
        for h in os.environ.get("ALLOWED_TUNNEL_HOSTS", "").split(",")
        if h.strip()
    }
    if host not in extra_allowed and not _ALLOWED_PINGGY_HOST_RE.match(host):
        raise ValueError(f"tunnel_url host {host!r} is not an allowed tunnel domain")
    return cleaned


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

    @field_validator("tunnel_url")
    @classmethod
    def _validate_tunnel(cls, value: Optional[str]) -> Optional[str]:
        if value is None or not value.strip():
            return None
        return validate_tunnel_url(value)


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
