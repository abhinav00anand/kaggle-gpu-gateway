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


ALLOWED_MACHINE_SHAPES = {
    "NvidiaTeslaT4",
    "NvidiaL4",
    "TpuV5E8",
}


def validate_machine_shape(value: Optional[str]) -> Optional[str]:
    """Validate optional Kaggle machine_shape against known accelerators."""
    if value is None or not value.strip():
        return None
    cleaned = value.strip()
    if cleaned not in ALLOWED_MACHINE_SHAPES:
        allowed = ", ".join(sorted(ALLOWED_MACHINE_SHAPES))
        raise ValueError(f"Invalid machine_shape {cleaned!r}. Allowed: {allowed}")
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
    timeout: Optional[int] = Field(default=None, ge=10, description="Max seconds to wait for boot and execution (defaults to gateway config).")
    accelerator: ComputeDevice = Field(default=ComputeDevice.GPU, description="Target Kaggle accelerator: 'gpu' or 'cpu'.")
    machine_shape: Optional[str] = Field(default=None, max_length=64, description="Optional Kaggle GPU machine shape (defaults to NvidiaTeslaT4 for GPU).")
    env: Dict[str, str] = Field(default_factory=dict, description="Optional non-secret environment variables for the job.")

    @field_validator("machine_shape")
    @classmethod
    def _validate_shape(cls, value: Optional[str]) -> Optional[str]:
        return validate_machine_shape(value)

    @field_validator("env")
    @classmethod
    def _validate_env(cls, value: Dict[str, str]) -> Dict[str, str]:
        if len(value) > 32:
            raise ValueError("env may contain at most 32 entries")
        for k, v in value.items():
            if len(k) > 64:
                raise ValueError(f"env key {k[:16]!r}... exceeds 64 characters")
            if len(v) > 1024:
                raise ValueError(f"env value for {k!r} exceeds 1024 characters")
        return value


class JobResult(BaseModel):
    job_id: str = Field(..., min_length=1, max_length=128)
    ok: bool
    returncode: int
    stdout: str = Field(..., max_length=250_000)
    stderr: str = Field(..., max_length=250_000)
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
    tunnel_enabled: Optional[bool] = None
    worker_id: Optional[str] = Field(default=None, max_length=128)
    gpu_name: Optional[str] = Field(default=None, max_length=256)
    accelerator: Optional[ComputeDevice] = None
    capabilities: list[str] = Field(default_factory=list, max_length=20)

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

    @field_validator("machine_shape")
    @classmethod
    def _validate_shape(cls, value: Optional[str]) -> Optional[str]:
        return validate_machine_shape(value)


class WakeResponse(BaseModel):
    state: WorkerState
    accelerator: Optional[ComputeDevice] = None
    message: str
