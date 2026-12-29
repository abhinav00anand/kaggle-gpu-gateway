"""Configuration loader for the Kaggle GPU worker notebook."""

from __future__ import annotations

import os
from dataclasses import dataclass
from urllib.parse import urlparse


def _load_kaggle_secret(name: str) -> str:
    """Read a secret from env first, then fall back to Kaggle UserSecretsClient."""
    value = os.environ.get(name, "").strip()
    if value:
        return value
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore[import-not-found]

        return (UserSecretsClient().get_secret(name) or "").strip()
    except Exception:
        return ""


def _env_int(name: str, default: int, minimum: int, maximum: int | None = None) -> int:
    raw = os.environ.get(name, str(default)).strip()
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be <= {maximum}, got {value}")
    return value


def _validate_gateway_url(url: str) -> str:
    cleaned = url.strip().rstrip("/")
    parsed = urlparse(cleaned)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    if scheme == "https" and host:
        return cleaned
    if scheme == "http" and host in {"127.0.0.1", "localhost"}:
        return cleaned
    raise ValueError(
        f"GATEWAY_URL must use https:// (or http://localhost for local dev), got {url!r}"
    )


@dataclass(frozen=True)
class WorkerSettings:
    gateway_url: str
    worker_token: str
    idle_shutdown_s: int = 300
    heartbeat_interval_s: int = 15
    local_port: int = 9000
    enable_tunnel: bool = True
    ssh_bin: str = "ssh"
    pinggy_host: str = "a.pinggy.io"
    pinggy_token: str = ""
    llm_backend: str = "transformers"  # "none" | "transformers" | "ollama"
    llm_model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    ollama_url: str = "http://127.0.0.1:11434"
    max_output_bytes: int = 200_000
    poll_timeout_s: int = 45
    max_job_timeout_s: int = 600

    @classmethod
    def from_env(cls) -> "WorkerSettings":
        gateway_url = _load_kaggle_secret("GATEWAY_URL")
        worker_token = _load_kaggle_secret("WORKER_TOKEN")
        if not gateway_url:
            raise ValueError("Missing required secret/env: GATEWAY_URL")
        if not worker_token:
            raise ValueError("Missing required secret/env: WORKER_TOKEN")

        return cls(
            gateway_url=_validate_gateway_url(gateway_url),
            worker_token=worker_token,
            idle_shutdown_s=_env_int("IDLE_SHUTDOWN_S", 300, minimum=10),
            heartbeat_interval_s=_env_int("HEARTBEAT_INTERVAL_S", 15, minimum=1),
            local_port=_env_int("LOCAL_PORT", 9000, minimum=1, maximum=65535),
            enable_tunnel=os.environ.get("ENABLE_TUNNEL", "true").strip().lower() in {"1", "true", "yes"},
            ssh_bin=os.environ.get("SSH_BIN", "ssh").strip() or "ssh",
            pinggy_host=os.environ.get("PINGGY_HOST", "a.pinggy.io").strip() or "a.pinggy.io",
            pinggy_token=_load_kaggle_secret("PINGGY_TOKEN"),
            llm_backend=os.environ.get("LLM_BACKEND", "transformers").strip().lower(),
            llm_model=os.environ.get("LLM_MODEL", "Qwen/Qwen2.5-0.5B-Instruct").strip(),
            ollama_url=os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434").strip().rstrip("/"),
            max_output_bytes=_env_int("MAX_OUTPUT_BYTES", 200_000, minimum=1024),
            poll_timeout_s=_env_int("POLL_TIMEOUT_S", 45, minimum=5, maximum=300),
            max_job_timeout_s=_env_int("MAX_JOB_TIMEOUT_S", 600, minimum=10, maximum=3600),
        )
