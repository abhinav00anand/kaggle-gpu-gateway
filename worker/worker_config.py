"""Configuration loader for the Kaggle GPU worker notebook."""

from __future__ import annotations

import os
from dataclasses import dataclass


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

    @classmethod
    def from_env(cls) -> "WorkerSettings":
        gateway_url = _load_kaggle_secret("GATEWAY_URL").rstrip("/")
        worker_token = _load_kaggle_secret("WORKER_TOKEN")
        if not gateway_url:
            raise ValueError("Missing required secret/env: GATEWAY_URL")
        if not worker_token:
            raise ValueError("Missing required secret/env: WORKER_TOKEN")

        return cls(
            gateway_url=gateway_url,
            worker_token=worker_token,
            idle_shutdown_s=int(os.environ.get("IDLE_SHUTDOWN_S", "300")),
            heartbeat_interval_s=int(os.environ.get("HEARTBEAT_INTERVAL_S", "15")),
            local_port=int(os.environ.get("LOCAL_PORT", "9000")),
            enable_tunnel=os.environ.get("ENABLE_TUNNEL", "true").strip().lower() in {"1", "true", "yes"},
            ssh_bin=os.environ.get("SSH_BIN", "ssh").strip() or "ssh",
            pinggy_host=os.environ.get("PINGGY_HOST", "a.pinggy.io").strip() or "a.pinggy.io",
            pinggy_token=_load_kaggle_secret("PINGGY_TOKEN"),
            llm_backend=os.environ.get("LLM_BACKEND", "transformers").strip().lower(),
            llm_model=os.environ.get("LLM_MODEL", "Qwen/Qwen2.5-0.5B-Instruct").strip(),
            ollama_url=os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434").strip().rstrip("/"),
            max_output_bytes=int(os.environ.get("MAX_OUTPUT_BYTES", "200000")),
        )
