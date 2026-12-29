"""Environment-driven configuration for the Kaggle GPU Gateway."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse


def _env_int(name: str, default: int, minimum: int = 1) -> int:
    raw = os.environ.get(name, str(default)).strip()
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer, got {raw!r}") from exc
    if value < minimum:
        raise ValueError(f"Environment variable {name} must be >= {minimum}, got {value}")
    return value


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class GatewaySettings:
    """Validated runtime settings for the gateway server."""

    api_token: str
    worker_token: str
    kernel_dir: Path
    kaggle_kernel_id: str = ""
    kaggle_cli: str = "kaggle"
    public_url: str = ""
    heartbeat_ttl_s: int = 45
    boot_cooldown_s: int = 180
    serverless_default_timeout_s: int = 300
    serverless_max_timeout_s: int = 300
    chat_boot_wait_s: int = 240
    mcp_boot_wait_s: int = 45
    poll_wait_s: int = 20
    completed_history_limit: int = 100
    max_proxy_body_bytes: int = 10 * 1024 * 1024
    auto_boot_enabled: bool = True
    inject_worker_secrets: bool = True
    log_level: str = "INFO"

    def validate(self) -> None:
        if len(self.api_token) < 12:
            raise ValueError("API_TOKEN must be at least 12 characters long")
        if len(self.worker_token) < 12:
            raise ValueError("WORKER_TOKEN must be at least 12 characters long")
        if self.api_token == self.worker_token:
            raise ValueError("API_TOKEN and WORKER_TOKEN must be distinct secrets")
        if self.serverless_default_timeout_s > self.serverless_max_timeout_s:
            raise ValueError("SERVERLESS_DEFAULT_TIMEOUT_S cannot exceed SERVERLESS_MAX_TIMEOUT_S")
        if self.public_url:
            parsed = urlparse(self.public_url)
            scheme = parsed.scheme.lower()
            host = (parsed.hostname or "").lower()
            if not (scheme == "https" and host) and not (
                scheme == "http" and host in {"127.0.0.1", "localhost"}
            ):
                raise ValueError(
                    f"GATEWAY_URL must use https:// (or http://localhost for local dev), got {self.public_url!r}"
                )

    @classmethod
    def from_env(cls) -> "GatewaySettings":
        api_token = os.environ.get("API_TOKEN", "").strip()
        worker_token = os.environ.get("WORKER_TOKEN", "").strip()
        if not api_token:
            raise ValueError("Missing required environment variable: API_TOKEN")
        if not worker_token:
            raise ValueError("Missing required environment variable: WORKER_TOKEN")

        settings = cls(
            api_token=api_token,
            worker_token=worker_token,
            kernel_dir=Path(os.environ.get("KERNEL_DIR", "./worker_kernel")),
            kaggle_kernel_id=os.environ.get("KAGGLE_KERNEL_ID", "").strip(),
            kaggle_cli=os.environ.get("KAGGLE_CLI", "kaggle").strip() or "kaggle",
            public_url=(
                os.environ.get("GATEWAY_URL", "")
                or os.environ.get("RENDER_EXTERNAL_URL", "")
            ).strip().rstrip("/"),
            heartbeat_ttl_s=_env_int("HEARTBEAT_TTL_S", 45, minimum=5),
            boot_cooldown_s=_env_int("BOOT_COOLDOWN_S", 180, minimum=10),
            serverless_default_timeout_s=_env_int("SERVERLESS_DEFAULT_TIMEOUT_S", 300, minimum=10),
            serverless_max_timeout_s=_env_int("SERVERLESS_MAX_TIMEOUT_S", 300, minimum=30),
            chat_boot_wait_s=_env_int("CHAT_BOOT_WAIT_S", 240, minimum=10),
            mcp_boot_wait_s=_env_int("MCP_BOOT_WAIT_S", 45, minimum=5),
            poll_wait_s=_env_int("POLL_WAIT_S", 20, minimum=1),
            completed_history_limit=_env_int("COMPLETED_HISTORY_LIMIT", 100, minimum=10),
            max_proxy_body_bytes=_env_int("MAX_PROXY_BODY_BYTES", 10 * 1024 * 1024, minimum=1024),
            auto_boot_enabled=_env_bool("AUTO_BOOT_ENABLED", True),
            inject_worker_secrets=_env_bool("INJECT_WORKER_SECRETS", True),
            log_level=os.environ.get("LOG_LEVEL", "INFO").strip().upper() or "INFO",
        )
        settings.validate()
        return settings
