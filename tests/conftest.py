"""Shared pytest fixtures for gateway tests."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
import pytest_asyncio

from gateway.config import GatewaySettings
from gateway.main import create_app

API_TOKEN = "test-client-api-token-12345"
WORKER_TOKEN = "test-worker-secret-token-67890"


@pytest.fixture
def settings(tmp_path: Path) -> GatewaySettings:
    kernel_dir = tmp_path / "worker_kernel"
    kernel_dir.mkdir()
    (kernel_dir / "kernel-metadata.json").write_text('{"id": "demo/worker"}', encoding="utf-8")
    return GatewaySettings(
        api_token=API_TOKEN,
        worker_token=WORKER_TOKEN,
        kernel_dir=kernel_dir,
        heartbeat_ttl_s=30,
        boot_cooldown_s=60,
        serverless_default_timeout_s=300,
        serverless_max_timeout_s=300,
        poll_wait_s=1,
        auto_boot_enabled=False,
        log_level="WARNING",
    )


@pytest.fixture
def app(settings: GatewaySettings):
    return create_app(settings)


@pytest_asyncio.fixture
async def client(app):
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as ac:
        yield ac


@pytest.fixture
def api_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {API_TOKEN}"}


@pytest.fixture
def worker_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {WORKER_TOKEN}"}
