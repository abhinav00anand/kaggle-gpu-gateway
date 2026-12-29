"""Regression tests for auth, concurrency, cancellation, proxy, config, and bundler bugs."""

from __future__ import annotations

import asyncio

import httpx
import pytest
from fastapi import FastAPI

from gateway.models import JobSubmission, validate_machine_shape
from gateway.state import GatewayState
from scripts.build_kaggle_kernel import _strip_local_imports
from worker.executor import _safe_job_prefix
from worker.kaggle_worker import BearerAuthASGIMiddleware
from worker.worker_config import WorkerSettings


@pytest.mark.asyncio
async def test_non_ascii_bearer_token_returns_401(client):
    resp = await client.get(
        "/status", headers=[(b"authorization", "Bearer é-invalid".encode("latin-1"))]
    )
    assert resp.status_code == 401


@pytest.mark.asyncio
async def test_worker_middleware_non_ascii_token_returns_401():
    inner = FastAPI()

    @inner.get("/ping")
    async def ping():
        return {"ok": True}

    app = BearerAuthASGIMiddleware(inner, "ascii-worker-token")
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
        resp = await ac.get(
            "/ping", headers=[(b"authorization", "Bearer café".encode("latin-1"))]
        )
        assert resp.status_code == 401


@pytest.mark.asyncio
async def test_cancelled_job_is_skipped_by_next_job(client, worker_headers):
    state = client._transport.app.state.gateway_state
    await state.job_queue.put(JobSubmission(job_id="abandoned", script="print(1)", timeout=30))
    state.cancel_job("abandoned")
    await state.job_queue.put(JobSubmission(job_id="fresh", script="print(2)", timeout=30))

    resp = await client.get("/internal/next-job", headers=worker_headers)
    assert resp.status_code == 200
    assert resp.json()["job"]["job_id"] == "fresh"


def test_shutdown_clears_boot_cooldown_and_new_worker_clears_flag():
    state = GatewayState(heartbeat_ttl_s=30, boot_cooldown_s=180)
    state.mark_boot_pushed(now=100.0)
    state.record_worker_heartbeat(worker_id="worker-1", now=120.0)
    state.request_shutdown()
    assert state.last_boot_push == 0.0
    assert state.shutdown_requested is True

    # A brand-new worker registering clears the stale shutdown flag
    state.record_worker_heartbeat(worker_id="worker-2", now=200.0)
    assert state.shutdown_requested is False


def test_validate_machine_shape():
    assert validate_machine_shape("NvidiaTeslaT4") == "NvidiaTeslaT4"
    assert validate_machine_shape("NvidiaL4") == "NvidiaL4"
    assert validate_machine_shape(None) is None
    with pytest.raises(ValueError, match="Invalid machine_shape"):
        validate_machine_shape("../../evil-shape")


def test_worker_settings_reject_invalid_values(monkeypatch):
    monkeypatch.setenv("GATEWAY_URL", "http://insecure.example.com")
    monkeypatch.setenv("WORKER_TOKEN", "worker-secret-1234")
    with pytest.raises(ValueError, match="https://"):
        WorkerSettings.from_env()

    monkeypatch.setenv("GATEWAY_URL", "https://safe.example.com")
    monkeypatch.setenv("IDLE_SHUTDOWN_S", "0")
    with pytest.raises(ValueError, match="IDLE_SHUTDOWN_S"):
        WorkerSettings.from_env()

    monkeypatch.setenv("IDLE_SHUTDOWN_S", "300")
    monkeypatch.setenv("HEARTBEAT_INTERVAL_S", "0")
    with pytest.raises(ValueError, match="HEARTBEAT_INTERVAL_S"):
        WorkerSettings.from_env()

    monkeypatch.setenv("HEARTBEAT_INTERVAL_S", "15")
    monkeypatch.setenv("LOCAL_PORT", "99999")
    with pytest.raises(ValueError, match="LOCAL_PORT"):
        WorkerSettings.from_env()


def test_bundler_strips_multiline_imports_and_renames_logger():
    sample = (
        "from .executor import (\n"
        "    execute_python_script,\n"
        ")\n"
        "logger = logging.getLogger('worker.sample')\n"
        "logger.info('hi')\n"
    )
    out = _strip_local_imports(sample, "sample")
    assert "execute_python_script" not in out
    assert "_logger_sample = logging.getLogger" in out
    assert "_logger_sample.info('hi')" in out


def test_safe_job_prefix_sanitizes_path_separators():
    prefix = _safe_job_prefix("../abc/\\def")
    assert "/" not in prefix
    assert "\\" not in prefix
    assert ".." not in prefix


@pytest.mark.asyncio
async def test_proxy_fails_fast_when_tunnel_disabled(client, api_headers, worker_headers):
    await client.post(
        "/internal/register",
        headers=worker_headers,
        json={"tunnel_enabled": False, "gpu_name": "CPU (no CUDA)", "accelerator": "cpu"},
    )
    resp = await client.post("/chat", headers=api_headers, json={"prompt": "hi"})
    assert resp.status_code == 503
    assert "ENABLE_TUNNEL=false" in resp.json()["detail"]


@pytest.mark.asyncio
async def test_get_serverless_status_202_and_404(client, api_headers):
    state = client._transport.app.state.gateway_state
    state.create_waiter("running-job")
    r_202 = await client.get("/serverless/running-job", headers=api_headers)
    assert r_202.status_code == 202
    state.drop_waiter("running-job")

    r_404 = await client.get("/serverless/unknown-job", headers=api_headers)
    assert r_404.status_code == 404
