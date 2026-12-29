"""Regression tests for security hardening and reliability fixes."""

from __future__ import annotations

import time
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI

from gateway.models import WorkerState, validate_tunnel_url
from gateway.state import GatewayState
from scripts.build_kaggle_kernel import write_kernel_bundle
from worker.executor import execute_python_script
from worker.kaggle_worker import BearerAuthASGIMiddleware, WorkerRuntime
from worker.llm_backend import LLMBackend
from worker.tunnel import TunnelProcess
from worker.worker_config import WorkerSettings


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://abc.run.pinggy-free.link",
        "https://127.0.0.1:9000",
        "https://169.254.169.254/latest/meta-data",
        "https://10.0.0.5",
        "https://evil.example.com",
        "https://user:pass@abc.run.pinggy-free.link",
        "https://dashboard.pinggy.io",
    ],
)
def test_validate_tunnel_url_rejects_unsafe_targets(bad_url: str):
    with pytest.raises(ValueError):
        validate_tunnel_url(bad_url)


def test_validate_tunnel_url_accepts_pinggy_https():
    assert (
        validate_tunnel_url("https://abc-12-34.run.pinggy-free.link/")
        == "https://abc-12-34.run.pinggy-free.link"
    )
    assert (
        validate_tunnel_url("https://xyz-1-2.free.pinggy.net")
        == "https://xyz-1-2.free.pinggy.net"
    )


@pytest.mark.asyncio
async def test_internal_register_rejects_ssrf_tunnel_url(client, worker_headers):
    resp = await client.post(
        "/internal/register",
        headers=worker_headers,
        json={"tunnel_url": "http://169.254.169.254/latest/meta-data"},
    )
    assert resp.status_code == 422


@pytest.mark.asyncio
async def test_mcp_bearer_auth_middleware():
    inner = FastAPI()

    @inner.get("/ping")
    async def ping():
        return {"ok": True}

    protected = BearerAuthASGIMiddleware(inner, "secret-worker-token")
    transport = httpx.ASGITransport(app=protected)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
        assert (await ac.get("/ping")).status_code == 401
        assert (
            await ac.get("/ping", headers={"Authorization": "Bearer wrong"})
        ).status_code == 401
        ok = await ac.get(
            "/ping", headers={"Authorization": "Bearer secret-worker-token"}
        )
        assert ok.status_code == 200
        assert ok.json() == {"ok": True}


def test_executor_uses_env_allowlist_and_blocks_overrides(monkeypatch):
    monkeypatch.setenv("KAGGLE_API_TOKEN", "should-not-leak")
    monkeypatch.setenv("GATEWAY_URL", "https://should-not-leak.example")
    res = execute_python_script(
        job_id="allowlist1",
        script=(
            "import os\n"
            "for k in ['KAGGLE_API_TOKEN', 'GATEWAY_URL', 'LD_PRELOAD', 'PYTHONPATH']:\n"
            "    print(k, os.environ.get(k, 'MISSING'))\n"
            "print('CUSTOM_OK', os.environ.get('CUSTOM_OK', 'MISSING'))\n"
        ),
        extra_env={
            "LD_PRELOAD": "/tmp/evil.so",
            "PYTHONPATH": "/tmp/evil",
            "CUSTOM_OK": "yes",
        },
        timeout_s=10,
    )
    assert res["ok"] is True
    out = res["stdout"]
    assert "KAGGLE_API_TOKEN MISSING" in out
    assert "GATEWAY_URL MISSING" in out
    assert "LD_PRELOAD MISSING" in out
    assert "PYTHONPATH MISSING" in out
    assert "CUSTOM_OK yes" in out


def test_write_kernel_bundle_refuses_secret_in_public_kernel(tmp_path: Path):
    with pytest.raises(ValueError, match="non-private"):
        write_kernel_bundle(
            tmp_path / "pub",
            "demo/pub-worker",
            is_private=False,
            default_worker_token="super-secret-token",
        )


def test_ssh_tunnel_uses_accept_new_host_key_checking():
    settings = WorkerSettings(
        gateway_url="https://demo.onrender.com",
        worker_token="worker-secret-token-123",
        enable_tunnel=True,
    )
    cmd = TunnelProcess(settings)._build_ssh_command()
    assert "StrictHostKeyChecking=accept-new" in cmd
    assert "StrictHostKeyChecking=no" not in cmd


def test_idle_watchdog_does_not_expire_during_active_job():
    settings = WorkerSettings(
        gateway_url="https://demo.onrender.com",
        worker_token="worker-secret-token-123",
        idle_shutdown_s=10,
    )
    runtime = WorkerRuntime(settings)
    with runtime.activity_scope():
        # Even far past idle_shutdown_s, active work prevents shutdown
        assert runtime.is_idle_expired(now=time.time() + 1000) is False
    assert runtime.is_idle_expired(now=time.time() + 1000) is True


def test_llm_backend_rejects_invalid_parameters():
    settings = WorkerSettings(
        gateway_url="https://demo.onrender.com",
        worker_token="worker-secret-token-123",
        llm_backend="ollama",
        llm_model="llama3",
    )
    backend = LLMBackend(settings)
    res_tok = backend.chat({"prompt": "hi", "max_tokens": "not-an-int"})
    assert res_tok["ok"] is False
    res_temp = backend.chat({"prompt": "hi", "temperature": "hot"})
    assert res_temp["ok"] is False


def test_state_uses_configurable_boot_cooldown():
    state = GatewayState(heartbeat_ttl_s=30, boot_cooldown_s=60)
    state.mark_boot_pushed(now=100.0)
    assert state.current_state(now=150.0) == WorkerState.BOOTING
    assert state.current_state(now=165.0) == WorkerState.OFFLINE


def test_cancelled_jobs_uses_lru_eviction():
    state = GatewayState(history_limit=1)  # max_cancelled = 4
    for i in range(5):
        state.cancel_job(f"job-{i}")
    # Oldest entry evicted, newest entries preserved
    assert state.is_job_cancelled("job-0") is False
    assert state.is_job_cancelled("job-4") is True
    assert state.consume_cancelled("job-4") is True
    assert state.is_job_cancelled("job-4") is False


def test_llm_backend_rejects_non_list_messages():
    settings = WorkerSettings(
        gateway_url="https://demo.onrender.com",
        worker_token="worker-secret-token-123",
        llm_backend="ollama",
        llm_model="llama3",
    )
    backend = LLMBackend(settings)
    assert backend.chat({"messages": "not-a-list"})["ok"] is False
    assert backend.chat({"messages": ["bad"]})["ok"] is False

