"""Tests for /status, /wake, /shutdown, and /internal/register."""

from __future__ import annotations

import pytest


@pytest.mark.asyncio
async def test_register_status_and_shutdown_signal(client, api_headers, worker_headers):
    reg = await client.post(
        "/internal/register",
        headers=worker_headers,
        json={
            "tunnel_url": "https://demo-1-2-3.run.pinggy-free.link",
            "gpu_name": "Tesla T4",
            "capabilities": ["serverless", "chat", "mcp"],
        },
    )
    assert reg.status_code == 200
    assert reg.json() == {"ok": True, "should_shutdown": False}

    st = await client.get("/status", headers=api_headers)
    assert st.status_code == 200
    body = st.json()
    assert body["worker_online"] is True
    assert body["state"] == "online"
    assert body["gpu_name"] == "Tesla T4"
    assert body["tunnel_url"] == "https://demo-1-2-3.run.pinggy-free.link"

    sd = await client.post("/shutdown", headers=api_headers)
    assert sd.status_code == 200
    assert sd.json()["state"] == "shutting_down"

    # Next heartbeat tells worker to exit
    reg2 = await client.post("/internal/register", headers=worker_headers, json={})
    assert reg2.status_code == 200
    assert reg2.json()["should_shutdown"] is True
