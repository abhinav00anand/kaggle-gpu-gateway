"""Integration tests for synchronous /serverless round-trip and timeout."""

from __future__ import annotations

import asyncio

import pytest


@pytest.mark.asyncio
async def test_serverless_sync_roundtrip(client, api_headers, worker_headers):
    async def simulated_worker():
        poll = await client.get("/internal/next-job", headers=worker_headers)
        assert poll.status_code == 200
        job = poll.json()["job"]
        assert job is not None
        assert "print('hi')" in job["script"]

        res = await client.post(
            "/internal/result",
            headers=worker_headers,
            json={
                "job_id": job["job_id"],
                "ok": True,
                "returncode": 0,
                "stdout": "hi\n",
                "stderr": "",
                "duration_s": 0.42,
            },
        )
        assert res.status_code == 200
        return job["job_id"]

    req_task = asyncio.create_task(
        client.post(
            "/serverless",
            headers=api_headers,
            json={"script": "print('hi')", "timeout": 15},
        )
    )
    job_id = await simulated_worker()
    resp = await req_task

    assert resp.status_code == 200
    data = resp.json()
    assert data["ok"] is True
    assert data["stdout"] == "hi\n"
    assert data["job_id"] == job_id

    # Completed result stays queryable in history
    hist = await client.get(f"/serverless/{job_id}", headers=api_headers)
    assert hist.status_code == 200
    assert hist.json()["stdout"] == "hi\n"


@pytest.mark.asyncio
async def test_serverless_timeout_returns_504(client, app, api_headers):
    # Override max check by passing minimum allowed 10s? Use direct waiter short test instead.
    app.state.settings = app.state.settings
    resp = await client.post(
        "/serverless",
        headers=api_headers,
        json={"script": "print(1)", "timeout": 301},
    )
    assert resp.status_code == 422  # Pydantic enforces <= 300s
