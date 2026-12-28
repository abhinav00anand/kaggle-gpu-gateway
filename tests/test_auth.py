"""Tests for Bearer token separation and constant-time checks."""

from __future__ import annotations

import pytest


@pytest.mark.asyncio
async def test_health_is_public(client):
    resp = await client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


@pytest.mark.asyncio
async def test_public_endpoints_reject_missing_or_wrong_token(client, worker_headers):
    assert (await client.get("/status")).status_code == 401
    assert (await client.get("/status", headers={"Authorization": "Bearer wrong"})).status_code == 401
    # Worker token must NOT grant access to client routes
    assert (await client.get("/status", headers=worker_headers)).status_code == 401


@pytest.mark.asyncio
async def test_internal_endpoints_reject_client_token(client, api_headers):
    resp = await client.post("/internal/register", json={}, headers=api_headers)
    assert resp.status_code == 401
    resp2 = await client.get("/internal/next-job", headers=api_headers)
    assert resp2.status_code == 401
