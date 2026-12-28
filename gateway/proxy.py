"""Reverse-proxy helper forwarding requests to the live Kaggle worker tunnel."""

from __future__ import annotations

import asyncio
import logging
import time

import httpx
from fastapi import HTTPException, Request, status
from fastapi.responses import Response

from .models import validate_tunnel_url

logger = logging.getLogger("gateway.proxy")

_HOP_BY_HOP_HEADERS = {
    "host",
    "authorization",
    "content-length",
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
}


async def wait_for_worker_tunnel(request: Request, wait_timeout_s: int) -> str:
    """Trigger boot if needed and wait until the worker reports a tunnel URL."""
    state = request.app.state.gateway_state
    launcher = request.app.state.launcher

    await launcher.ensure_worker_booting()
    deadline = time.time() + wait_timeout_s

    while True:
        if state.is_worker_online() and state.tunnel_url:
            return state.tunnel_url
        if time.time() >= deadline:
            raise HTTPException(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                detail=(
                    f"GPU worker tunnel did not become ready within {wait_timeout_s}s. "
                    "Call /wake first and check /status."
                ),
            )
        await asyncio.sleep(1.5)


async def proxy_request_to_worker(
    request: Request,
    path: str,
    wait_boot_s: int,
    request_timeout_s: float = 300.0,
) -> Response:
    """Forward an incoming HTTP request to the worker's tunnel URL."""
    base_url = await wait_for_worker_tunnel(request, wait_boot_s)
    try:
        safe_base_url = validate_tunnel_url(base_url)
    except ValueError as exc:
        logger.warning("Refusing to proxy to invalid tunnel_url: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Registered worker tunnel URL is invalid.",
        ) from exc

    target = f"{safe_base_url}/{path.lstrip('/')}"
    if request.url.query:
        target = f"{target}?{request.url.query}"

    body = await request.body()
    headers = {
        k: v for k, v in request.headers.items() if k.lower() not in _HOP_BY_HOP_HEADERS
    }
    headers["Authorization"] = f"Bearer {request.app.state.settings.worker_token}"
    # Skip Pinggy free-tier browser interstitial screen for API/MCP clients
    headers["X-Pinggy-No-Screen"] = "true"

    client: httpx.AsyncClient = request.app.state.http_client
    try:
        upstream = await client.request(
            method=request.method,
            url=target,
            content=body,
            headers=headers,
            timeout=request_timeout_s,
        )
    except httpx.TimeoutException as exc:
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="Upstream GPU worker timed out handling the request",
        ) from exc
    except httpx.HTTPError as exc:
        logger.error("Upstream worker tunnel request failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Failed to reach GPU worker tunnel.",
        ) from exc

    passthrough_headers = {}
    if "mcp-session-id" in upstream.headers:
        passthrough_headers["mcp-session-id"] = upstream.headers["mcp-session-id"]

    return Response(
        content=upstream.content,
        status_code=upstream.status_code,
        media_type=upstream.headers.get("content-type"),
        headers=passthrough_headers,
    )
