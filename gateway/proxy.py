"""Reverse-proxy helper forwarding requests to the live Kaggle worker tunnel."""

from __future__ import annotations

import asyncio
import logging
import time

import httpx
from fastapi import HTTPException, Request, status
from fastapi.responses import Response, StreamingResponse

from .models import validate_tunnel_url

logger = logging.getLogger("gateway.proxy")

_PASSTHROUGH_RESPONSE_HEADERS = {
    "mcp-session-id",
    "cache-control",
    "www-authenticate",
    "x-accel-buffering",
}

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
    deadline = time.monotonic() + wait_timeout_s

    while True:
        if state.is_worker_online():
            if state.tunnel_url:
                return state.tunnel_url
            if state.tunnel_enabled is False:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Worker is online with ENABLE_TUNNEL=false; /chat and /mcp are unavailable.",
                )
        if time.monotonic() >= deadline:
            raise HTTPException(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                detail=(
                    f"GPU worker tunnel did not become ready within {wait_timeout_s}s. "
                    "Call /wake first and check /status."
                ),
            )
        await asyncio.sleep(1.5)


async def _read_bounded_body(request: Request, max_bytes: int) -> bytes:
    """Read request body without exceeding `max_bytes` (prevents OOM on small hosts)."""
    content_length = request.headers.get("content-length")
    if content_length:
        try:
            if int(content_length) > max_bytes:
                raise HTTPException(
                    status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    detail=f"Request body exceeds limit of {max_bytes} bytes.",
                )
        except ValueError:
            pass

    chunks: list[bytes] = []
    total = 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"Request body exceeds limit of {max_bytes} bytes.",
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _extract_passthrough_headers(headers: httpx.Headers) -> dict[str, str]:
    return {
        k: v for k, v in headers.items() if k.lower() in _PASSTHROUGH_RESPONSE_HEADERS
    }


async def proxy_request_to_worker(
    request: Request,
    path: str,
    wait_boot_s: int,
    request_timeout_s: float = 300.0,
) -> Response:
    """Forward an incoming HTTP request to the worker's tunnel URL (SSE-safe)."""
    settings = request.app.state.settings
    body = await _read_bounded_body(request, settings.max_proxy_body_bytes)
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

    connection_header = request.headers.get("connection", "")
    dynamic_hop_by_hop = {
        h.strip().lower() for h in connection_header.split(",") if h.strip()
    }
    excluded_headers = _HOP_BY_HOP_HEADERS | dynamic_hop_by_hop
    headers = {
        k: v for k, v in request.headers.items() if k.lower() not in excluded_headers
    }
    headers["Authorization"] = f"Bearer {settings.worker_token}"
    # Skip Pinggy free-tier browser interstitial screen for API/MCP clients
    headers["X-Pinggy-No-Screen"] = "true"

    client: httpx.AsyncClient = request.app.state.http_client
    req = client.build_request(
        method=request.method,
        url=target,
        content=body,
        headers=headers,
        timeout=request_timeout_s,
    )
    try:
        upstream = await client.send(req, stream=True)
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

    content_type = upstream.headers.get("content-type", "")
    passthrough_headers = _extract_passthrough_headers(upstream.headers)

    # Stream SSE responses directly so MCP event streams don't buffer until timeout
    if "text/event-stream" in content_type.lower():
        async def stream_body():
            try:
                async for chunk in upstream.aiter_raw():
                    yield chunk
            finally:
                await upstream.aclose()

        return StreamingResponse(
            stream_body(),
            status_code=upstream.status_code,
            media_type=content_type,
            headers=passthrough_headers,
        )

    try:
        content = await upstream.aread()
    finally:
        await upstream.aclose()

    if upstream.status_code in {204, 304}:
        return Response(
            status_code=upstream.status_code,
            headers=passthrough_headers,
        )

    return Response(
        content=content,
        status_code=upstream.status_code,
        media_type=content_type or None,
        headers=passthrough_headers,
    )
