"""/mcp reverse-proxy endpoint forwarding MCP traffic to the live GPU worker."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request
from fastapi.responses import Response

from ..auth import require_api_token
from ..proxy import proxy_request_to_worker

router = APIRouter(tags=["mcp"])


@router.api_route(
    "/mcp",
    methods=["GET", "POST", "DELETE"],
    dependencies=[Depends(require_api_token)],
)
@router.api_route(
    "/mcp/{subpath:path}",
    methods=["GET", "POST", "DELETE"],
    dependencies=[Depends(require_api_token)],
)
async def mcp_proxy(request: Request, subpath: str = "") -> Response:
    """Forward MCP requests to the live worker. Call /wake first on cold start."""
    settings = request.app.state.settings
    path = f"/mcp/{subpath}" if subpath else "/mcp/"
    return await proxy_request_to_worker(
        request=request,
        path=path,
        wait_boot_s=settings.mcp_boot_wait_s,
        request_timeout_s=120.0,
    )
