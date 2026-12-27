"""/chat reverse-proxy endpoint forwarding to the Kaggle worker LLM backend."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request
from fastapi.responses import Response

from ..auth import require_api_token
from ..proxy import proxy_request_to_worker

router = APIRouter(tags=["chat"])


@router.post("/chat", dependencies=[Depends(require_api_token)])
async def chat(request: Request) -> Response:
    """Wake the worker if needed and forward chat requests to its /chat endpoint."""
    settings = request.app.state.settings
    return await proxy_request_to_worker(
        request=request,
        path="/chat",
        wait_boot_s=settings.chat_boot_wait_s,
        request_timeout_s=300.0,
    )
