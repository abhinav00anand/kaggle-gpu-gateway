"""FastAPI application factory for the Kaggle GPU Gateway."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Optional

import httpx
from fastapi import FastAPI

from . import __version__
from .config import GatewaySettings
from .kaggle_launcher import KaggleLauncher
from .routes import chat, health, internal, mcp, serverless
from .state import GatewayState


def configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)-7s [%(name)s] %(message)s",
    )


def create_app(settings: Optional[GatewaySettings] = None) -> FastAPI:
    """Build and configure the FastAPI gateway instance."""
    resolved = settings or GatewaySettings.from_env()
    configure_logging(resolved.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        async with httpx.AsyncClient() as client:
            app.state.http_client = client
            yield

    app = FastAPI(
        title="Kaggle GPU Gateway",
        version=__version__,
        description="Single personal gateway for on-demand Kaggle GPU /serverless, /chat, and /mcp.",
        lifespan=lifespan,
    )
    state = GatewayState(
        heartbeat_ttl_s=resolved.heartbeat_ttl_s,
        history_limit=resolved.completed_history_limit,
        boot_cooldown_s=resolved.boot_cooldown_s,
    )
    app.state.settings = resolved
    app.state.gateway_state = state
    app.state.launcher = KaggleLauncher(resolved, state)

    app.include_router(health.router)
    app.include_router(serverless.router)
    app.include_router(chat.router)
    app.include_router(mcp.router)
    app.include_router(internal.router)

    return app


def get_app() -> FastAPI:
    """Uvicorn entrypoint helper (`uvicorn gateway.main:get_app --factory`)."""
    return create_app()
