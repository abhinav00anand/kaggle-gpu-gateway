"""Constant-time Bearer token authentication dependencies."""

from __future__ import annotations

import hmac
from typing import Optional

from fastapi import Header, HTTPException, Request, status


def _extract_bearer_token(authorization: Optional[str]) -> Optional[str]:
    if not authorization:
        return None
    parts = authorization.split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return None
    token = parts[1].strip()
    return token or None


def verify_token(authorization: Optional[str], expected: str) -> None:
    """Raise HTTP 401 unless Authorization contains a matching Bearer token."""
    provided = _extract_bearer_token(authorization)
    if not provided or not hmac.compare_digest(
        provided.encode("utf-8"), expected.encode("utf-8")
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing bearer token",
            headers={"WWW-Authenticate": "Bearer"},
        )


def require_api_token(
    request: Request,
    authorization: Optional[str] = Header(default=None),
) -> None:
    """FastAPI dependency protecting public client endpoints."""
    verify_token(authorization, request.app.state.settings.api_token)


def require_worker_token(
    request: Request,
    authorization: Optional[str] = Header(default=None),
) -> None:
    """FastAPI dependency protecting internal Kaggle worker endpoints."""
    verify_token(authorization, request.app.state.settings.worker_token)
