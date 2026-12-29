"""Optional FastMCP server exposing GPU info and script execution tools."""

from __future__ import annotations

import logging
import uuid
from contextlib import nullcontext
from typing import Callable, ContextManager, Optional

from .executor import execute_python_script

logger = logging.getLogger("worker.mcp")


def detect_accelerator() -> str:
    """Return 'gpu' when CUDA is available, otherwise 'cpu'."""
    try:
        import torch  # type: ignore[import-not-found]

        return "gpu" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def detect_gpu_name() -> str:
    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
        return "CPU (no CUDA)"
    except Exception:
        return "unknown"


def _ensure_mcp_installed() -> bool:
    """Install `mcp<2` via pip if missing or incompatible on the Kaggle runtime."""
    try:
        import mcp.server.fastmcp  # type: ignore[import-not-found]  # noqa: F401
        return True
    except (ImportError, ModuleNotFoundError):
        pass

    import importlib
    import subprocess
    import sys

    logger.info("Installing `mcp<2` package for /mcp endpoint...")
    proc = subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "mcp<2"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    if proc.returncode != 0:
        logger.warning("Failed to install `mcp<2`: %s", proc.stderr.strip())
        return False
    importlib.invalidate_caches()
    return True


def build_mcp_server(
    activity_scope: Optional[Callable[[], ContextManager[None]]] = None,
) -> Optional[object]:
    """Return a configured FastMCP server instance if `mcp<2` is available."""
    if not _ensure_mcp_installed():
        logger.info("`mcp` package unavailable; /mcp route will return 501.")
        return None
    try:
        from mcp.server.fastmcp import FastMCP  # type: ignore[import-not-found]
    except Exception as exc:
        logger.warning("Failed to import FastMCP: %s", exc)
        return None

    kwargs: dict = {
        "streamable_http_path": "/",
        "stateless_http": True,
    }
    try:
        from mcp.server.transport_security import (  # type: ignore[import-not-found]
            TransportSecuritySettings,
        )

        # Allow dynamic Pinggy tunnel Host headers (already gated by gateway auth)
        kwargs["transport_security"] = TransportSecuritySettings(
            enable_dns_rebinding_protection=False
        )
    except Exception:
        pass

    mcp = FastMCP("Kaggle GPU Worker", **kwargs)

    @mcp.tool()
    def gpu_status() -> dict:
        """Return the active GPU device name and basic runtime info."""
        info: dict = {"gpu": detect_gpu_name()}
        try:
            import torch  # type: ignore[import-not-found]

            info["cuda_available"] = torch.cuda.is_available()
            if torch.cuda.is_available():
                free_b, total_b = torch.cuda.mem_get_info()
                info["vram_free_gb"] = round(free_b / (1024**3), 2)
                info["vram_total_gb"] = round(total_b / (1024**3), 2)
        except Exception:
            pass
        return info

    @mcp.tool()
    def run_python(script: str, timeout_s: int = 120) -> dict:
        """Execute a Python snippet on the Kaggle GPU worker."""
        ctx = activity_scope() if activity_scope is not None else nullcontext()
        with ctx:
            return execute_python_script(
                job_id=f"mcp_{uuid.uuid4().hex[:8]}",
                script=script,
                timeout_s=min(max(timeout_s, 5), 300),
            )

    return mcp
