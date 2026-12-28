"""Main entrypoint for the on-demand Kaggle GPU worker.

Runs:
1. Local FastAPI server (for /chat and /mcp when ENABLE_TUNNEL=true).
2. Heartbeat loop registering with the VPS gateway.
3. Outbound long-poll loop executing /serverless jobs (works even without a tunnel).
4. Idle watchdog that exits cleanly to release Kaggle GPU quota.
"""

from __future__ import annotations

import hmac
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from typing import Any, Dict, Optional

import requests
import uvicorn
from fastapi import FastAPI, Header, HTTPException

from .executor import execute_python_script
from .llm_backend import LLMBackend
from .mcp_server import build_mcp_server, detect_gpu_name
from .tunnel import TunnelProcess
from .worker_config import WorkerSettings

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-7s [%(name)s] %(message)s",
)
logger = logging.getLogger("worker.main")


class WorkerRuntime:
    def __init__(self, settings: WorkerSettings) -> None:
        self.settings = settings
        self.llm = LLMBackend(settings)
        self.tunnel = TunnelProcess(settings)
        self.gpu_name = detect_gpu_name()
        self.accelerator = "gpu" if ("cuda" not in self.gpu_name.lower() and self.gpu_name not in {"unknown", "CPU (no CUDA)"}) else "cpu"
        self.tunnel_url: Optional[str] = None
        self.last_activity = time.time()
        self.stop_event = threading.Event()
        self.headers = {"Authorization": f"Bearer {settings.worker_token}"}

    def touch(self) -> None:
        self.last_activity = time.time()

    def capabilities(self) -> list[str]:
        caps = ["serverless"]
        if self.tunnel_url and self.llm.is_enabled():
            caps.append("chat")
        if self.tunnel_url:
            caps.append("mcp")
        return caps

    def verify_worker_auth(self, authorization: Optional[str]) -> None:
        if not authorization or not authorization.lower().startswith("bearer "):
            raise HTTPException(status_code=401, detail="Missing bearer token")
        provided = authorization.split(" ", 1)[1].strip()
        if not hmac.compare_digest(provided, self.settings.worker_token):
            raise HTTPException(status_code=401, detail="Invalid bearer token")

    def build_local_app(self) -> FastAPI:
        mcp_server = build_mcp_server()
        mcp_app = mcp_server.streamable_http_app() if mcp_server is not None else None  # type: ignore[attr-defined]

        @asynccontextmanager
        async def lifespan(_app: FastAPI):
            if mcp_server is not None and hasattr(mcp_server, "session_manager"):
                async with mcp_server.session_manager.run():  # type: ignore[attr-defined]
                    yield
            else:
                yield

        app = FastAPI(title="Kaggle GPU Worker", lifespan=lifespan)

        @app.get("/health")
        def health() -> dict[str, str]:
            return {"status": "ok", "gpu": self.gpu_name}

        @app.post("/chat")
        def chat(payload: Dict[str, Any], authorization: Optional[str] = Header(default=None)):
            self.verify_worker_auth(authorization)
            self.touch()
            result = self.llm.chat(payload)
            self.touch()
            if not result.get("ok"):
                raise HTTPException(status_code=400, detail=result.get("error", "Chat error"))
            return result

        if mcp_app is not None:
            app.mount("/mcp", mcp_app)  # type: ignore[arg-type]
        else:

            @app.api_route("/mcp", methods=["GET", "POST", "DELETE"])
            @app.api_route("/mcp/{subpath:path}", methods=["GET", "POST", "DELETE"])
            def mcp_unavailable(subpath: str = ""):
                raise HTTPException(
                    status_code=501,
                    detail="MCP server unavailable: install `mcp<2` package on the Kaggle worker.",
                )

        return app

    def heartbeat_loop(self) -> None:
        while not self.stop_event.is_set():
            try:
                resp = requests.post(
                    f"{self.settings.gateway_url}/internal/register",
                    json={
                        "tunnel_url": self.tunnel_url,
                        "gpu_name": self.gpu_name,
                        "accelerator": self.accelerator,
                        "capabilities": self.capabilities(),
                    },
                    headers=self.headers,
                    timeout=10,
                )
                if resp.ok and resp.json().get("should_shutdown"):
                    logger.info("Shutdown requested by gateway. Exiting.")
                    self.request_exit()
                    return
            except Exception as exc:
                logger.warning("Heartbeat failed: %s", exc)
            self.stop_event.wait(self.settings.heartbeat_interval_s)

    def idle_watchdog_loop(self) -> None:
        while not self.stop_event.is_set():
            idle_for = time.time() - self.last_activity
            if idle_for >= self.settings.idle_shutdown_s:
                logger.info("Idle for %.0fs (>= %ss). Shutting down GPU worker.", idle_for, self.settings.idle_shutdown_s)
                self.request_exit()
                return
            self.stop_event.wait(5)

    def job_poll_loop(self) -> None:
        while not self.stop_event.is_set():
            try:
                resp = requests.get(
                    f"{self.settings.gateway_url}/internal/next-job",
                    headers=self.headers,
                    timeout=35,
                )
                if not resp.ok:
                    logger.warning("next-job returned HTTP %s", resp.status_code)
                    time.sleep(2)
                    continue
                data = resp.json()
                if data.get("should_shutdown"):
                    logger.info("Shutdown requested by gateway. Exiting.")
                    self.request_exit()
                    return

                job = data.get("job")
                if not job:
                    continue

                self.touch()
                logger.info("Running serverless job %s", job["job_id"])
                result = execute_python_script(
                    job_id=job["job_id"],
                    script=job["script"],
                    timeout_s=job.get("timeout", 300),
                    extra_env=job.get("env"),
                    max_output_bytes=self.settings.max_output_bytes,
                )
                requests.post(
                    f"{self.settings.gateway_url}/internal/result",
                    json=result,
                    headers=self.headers,
                    timeout=15,
                )
                self.touch()
            except Exception as exc:
                logger.warning("Job poll loop error: %s", exc)
                time.sleep(2)

    def request_exit(self) -> None:
        self.stop_event.set()
        self.tunnel.stop()
        os._exit(0)

    def _start_tunnel_service(self) -> None:
        try:
            app = self.build_local_app()
            server = uvicorn.Server(
                uvicorn.Config(
                    app,
                    host="127.0.0.1",
                    port=self.settings.local_port,
                    log_level="warning",
                )
            )
            threading.Thread(target=server.run, daemon=True).start()
            self.tunnel_url = self.tunnel.start()
        except Exception as exc:
            logger.exception("Failed to start local /chat+/mcp server or Pinggy tunnel: %s", exc)

    def run(self) -> None:
        logger.info("Starting Kaggle GPU worker (gpu=%s, idle_shutdown=%ss)", self.gpu_name, self.settings.idle_shutdown_s)
        # Start heartbeat & watchdog immediately so /serverless is available fast
        threading.Thread(target=self.heartbeat_loop, daemon=True).start()
        threading.Thread(target=self.idle_watchdog_loop, daemon=True).start()
        if self.settings.enable_tunnel:
            threading.Thread(target=self._start_tunnel_service, daemon=True).start()
        self.job_poll_loop()


def main() -> None:
    settings = WorkerSettings.from_env()
    WorkerRuntime(settings).run()


if __name__ == "__main__":
    main()
