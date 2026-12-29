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
import socket
import threading
import time
import uuid
from contextlib import asynccontextmanager, contextmanager
from typing import Any, Dict, Iterator, Optional

import requests
import uvicorn
from fastapi import FastAPI, Header, HTTPException

from .executor import execute_python_script
from .llm_backend import LLMBackend
from .mcp_server import build_mcp_server, detect_accelerator, detect_gpu_name
from .tunnel import TunnelProcess
from .worker_config import WorkerSettings

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-7s [%(name)s] %(message)s",
)
logger = logging.getLogger("worker.main")


class BearerAuthASGIMiddleware:
    """Protect mounted ASGI sub-apps (such as /mcp) with Bearer WORKER_TOKEN auth."""

    def __init__(self, app: Any, expected_token: str) -> None:
        self.app = app
        self.expected_token = expected_token

    async def __call__(self, scope: Dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") == "http":
            headers = {
                k.decode("latin-1").lower(): v.decode("latin-1")
                for k, v in scope.get("headers", [])
            }
            auth = headers.get("authorization", "")
            provided = auth.split(" ", 1)[1].strip() if auth.lower().startswith("bearer ") else ""
            if not provided or not hmac.compare_digest(
                provided.encode("utf-8"), self.expected_token.encode("utf-8")
            ):
                body = b'{"detail":"Invalid or missing bearer token"}'
                await send(
                    {
                        "type": "http.response.start",
                        "status": 401,
                        "headers": [
                            (b"content-type", b"application/json"),
                            (b"content-length", str(len(body)).encode("ascii")),
                            (b"www-authenticate", b"Bearer"),
                        ],
                    }
                )
                await send({"type": "http.response.body", "body": body})
                return
        await self.app(scope, receive, send)


class WorkerRuntime:
    def __init__(self, settings: WorkerSettings) -> None:
        self.settings = settings
        self.llm = LLMBackend(settings)
        self.tunnel = TunnelProcess(settings)
        self.gpu_name = detect_gpu_name()
        self.accelerator = detect_accelerator()
        self.tunnel_url: Optional[str] = None
        self._mcp_ready: bool = False
        self.worker_id = uuid.uuid4().hex
        self.last_activity = time.monotonic()
        self._active_jobs = 0
        self._activity_lock = threading.Lock()
        self._exit_lock = threading.Lock()
        self._exiting = False
        self.stop_event = threading.Event()
        self.headers = {"Authorization": f"Bearer {settings.worker_token}"}

    def touch(self) -> None:
        with self._activity_lock:
            self.last_activity = time.monotonic()

    @contextmanager
    def activity_scope(self) -> Iterator[None]:
        """Track an active job so the idle watchdog never kills work mid-run."""
        with self._activity_lock:
            self._active_jobs += 1
            self.last_activity = time.monotonic()
        try:
            yield
        finally:
            with self._activity_lock:
                self._active_jobs = max(0, self._active_jobs - 1)
                self.last_activity = time.monotonic()

    def is_idle_expired(self, now: Optional[float] = None) -> bool:
        current = time.monotonic() if now is None else now
        with self._activity_lock:
            if self._active_jobs > 0:
                return False
            return (current - self.last_activity) >= self.settings.idle_shutdown_s

    def capabilities(self) -> list[str]:
        caps = ["serverless"]
        if self.tunnel_url and self.llm.is_enabled() and self.settings.llm_model:
            caps.append("chat")
        if self.tunnel_url and self._mcp_ready:
            caps.append("mcp")
        return caps

    def verify_worker_auth(self, authorization: Optional[str]) -> None:
        if not authorization or not authorization.lower().startswith("bearer "):
            raise HTTPException(status_code=401, detail="Missing bearer token")
        provided = authorization.split(" ", 1)[1].strip()
        if not hmac.compare_digest(
            provided.encode("utf-8"), self.settings.worker_token.encode("utf-8")
        ):
            raise HTTPException(status_code=401, detail="Invalid bearer token")

    def build_local_app(self) -> FastAPI:
        mcp_server = build_mcp_server(activity_scope=self.activity_scope)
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
            with self.activity_scope():
                result = self.llm.chat(payload)
            if not result.get("ok"):
                raise HTTPException(status_code=400, detail=result.get("error", "Chat error"))
            return result

        if mcp_app is not None:
            self._mcp_ready = True
            protected_mcp = BearerAuthASGIMiddleware(mcp_app, self.settings.worker_token)
            app.mount("/mcp", protected_mcp)  # type: ignore[arg-type]
        else:
            self._mcp_ready = False

            @app.api_route("/mcp", methods=["GET", "POST", "DELETE"])
            @app.api_route("/mcp/{subpath:path}", methods=["GET", "POST", "DELETE"])
            def mcp_unavailable(subpath: str = ""):
                raise HTTPException(
                    status_code=501,
                    detail="MCP server unavailable: install `mcp<2` package on the Kaggle worker.",
                )

        return app

    def _ensure_tunnel_alive(self) -> None:
        if not self.settings.enable_tunnel:
            return
        proc = self.tunnel.proc
        if proc is not None and proc.poll() is not None:
            logger.warning("Pinggy tunnel exited (rc=%s); restarting...", proc.returncode)
            self.tunnel_url = self.tunnel.start()

    def heartbeat_loop(self) -> None:
        while not self.stop_event.is_set():
            try:
                self._ensure_tunnel_alive()
                resp = requests.post(
                    f"{self.settings.gateway_url}/internal/register",
                    json={
                        "tunnel_url": self.tunnel_url,
                        "tunnel_enabled": self.settings.enable_tunnel,
                        "worker_id": self.worker_id,
                        "gpu_name": self.gpu_name,
                        "accelerator": self.accelerator,
                        "capabilities": self.capabilities(),
                    },
                    headers=self.headers,
                    timeout=10,
                )
                if resp.status_code in {401, 403}:
                    logger.error(
                        "Gateway rejected WORKER_TOKEN (HTTP %s). Exiting to avoid burning GPU quota.",
                        resp.status_code,
                    )
                    self.request_exit()
                    return
                if resp.ok and resp.json().get("should_shutdown"):
                    logger.info("Shutdown requested by gateway. Exiting.")
                    self.request_exit()
                    return
            except Exception as exc:
                logger.warning("Heartbeat failed: %s", exc)
            self.stop_event.wait(self.settings.heartbeat_interval_s)

    def _post_job_result(self, result: Dict[str, Any]) -> bool:
        """POST job result with retry on transient errors; returns should_shutdown."""
        for attempt in range(1, 4):
            try:
                resp = requests.post(
                    f"{self.settings.gateway_url}/internal/result",
                    json=result,
                    headers=self.headers,
                    timeout=15,
                )
                if resp.ok:
                    try:
                        return bool(resp.json().get("should_shutdown"))
                    except ValueError:
                        return False
                logger.warning(
                    "Posting result for %s failed (HTTP %s, attempt %d/3)",
                    result.get("job_id"),
                    resp.status_code,
                    attempt,
                )
            except Exception as exc:
                logger.warning(
                    "Posting result for %s error (attempt %d/3): %s",
                    result.get("job_id"),
                    attempt,
                    exc,
                )
            time.sleep(attempt)
        return False

    def idle_watchdog_loop(self) -> None:
        while not self.stop_event.is_set():
            if self.is_idle_expired():
                logger.info(
                    "Idle for >= %ss with no active jobs. Shutting down GPU worker.",
                    self.settings.idle_shutdown_s,
                )
                self.request_exit()
                return
            self.stop_event.wait(5)

    def job_poll_loop(self) -> None:
        while not self.stop_event.is_set():
            try:
                resp = requests.get(
                    f"{self.settings.gateway_url}/internal/next-job",
                    headers=self.headers,
                    timeout=self.settings.poll_timeout_s,
                )
                if resp.status_code in {401, 403}:
                    logger.error(
                        "Gateway rejected WORKER_TOKEN on next-job (HTTP %s). Exiting to avoid burning GPU quota.",
                        resp.status_code,
                    )
                    self.request_exit()
                    return
                if not resp.ok:
                    logger.warning("next-job returned HTTP %s", resp.status_code)
                    time.sleep(2)
                    continue
                data = resp.json()
                job = data.get("job")
                should_shutdown = bool(data.get("should_shutdown"))
                if not job:
                    if should_shutdown:
                        logger.info("Shutdown requested by gateway. Exiting.")
                        self.request_exit()
                        return
                    continue

                logger.info("Running serverless job %s", job["job_id"])
                with self.activity_scope():
                    result = execute_python_script(
                        job_id=job["job_id"],
                        script=job["script"],
                        timeout_s=job.get("timeout", 300),
                        max_timeout_s=self.settings.max_job_timeout_s,
                        extra_env=job.get("env"),
                        max_output_bytes=self.settings.max_output_bytes,
                    )
                    should_shutdown = self._post_job_result(result) or should_shutdown
                if should_shutdown:
                    logger.info("Shutdown requested by gateway. Exiting.")
                    self.request_exit()
                    return
            except Exception as exc:
                logger.warning("Job poll loop error: %s", exc)
                time.sleep(2)

    def request_exit(self) -> None:
        with self._exit_lock:
            if self._exiting:
                return
            self._exiting = True
            self.stop_event.set()
            self.tunnel.stop()
            os._exit(0)

    def _wait_for_local_server(self, timeout_s: float = 10.0) -> bool:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            try:
                with socket.create_connection(("127.0.0.1", self.settings.local_port), timeout=0.5):
                    return True
            except OSError:
                time.sleep(0.1)
        return False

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
            if not self._wait_for_local_server():
                logger.error("Local worker HTTP server did not bind on 127.0.0.1:%s", self.settings.local_port)
                return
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
