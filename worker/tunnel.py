"""Pinggy SSH tunnel launcher for exposing /chat and /mcp from Kaggle.

Uses the system `ssh` client (pre-installed on Kaggle) so no extra tunnel
binary download is required.
"""

from __future__ import annotations

import logging
import os
import queue
import re
import subprocess
import threading
import time
from typing import IO, Optional

from .worker_config import WorkerSettings

logger = logging.getLogger("worker.tunnel")

PINGGY_URL_RE = re.compile(
    r"https://(?!dashboard\.|www\.|docs\.|blog\.)[a-zA-Z0-9.-]+\.(?:pinggy-free\.link|(?:free\.)?pinggy\.(?:link|net|io|online))"
)


def extract_pinggy_url(text: str) -> Optional[str]:
    """Return the first real HTTPS Pinggy tunnel URL found in SSH output, if any."""
    for match in PINGGY_URL_RE.finditer(text):
        url = match.group(0).rstrip("/")
        if url.lower().endswith("dashboard.pinggy.io"):
            continue
        return url
    return None


class TunnelProcess:
    """Manages an outbound `ssh` reverse tunnel to Pinggy."""

    def __init__(self, settings: WorkerSettings) -> None:
        self.settings = settings
        self.proc: Optional[subprocess.Popen[str]] = None
        self.public_url: Optional[str] = None

    def _build_ssh_command(self) -> list[str]:
        target = self.settings.pinggy_host
        if self.settings.pinggy_token:
            target = f"{self.settings.pinggy_token}@{target}"
        strict_mode = os.environ.get("PINGGY_STRICT_HOST_KEY_CHECKING", "accept-new").strip() or "accept-new"
        known_hosts = os.environ.get("PINGGY_KNOWN_HOSTS", "").strip()
        cmd = [
            self.settings.ssh_bin,
            "-T",
            "-p",
            "443",
            "-o",
            f"StrictHostKeyChecking={strict_mode}",
            "-o",
            "ServerAliveInterval=30",
            "-o",
            "ExitOnForwardFailure=yes",
        ]
        if known_hosts:
            cmd.extend(["-o", f"UserKnownHostsFile={known_hosts}"])
        cmd.extend(["-R0:127.0.0.1:" + str(self.settings.local_port), target])
        return cmd

    @staticmethod
    def _drain_stream(stream: IO[str]) -> None:
        """Continuously drain SSH stdout so the OS pipe buffer never deadlocks."""
        try:
            for _ in stream:
                pass
        except Exception:
            pass

    @staticmethod
    def _reader_thread(stream: IO[str], lines: "queue.Queue[Optional[str]]") -> None:
        """Read SSH stdout into a queue so start() never blocks past deadline."""
        try:
            for line in stream:
                lines.put(line)
        except Exception:
            pass
        finally:
            lines.put(None)

    def start(self) -> Optional[str]:
        if not self.settings.enable_tunnel:
            logger.info("Tunnel disabled; running in outbound pull-queue mode only.")
            return None

        cmd = self._build_ssh_command()
        logger.info("Starting Pinggy SSH tunnel via %s", self.settings.pinggy_host)
        try:
            self.proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
        except FileNotFoundError:
            logger.error("SSH binary not found: %s", self.settings.ssh_bin)
            return None

        assert self.proc.stdout is not None
        line_queue: "queue.Queue[Optional[str]]" = queue.Queue()
        reader = threading.Thread(
            target=self._reader_thread,
            args=(self.proc.stdout, line_queue),
            daemon=True,
        )
        reader.start()

        deadline = time.monotonic() + 30
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                line = line_queue.get(timeout=min(remaining, 0.5))
            except queue.Empty:
                if self.proc.poll() is not None:
                    logger.warning("Pinggy SSH process exited early (rc=%s).", self.proc.returncode)
                    return None
                continue
            if line is None:
                logger.warning("Pinggy SSH stdout closed before emitting a tunnel URL (rc=%s).", self.proc.poll())
                return None
            url = extract_pinggy_url(line)
            if url:
                self.public_url = url
                logger.info("Started Pinggy tunnel: %s", self.public_url)
                def _drain_remaining() -> None:
                    while True:
                        item = line_queue.get()
                        if item is None:
                            break
                threading.Thread(target=_drain_remaining, daemon=True).start()
                return self.public_url

        logger.warning("Timed out waiting for Pinggy tunnel URL.")
        self.stop()
        return None

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
