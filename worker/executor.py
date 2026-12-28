"""Subprocess Python script executor with timeout and bounded output."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, Optional


def _truncate_text(text: str, max_bytes: int) -> tuple[str, bool]:
    encoded = text.encode("utf-8", errors="replace")
    if len(encoded) <= max_bytes:
        return text, False
    marker = "\n...[output truncated]...\n"
    keep = max(0, max_bytes - len(marker.encode("utf-8")))
    head = encoded[:keep].decode("utf-8", errors="ignore")
    return head + marker, True


def execute_python_script(
    *,
    job_id: str,
    script: str,
    timeout_s: int = 300,
    extra_env: Optional[Dict[str, str]] = None,
    max_output_bytes: int = 200_000,
) -> Dict[str, Any]:
    """Run a submitted Python script in a fresh subprocess and return structured output."""
    start = time.monotonic()
    temp_path: Optional[str] = None
    env = os.environ.copy()
    # Prevent submitted scripts from accidentally inheriting gateway control secrets
    env.pop("WORKER_TOKEN", None)
    env.pop("PINGGY_TOKEN", None)
    if extra_env:
        for key, value in extra_env.items():
            if key in {"WORKER_TOKEN", "PINGGY_TOKEN", "PATH", "PYTHONPATH"}:
                continue
            env[str(key)] = str(value)

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".py",
            prefix=f"job_{job_id[:8]}_",
            encoding="utf-8",
            delete=False,
        ) as handle:
            handle.write(script)
            temp_path = handle.name

        proc = subprocess.run(
            [sys.executable, temp_path],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=max(1, min(timeout_s, 300)),
            env=env,
        )
        duration = round(time.monotonic() - start, 3)
        stdout, out_trunc = _truncate_text(proc.stdout or "", max_output_bytes)
        stderr, err_trunc = _truncate_text(proc.stderr or "", max_output_bytes)
        return {
            "job_id": job_id,
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "stdout": stdout,
            "stderr": stderr,
            "duration_s": duration,
            "truncated": out_trunc or err_trunc,
        }
    except subprocess.TimeoutExpired as exc:
        duration = round(time.monotonic() - start, 3)
        raw_out = exc.stdout if isinstance(exc.stdout, str) else (exc.stdout or b"").decode("utf-8", errors="replace")
        raw_err = exc.stderr if isinstance(exc.stderr, str) else (exc.stderr or b"").decode("utf-8", errors="replace")
        stdout, out_trunc = _truncate_text(raw_out, max_output_bytes)
        stderr, err_trunc = _truncate_text(
            f"{raw_err}\nJob timed out after {timeout_s}s.".strip(),
            max_output_bytes,
        )
        return {
            "job_id": job_id,
            "ok": False,
            "returncode": -1,
            "stdout": stdout,
            "stderr": stderr,
            "duration_s": duration,
            "truncated": out_trunc or err_trunc,
        }
    except Exception as exc:
        duration = round(time.monotonic() - start, 3)
        return {
            "job_id": job_id,
            "ok": False,
            "returncode": -1,
            "stdout": "",
            "stderr": f"Executor error: {exc}",
            "duration_s": duration,
            "truncated": False,
        }
    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass
