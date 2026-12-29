"""Subprocess Python script executor with timeout and bounded output."""

from __future__ import annotations

import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, Optional

_JOB_PREFIX_RE = re.compile(r"[^a-zA-Z0-9_-]")


def _safe_job_prefix(job_id: str) -> str:
    cleaned = _JOB_PREFIX_RE.sub("", job_id[:16])
    return f"job_{cleaned or 'run'}_"


def _kill_process_tree(proc: subprocess.Popen[str]) -> None:
    """Terminate the entire process group on POSIX so child GPU processes exit."""
    if os.name == "posix":
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            return
        except (ProcessLookupError, PermissionError, OSError):
            pass
    try:
        proc.kill()
    except OSError:
        pass


def _truncate_text(text: str, max_bytes: int) -> tuple[str, bool]:
    encoded = text.encode("utf-8", errors="replace")
    if len(encoded) <= max_bytes:
        return text, False
    marker = "\n...[output truncated]...\n"
    keep = max(0, max_bytes - len(marker.encode("utf-8")))
    head = encoded[:keep].decode("utf-8", errors="ignore")
    return head + marker, True


_SAFE_ENV_ALLOWLIST = {
    "PATH",
    "HOME",
    "USER",
    "LOGNAME",
    "LANG",
    "LC_ALL",
    "TERM",
    "TMPDIR",
    "TEMP",
    "TMP",
    "CUDA_VISIBLE_DEVICES",
    "NVIDIA_VISIBLE_DEVICES",
    "VIRTUAL_ENV",
    "CONDA_PREFIX",
    "SYSTEMROOT",
    "COMSPEC",
    "WINDIR",
    "PATHEXT",
}

_BLOCKED_ENV_PREFIXES = ("LD_", "PYTHON", "KAGGLE_")
_BLOCKED_ENV_NAMES = {
    "WORKER_TOKEN",
    "PINGGY_TOKEN",
    "GATEWAY_URL",
    "PATH",
    "HOME",
    "USER",
    "SHELL",
    "ENV",
    "BASH_ENV",
}


def _build_subprocess_env(extra_env: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """Construct a minimal allowlisted environment for executed scripts."""
    env: Dict[str, str] = {}
    for key in _SAFE_ENV_ALLOWLIST:
        val = os.environ.get(key)
        if val is not None:
            env[key] = val

    if extra_env:
        for raw_key, value in extra_env.items():
            key = str(raw_key).strip()
            upper = key.upper()
            if not key or upper in _BLOCKED_ENV_NAMES or upper.startswith(_BLOCKED_ENV_PREFIXES):
                continue
            env[key] = str(value)
    return env


def execute_python_script(
    *,
    job_id: str,
    script: str,
    timeout_s: int = 300,
    max_timeout_s: int = 600,
    extra_env: Optional[Dict[str, str]] = None,
    max_output_bytes: int = 200_000,
) -> Dict[str, Any]:
    """Run a submitted Python script in a fresh subprocess and return structured output."""
    start = time.monotonic()
    temp_path: Optional[str] = None
    env = _build_subprocess_env(extra_env)

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".py",
            prefix=_safe_job_prefix(job_id),
            encoding="utf-8",
            delete=False,
        ) as handle:
            handle.write(script)
            temp_path = handle.name

        effective_timeout = max(1, min(timeout_s, max_timeout_s))
        popen_kwargs: Dict[str, Any] = {
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
            "env": env,
        }
        if os.name == "posix":
            popen_kwargs["start_new_session"] = True

        proc = subprocess.Popen([sys.executable, temp_path], **popen_kwargs)
        try:
            raw_out, raw_err = proc.communicate(timeout=effective_timeout)
        except subprocess.TimeoutExpired:
            _kill_process_tree(proc)
            try:
                raw_out, raw_err = proc.communicate(timeout=5)
            except Exception:
                raw_out, raw_err = "", ""
            duration = round(time.monotonic() - start, 3)
            stdout, out_trunc = _truncate_text(raw_out or "", max_output_bytes)
            stderr, err_trunc = _truncate_text(
                f"{raw_err or ''}\nJob timed out after {effective_timeout}s.".strip(),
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

        duration = round(time.monotonic() - start, 3)
        stdout, out_trunc = _truncate_text(raw_out or "", max_output_bytes)
        stderr, err_trunc = _truncate_text(raw_err or "", max_output_bytes)
        return {
            "job_id": job_id,
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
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
