"""Unit tests for the worker subprocess Python script executor."""

from __future__ import annotations

from worker.executor import execute_python_script


def test_executor_runs_script_and_captures_stdout():
    res = execute_python_script(job_id="abc12345", script="print('hello-gpu')", timeout_s=10)
    assert res["ok"] is True
    assert res["returncode"] == 0
    assert res["stdout"].strip() == "hello-gpu"
    assert res["truncated"] is False


def test_executor_captures_nonzero_exit_and_stderr():
    res = execute_python_script(
        job_id="err12345",
        script="import sys; print('boom', file=sys.stderr); sys.exit(3)",
        timeout_s=10,
    )
    assert res["ok"] is False
    assert res["returncode"] == 3
    assert "boom" in res["stderr"]


def test_executor_truncates_large_output():
    res = execute_python_script(
        job_id="big12345",
        script="print('x' * 5000)",
        timeout_s=10,
        max_output_bytes=500,
    )
    assert res["ok"] is True
    assert res["truncated"] is True
    assert "output truncated" in res["stdout"]


def test_executor_strips_sensitive_env(monkeypatch):
    monkeypatch.setenv("WORKER_TOKEN", "super-secret-value")
    res = execute_python_script(
        job_id="sec12345",
        script="import os; print(os.environ.get('WORKER_TOKEN', 'MISSING'))",
        timeout_s=10,
    )
    assert res["ok"] is True
    assert res["stdout"].strip() == "MISSING"
