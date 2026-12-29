"""Regression tests for reliability, clock, validation, and job-safety fixes."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from gateway.config import GatewaySettings
from gateway.models import JobResult, ServerlessRequest
from gateway.state import GatewayState


def test_store_result_rejects_unknown_job_id():
    state = GatewayState(history_limit=5)
    forged = JobResult(
        job_id="forged-id",
        ok=True,
        returncode=0,
        stdout="fake",
        stderr="",
        duration_s=0.1,
    )
    assert state.store_result(forged) is False
    assert state.get_result("forged-id") is None


@pytest.mark.asyncio
async def test_store_result_accepts_known_job_id():
    state = GatewayState(history_limit=5)
    fut = state.create_waiter("real-job")
    res = JobResult(
        job_id="real-job",
        ok=True,
        returncode=0,
        stdout="ok",
        stderr="",
        duration_s=0.2,
    )
    assert state.store_result(res) is True
    assert fut.done() and fut.result().stdout == "ok"


def test_serverless_env_bounds():
    too_many = {f"K{i}": "v" for i in range(40)}
    with pytest.raises(ValidationError):
        ServerlessRequest(script="print(1)", env=too_many)

    with pytest.raises(ValidationError):
        ServerlessRequest(script="print(1)", env={"A" * 65: "v"})

    with pytest.raises(ValidationError):
        ServerlessRequest(script="print(1)", env={"K": "x" * 1025})


def test_gateway_settings_reject_insecure_public_url(tmp_path):
    settings = GatewaySettings(
        api_token="client-token-123456",
        worker_token="worker-token-654321",
        kernel_dir=tmp_path,
        public_url="http://insecure.example.com",
    )
    with pytest.raises(ValueError, match="https://"):
        settings.validate()
