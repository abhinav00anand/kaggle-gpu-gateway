"""Tests for GatewayState lifecycle and bounded history."""

from __future__ import annotations

from gateway.models import JobResult, WorkerState
from gateway.state import GatewayState


def test_worker_state_transitions():
    state = GatewayState(heartbeat_ttl_s=30)
    assert state.current_state(now=100.0) == WorkerState.OFFLINE

    state.mark_boot_pushed(now=100.0)
    assert state.current_state(now=150.0) == WorkerState.BOOTING

    state.record_worker_heartbeat(tunnel_url="https://gpu.example.com/", gpu_name="T4", now=200.0)
    assert state.is_worker_online(now=210.0) is True
    assert state.current_state(now=210.0) == WorkerState.ONLINE
    assert state.tunnel_url == "https://gpu.example.com"

    state.request_shutdown()
    assert state.current_state(now=210.0) == WorkerState.SHUTTING_DOWN

    # After TTL expires
    assert state.is_worker_online(now=250.0) is False


def test_completed_history_is_bounded():
    state = GatewayState(history_limit=2)
    for idx in range(3):
        state.known_jobs.add(f"job-{idx}")
        assert state.store_result(
            JobResult(
                job_id=f"job-{idx}",
                ok=True,
                returncode=0,
                stdout=str(idx),
                stderr="",
                duration_s=0.1,
            )
        ) is True
    assert state.get_result("job-0") is None
    assert state.get_result("job-1") is not None
    assert state.get_result("job-2") is not None


def test_store_result_ignores_unknown_job_ids():
    state = GatewayState(history_limit=2)
    assert (
        state.store_result(
            JobResult(
                job_id="unknown-job",
                ok=True,
                returncode=0,
                stdout="fake",
                stderr="",
                duration_s=0.1,
            )
        )
        is False
    )
    assert state.get_result("unknown-job") is None
