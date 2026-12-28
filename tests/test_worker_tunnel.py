"""Unit tests for Pinggy SSH tunnel URL extraction and command building."""

from __future__ import annotations

from worker.tunnel import TunnelProcess, extract_pinggy_url
from worker.worker_config import WorkerSettings


def test_extract_pinggy_url_variants():
    assert extract_pinggy_url("Visit https://dashboard.pinggy.io to upgrade") is None
    assert (
        extract_pinggy_url(
            "Your tunnel will expire in 60 minutes. https://dashboard.pinggy.io\n"
            "https://jcmka-34-76-139-121.run.pinggy-free.link\n"
            "https://xwhgq-34-76-139-121.free.pinggy.net\n"
        )
        == "https://jcmka-34-76-139-121.run.pinggy-free.link"
    )
    assert (
        extract_pinggy_url("https://xwhgq-34-76-139-121.free.pinggy.net")
        == "https://xwhgq-34-76-139-121.free.pinggy.net"
    )
    assert (
        extract_pinggy_url("Forwarding http -> https://abc123.pinggy.online/ ")
        == "https://abc123.pinggy.online"
    )
    assert extract_pinggy_url("no url here") is None


def test_tunnel_builds_pinggy_ssh_command():
    settings = WorkerSettings(
        gateway_url="https://demo.onrender.com",
        worker_token="worker-secret-token-123",
        local_port=9000,
        enable_tunnel=True,
    )
    cmd = TunnelProcess(settings)._build_ssh_command()
    assert cmd[0] == "ssh"
    assert "-p" in cmd and "443" in cmd
    assert "-R0:127.0.0.1:9000" in cmd
    assert "a.pinggy.io" in cmd
