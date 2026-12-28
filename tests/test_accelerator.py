"""Tests for CPU/GPU accelerator switching in launcher, /wake, and /serverless."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from gateway.config import GatewaySettings
from gateway.kaggle_launcher import KaggleLauncher
from gateway.models import ComputeDevice
from gateway.state import GatewayState


def test_prepare_kernel_dir_toggles_enable_gpu(tmp_path: Path):
    kernel_dir = tmp_path / "worker_kernel"
    settings = GatewaySettings(
        api_token="test-client-api-token-12345",
        worker_token="test-worker-secret-token-67890",
        kernel_dir=kernel_dir,
        kaggle_kernel_id="demo/gpu-worker",
        auto_boot_enabled=True,
    )
    state = GatewayState()
    launcher = KaggleLauncher(settings, state)

    launcher._prepare_kernel_dir(ComputeDevice.CPU)
    meta_cpu = json.loads((kernel_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta_cpu["enable_gpu"] is False
    assert "machine_shape" not in meta_cpu

    launcher._prepare_kernel_dir(ComputeDevice.GPU)
    meta_gpu = json.loads((kernel_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta_gpu["enable_gpu"] is True
    assert meta_gpu["machine_shape"] == "NvidiaTeslaT4"

    launcher._prepare_kernel_dir(ComputeDevice.GPU, machine_shape="NvidiaL4")
    meta_l4 = json.loads((kernel_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta_l4["machine_shape"] == "NvidiaL4"


@pytest.mark.asyncio
async def test_wake_accepts_cpu_and_defaults_to_gpu(client, api_headers):
    r_default = await client.post("/wake", headers=api_headers)
    assert r_default.status_code == 200
    assert r_default.json()["accelerator"] == "gpu"

    r_cpu = await client.post("/wake", headers=api_headers, json={"accelerator": "cpu"})
    assert r_cpu.status_code == 200
    assert r_cpu.json()["accelerator"] == "cpu"


@pytest.mark.asyncio
async def test_register_reports_accelerator_in_status(client, api_headers, worker_headers):
    await client.post(
        "/internal/register",
        headers=worker_headers,
        json={"gpu_name": "CPU (no CUDA)", "accelerator": "cpu", "capabilities": ["serverless"]},
    )
    st = await client.get("/status", headers=api_headers)
    assert st.status_code == 200
    assert st.json()["accelerator"] == "cpu"
    assert st.json()["gpu_name"] == "CPU (no CUDA)"
