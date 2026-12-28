"""Tests for the single-file Kaggle worker bundler."""

from __future__ import annotations

import json
import py_compile
from pathlib import Path

from scripts.build_kaggle_kernel import write_kernel_bundle


def test_write_kernel_bundle_produces_valid_python_and_metadata(tmp_path: Path):
    kernel_dir = tmp_path / "worker_kernel"
    script_path, metadata_path = write_kernel_bundle(kernel_dir, "demo-user/gpu-worker")

    assert script_path.is_file()
    assert metadata_path.is_file()

    # Ensure generated single-file bundle compiles cleanly with no syntax errors
    py_compile.compile(str(script_path), doraise=True)

    meta = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert meta["id"] == "demo-user/gpu-worker"
    assert meta["title"] == "gpu-worker"
    assert meta["code_file"] == "kaggle_worker.py"
    assert meta["enable_gpu"] is True
    assert meta["is_private"] is True

    # Ensure local relative imports were stripped
    source = script_path.read_text(encoding="utf-8")
    assert "from .executor import" not in source
    assert "from .worker_config import" not in source


def test_write_kernel_bundle_injects_private_defaults(tmp_path: Path):
    kernel_dir = tmp_path / "worker_kernel_priv"
    script_path, metadata_path = write_kernel_bundle(
        kernel_dir,
        "demo-user/gpu-worker",
        default_gateway_url="https://demo.onrender.com",
        default_worker_token="worker-secret-xyz",
    )
    py_compile.compile(str(script_path), doraise=True)
    source = script_path.read_text(encoding="utf-8")
    assert "os.environ.setdefault('GATEWAY_URL', 'https://demo.onrender.com')" in source
    assert "os.environ.setdefault('WORKER_TOKEN', 'worker-secret-xyz')" in source
    assert json.loads(metadata_path.read_text(encoding="utf-8"))["is_private"] is True
