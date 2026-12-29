"""Asynchronous Kaggle CLI kernel launcher with cooldown and locking."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import tempfile
import time
from pathlib import Path

from fastapi import HTTPException, status

from .config import GatewaySettings
from .models import ComputeDevice, WorkerState, validate_machine_shape
from .state import GatewayState

logger = logging.getLogger("gateway.launcher")


def _atomic_write_json(path: Path, data: dict) -> None:
    """Write JSON atomically using a temporary file in the same directory."""
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=".meta_", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2)
            handle.write("\n")
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.remove(tmp_name)
        except OSError:
            pass
        raise


class KaggleLauncher:
    """Debounces and invokes `kaggle kernels push` to wake the GPU or CPU worker."""

    def __init__(self, settings: GatewaySettings, state: GatewayState) -> None:
        self.settings = settings
        self.state = state

    def _prepare_kernel_dir(
        self,
        accelerator: ComputeDevice,
        machine_shape: str | None = None,
    ) -> Path:
        kernel_dir = self.settings.kernel_dir
        metadata = kernel_dir / "kernel-metadata.json"
        enable_gpu = accelerator == ComputeDevice.GPU
        validated_shape = validate_machine_shape(machine_shape) if enable_gpu else None
        resolved_shape = (validated_shape or "NvidiaTeslaT4") if enable_gpu else None

        if self.settings.kaggle_kernel_id:
            try:
                from scripts.build_kaggle_kernel import write_kernel_bundle

                inject = self.settings.inject_worker_secrets
                write_kernel_bundle(
                    kernel_dir,
                    self.settings.kaggle_kernel_id,
                    enable_gpu=enable_gpu,
                    is_private=True,
                    machine_shape=resolved_shape,
                    default_gateway_url=self.settings.public_url if inject else "",
                    default_worker_token=self.settings.worker_token if inject else "",
                )
                logger.info(
                    "Prepared Kaggle kernel bundle at %s (id=%s, enable_gpu=%s, machine_shape=%s)",
                    kernel_dir,
                    self.settings.kaggle_kernel_id,
                    enable_gpu,
                    resolved_shape,
                )
            except Exception as exc:
                logger.exception("Failed to auto-build Kaggle kernel bundle: %s", exc)
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail="Failed to prepare Kaggle kernel bundle; check gateway logs.",
                ) from exc
        elif metadata.is_file():
            try:
                data = json.loads(metadata.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError) as exc:
                logger.error("Corrupted or unreadable kernel metadata at %s: %s", metadata, exc)
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail="Existing kernel-metadata.json is invalid; check gateway logs.",
                ) from exc
            if not isinstance(data, dict):
                logger.error("Kernel metadata at %s must be a JSON object", metadata)
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail="Existing kernel-metadata.json must be a JSON object.",
                )

            if not isinstance(data, dict):
                logger.error("Kernel metadata at %s must be a JSON object", metadata)
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail="Existing kernel-metadata.json must be a JSON object.",
                )

            changed = False
            if data.get("is_private") is not True:
                data["is_private"] = True
                changed = True
            if bool(data.get("enable_gpu")) != enable_gpu:
                data["enable_gpu"] = enable_gpu
                changed = True
            if enable_gpu and data.get("machine_shape") != resolved_shape:
                data["machine_shape"] = resolved_shape
                changed = True
            elif not enable_gpu and "machine_shape" in data:
                data.pop("machine_shape", None)
                changed = True
            if changed:
                _atomic_write_json(metadata, data)

        if not metadata.is_file():
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=(
                    f"Kaggle kernel metadata not found at {metadata}. "
                    "Set KAGGLE_KERNEL_ID=username/kernel-slug to auto-generate it."
                ),
            )
        return kernel_dir

    def _check_online_compatibility(
        self,
        accelerator: ComputeDevice,
        strict_accelerator: bool,
    ) -> WorkerState:
        if self.state.shutdown_requested:
            if strict_accelerator:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Worker is currently shutting down. Retry shortly.",
                )
            return WorkerState.SHUTTING_DOWN
        if (
            strict_accelerator
            and self.state.accelerator is not None
            and self.state.accelerator != accelerator
        ):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=(
                    f"Worker is currently online on '{self.state.accelerator.value}', "
                    f"not '{accelerator.value}'. Call POST /shutdown first."
                ),
            )
        return WorkerState.ONLINE

    async def ensure_worker_booting(
        self,
        accelerator: ComputeDevice = ComputeDevice.GPU,
        machine_shape: str | None = None,
        *,
        strict_accelerator: bool = False,
    ) -> WorkerState:
        """Return ONLINE if worker is live, or push kernel once per cooldown."""
        if self.state.is_worker_online():
            return self._check_online_compatibility(accelerator, strict_accelerator)

        if not self.settings.auto_boot_enabled:
            logger.info("Auto-boot disabled; leaving worker in current state.")
            return self.state.current_state()

        async with self.state.boot_lock:
            if self.state.is_worker_online():
                return self._check_online_compatibility(accelerator, strict_accelerator)

            now = time.monotonic()
            elapsed = now - self.state.last_boot_push
            if self.state.last_boot_push > 0 and elapsed < self.settings.boot_cooldown_s:
                logger.debug("Skipping kernel push; cooldown active (%.1fs elapsed).", elapsed)
                return WorkerState.BOOTING

            kernel_dir = await asyncio.to_thread(
                self._prepare_kernel_dir, accelerator, machine_shape
            )
            self.state.mark_boot_pushed(now, accelerator=accelerator)
            logger.info("Pushing Kaggle kernel from %s (accelerator=%s)", kernel_dir, accelerator.value)

            proc: asyncio.subprocess.Process | None = None
            try:
                proc = await asyncio.create_subprocess_exec(
                    self.settings.kaggle_cli,
                    "kernels",
                    "push",
                    "-p",
                    str(kernel_dir),
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=60)
            except FileNotFoundError as exc:
                self.state.clear_boot_push()
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail="Kaggle CLI is not available on the gateway host.",
                ) from exc
            except asyncio.TimeoutError as exc:
                if proc is not None and proc.returncode is None:
                    proc.kill()
                    try:
                        await proc.wait()
                    except Exception:
                        pass
                self.state.clear_boot_push()
                raise HTTPException(
                    status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                    detail="Timed out invoking Kaggle CLI to boot GPU worker.",
                ) from exc
            except asyncio.CancelledError:
                if proc is not None and proc.returncode is None:
                    proc.kill()
                    try:
                        await proc.wait()
                    except Exception:
                        pass
                self.state.clear_boot_push()
                raise
            finally:
                if self.settings.kaggle_kernel_id and self.settings.inject_worker_secrets:
                    pushed_script = kernel_dir / "kaggle_worker.py"
                    if pushed_script.is_file():
                        try:
                            pushed_script.unlink()
                        except OSError:
                            pass

            stdout = stdout_b.decode("utf-8", errors="replace").strip()
            stderr = stderr_b.decode("utf-8", errors="replace").strip()
            if proc.returncode != 0:
                self.state.clear_boot_push()
                logger.error("Kaggle kernel push failed (rc=%s): %s %s", proc.returncode, stderr, stdout)
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail="Kaggle kernel push failed; check gateway logs for details.",
                )

            logger.info("Kaggle kernel push succeeded: %s", stdout or "ok")
            return WorkerState.BOOTING
