"""Build a single-file Kaggle script kernel bundle inside KERNEL_DIR.

Kaggle's `kernels push` uploads a single script file (`code_file`) defined in
`kernel-metadata.json`. This bundler combines `worker/*.py` into one
self-contained `kaggle_worker.py` so Render (or any VPS) can generate the
kernel directory directly from environment variables without manual edits.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WORKER_DIR = PROJECT_ROOT / "worker"

# Ordered so dependencies always appear before modules that use them.
WORKER_MODULE_ORDER = [
    "worker_config.py",
    "executor.py",
    "llm_backend.py",
    "mcp_server.py",
    "tunnel.py",
    "kaggle_worker.py",
]

_RELATIVE_IMPORT_START_RE = re.compile(
    r"^\s*from\s+\.(?:worker_config|executor|llm_backend|mcp_server|tunnel)\s+import\s+"
)
_FUTURE_IMPORT_RE = re.compile(r"^\s*from\s+__future__\s+import\s+annotations\s*$")
_LOGGER_NAME_RE = re.compile(r"\blogger\b")


def _strip_local_imports(source: str, module_stem: str) -> str:
    kept: list[str] = []
    skipping_multiline = False
    for line in source.splitlines():
        if skipping_multiline:
            if ")" in line:
                skipping_multiline = False
            continue
        if _FUTURE_IMPORT_RE.match(line):
            continue
        if _RELATIVE_IMPORT_START_RE.match(line):
            if "(" in line and ")" not in line:
                skipping_multiline = True
            continue
        kept.append(line)

    cleaned = "\n".join(kept).strip()
    # Avoid module-level `logger` overwriting across concatenated modules
    return _LOGGER_NAME_RE.sub(f"_logger_{module_stem}", cleaned)


def build_single_file_worker(
    worker_dir: Path = WORKER_DIR,
    *,
    default_gateway_url: str = "",
    default_worker_token: str = "",
) -> str:
    """Combine worker modules into a single runnable Python script."""
    chunks = [
        '"""Auto-generated single-file Kaggle GPU worker bundle."""',
        "from __future__ import annotations",
        "import os",
        "",
    ]
    if default_gateway_url:
        chunks.append(f"os.environ.setdefault('GATEWAY_URL', {default_gateway_url!r})")
    if default_worker_token:
        chunks.append(f"os.environ.setdefault('WORKER_TOKEN', {default_worker_token!r})")
    if default_gateway_url or default_worker_token:
        chunks.append("")

    for filename in WORKER_MODULE_ORDER:
        path = worker_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f"Missing worker module: {path}")
        raw = path.read_text(encoding="utf-8")
        cleaned = _strip_local_imports(raw, path.stem)
        chunks.append(f"\n# {'=' * 20} {filename} {'=' * 20}\n")
        chunks.append(cleaned)
        chunks.append("")
    return "\n".join(chunks).rstrip() + "\n"


def write_kernel_bundle(
    kernel_dir: Path,
    kernel_id: str,
    *,
    worker_dir: Path = WORKER_DIR,
    enable_gpu: bool = True,
    enable_internet: bool = True,
    is_private: bool = True,
    machine_shape: Optional[str] = None,
    default_gateway_url: str = "",
    default_worker_token: str = "",
) -> tuple[Path, Path]:
    """Write `kaggle_worker.py` and `kernel-metadata.json` into `kernel_dir`."""
    cleaned_id = kernel_id.strip()
    if "/" not in cleaned_id:
        raise ValueError(
            f"KAGGLE_KERNEL_ID must be in 'username/kernel-slug' format, got {kernel_id!r}"
        )
    title = cleaned_id.split("/", 1)[1].strip() or "gpu-worker"

    if default_worker_token and not is_private:
        raise ValueError("Refusing to inject WORKER_TOKEN into a non-private kernel")

    kernel_dir.mkdir(parents=True, exist_ok=True)
    script_path = kernel_dir / "kaggle_worker.py"
    metadata_path = kernel_dir / "kernel-metadata.json"

    script_path.write_text(
        build_single_file_worker(
            worker_dir,
            default_gateway_url=default_gateway_url,
            default_worker_token=default_worker_token,
        ),
        encoding="utf-8",
    )
    if default_worker_token:
        try:
            os.chmod(script_path, 0o600)
        except OSError:
            pass
    metadata: dict = {
        "id": cleaned_id,
        "title": title,
        "code_file": "kaggle_worker.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": is_private,
        "enable_gpu": enable_gpu,
        "enable_internet": enable_internet,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
    }
    if enable_gpu:
        metadata["machine_shape"] = (machine_shape or "NvidiaTeslaT4").strip()
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return script_path, metadata_path


def main(argv: Optional[list[str]] = None) -> int:
    del argv
    kernel_dir = Path(os.environ.get("KERNEL_DIR", "./worker_kernel"))
    kernel_id = os.environ.get("KAGGLE_KERNEL_ID", "").strip()
    if not kernel_id:
        print(
            "Error: set KAGGLE_KERNEL_ID=your-kaggle-username/gpu-worker",
            file=sys.stderr,
        )
        return 1
    script_path, metadata_path = write_kernel_bundle(kernel_dir, kernel_id)
    print(f"Wrote {script_path} and {metadata_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
