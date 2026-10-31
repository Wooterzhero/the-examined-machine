"""Environment fingerprint: everything needed to know *what* produced a result."""

from __future__ import annotations

import hashlib
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

from . import paths

KEY_PACKAGES = [
    "torch", "transformer-lens", "sae-lens", "transformers", "numpy",
    "plotly", "scikit-learn", "datasets", "huggingface-hub", "circuitsvis",
]


def _run(cmd: list[str]) -> str | None:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=20, check=False)
        return out.stdout.strip() if out.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def _version(dist: str) -> str | None:
    for name in (dist, dist.replace("-", "_")):
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return None


def file_sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_state() -> dict:
    root = str(paths.LAB_ROOT)
    commit = _run(["git", "-C", root, "rev-parse", "HEAD"])
    status = _run(["git", "-C", root, "status", "--porcelain"])
    return {"commit": commit, "dirty": (bool(status) if status is not None else None)}


def collect() -> dict:
    info: dict = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": sys.version,
        "python_executable": paths.redact(sys.executable),
        "platform": platform.platform(),
        "lab_root": paths.redact(paths.LAB_ROOT),
        "lab_data": paths.redact(paths.LAB_DATA),
        "git": git_state(),
        "uv_lock_sha256": file_sha256(paths.LAB_ROOT / "uv.lock"),
        "packages": {name: _version(name) for name in KEY_PACKAGES},
        "env_flags": {k: paths.redact(os.environ[k]) if k in os.environ else None for k in
                      ("HF_HUB_OFFLINE", "HF_HOME", "LAB_ONLINE", "CUDA_VISIBLE_DEVICES", "CUBLAS_WORKSPACE_CONFIG")},
        "nvidia_driver": _run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]),
    }
    try:
        import torch
        info["torch"] = {
            "version": torch.__version__,
            "cuda_build": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "cuda_available": torch.cuda.is_available(),
        }
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            info["gpu"] = {
                "name": p.name,
                "compute_capability": f"{p.major}.{p.minor}",
                "total_memory_bytes": p.total_memory,
            }
    except ImportError:
        info["torch"] = None
    return info
