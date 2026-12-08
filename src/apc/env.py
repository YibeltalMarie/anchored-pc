"""Environment recording and determinism settings.

Every run saves the output of environment_info() next to its results, so a
result can always be traced back to the code, library versions and GPU that
produced it.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import platform
import subprocess
from pathlib import Path

import torch


def set_determinism() -> None:
    """Make GPU results repeatable for a given seed.

    Call this at the start of a session, before any CUDA work. The cuBLAS
    setting is read when CUDA starts, so setting it later has no effect.
    """
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    # Newer GPUs can use TF32, which silently lowers float32 matmul precision.
    # The study compares small gradient differences, so full precision is kept.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def get_device() -> torch.device:
    """Return the GPU if one is available, otherwise the CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _git(repo_dir: str | Path, *args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(repo_dir), *args],
            capture_output=True, text=True, check=True,
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def environment_info(repo_dir: str | Path = ".") -> dict:
    """Collect the facts needed to reproduce a run."""
    cuda = torch.cuda.is_available()
    status = _git(repo_dir, "status", "--porcelain")
    return {
        "timestamp": _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": cuda,
        "cuda_version": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if cuda else None,
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "git_commit": _git(repo_dir, "rev-parse", "HEAD"),
        # True means the code had uncommitted changes when the run started.
        "git_dirty": None if status is None else bool(status),
    }


def write_environment(info: dict, path: str | Path) -> Path:
    """Save environment_info() output as JSON, creating folders as needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(info, indent=2))
    return path
