"""What produced a result: code version, checkpoint and manifest hashes.

Every evaluation writes this next to its predictions, so a number in the
paper can be traced back to the exact checkpoint, test list and commit.
"""

from __future__ import annotations

import hashlib
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

from src.utils.config import project_root


def sha256(path: str | Path, chunk: int = 1 << 20) -> str:
    path = Path(path)
    if path.is_dir():  # e.g. a VideoMAE folder: hash every file in a fixed order
        h = hashlib.sha256()
        for p in sorted(path.rglob("*")):
            if p.is_file():
                h.update(p.relative_to(path).as_posix().encode())
                h.update(sha256(p).encode())
        return h.hexdigest()
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def git_state() -> dict:
    def run(*args):
        try:
            return subprocess.run(["git", *args], cwd=project_root(), capture_output=True,
                                  text=True, timeout=10).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""
    return {"commit": run("rev-parse", "HEAD") or None,
            "dirty": bool(run("status", "--porcelain", "--untracked-files=no"))}


def describe(checkpoints: list[str | Path], manifest: str | Path | None = None, **extra) -> dict:
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git": git_state(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else platform.processor() or "cpu",
        "checkpoints": {str(c): sha256(c) for c in checkpoints},
        "manifest": {"path": str(manifest), "sha256": sha256(manifest)} if manifest else None,
        **extra,
    }
