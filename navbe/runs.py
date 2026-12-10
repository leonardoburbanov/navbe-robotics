"""Every training leaves a folder in runs/ that says how to reproduce it."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import time
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import torch

from navbe import paths


def new_run(name: str) -> Path:
    """Create runs/<timestamp>-<name>/."""
    stem = f"{time.strftime('%Y%m%d-%H%M%S')}-{name}"
    folder, n = paths.RUNS / stem, 1
    while folder.exists():
        n += 1
        folder = paths.RUNS / f"{stem}-{n}"
    folder.mkdir(parents=True)
    return folder


def write_manifest(folder: Path, **fields: Any) -> dict[str, Any]:
    """Save the run's manifest, adding the code and library versions it ran with."""
    lock = paths.ROOT / "uv.lock"
    manifest = {
        "id": folder.name,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "code": {"commit": _git("rev-parse", "HEAD"), "uncommitted_changes": bool(_git("status", "--porcelain"))},
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "mujoco": mujoco.__version__,
            "uv_lock_sha256": hashlib.sha256(lock.read_bytes()).hexdigest() if lock.is_file() else None,
        },
        **fields,
    }
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def data_hash(episodes: list[tuple[np.ndarray, np.ndarray]]) -> str:
    """Fingerprint of the exact numbers a policy was trained on."""
    digest = hashlib.sha256()
    for x, y in episodes:
        digest.update(np.ascontiguousarray(x, dtype=np.float32).tobytes())
        digest.update(np.ascontiguousarray(y, dtype=np.float32).tobytes())
    return digest.hexdigest()


def _git(*args: str) -> str | None:
    try:
        done = subprocess.run(["git", *args], cwd=paths.ROOT, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return done.stdout.strip()
