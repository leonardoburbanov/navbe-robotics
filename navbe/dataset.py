"""The one store of training episodes: a LeRobotDataset v3 plus a labels file.

Frames (observation, marker pose, action) go to LeRobot's parquet files, which are
append-only. Everything that can change or that LeRobot has no field for (where
the episode came from, whether it succeeded, a human approval, the sim seed) lives
in navbe_episodes.json next to them.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import warnings
from pathlib import Path
from typing import Any

import numpy as np

from navbe import paths
from navbe.motion import DT
from navbe.robots import ACTIVE

REPO_ID = f"navbe/{ACTIVE.id}_marker_in_paper"
TASK = "Put the yellow marker inside the paper"
MIN_FRAMES = 30
# ponytail: widest step seen in 80 real trials is 5.7 degrees per frame; 15 means a glitch.
MAX_JUMP_DEG = 15.0

_lock = threading.Lock()
# LeRobot re-enables the progress bars after each save; only the env var keeps the server log clean.
os.environ.setdefault("HF_DATASETS_DISABLE_PROGRESS_BARS", "1")
warnings.filterwarnings("ignore", message="Cannot enable progress bars")
# LeRobot warns on every import that it cannot decode video; this dataset has none.
logging.getLogger("lerobot.utils.import_utils").setLevel(logging.ERROR)


class InvalidEpisode(ValueError):
    """The recording is broken and must not reach training."""


def validate(obs: np.ndarray, actions: np.ndarray) -> None:
    """Reject recordings with missing data, NaNs, impossible angles or jumps."""
    n_joints = len(ACTIVE.joints)
    if actions.ndim != 2 or actions.shape[1] != n_joints or obs.shape != actions.shape:
        raise InvalidEpisode(f"forma inesperada: obs {obs.shape}, acciones {actions.shape}")
    if len(actions) < MIN_FRAMES:
        raise InvalidEpisode(f"muy corto: {len(actions)} frames (mínimo {MIN_FRAMES})")
    for name, values in (("obs", obs), ("acciones", actions)):
        if not np.isfinite(values).all():
            raise InvalidEpisode(f"NaN o infinito en {name}")
        if np.abs(values[:, :-1]).max() > 180.0:
            raise InvalidEpisode(f"ángulo fuera de ±180° en {name}")
        if values[:, -1].min() < -5.0 or values[:, -1].max() > 105.0:
            raise InvalidEpisode(f"pinza fuera de 0..100 en {name}")
    jump = float(np.abs(np.diff(actions[:, :-1], axis=0)).max())
    if jump > MAX_JUMP_DEG:
        raise InvalidEpisode(f"salto de {jump:.0f}° entre dos frames")


def labels(root: Path | None = None) -> dict[str, dict[str, Any]]:
    """Every episode's labels, keyed by episode id. root defaults to data/dataset."""
    file = _labels_file(root or paths.DATASET)
    if not file.is_file():
        return {}
    return json.loads(file.read_text(encoding="utf-8"))


def usable(label: dict[str, Any]) -> bool:
    """Imitate it? A human verdict wins; otherwise the measured success."""
    if label.get("approved") is not None:
        return bool(label["approved"])
    return label.get("success") is True


def add_episode(
    episode_id: str,
    source: str,
    obs: np.ndarray,
    actions: np.ndarray,
    marker_pose: dict[str, float],
    success: bool | None,
    approved: bool | None = None,
    root: Path | None = None,
    **extra: Any,
) -> None:
    """Validate and append one episode. source is 'synth', 'demo' or 'arena'."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    obs = np.asarray(obs, dtype=np.float32)
    actions = np.asarray(actions, dtype=np.float32)
    validate(obs, actions)
    yaw = np.deg2rad(marker_pose["yaw_deg"])
    cond = np.array([marker_pose["x"], marker_pose["y"], np.sin(yaw), np.cos(yaw)], dtype=np.float32)

    root = root or paths.DATASET
    with _lock:
        known = labels(root)
        if episode_id in known:
            raise InvalidEpisode(f"el episodio {episode_id} ya está guardado")
        if (root / "meta" / "info.json").is_file():
            ds = LeRobotDataset.resume(REPO_ID, root=root)
        else:
            ds = LeRobotDataset.create(
                REPO_ID, fps=int(round(1.0 / DT)), features=_features(), root=root,
                robot_type=ACTIVE.id, use_videos=False,
            )
        index = ds.meta.total_episodes
        for state, action in zip(obs, actions):
            ds.add_frame({
                "observation.state": state,
                "observation.environment_state": cond,
                "action": action,
                "task": TASK,
            })
        ds.save_episode()
        ds.finalize()
        known[episode_id] = {
            "episode_index": index,
            "source": source,
            "success": success,
            "approved": approved,
            "n_frames": len(actions),
            "marker_pose": marker_pose,
            **extra,
        }
        _write_labels(root, known)


def add_trial(folder: Path) -> None:
    """Add one Arena trial folder (joints.npz, meta.json, maybe actual_joints.npz)."""
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    actions = np.load(folder / "joints.npz")["joints"]
    obs = None
    if (folder / "actual_joints.npz").is_file():
        obs = np.load(folder / "actual_joints.npz")["joints"]
    if obs is None or len(obs) != len(actions):
        obs = previous_action(actions)
    outcome = meta.get("outcome")
    success = None
    if outcome:
        diagnosis = outcome.get("diagnosis") or {}
        success = any(x.get(k) is True for x, k in
                      ((outcome, "succeeded"), (outcome, "covered"), (diagnosis, "succeeded")))
    add_episode(
        folder.name, "arena", obs, actions,
        {"x": meta["marker_xy"][0], "y": meta["marker_xy"][1], "yaw_deg": meta.get("yaw_deg", 0.0)},
        success=success, approved=meta.get("approved"), mode=meta.get("mode"),
    )


def previous_action(actions: np.ndarray) -> np.ndarray:
    """Stand-in observation for recordings without measured joints: the last command."""
    return np.vstack([actions[:1], actions[:-1]])


def set_approved(episode_id: str, approved: bool) -> bool:
    """Record a human verdict. False when the episode is not in the dataset."""
    with _lock:
        known = labels()
        if episode_id not in known:
            return False
        known[episode_id]["approved"] = approved
        _write_labels(paths.DATASET, known)
        return True


def load(sources: tuple[str, ...], root: Path | None = None) -> list[dict[str, Any]]:
    """Usable episodes from these sources, with their obs, cond and action arrays."""
    root = root or paths.DATASET
    wanted = {
        label["episode_index"]: {"id": episode_id, **label}
        for episode_id, label in labels(root).items()
        if label["source"] in sources and usable(label)
    }
    if not wanted:
        return []
    import pandas as pd

    files = sorted((root / "data").rglob("*.parquet"))
    frames = pd.concat([pd.read_parquet(f) for f in files]).sort_values(["episode_index", "frame_index"])
    out = []
    for index, group in frames[frames["episode_index"].isin(wanted)].groupby("episode_index"):
        out.append({
            **wanted[int(index)],
            "obs": np.stack(group["observation.state"].to_numpy()),
            "cond": np.stack(group["observation.environment_state"].to_numpy()),
            "actions": np.stack(group["action"].to_numpy()),
        })
    return out


def _features() -> dict:
    joints = {"dtype": "float32", "shape": (len(ACTIVE.joints),), "names": ACTIVE.joints}
    return {
        "observation.state": joints,
        "observation.environment_state": {
            "dtype": "float32", "shape": (4,), "names": ["marker_x", "marker_y", "sin_yaw", "cos_yaw"],
        },
        "action": joints,
    }


def _labels_file(root: Path) -> Path:
    return root / "navbe_episodes.json"


def _write_labels(root: Path, known: dict) -> None:
    # Write then rename, so a crash cannot leave half a file.
    tmp = _labels_file(root).with_suffix(".tmp")
    tmp.write_text(json.dumps(known, indent=1), encoding="utf-8")
    os.replace(tmp, _labels_file(root))
