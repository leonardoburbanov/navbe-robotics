"""Parallel synthetic rollout generator for the Train tab.

Runs four NavbeEnv instances in one thread with the scripted expert, saves every
episode (successful or not, labelled) to data/synth/, and publishes 2x2
thumbnails + aggregate results over navbe.live. Each episode records the seed and
randomization level that reproduce it.
"""

from __future__ import annotations

import base64
import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from navbe import live, motion, paths
from navbe.env import NavbeEnv

N_ENVS = 4
PUBLISH_DT = 1.0 / 8.0


@dataclass
class _Slot:
    """One environment and the rollout it is currently playing."""

    env_id: int
    env: NavbeEnv
    base_seed: int
    status: str = "planeando"
    detail: str = "iniciando"
    episode: int = 0
    attempt: int = 0
    seed: int = 0
    frames: list[dict[str, float]] = field(default_factory=list)
    obs_joints: list[np.ndarray] = field(default_factory=list)
    obs: np.ndarray | None = None
    jpeg: str = ""


def episode_seed(base_seed: int, env_id: int, attempt: int) -> int:
    """Independent, reproducible seed for each episode of a generation run."""
    return int(np.random.SeedSequence([base_seed, env_id, attempt]).generate_state(1)[0])


def _reset_episode(slot: _Slot) -> bool:
    """Reset to a new seeded scene and plan the expert trajectory."""
    slot.status = "planeando"
    slot.detail = "buscando agarre"
    # Try a few seeds in case IK cannot reach a corner.
    for _ in range(8):
        slot.attempt += 1
        slot.seed = episode_seed(slot.base_seed, slot.env_id, slot.attempt)
        slot.obs, _info = slot.env.reset(seed=slot.seed)
        try:
            slot.frames = slot.env.expert_plan()
        except RuntimeError:
            continue
        slot.env.max_steps = len(slot.frames)
        slot.episode += 1
        slot.obs_joints = []
        slot.status = "corriendo"
        slot.detail = f"ep {slot.episode} · 0/{len(slot.frames)}"
        slot.jpeg = slot.env.jpeg()
        return True

    slot.status = "fallo"
    slot.detail = "sin solución IK"
    slot.frames = []
    return False


def _step_slot(slot: _Slot) -> tuple[bool, bool]:
    """Advance one 30 Hz frame. Returns (finished, success)."""
    step = slot.env.steps
    slot.obs_joints.append(slot.obs[: len(motion.JOINTS)])
    action = np.array([slot.frames[step][f"{name}.pos"] for name in motion.JOINTS], dtype=np.float32)
    slot.obs, _reward, _terminated, truncated, info = slot.env.step(action)
    slot.detail = f"ep {slot.episode} · {slot.env.steps}/{len(slot.frames)}"
    return truncated, info["success"]


def _save_episode(slot: _Slot, success: bool) -> Path:
    """Save one synthetic episode to data/synth/ in the same layout as trials."""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    folder = paths.SYNTH / f"{stamp}-sim{slot.env_id + 1}-ep{slot.episode}"
    folder.mkdir(parents=True, exist_ok=True)

    raw = base64.standard_b64decode(slot.jpeg)
    img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is not None:
        cv2.imwrite(str(folder / "frame.jpg"), img)

    names = [f"{name}.pos" for name in motion.JOINTS]
    actions = np.array([[f[name] for name in names] for f in slot.frames], dtype=np.float32)
    obs = np.asarray(slot.obs_joints, dtype=np.float32)
    np.savez_compressed(folder / "joints.npz", names=np.array(names), joints=actions, obs=obs, actions=actions)
    meta = {
        "env_id": slot.env_id + 1,
        "episode": slot.episode,
        "seed": slot.seed,
        "randomization": slot.env.randomization,
        "params": slot.env.params,
        "marker_pose": slot.env.marker_pose,
        "true_marker_pose": slot.env.true_pose,
        "n_frames": len(slot.frames),
        "seconds": round(len(slot.frames) * motion.DT, 1),
        "success": success,
    }
    (folder / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return folder


def dataset_summary() -> dict:
    """Summarize saved synthetic episodes in data/synth/ and any trained policy metadata."""
    episodes = 0
    failed = 0
    frames = 0
    poses: list[dict[str, float]] = []
    if paths.SYNTH.is_dir():
        for folder in sorted(paths.SYNTH.iterdir()):
            meta_file = folder / "meta.json"
            if not (folder.is_dir() and meta_file.is_file() and (folder / "joints.npz").is_file()):
                continue
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
            except Exception:
                continue
            if meta.get("success") is False:
                failed += 1
                continue
            episodes += 1
            frames += int(meta.get("n_frames", 0))
            pose = meta.get("marker_pose")
            if isinstance(pose, dict) and "x" in pose and "y" in pose:
                poses.append(
                    {
                        "x": float(pose["x"]),
                        "y": float(pose["y"]),
                        "yaw_deg": float(pose.get("yaw_deg", 0.0)),
                    }
                )

    policy_info: dict | None = None
    if paths.POLICY.is_file() and paths.POLICY_META.is_file():
        try:
            policy_info = json.loads(paths.POLICY_META.read_text(encoding="utf-8"))
        except Exception:
            policy_info = None

    from navbe import policy as policy_mod

    real_episodes, real_frames = policy_mod.list_real_episodes()

    return {
        "episodes": episodes,
        "failed_episodes": failed,
        "frames": frames,
        "real_episodes": real_episodes,
        "real_frames": real_frames,
        "poses": poses,
        "policy": policy_info,
    }


def _publish_state(
    slots: list[_Slot],
    attempts: int,
    successes: int,
    failures: int,
    last_ok_jpeg: str,
    last_ok_label: str,
) -> None:
    """Push the 2x2 thumbnails and aggregate result to the live WebSocket."""
    live.publish(
        {
            "train": {
                "envs": [
                    {
                        "id": slot.env_id + 1,
                        "status": slot.status,
                        "detail": slot.detail,
                        "jpeg": slot.jpeg,
                    }
                    for slot in slots
                ],
                "result": {
                    "attempts": attempts,
                    "successes": successes,
                    "failures": failures,
                    "last_ok_jpeg": last_ok_jpeg,
                    "last_ok_label": last_ok_label,
                },
            }
        }
    )


def run(
    stop: threading.Event | None = None,
    n_envs: int = N_ENVS,
    seed: int | None = None,
    randomization: str = "visual",
) -> None:
    """Run n_envs rollouts in one thread until stop is set."""
    stop = stop or threading.Event()
    base_seed = seed if seed is not None else int(time.time())
    print(f"datos sintéticos: seed={base_seed} randomización={randomization}")
    slots = [_Slot(i, NavbeEnv(randomization), base_seed) for i in range(n_envs)]

    attempts = 0
    successes = 0
    failures = 0
    last_ok_jpeg = ""
    last_ok_label = ""

    # ponytail: single-threaded lockstep loop avoids MuJoCo OpenGL context-per-thread issues on Windows.
    try:
        for slot in slots:
            if stop.is_set():
                break
            _reset_episode(slot)
            _publish_state(slots, attempts, successes, failures, last_ok_jpeg, last_ok_label)
        last_pub = time.perf_counter()

        while not stop.is_set():
            finished_any = False
            for slot in slots:
                if stop.is_set():
                    break
                if slot.status != "corriendo" or not slot.frames:
                    _reset_episode(slot)
                    continue
                done, success = _step_slot(slot)
                if done:
                    finished_any = True
                    attempts += 1
                    slot.jpeg = slot.env.jpeg()
                    folder = _save_episode(slot, success)
                    if success:
                        successes += 1
                        slot.status = "ok"
                        slot.detail = f"ep {slot.episode} · dentro"
                        last_ok_jpeg = slot.jpeg
                        last_ok_label = f"Sim #{slot.env_id + 1} · ep {slot.episode} ({folder.name})"
                    else:
                        failures += 1
                        slot.status = "fallo"
                        slot.detail = f"ep {slot.episode} · fuera"

            now = time.perf_counter()
            if finished_any or (now - last_pub) >= PUBLISH_DT:
                for slot in slots:
                    if slot.status == "corriendo":
                        slot.jpeg = slot.env.jpeg()
                _publish_state(slots, attempts, successes, failures, last_ok_jpeg, last_ok_label)
                last_pub = now
    finally:
        for slot in slots:
            slot.env.close()
