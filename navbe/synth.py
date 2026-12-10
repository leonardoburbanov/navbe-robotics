"""Parallel synthetic rollout generator for the Train tab.

Runs four NavbeEnv instances in one thread with the scripted expert, adds every
episode (successful or not, labelled) to the dataset, and publishes 2x2
thumbnails + aggregate results over navbe.live. Each episode records the seed and
randomization level that reproduce it.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from navbe import dataset, live, motion, paths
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


def _save_episode(slot: _Slot, success: bool) -> str:
    """Append one rollout to the dataset and return its id."""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    episode_id = f"synth-{stamp}-sim{slot.env_id + 1}-ep{slot.episode}"
    names = [f"{name}.pos" for name in motion.JOINTS]
    actions = np.array([[f[name] for name in names] for f in slot.frames], dtype=np.float32)
    dataset.add_episode(
        episode_id, "synth", np.asarray(slot.obs_joints), actions, slot.env.marker_pose, success,
        seed=slot.seed, randomization=slot.env.randomization, params=slot.env.params,
        true_marker_pose=slot.env.true_pose,
    )
    return episode_id


def dataset_summary() -> dict:
    """Summarize the synthetic episodes in the dataset and any trained policy metadata."""
    synthetic = [e for e in dataset.labels().values() if e["source"] == "synth"]
    good = [e for e in synthetic if dataset.usable(e)]

    policy_info: dict | None = None
    if paths.POLICY.is_file() and paths.POLICY_META.is_file():
        try:
            policy_info = json.loads(paths.POLICY_META.read_text(encoding="utf-8"))
        except Exception:
            policy_info = None

    from navbe import policy as policy_mod

    real_episodes, real_frames = policy_mod.list_real_episodes()

    return {
        "episodes": len(good),
        "failed_episodes": len(synthetic) - len(good),
        "frames": sum(e["n_frames"] for e in good),
        "real_episodes": real_episodes,
        "real_frames": real_frames,
        "poses": [e["marker_pose"] for e in good],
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
                    try:
                        episode_id = _save_episode(slot, success)
                    except dataset.InvalidEpisode as exc:
                        episode_id = "descartado"
                        print(f"[datos] episodio descartado: {exc}")
                    if success:
                        successes += 1
                        slot.status = "ok"
                        slot.detail = f"ep {slot.episode} · dentro"
                        last_ok_jpeg = slot.jpeg
                        last_ok_label = f"Sim #{slot.env_id + 1} · ep {slot.episode} ({episode_id})"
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
