"""Parallel MuJoCo synthetic rollout generator for the Train tab.

Runs four independent MuJoCo scenes in one thread, steps real contact physics
(mj_step), filters by table.covered(), saves successful episodes to data/synth/,
and publishes 2x2 thumbnails + aggregate results over so101.live.
"""

from __future__ import annotations

import base64
import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import mujoco
import numpy as np

from so101 import live, motion, park, paths, table

N_ENVS = 4
RENDER_W = 320
RENDER_H = 240
PUBLISH_DT = 1.0 / 8.0


@dataclass
class _Env:
    """One independent MuJoCo scene and its current rollout state."""

    env_id: int
    model: mujoco.MjModel
    data: mujoco.MjData
    renderer: mujoco.Renderer
    rng: np.random.Generator
    act_ids: list[int]
    substeps: int
    grip_low: float
    grip_high: float
    status: str = "planeando"
    detail: str = "iniciando"
    episode: int = 0
    frames: list[dict[str, float]] = field(default_factory=list)
    obs_joints: list[list[float]] = field(default_factory=list)
    frame_i: int = 0
    marker_pose: dict[str, float] = field(default_factory=dict)
    jpeg: str = ""


def _make_env(env_id: int, seed: int) -> _Env:
    """Create one isolated MuJoCo model, data, and offscreen renderer."""
    model, data = motion.load()
    renderer = motion.make_renderer(model, width=RENDER_W, height=RENDER_H)
    act_ids = [model.actuator(name).id for name in motion.JOINTS]
    grip_low, grip_high = (float(v) for v in model.jnt_range[model.joint("gripper").id])
    substeps = max(1, int(round(motion.DT / float(model.opt.timestep))))
    return _Env(
        env_id=env_id,
        model=model,
        data=data,
        renderer=renderer,
        rng=np.random.default_rng(seed),
        act_ids=act_ids,
        substeps=substeps,
        grip_low=grip_low,
        grip_high=grip_high,
    )


def _randomize_look(env: _Env) -> None:
    """Perturb lighting and yellow marker tint so the four scenes look distinct."""
    m = env.model
    r = env.rng
    m.light_pos[0] = [
        float(r.uniform(-0.35, 0.55)),
        float(r.uniform(-0.45, 0.45)),
        float(r.uniform(2.5, 4.0)),
    ]
    amb = float(r.uniform(0.20, 0.42))
    dif = float(r.uniform(0.48, 0.78))
    m.vis.headlight.ambient[:] = [amb, amb, amb]
    m.vis.headlight.diffuse[:] = [dif, dif, dif]
    mat = m.material("marker").id
    base = np.array([0.95, 0.82, 0.05])
    m.mat_rgba[mat, :3] = np.clip(base + r.uniform(-0.10, 0.10, size=3), 0.0, 1.0)


def _sample_marker_outside(env: _Env) -> dict[str, float]:
    """Place the marker at a reachable pose outside the white paper."""
    m, d, r = env.model, env.data, env.rng
    free = m.joint("marker_free").qposadr.item()
    dof = m.joint("marker_free").dofadr.item()
    z = float(m.body("paper").pos[2] + m.geom("marker").size[2])

    for _ in range(200):
        rad = float(r.uniform(0.15, 0.23))
        ang = float(r.uniform(-0.75, 0.75))
        x = rad * float(np.cos(ang))
        y = rad * float(np.sin(ang))
        yaw = float(r.uniform(-np.pi / 2.0, np.pi / 2.0))
        d.qpos[free : free + 7] = [x, y, z, np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)]
        d.qvel[dof : dof + 6] = 0.0
        mujoco.mj_forward(m, d)
        if not table.covered(m, d):
            return {"x": round(x, 4), "y": round(y, 4), "yaw_deg": round(float(np.degrees(yaw)), 1)}
    raise RuntimeError("no se encontró pose válida fuera de la hoja")


def _reset_episode(env: _Env) -> bool:
    """Sample a new marker pose, plan a trajectory, and reset physics to the parked pose."""
    env.status = "planeando"
    env.detail = "buscando agarre"
    _randomize_look(env)

    grip_j = env.model.joint("gripper").id
    grip_a = env.model.actuator("gripper").id
    orig_low = -0.17453297762778586

    # Try a few random poses in case IK cannot reach a corner.
    for _ in range(8):
        env.model.jnt_range[grip_j, 0] = orig_low
        env.model.actuator_ctrlrange[grip_a, 0] = orig_low
        pose = _sample_marker_outside(env)
        free = env.model.joint("marker_free").qposadr.item()
        saved_marker = env.data.qpos[free : free + 7].copy()
        try:
            # Raise pick plane slightly so pads align with the 19 mm barrel center above the floor.
            frames, _plan = motion.track(env.model, env.data, z_plane=[0.0, 0.0, 0.005])
        except RuntimeError:
            continue

        # ponytail: keep orig_low during IK so pad_fixed clears the barrel on descent,
        # then extend the sim-only lower stop during mj_step so the jaw pinches the 19 mm barrel.
        env.model.jnt_range[grip_j, 0] = -0.25
        env.model.actuator_ctrlrange[grip_a, 0] = -0.25
        env.grip_low = -0.25

        # Restore parked arm + sampled marker for clean physics rollout.
        env.data.qvel[:] = 0.0
        rest = {f"{name}.pos": float(park.REST[name]) for name in motion.JOINTS}
        motion.apply_action(env.model, env.data, rest)
        env.data.qpos[free : free + 7] = saved_marker
        mujoco.mj_forward(env.model, env.data)

        env.episode += 1
        env.frames = frames
        env.obs_joints = []
        env.frame_i = 0
        env.marker_pose = pose
        env.status = "corriendo"
        env.detail = f"ep {env.episode} · 0/{len(frames)}"
        env.jpeg = motion.render_jpeg(env.renderer, env.data)
        return True

    env.status = "fallo"
    env.detail = "sin solución IK"
    return False


def read_obs(env: _Env, offsets: dict[str, float]) -> list[float]:
    """Read current 6 joint positions in follower units (degrees, gripper 0..100)."""
    obs = [
        float(np.rad2deg(env.data.qpos[env.model.joint(name).qposadr.item()]) - offsets[name])
        for name in motion.JOINTS[:-1]
    ]
    grip = float(env.data.qpos[env.model.joint("gripper").qposadr.item()])
    grip_pct = float(np.clip((grip - env.grip_low) / max(env.grip_high - env.grip_low, 1e-6), 0.0, 1.0) * 100.0)
    obs.append(grip_pct)
    return obs


def _step_env(env: _Env, offsets: dict[str, float]) -> bool:
    """Advance one 30 Hz trajectory frame using real MuJoCo contact physics.

    Returns True when the episode has finished.
    """
    env.obs_joints.append(read_obs(env, offsets))
    action = env.frames[env.frame_i]
    for name, act_id in zip(motion.JOINTS[:-1], env.act_ids[:-1]):
        env.data.ctrl[act_id] = np.deg2rad(float(action[f"{name}.pos"]) + offsets[name])
    grip_cmd = float(action["gripper.pos"])
    # Map the real-servo hold command (10%) to full sim closure (0%) so the jaw squeezes the barrel.
    if grip_cmd <= motion.GRIP_HOLD + 1.0:
        grip_cmd = 0.0
    env.data.ctrl[env.act_ids[-1]] = env.grip_low + grip_cmd / 100.0 * (
        env.grip_high - env.grip_low
    )
    for _ in range(env.substeps):
        mujoco.mj_step(env.model, env.data)

    env.frame_i += 1
    env.detail = f"ep {env.episode} · {env.frame_i}/{len(env.frames)}"
    return env.frame_i >= len(env.frames)


def _save_episode(env: _Env) -> Path:
    """Save a successful synthetic episode to data/synth/ in the same layout as trials."""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    folder = paths.SYNTH / f"{stamp}-sim{env.env_id + 1}-ep{env.episode}"
    folder.mkdir(parents=True, exist_ok=True)

    raw = base64.standard_b64decode(env.jpeg)
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is not None:
        cv2.imwrite(str(folder / "frame.jpg"), img)

    names = [f"{name}.pos" for name in motion.JOINTS]
    actions = np.array([[f[name] for name in names] for f in env.frames], dtype=np.float32)
    obs = np.asarray(env.obs_joints, dtype=np.float32) if env.obs_joints else actions.copy()
    np.savez_compressed(folder / "joints.npz", names=np.array(names), joints=actions, obs=obs, actions=actions)
    meta = {
        "env_id": env.env_id + 1,
        "episode": env.episode,
        "marker_pose": env.marker_pose,
        "n_frames": len(env.frames),
        "seconds": round(len(env.frames) * motion.DT, 1),
        "success": True,
    }
    (folder / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return folder


def dataset_summary() -> dict:
    """Summarize saved synthetic episodes in data/synth/ and any trained policy metadata."""
    episodes = 0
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

    from so101 import policy as policy_mod

    real_episodes, real_frames = policy_mod.list_real_episodes()

    return {
        "episodes": episodes,
        "frames": frames,
        "real_episodes": real_episodes,
        "real_frames": real_frames,
        "poses": poses,
        "policy": policy_info,
    }


def _publish_state(
    envs: list[_Env],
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
                        "id": env.env_id + 1,
                        "status": env.status,
                        "detail": env.detail,
                        "jpeg": env.jpeg,
                    }
                    for env in envs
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


def run(stop: threading.Event | None = None, n_envs: int = N_ENVS) -> None:
    """Run n_envs MuJoCo rollouts in one thread until stop is set."""
    stop = stop or threading.Event()
    base_seed = int(time.time()) & 0xFFFF
    envs = [_make_env(i, base_seed + i * 97) for i in range(n_envs)]
    offsets = motion.arm_offsets()

    attempts = 0
    successes = 0
    failures = 0
    last_ok_jpeg = ""
    last_ok_label = ""

    # ponytail: single-threaded lockstep loop avoids MuJoCo OpenGL context-per-thread issues on Windows.
    for env in envs:
        if stop.is_set():
            break
        _reset_episode(env)
        _publish_state(envs, attempts, successes, failures, last_ok_jpeg, last_ok_label)
    last_pub = time.perf_counter()

    try:
        while not stop.is_set():
            finished_any = False
            for env in envs:
                if stop.is_set():
                    break
                if env.status != "corriendo" or not env.frames:
                    _reset_episode(env)
                    continue
                done = _step_env(env, offsets)
                if done:
                    finished_any = True
                    attempts += 1
                    env.jpeg = motion.render_jpeg(env.renderer, env.data)
                    if table.covered(env.model, env.data):
                        successes += 1
                        env.status = "ok"
                        env.detail = f"ep {env.episode} · dentro"
                        folder = _save_episode(env)
                        last_ok_jpeg = env.jpeg
                        last_ok_label = f"Sim #{env.env_id + 1} · ep {env.episode} ({folder.name})"
                    else:
                        failures += 1
                        env.status = "fallo"
                        env.detail = f"ep {env.episode} · fuera"

            now = time.perf_counter()
            if finished_any or (now - last_pub) >= PUBLISH_DT:
                for env in envs:
                    if env.status == "corriendo":
                        env.jpeg = motion.render_jpeg(env.renderer, env.data)
                _publish_state(envs, attempts, successes, failures, last_ok_jpeg, last_ok_label)
                last_pub = now
    finally:
        for env in envs:
            env.renderer.close()
