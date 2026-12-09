"""Behavior Cloning MLP policy trained on data/synth/ and evaluated closed-loop in MuJoCo."""

from __future__ import annotations

import json
import threading
import time
from typing import Any

import mujoco
import numpy as np
import torch
from torch import nn

from so101 import live, motion, park, paths, synth, table

MIN_EPISODES = 3
EPOCHS = 120
BATCH_SIZE = 256
LR = 2e-3
EVAL_PUBLISH_DT = 1.0 / 10.0


def _build_mlp() -> nn.Sequential:
    """3-layer MLP mapping [6 joints, marker x, y, sin(yaw), cos(yaw), t_norm] -> 6 joint targets."""
    return nn.Sequential(
        nn.Linear(11, 128),
        nn.ReLU(),
        nn.Linear(128, 128),
        nn.ReLU(),
        nn.Linear(128, 6),
    )


def _load_dataset() -> tuple[np.ndarray, np.ndarray, int, int]:
    """Load all saved synthetic episodes from data/synth/ into (X, Y) arrays."""
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    lengths: list[int] = []

    if paths.SYNTH.is_dir():
        for folder in sorted(paths.SYNTH.iterdir()):
            meta_file = folder / "meta.json"
            npz_file = folder / "joints.npz"
            if not (folder.is_dir() and meta_file.is_file() and npz_file.is_file()):
                continue
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
                pose = meta.get("marker_pose") or {}
                mx = float(pose["x"])
                my = float(pose["y"])
                yaw_rad = float(np.deg2rad(float(pose.get("yaw_deg", 0.0))))
                data = np.load(npz_file)
                actions = np.asarray(
                    data["actions"] if "actions" in data else data["joints"], dtype=np.float32
                )
                if "obs" in data and len(data["obs"]) == len(actions):
                    obs = np.asarray(data["obs"], dtype=np.float32)
                else:
                    # Fallback for legacy episodes saved before obs_joints was logged.
                    obs = np.vstack([actions[:1], actions[:-1]]).astype(np.float32)
            except Exception:
                continue

            n = len(actions)
            if n < 2:
                continue
            t_norm = np.linspace(0.0, 1.0, n, dtype=np.float32).reshape(-1, 1)
            cond = np.tile(
                np.array([mx, my, np.sin(yaw_rad), np.cos(yaw_rad)], dtype=np.float32),
                (n, 1),
            )
            xs.append(np.hstack([obs, cond, t_norm]))
            ys.append(actions)
            lengths.append(n)

    if len(lengths) < MIN_EPISODES:
        raise RuntimeError(
            f"Se necesitan al menos {MIN_EPISODES} episodios exitosos en data/synth/ (hay {len(lengths)})."
        )
    return (
        np.vstack(xs).astype(np.float32),
        np.vstack(ys).astype(np.float32),
        len(lengths),
        int(round(float(np.mean(lengths)))),
    )


def train(stop: threading.Event | None = None) -> dict[str, Any]:
    """Train a Behavior Cloning MLP on data/synth/ and stream loss updates to so101.live."""
    stop = stop or threading.Event()
    X, Y, n_episodes, avg_steps = _load_dataset()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_name = "CUDA" if device.type == "cuda" else "CPU"

    x_mean = X.mean(axis=0)
    x_std = np.maximum(X.std(axis=0), 1e-5)
    y_mean = Y.mean(axis=0)
    y_std = np.maximum(Y.std(axis=0), 1e-5)

    x_t = torch.from_numpy((X - x_mean) / x_std).to(device)
    y_t = torch.from_numpy((Y - y_mean) / y_std).to(device)

    model = _build_mlp().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.MSELoss()

    n_samples = len(x_t)
    loss_history: list[float] = []

    live.publish(
        {
            "policy_train": {
                "status": "running",
                "epoch": 0,
                "epochs": EPOCHS,
                "loss": None,
                "loss_history": [],
                "device": device_name,
                "episodes_used": n_episodes,
                "frames_used": n_samples,
            }
        }
    )

    for epoch in range(1, EPOCHS + 1):
        if stop.is_set():
            break
        perm = torch.randperm(n_samples, device=device)
        total = 0.0
        for start in range(0, n_samples, BATCH_SIZE):
            idx = perm[start : start + BATCH_SIZE]
            opt.zero_grad()
            pred = model(x_t[idx])
            loss = loss_fn(pred, y_t[idx])
            loss.backward()
            opt.step()
            total += float(loss.item()) * len(idx)

        epoch_loss = round(total / max(1, n_samples), 5)
        loss_history.append(epoch_loss)

        if epoch == 1 or epoch % 4 == 0 or epoch == EPOCHS:
            live.publish(
                {
                    "policy_train": {
                        "status": "running",
                        "epoch": epoch,
                        "epochs": EPOCHS,
                        "loss": epoch_loss,
                        "loss_history": loss_history,
                        "device": device_name,
                        "episodes_used": n_episodes,
                        "frames_used": n_samples,
                    }
                }
            )

    paths.DATA.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.cpu().state_dict(),
            "x_mean": x_mean,
            "x_std": x_std,
            "y_mean": y_mean,
            "y_std": y_std,
            "avg_steps": avg_steps,
        },
        paths.POLICY,
    )
    meta = {
        "episodes_used": n_episodes,
        "frames_used": n_samples,
        "epochs": len(loss_history),
        "final_loss": loss_history[-1] if loss_history else 0.0,
        "loss_history": loss_history,
        "device": device_name,
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    paths.POLICY_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    live.publish(
        {
            "policy_train": {
                "status": "done",
                "epoch": len(loss_history),
                "epochs": EPOCHS,
                "loss": meta["final_loss"],
                "loss_history": loss_history,
                "device": device_name,
                "episodes_used": n_episodes,
                "frames_used": n_samples,
            }
        }
    )
    return meta


def evaluate(stop: threading.Event | None = None) -> dict[str, Any]:
    """Run the trained neural policy closed-loop in MuJoCo (no IK planner) and stream frames."""
    stop = stop or threading.Event()
    if not paths.POLICY.is_file():
        raise RuntimeError("Aún no hay política entrenada. Pulsa 'Entrenar política' primero.")

    ckpt = torch.load(paths.POLICY, map_location="cpu", weights_only=False)
    model = _build_mlp()
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    x_mean = np.asarray(ckpt["x_mean"], dtype=np.float32)
    x_std = np.asarray(ckpt["x_std"], dtype=np.float32)
    y_mean = np.asarray(ckpt["y_mean"], dtype=np.float32)
    y_std = np.asarray(ckpt["y_std"], dtype=np.float32)
    n_steps = int(ckpt.get("avg_steps", 393))

    env = synth._make_env(0, int(time.time()) & 0xFFFF)
    offsets = motion.arm_offsets()
    grip_j = env.model.joint("gripper").id
    grip_a = env.model.actuator("gripper").id
    env.model.jnt_range[grip_j, 0] = -0.25
    env.model.actuator_ctrlrange[grip_a, 0] = -0.25
    env.grip_low = -0.25

    try:
        pose = synth._sample_marker_outside(env)
        free = env.model.joint("marker_free").qposadr.item()
        saved_marker = env.data.qpos[free : free + 7].copy()

        env.data.qvel[:] = 0.0
        rest = {f"{name}.pos": float(park.REST[name]) for name in motion.JOINTS}
        motion.apply_action(env.model, env.data, rest)
        env.data.qpos[free : free + 7] = saved_marker
        mujoco.mj_forward(env.model, env.data)

        mx = float(pose["x"])
        my = float(pose["y"])
        yaw_rad = float(np.deg2rad(float(pose["yaw_deg"])))
        cond = np.array([mx, my, np.sin(yaw_rad), np.cos(yaw_rad)], dtype=np.float32)

        start_z = float(env.data.geom("marker").xpos[2])
        max_z = start_z
        last_pub = 0.0

        for step in range(n_steps):
            if stop.is_set():
                break
            obs = np.asarray(synth.read_obs(env, offsets), dtype=np.float32)
            t_norm = np.array([step / max(1, n_steps - 1)], dtype=np.float32)
            feat = (np.concatenate([obs, cond, t_norm]) - x_mean) / x_std
            with torch.no_grad():
                pred_norm = model(torch.from_numpy(feat).unsqueeze(0)).squeeze(0).numpy()
            pred = pred_norm * y_std + y_mean

            for j, (name, act_id) in enumerate(zip(motion.JOINTS[:-1], env.act_ids[:-1])):
                env.data.ctrl[act_id] = np.deg2rad(float(pred[j]) + offsets[name])
            grip_cmd = float(np.clip(pred[5], 0.0, 100.0))
            if grip_cmd <= motion.GRIP_HOLD + 1.0:
                grip_cmd = 0.0
            env.data.ctrl[env.act_ids[-1]] = env.grip_low + grip_cmd / 100.0 * (
                env.grip_high - env.grip_low
            )

            for _ in range(env.substeps):
                mujoco.mj_step(env.model, env.data)

            z = float(env.data.geom("marker").xpos[2])
            if z > max_z:
                max_z = z

            now = time.perf_counter()
            if (now - last_pub) >= EVAL_PUBLISH_DT:
                jpeg = motion.render_jpeg(env.renderer, env.data)
                live.publish(
                    {
                        "policy_eval": {
                            "status": "running",
                            "step": step + 1,
                            "n_steps": n_steps,
                            "jpeg": jpeg,
                            "covered": False,
                            "lift_cm": round((max_z - start_z) * 100.0, 1),
                            "marker_pose": pose,
                        }
                    }
                )
                last_pub = now

        covered = bool(table.covered(env.model, env.data))
        lift_cm = round((max_z - start_z) * 100.0, 1)
        jpeg = motion.render_jpeg(env.renderer, env.data)
        out = {
            "status": "ok" if covered else "fallo",
            "step": n_steps,
            "n_steps": n_steps,
            "jpeg": jpeg,
            "covered": covered,
            "lift_cm": lift_cm,
            "marker_pose": pose,
        }
        live.publish({"policy_eval": out})
        return out
    finally:
        env.renderer.close()
