"""Behavior Cloning MLP policy trained on synthetic and/or real episodes and evaluated closed-loop."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any, Literal

import mujoco
import numpy as np
import torch
from torch import nn

from navbe import live, motion, park, paths, synth, table

DataSource = Literal["synth", "real", "hybrid"]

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


def _pack_episode(
    obs: np.ndarray, actions: np.ndarray, mx: float, my: float, yaw_deg: float
) -> tuple[np.ndarray, np.ndarray] | None:
    """Build (X, Y) matrices for one episode."""
    n = len(actions)
    if n < 2 or len(obs) != n:
        return None
    yaw_rad = float(np.deg2rad(yaw_deg))
    t_norm = np.linspace(0.0, 1.0, n, dtype=np.float32).reshape(-1, 1)
    cond = np.tile(np.array([mx, my, np.sin(yaw_rad), np.cos(yaw_rad)], dtype=np.float32), (n, 1))
    return np.hstack([obs.astype(np.float32), cond, t_norm]), actions.astype(np.float32)


def _load_synth_or_demo_episode(folder: Path, require_ok: bool) -> tuple[np.ndarray, np.ndarray] | None:
    """Load one episode from data/synth/ or data/demos/."""
    meta_file = folder / "meta.json"
    npz_file = folder / "joints.npz"
    if not (folder.is_dir() and meta_file.is_file() and npz_file.is_file()):
        return None
    try:
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        if require_ok and meta.get("approved") is False:
            return None
        if require_ok and meta.get("covered") is False and meta.get("approved") is not True:
            return None
        pose = meta.get("marker_pose") or {}
        mx = float(pose["x"])
        my = float(pose["y"])
        yaw_deg = float(pose.get("yaw_deg", 0.0))
        data = np.load(npz_file)
        actions = np.asarray(data["actions"] if "actions" in data else data["joints"], dtype=np.float32)
        if "obs" in data and len(data["obs"]) == len(actions):
            obs = np.asarray(data["obs"], dtype=np.float32)
        else:
            obs = np.vstack([actions[:1], actions[:-1]]).astype(np.float32)
        return _pack_episode(obs, actions, mx, my, yaw_deg)
    except Exception:
        return None


def _is_trial_usable(meta: dict[str, Any]) -> bool:
    """Return True when a real Arena trial is approved or verified successful."""
    if meta.get("approved") is True:
        return True
    if meta.get("approved") is False:
        return False
    outcome = meta.get("outcome") or {}
    if outcome.get("succeeded") is True or outcome.get("covered") is True:
        return True
    diag = outcome.get("diagnosis") or {}
    return diag.get("succeeded") is True


def _load_trial_episode(folder: Path) -> tuple[np.ndarray, np.ndarray] | None:
    """Load one approved/successful real Arena episode from data/trials/."""
    meta_file = folder / "meta.json"
    npz_file = folder / "joints.npz"
    if not (folder.is_dir() and meta_file.is_file() and npz_file.is_file()):
        return None
    try:
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        if not _is_trial_usable(meta):
            return None
        marker_xy = meta.get("marker_xy")
        if not marker_xy or len(marker_xy) < 2:
            return None
        mx, my = float(marker_xy[0]), float(marker_xy[1])
        yaw_deg = float(meta.get("yaw_deg", 0.0))
        actions = np.asarray(np.load(npz_file)["joints"], dtype=np.float32)
        actual_file = folder / "actual_joints.npz"
        if actual_file.is_file():
            actual = np.asarray(np.load(actual_file)["joints"], dtype=np.float32)
            obs = actual if len(actual) == len(actions) else np.vstack([actions[:1], actions[:-1]])
        else:
            obs = np.vstack([actions[:1], actions[:-1]])
        return _pack_episode(obs, actions, mx, my, yaw_deg)
    except Exception:
        return None


def list_real_episodes() -> tuple[int, int]:
    """Return (episode_count, frame_count) of usable real episodes in data/demos/ and data/trials/."""
    episodes = 0
    frames = 0
    if paths.DEMOS.is_dir():
        for folder in sorted(paths.DEMOS.iterdir()):
            ep = _load_synth_or_demo_episode(folder, require_ok=True)
            if ep is not None:
                episodes += 1
                frames += len(ep[1])
    if paths.TRIALS.is_dir():
        for folder in sorted(paths.TRIALS.iterdir()):
            ep = _load_trial_episode(folder)
            if ep is not None:
                episodes += 1
                frames += len(ep[1])
    return episodes, frames


def _load_episodes(source: DataSource) -> tuple[list[tuple[np.ndarray, np.ndarray]], int, int]:
    """Load episodes according to source ('synth', 'real', or 'hybrid')."""
    episodes: list[tuple[np.ndarray, np.ndarray]] = []
    synth_count = 0
    real_count = 0

    if source in ("synth", "hybrid") and paths.SYNTH.is_dir():
        for folder in sorted(paths.SYNTH.iterdir()):
            ep = _load_synth_or_demo_episode(folder, require_ok=False)
            if ep is not None:
                episodes.append(ep)
                synth_count += 1

    if source in ("real", "hybrid"):
        if paths.DEMOS.is_dir():
            for folder in sorted(paths.DEMOS.iterdir()):
                ep = _load_synth_or_demo_episode(folder, require_ok=True)
                if ep is not None:
                    episodes.append(ep)
                    real_count += 1
        if paths.TRIALS.is_dir():
            for folder in sorted(paths.TRIALS.iterdir()):
                ep = _load_trial_episode(folder)
                if ep is not None:
                    episodes.append(ep)
                    real_count += 1

    if len(episodes) < MIN_EPISODES:
        raise RuntimeError(
            f"Se necesitan al menos {MIN_EPISODES} episodios para '{source}' (hay {len(episodes)})."
        )
    return episodes, synth_count, real_count


def load_checkpoint() -> tuple[nn.Sequential, dict[str, Any]]:
    """Load the saved BC policy checkpoint for inference in MuJoCo or Arena."""
    if not paths.POLICY.is_file():
        raise RuntimeError("Aún no hay política entrenada. Pulsa 'Entrenar política' primero.")
    ckpt = torch.load(paths.POLICY, map_location="cpu", weights_only=False)
    model = _build_mlp()
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def predict_step(
    model: nn.Sequential,
    ckpt: dict[str, Any],
    obs: np.ndarray,
    cond: np.ndarray,
    step: int,
    n_steps: int,
) -> np.ndarray:
    """Run one normalized forward pass and return 6 joint targets in follower units."""
    x_mean = np.asarray(ckpt["x_mean"], dtype=np.float32)
    x_std = np.asarray(ckpt["x_std"], dtype=np.float32)
    y_mean = np.asarray(ckpt["y_mean"], dtype=np.float32)
    y_std = np.asarray(ckpt["y_std"], dtype=np.float32)
    t_norm = np.array([min(1.0, step / max(1, n_steps - 1))], dtype=np.float32)
    feat = (np.concatenate([obs.astype(np.float32), cond.astype(np.float32), t_norm]) - x_mean) / x_std
    with torch.no_grad():
        pred_norm = model(torch.from_numpy(feat).unsqueeze(0)).squeeze(0).numpy()
    return (pred_norm * y_std + y_mean).astype(np.float32)


def train(stop: threading.Event | None = None, source: DataSource = "synth") -> dict[str, Any]:
    """Train a Behavior Cloning MLP with an 80/20 episode train/val split."""
    stop = stop or threading.Event()
    episodes, synth_count, real_count = _load_episodes(source)
    n_episodes = len(episodes)
    avg_steps = int(round(float(np.mean([len(ep[1]) for ep in episodes]))))

    rng = np.random.default_rng(42)
    order = rng.permutation(n_episodes)
    n_val = max(1, int(round(n_episodes * 0.2)))
    val_idx = order[:n_val]
    train_idx = order[n_val:]

    X_train = np.vstack([episodes[i][0] for i in train_idx]).astype(np.float32)
    Y_train = np.vstack([episodes[i][1] for i in train_idx]).astype(np.float32)
    X_val = np.vstack([episodes[i][0] for i in val_idx]).astype(np.float32)
    Y_val = np.vstack([episodes[i][1] for i in val_idx]).astype(np.float32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_name = "CUDA" if device.type == "cuda" else "CPU"

    x_mean = X_train.mean(axis=0)
    x_std = np.maximum(X_train.std(axis=0), 1e-5)
    y_mean = Y_train.mean(axis=0)
    y_std = np.maximum(Y_train.std(axis=0), 1e-5)

    x_t = torch.from_numpy((X_train - x_mean) / x_std).to(device)
    y_t = torch.from_numpy((Y_train - y_mean) / y_std).to(device)
    xv_t = torch.from_numpy((X_val - x_mean) / x_std).to(device)
    yv_t = torch.from_numpy((Y_val - y_mean) / y_std).to(device)

    model = _build_mlp().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.MSELoss()

    n_samples = len(x_t) + len(xv_t)
    loss_history: list[float] = []
    val_loss_history: list[float] = []

    live.publish(
        {
            "policy_train": {
                "status": "running",
                "source": source,
                "epoch": 0,
                "epochs": EPOCHS,
                "loss": None,
                "val_loss": None,
                "loss_history": [],
                "val_loss_history": [],
                "device": device_name,
                "episodes_used": n_episodes,
                "synth_episodes": synth_count,
                "real_episodes": real_count,
                "frames_used": n_samples,
            }
        }
    )

    for epoch in range(1, EPOCHS + 1):
        if stop.is_set():
            break
        model.train()
        perm = torch.randperm(len(x_t), device=device)
        total = 0.0
        for start in range(0, len(x_t), BATCH_SIZE):
            idx = perm[start : start + BATCH_SIZE]
            opt.zero_grad()
            pred = model(x_t[idx])
            loss = loss_fn(pred, y_t[idx])
            loss.backward()
            opt.step()
            total += float(loss.item()) * len(idx)

        epoch_loss = round(total / max(1, len(x_t)), 5)
        model.eval()
        with torch.no_grad():
            val_loss = round(float(loss_fn(model(xv_t), yv_t).item()), 5)
        loss_history.append(epoch_loss)
        val_loss_history.append(val_loss)

        if epoch == 1 or epoch % 4 == 0 or epoch == EPOCHS:
            live.publish(
                {
                    "policy_train": {
                        "status": "running",
                        "source": source,
                        "epoch": epoch,
                        "epochs": EPOCHS,
                        "loss": epoch_loss,
                        "val_loss": val_loss,
                        "loss_history": loss_history,
                        "val_loss_history": val_loss_history,
                        "device": device_name,
                        "episodes_used": n_episodes,
                        "synth_episodes": synth_count,
                        "real_episodes": real_count,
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
            "source": source,
        },
        paths.POLICY,
    )
    meta = {
        "source": source,
        "episodes_used": n_episodes,
        "synth_episodes": synth_count,
        "real_episodes": real_count,
        "frames_used": n_samples,
        "epochs": len(loss_history),
        "final_loss": loss_history[-1] if loss_history else 0.0,
        "final_val_loss": val_loss_history[-1] if val_loss_history else 0.0,
        "loss_history": loss_history,
        "val_loss_history": val_loss_history,
        "device": device_name,
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    paths.POLICY_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    live.publish(
        {
            "policy_train": {
                "status": "done",
                "source": source,
                "epoch": len(loss_history),
                "epochs": EPOCHS,
                "loss": meta["final_loss"],
                "val_loss": meta["final_val_loss"],
                "loss_history": loss_history,
                "val_loss_history": val_loss_history,
                "device": device_name,
                "episodes_used": n_episodes,
                "synth_episodes": synth_count,
                "real_episodes": real_count,
                "frames_used": n_samples,
            }
        }
    )
    return meta


def evaluate(stop: threading.Event | None = None) -> dict[str, Any]:
    """Run the trained neural policy closed-loop in MuJoCo (no IK planner) and stream frames."""
    stop = stop or threading.Event()
    model, ckpt = load_checkpoint()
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
            pred = predict_step(model, ckpt, obs, cond, step, n_steps)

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
